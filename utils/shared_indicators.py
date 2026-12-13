"""
共享指标日报 — 当天算一次，全系统复用

每天收盘后跑一次 compute_daily()，生成 data/reports/YYYY-MM-DD/shared_indicators/。
所有模块（回测/选股/AI/调优）通过 load_daily() 直接读取，不再各自重复计算。

用法:
    from utils.shared_indicators import SharedIndicators
    si = SharedIndicators("data")

    # 收盘后：批量计算今天所有股票的共享指标
    manifest = si.compute_daily(csv_manager, stock_codes)

    # 任意模块：加载今天的共享指标
    df = si.load_daily("600519", csv_manager)  # 返回带全部指标列的 DataFrame

    # 检查今天是否已计算
    if si.today_ready():
        batch = si.load_daily_batch(codes, csv_manager)  # {code: DataFrame}
"""
from __future__ import annotations
import json
import os
import threading
import time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np
import pandas as pd

from utils.logger import get_logger


# ── 模块级便捷函数（selector 等直接调用）──────

def calculate_shared_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """给一个 OHLCV DataFrame 加上全部共享指标列。"""
    return SharedIndicators._compute(df)

logger = get_logger(__name__)


# ── 进程池 worker（compute_daily 并行用）────────────
# 指标计算是 CPU 密集 + GIL 锁死的 pandas 小操作，线程加速≈0，
# 必须用多进程才能真正用满多核。每个任务独立读/算/写不同文件，无竞争。
def _compute_daily_worker(args):
    """读原始K线 → 算共享指标 → 写归档。模块级函数保证可 pickle。"""
    from utils.csv_manager import CSVManager
    code, data_dir, date_str = args
    cm = CSVManager(str(data_dir))
    si = SharedIndicators(str(data_dir))
    path = si._stock_path(code, date_str)
    df = cm.read_stock(code)
    if df is None or df.empty:
        return code, "fail"
    try:
        result = si._compute(df)
        result.to_csv(path, index=False, date_format="%Y-%m-%d")
        return code, "ok"
    except Exception as e:
        logger.warning(f"共享指标计算失败 {code}: {e}")
        return code, "fail"


def _read_archive_with_retry(path, retries: int = 5, delay: float = 0.5):
    """读归档 CSV，遇百度网盘同步等瞬时文件锁错误自动重试。

    归档目录位于百度网盘同步盘，批量并行读取时可能撞上同步器正在写
    的瞬时锁（read_csv 抛 out of memory / tokenizing / [Errno 22] 错误）。
    正常路径无异常，retry 零开销；仅异常时指数退避重试
    (0.5s → 1s → 2s → 4s → 8s)，覆盖同步盘较长的锁定窗口。
    """
    for attempt in range(retries):
        try:
            return pd.read_csv(path, parse_dates=["date"])
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(delay * (2 ** attempt))
    return None  # 不可达，保类型


def _limit_blas_threads():
    """子进程把 BLAS 线程压到1，避免 16 进程 × N 线程超订 16 核。"""
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[k] = '1'


class SharedIndicators:
    """共享指标日报 — 当天算一次，存归档，全局复用"""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.reports_root = self.data_dir / "reports"

    # ── 路径 ──────────────────────────────────────

    def _daily_dir(self, date_str: str = None) -> Path:
        """当天归档目录"""
        d = date_str or datetime.now().strftime("%Y-%m-%d")
        return self.reports_root / d / "shared_indicators"

    def _stock_path(self, code: str, date_str: str = None) -> Path:
        return self._daily_dir(date_str) / f"{code}.csv"

    def _manifest_path(self, date_str: str = None) -> Path:
        return self._daily_dir(date_str) / "manifest.json"

    # ── 状态查询 ─────────────────────────────────

    def _archive_is_complete(self, date_str: str, min_files: int = 500) -> bool:
        """判断某日归档是否完整（防止 partial 归档劫持为"最新就绪"）。

        以实际 csv 文件数为准——manifest.total 可能被测试的抽样 compute_daily
        覆盖污染（如 08-21 目录实有 5518 个 csv 但 manifest.total=50）。
        全市场约 5518 只，测试抽样 50 只的 partial 归档 < min_files → 判不完整。
        """
        daily = self._daily_dir(date_str)
        if not daily.exists():
            return False
        try:
            n_csv = len(list(daily.glob('*.csv')))
        except Exception:
            return False
        return n_csv >= min_files

    def today_ready(self) -> bool:
        """今天的共享指标是否已「完整」归档（不再是"目录存在即就绪"）。"""
        return self._archive_is_complete(datetime.now().strftime("%Y-%m-%d"))

    def get_date(self) -> str | None:
        """获取已就绪的最新「完整」归档日期（跳过 partial 归档）。"""
        if not self.reports_root.exists():
            return None
        for d in sorted(self.reports_root.iterdir(), reverse=True):
            if d.is_dir() and (d / "shared_indicators").exists():
                if self._archive_is_complete(d.name):
                    return d.name
        return None

    # ── 核心：当天批量计算归档 ─────────────────────

    def compute_daily(self, csv_manager, stock_codes: list[str],
                      date_str: str = None, force: bool = False,
                      workers: int = 8) -> dict:
        """
        批量计算当日所有股票的共享指标，归档到 data/reports/YYYY-MM-DD/shared_indicators/。

        date_str 不传则自动从数据中检测最新交易日（避免未开盘时标错日期）。
        workers>1 时并行计算（各股独立读/算/写不同文件，线程安全）。

        进程池崩溃回退（2026-12-05 用户批准保留，非缺陷，不要改回去）：
        - 语义：进程池在 `ex.map`/上下文初始化阶段抛异常（如
          `BrokenProcessPool`、低提交内存下子进程无法初始化）时，先把
          `ok`/`fail` 计数清零，再走串行分支对整批 `todo` 重算；
          **绝不把进程池已经产出的部分结果混进最终输出**。
        - `pool_used` 只有在进程池整批全部成功跑完时才置 `True`；
          只要池抛过异常，就按串行路径的结果为准。
        - 这是经过批准的既定行为（替代原先“部分池结果混入输出”的不确定
          行为），评审时不要当成 bug 改回“池失败即整体中止/部分结果保留”。

        Returns: manifest dict {date, total, ok, fail, path}
        """
        # 自动检测数据中的最新日期
        if date_str is None:
            date_str = self._detect_latest_date(csv_manager, stock_codes)
            logger.info(f"检测到数据最新日期: {date_str}")

        daily = self._daily_dir(date_str)
        daily.mkdir(parents=True, exist_ok=True)

        total = len(stock_codes)
        date_label = date_str

        # 收集需要计算的股票（跳过已有归档）
        todo = [
            code for code in stock_codes
            if force or not self._stock_path(code, date_str).exists()
        ]
        skip = total - len(todo)

        ok = fail = 0
        pool_used = False
        if workers > 1 and len(todo) > 20:
            # 多进程：CPU密集指标计算不受GIL限制，16核全利用
            args_list = [(c, str(self.data_dir), date_str) for c in todo]
            try:
                with ProcessPoolExecutor(
                        max_workers=workers, initializer=_limit_blas_threads) as ex:
                    for i, (code, status) in enumerate(
                            ex.map(_compute_daily_worker, args_list), 1):
                        if status == "ok":
                            ok += 1
                        else:
                            fail += 1
                        if i % 500 == 0:
                            logger.info(
                                f"共享指标: [{i}/{len(todo)}] ok={ok} skip={skip} fail={fail}")
                pool_used = True
            except Exception as e:
                # 进程池在低提交内存/子进程无法初始化等场景会整体崩溃
                # （BrokenProcessPool）；与策略扫描阶段同模式回退串行，不丢股、不跳检。
                logger.warning(f"进程池指标计算失败，回退串行: {type(e).__name__}: {e}")
                ok, fail = 0, 0
        if not pool_used:
            # 串行回退（小批量、进程池不可用或池崩溃后）
            for i, code in enumerate(todo, 1):
                _, status = _compute_daily_worker(
                    (code, str(self.data_dir), date_str))
                if status == "ok":
                    ok += 1
                else:
                    fail += 1
                if i % 500 == 0:
                    logger.info(
                        f"共享指标: [{i}/{len(todo)}] ok={ok} skip={skip} fail={fail}")

        # 写 manifest
        manifest = {
            "date": date_label,
            "generated_at": datetime.now().isoformat(),
            "total": total, "ok": ok, "skip": skip, "fail": fail,
            "path": str(daily),
        }
        with open(self._manifest_path(date_str), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        # 串入 DataArchive
        try:
            from utils.data_archive import DataArchive
            arch = DataArchive(str(self.data_dir))
            arch.snapshot(
                source="shared_indicators",
                total_stocks=ok + skip,
                updated=ok,
                failed=fail,
                skipped=skip,
                reference_date=date_label,
                extra={"path": str(daily)},
            )
        except Exception:
            pass

        logger.info(f"共享指标日报完成: {date_label} | ok={ok} fail={fail}")
        return manifest

    # ── 加载 ──────────────────────────────────────

    def load_daily(self, code: str, csv_manager=None,
                   date_str: str = None) -> pd.DataFrame | None:
        """
        加载某只股票当天的共享指标 DataFrame。
        优先从当天归档读，没有则回退到最近归档，再不济现场算。
        """
        path = self._stock_path(code, date_str)
        if path.exists():
            try:
                return _read_archive_with_retry(path)
            except Exception:
                pass  # 瞬时文件锁重试耗尽 → 降级现场算，不让单股拖垮调用方

        # 回退：找最近归档
        latest = self.get_date()
        if latest:
            path = self._stock_path(code, latest)
            if path.exists():
                try:
                    return _read_archive_with_retry(path)
                except Exception:
                    pass  # 同上，降级现场算

        # 现场算
        if csv_manager is not None:
            df = csv_manager.read_stock(code)
            if df is not None and not df.empty:
                return self._compute(df)
        return None

    def load_daily_batch(self, codes: list[str], csv_manager=None,
                         date_str: str = None,
                         workers: int = 16) -> dict[str, pd.DataFrame]:
        """批量加载共享指标（线程并行读盘）。

        date_str 不传则用最新已归档日期（解析一次，避免每只重复扫目录）。
        归档缺失的股票现场计算（GIL受限，但只在归档未生成的少数股票发生）。
        """
        # 归档日期只解析一次
        if date_str is None:
            date_str = self.get_date()
        batch_dir = self._daily_dir(date_str) if date_str else None

        def _load_one(code):
            df = None
            if batch_dir is not None:
                p = batch_dir / f"{code}.csv"
                if p.exists():
                    try:
                        df = _read_archive_with_retry(p)
                    except Exception:
                        df = None
            if df is None or df.empty:
                # 归档缺失 → 现场算
                if csv_manager is not None:
                    raw = csv_manager.read_stock(code)
                    if raw is not None and not raw.empty:
                        df = self._compute(raw)
            return code, df

        result = {}
        if workers > 1 and len(codes) > 50:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for code, df in ex.map(_load_one, codes):
                    if df is not None and not df.empty:
                        result[code] = df
        else:
            for code in codes:
                _, df = _load_one(code)
                if df is not None and not df.empty:
                    result[code] = df
        return result

    # ── 内部 ──────────────────────────────────────

    @staticmethod
    def _detect_latest_date(csv_manager, stock_codes: list[str], sample_size: int = 100) -> str:
        """从数据中检测最新交易日（抽样100只取众数）。

        解决未开盘时段误标日期的问题：
        - 凌晨1点跑归档 → 数据实际是昨天的 → 应标为昨天
        - 下午4点跑归档 → 数据是今天的 → 标为今天
        """
        from collections import Counter
        dates = []
        import random
        sample = random.sample(stock_codes, min(sample_size, len(stock_codes)))
        for code in sample:
            df = csv_manager.read_stock(code)
            if df is not None and not df.empty and 'date' in df.columns:
                d = str(df.iloc[0]['date'])[:10]
                if d and d != 'nan':
                    dates.append(d)
        if dates:
            # 取众数——排除异常个别过期数据
            counter = Counter(dates)
            return counter.most_common(1)[0][0]
        # 兜底
        return datetime.now().strftime("%Y-%m-%d")

    @staticmethod
    def _compute(df: pd.DataFrame) -> pd.DataFrame:
        from utils.technical import (
            KDJ, calculate_macd, calculate_brick_chart,
            calculate_zhixing_trend, calculate_atr, REF,
        )
        result = df.copy()
        result["date"] = pd.to_datetime(result["date"])

        trend = calculate_zhixing_trend(df)
        for col in trend.columns:
            result[col] = trend[col].values

        kdj = KDJ(df)
        for col in kdj.columns:
            result[col] = kdj[col].values

        macd = calculate_macd(df)
        for col in macd.columns:
            if col not in result.columns:
                result[col] = macd[col].values

        brick = calculate_brick_chart(df)
        for col in brick.columns:
            if col not in result.columns:
                result[col] = brick[col].values

        prev_vol = REF(df["volume"], 1)
        prev_vol[prev_vol == 0] = 1
        result["vol_ratio"] = df["volume"] / prev_vol

        # ATR 动态仓位所需数据
        atr = calculate_atr(df, period=14)
        result["ATR"] = atr.values
        close_vals = df["close"].values
        result["ATR_pct"] = np.where(close_vals > 0, atr.values / close_vals, 0)

        return result

    # ── 管理 ──────────────────────────────────────

    def manifest(self, date_str: str = None) -> dict:
        p = self._manifest_path(date_str)
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def list_dates(self) -> list[str]:
        if not self.reports_root.exists():
            return []
        return sorted([
            d.name for d in self.reports_root.iterdir()
            if d.is_dir() and (d / "shared_indicators").exists()
        ], reverse=True)
