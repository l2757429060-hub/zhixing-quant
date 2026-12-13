"""
数据质量监控 — 收盘后检查 CSV 数据的完整性、新鲜度、合理性。

用法:
    from utils.data_quality import DataQualityChecker
    checker = DataQualityChecker(data_dir="data")
    report = checker.run_full_check()
    # report 可直接传给 anomaly_alerts 或序列化到 JSON

检查项:
  1. 日期新鲜度 — 最新数据日期是否 ≥ 最近交易日
  2. 覆盖率 — 有数据的股票数是否在预期范围内（4500~5500）
  3. 异常价格 — 日涨跌幅 >20% 的价格尖刺
  4. 零成交量 — 连续 N 天成交量为零
  5. 文件大小 — 过小/过大的 CSV 文件
  6. 数据断层 — 相邻两条记录之间的日期差是否过大
"""
import json
import time
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from typing import Optional

import pandas as pd
import numpy as np

from utils.logger import get_logger
from utils.data_freshness import summarize_freshness
from utils.daily_bar_audit import audit_daily_bars
from utils.trading_calendar import (
    CalendarCoverageError, calendar_info, latest_trading_day,
    latest_completed_trading_day, shanghai_now, trading_days_between,
)

logger = get_logger(__name__)

# ── 阈值常量 ──────────────────────────────────────
EXPECTED_STOCK_COUNT_MIN = 4500    # 全市场最低预期股票数
EXPECTED_STOCK_COUNT_MAX = 6000    # 全市场最高预期股票数
MAX_DAILY_CHANGE_PCT = 20.0        # 单日涨跌幅超过此值视为异常
MAX_ZERO_VOL_DAYS = 10             # 连续零量天数超过此值告警
MIN_CSV_SIZE_BYTES = 200           # 小于此值视为损坏文件
MAX_CSV_SIZE_BYTES = 5 * 1024 * 1024  # 大于此值视为异常膨胀
MAX_DATE_GAP_DAYS = 7              # 相邻记录缺失交易日数大于此值视为断层
STALE_DAYS_WARNING = 1             # 距最新交易日超过此天数告警
STALE_DAYS_ERROR = 3               # 距最新交易日达到或超过此交易日数严重告警（含等号）
SAMPLE_SIZE = 200                  # 扫描异常时的抽样量


def _latest_trading_day(ref_date=None):
    """兼容入口：获取最近交易日（含交易所节假日）。"""
    return latest_trading_day(ref_date)


class DataQualityChecker:
    """数据质量检查器"""

    def __init__(self, data_dir: str = "data", as_of=None):
        self.data_dir = Path(data_dir)
        self.as_of = as_of
        self._warnings = []
        self._errors = []

    # ── 公共入口 ──────────────────────────────────

    def run_full_check(self) -> dict:
        """执行全量质量检查，返回结构化报告。"""
        t0 = time.time()
        self._warnings = []
        self._errors = []

        codes = self._list_all_codes()
        total = len(codes)

        report = {
            "check_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data_dir": str(self.data_dir),
            "total_stocks": total,
            "latest_trading_day": None,
            "calendar": calendar_info(),
            "checks": {},
            "warnings": [],
            "errors": [],
            "elapsed_sec": 0,
        }

        # 1. 覆盖率
        report["checks"]["coverage"] = self._check_coverage(total)

        # 2. 日期新鲜度（抽样 200 只）
        report["checks"]["freshness"] = self._check_freshness(codes)
        report["latest_trading_day"] = report["checks"]["freshness"].get("latest_trading_day")

        # 3. 异常扫描（抽样）
        sample = self._sample(codes, SAMPLE_SIZE)
        report["checks"]["anomalies"] = self._scan_anomalies(sample)
        report["checks"]["anomalies"]["sample_ratio"] = len(sample) / total if total else 0

        # 4. 汇总
        report["warnings"] = self._warnings[:30]  # 最多保留30条
        report["errors"] = self._errors[:20]
        report["healthy"] = len(self._errors) == 0
        report["trade_blockers"] = []
        for key, label in (("coverage", "数据覆盖率不足"), ("freshness", "日线新鲜度不达标")):
            if not report["checks"][key].get("ok"):
                report["trade_blockers"].append(label)
        if not report["healthy"]:
            report["trade_blockers"].append("存在数据质量错误")
        report["trade_ready"] = not report["trade_blockers"]
        report["elapsed_sec"] = round(time.time() - t0, 2)

        # 日志摘要
        if report["healthy"]:
            logger.info(f"数据质量检查通过: {total}只, {report['elapsed_sec']}s")
        else:
            logger.warning(
                f"数据质量检查发现 {len(self._errors)} 个错误, "
                f"{len(self._warnings)} 个警告"
            )

        return report

    # ── 检查项 ────────────────────────────────────

    def _check_coverage(self, total: int) -> dict:
        ok = EXPECTED_STOCK_COUNT_MIN <= total <= EXPECTED_STOCK_COUNT_MAX
        result = {
            "total": total,
            "expected_range": [EXPECTED_STOCK_COUNT_MIN, EXPECTED_STOCK_COUNT_MAX],
            "ok": ok,
        }
        if not ok:
            msg = f"股票总数 {total} 超出预期范围 [{EXPECTED_STOCK_COUNT_MIN}, {EXPECTED_STOCK_COUNT_MAX}]"
            self._warnings.append(msg)
        return result

    def _check_freshness(self, codes: list) -> dict:
        """抽样检查最新数据日期。"""
        try:
            latest_trading = latest_completed_trading_day(self.as_of or shanghai_now())
        except CalendarCoverageError as exc:
            self._errors.append(str(exc))
            return {"ok": False, "status": "unknown", "checked": 0, "mode_date": None,
                    "error": str(exc)}

        latest_dates = {}
        sample = self._sample(codes, 100)
        for code in sample:
            df = self._read_safe(code)
            if df.empty:
                continue
            try:
                dates = pd.to_datetime(df["date"], errors="coerce")
                if dates.notna().any():
                    latest_dates[code] = dates.max().date()
            except (KeyError, TypeError, ValueError):
                continue

        result = summarize_freshness(latest_dates, latest_trading, len(sample))
        self._errors.extend(result["invalid_samples"][:5])
        if result["mode_date"] is None:
            self._errors.append("无法读取任何数据的日期字段")
            return result

        staleness = result["staleness_days"]
        if staleness >= STALE_DAYS_ERROR:
            self._errors.append(
                f"数据过期: 众数日期={result['mode_date']}, 落后{staleness}个交易日"
            )
        if not result["ok"]:
            self._warnings.append(
                f"数据新鲜度不足: 最新日线覆盖{result['fresh_ratio']:.0%}, "
                f"要求{result['required_fresh_ratio']:.0%}; 读取失败{result['read_error_count']}只"
            )

        return result

    def _scan_anomalies(self, codes: list) -> dict:
        """扫描价格尖刺、零量、断层。"""
        price_spikes = []
        zero_vol_stocks = []
        date_gaps = []
        file_issues = []
        history_issues = []
        history_checked = 0
        unknown_years = set()

        for code in codes:
            path = self._csv_path(code)
            if not path.exists():
                file_issues.append(f"{code}: 文件缺失")
                self._errors.append(f"{code}: 日线文件缺失")
                continue

            # 文件大小
            size = path.stat().st_size
            if size < MIN_CSV_SIZE_BYTES:
                file_issues.append(f"{code}: 文件过小 ({size}B)")
                self._errors.append(f"{code}: 日线文件过小，无法确认完整性")
                continue
            if size > MAX_CSV_SIZE_BYTES:
                file_issues.append(f"{code}: 文件过大 ({size}B)")

            df = self._read_safe(code)
            history = audit_daily_bars(df)
            history_checked += 1
            unknown_years.update(history["unknown_calendar_years"])
            if history["errors"]:
                history_issues.append({"code": code, **history})
                self._errors.append(f"{code}: 历史日线异常: " + "; ".join(history["errors"]))
                # 有歧义的历史不能继续计算涨幅和断层，避免产生误导性告警。
                continue
            if len(df) < 5:
                continue

            # 价格尖刺：日间涨跌幅 > 阈值
            if "close" in df.columns:
                closes = df["close"].head(10).values
                for i in range(len(closes) - 1):
                    try:
                        prev = closes[i + 1]  # 降序：i+1 是前一天
                        curr = closes[i]
                        if prev <= 0:
                            continue
                        chg = abs((curr - prev) / prev) * 100
                        if chg > MAX_DAILY_CHANGE_PCT:
                            d = str(df["date"].iloc[i])[:10] if "date" in df.columns else f"row{i}"
                            price_spikes.append(f"{code} {d}: {chg:.1f}%")
                            break
                    except (ZeroDivisionError, TypeError, IndexError):
                        continue

            # 零成交量
            if "volume" in df.columns:
                vol = df["volume"].head(30)
                zero_run = 0
                max_run = 0
                for v in vol:
                    if pd.isna(v) or v == 0:
                        zero_run += 1
                        max_run = max(max_run, zero_run)
                    else:
                        zero_run = 0
                if max_run >= MAX_ZERO_VOL_DAYS:
                    zero_vol_stocks.append(f"{code}: 连续{max_run}天零量")

            # 日期断层
            if "date" in df.columns:
                dates = pd.to_datetime(
                    df["date"].head(20), errors="coerce"
                ).dropna()
                if len(dates) >= 2:
                    for i in range(len(dates) - 1):
                        try:
                            gap = max(0, abs(trading_days_between(
                                dates.iloc[i].date(), dates.iloc[i + 1].date()
                            )) - 1)
                        except CalendarCoverageError as exc:
                            if str(exc) not in self._warnings:
                                self._warnings.append(str(exc))
                            break
                        if gap > MAX_DATE_GAP_DAYS:
                            d1 = str(dates.iloc[i])[:10]
                            date_gaps.append(f"{code}: {d1} 缺失 {gap}个交易日")
                            break

        # 汇总
        if unknown_years:
            self._warnings.append(f"历史交易日历未覆盖 {sorted(unknown_years)} 年，仅检查周末，未验证节假日")
        for issue in file_issues[:5]:
            self._warnings.append(f"文件异常: {issue}")
        for spike in price_spikes[:10]:
            self._warnings.append(f"价格尖刺: {spike}")
        for zv in zero_vol_stocks[:10]:
            self._warnings.append(f"零量异常: {zv}")
        for gap in date_gaps[:10]:
            self._warnings.append(f"日期断层: {gap}")

        return {
            "sampled_stocks": len(codes),
            "history_checked": history_checked,
            "history_issue_count": len(history_issues),
            "history_issues": history_issues[:5],
            "unknown_calendar_years": sorted(unknown_years),
            "price_spike_count": len(price_spikes),
            "zero_vol_count": len(zero_vol_stocks),
            "date_gap_count": len(date_gaps),
            "file_issue_count": len(file_issues),
            "price_spikes": price_spikes[:5],
            "zero_vol_stocks": zero_vol_stocks[:5],
            "date_gaps": date_gaps[:5],
            "file_issues": file_issues[:5],
        }

    # ── 工具方法 ──────────────────────────────────

    def _list_all_codes(self) -> list:
        """获取所有股票代码。适配现有 CSV 目录结构（data/00/, data/30/...）。"""
        codes = []
        if not self.data_dir.exists():
            return codes
        for prefix_dir in sorted(self.data_dir.iterdir()):
            if not prefix_dir.is_dir() or prefix_dir.name.startswith("."):
                continue
            for f in prefix_dir.glob("*.csv"):
                code = f.stem
                if code.isdigit() and len(code) == 6 and not code.startswith("881"):
                    codes.append(code)
        return codes

    def _csv_path(self, code: str) -> Path:
        return self.data_dir / code[:2] / f"{code}.csv"

    def _read_safe(self, code: str) -> pd.DataFrame:
        try:
            df = pd.read_csv(self._csv_path(code))
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"].astype(str), format="mixed", errors="coerce")
                df = df.sort_values("date", ascending=False).reset_index(drop=True)
            return df
        except Exception:
            return pd.DataFrame()

    @staticmethod
    def _sample(codes: list, n: int) -> list:
        import random
        if len(codes) <= n:
            return codes
        return random.Random(0).sample(sorted(codes), n)
