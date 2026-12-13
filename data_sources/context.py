"""
DataContext — 统一数据门面。

六层数据源收束为单一入口。Selector/Backtest/AI 全部走这个门面，
不再各自持有 CSVManager / MarketDataSource / SignalDataSource。

渐进兼容：现有代码仍可独立使用 CSVManager 等老接口。
"""
import json
import logging
import math
import time
from pathlib import Path
from datetime import datetime
from typing import Optional

import pandas as pd

from .signals import SignalDataSource
from .market import MarketDataSource
from .research import ResearchDataSource
from .news import NewsDataSource
from .fundamentals import FundamentalsDataSource
from .announcements import AnnouncementsDataSource
from utils.logger import get_logger


def _make_signal(cache_dir="data/signal_cache"):
    return SignalDataSource(cache_dir=cache_dir)

def _make_market(cache_dir="data/signal_cache"):
    return MarketDataSource(cache_dir=cache_dir)

def _make_research(cache_dir="data/signal_cache"):
    return ResearchDataSource(cache_dir=cache_dir)

def _make_news(cache_dir="data/signal_cache"):
    return NewsDataSource(cache_dir=cache_dir)

def _make_fundamentals(cache_dir="data/signal_cache"):
    return FundamentalsDataSource(cache_dir=cache_dir)

def _make_announcements(cache_dir="data/signal_cache"):
    return AnnouncementsDataSource(cache_dir=cache_dir)

logger = get_logger(__name__)


# Tencent exposes ``mcap_yi`` in 亿元. DataContext's public market-cap
# mapping is consumed by strategy thresholds expressed in yuan.
_MCAP_CACHE_VERSION = 2
_MCAP_CACHE_UNIT = "yuan"
_TENCENT_MCAP_YI_TO_YUAN = 100_000_000


def _positive_finite_number(value) -> float:
    """Return a usable positive number, or zero for malformed quote data."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def _tencent_mcap_yi_to_yuan(value) -> float:
    """Convert Tencent's mcap_yi field from 亿元 to yuan."""
    return _positive_finite_number(value) * _TENCENT_MCAP_YI_TO_YUAN


class DataContext:
    """统一数据门面 — 所有数据请求的唯一入口。"""

    def __init__(self, data_dir: str = "data", enable_signals: bool = True,
                 csv_manager=None):
        self.data_dir = Path(data_dir)
        self._csv_manager = csv_manager  # 允许注入 mock
        self._names_cache: dict = {}
        self._mcap_cache: dict = {}
        self._mcap_date: str = ""

        # 六层数据源（懒加载）
        self._market = None
        self._signals = None
        self._research = None
        self._news = None
        self._fundamentals = None
        self._announcements = None
        self._enable_signals = enable_signals

    # ── 懒加载 ──────────────────────────────────────
    @property
    def csv(self):
        if self._csv_manager is None:
            from utils.csv_manager import CSVManager
            self._csv_manager = CSVManager(str(self.data_dir))
        return self._csv_manager

    @property
    def market(self):
        if self._market is None:
            self._market = _make_market()
        return self._market

    @property
    def signals(self):
        if self._signals is None:
            self._signals = _make_signal()
        return self._signals

    @property
    def research(self):
        if self._research is None:
            self._research = _make_research()
        return self._research

    @property
    def news(self):
        if self._news is None:
            self._news = _make_news()
        return self._news

    @property
    def fundamentals(self):
        if self._fundamentals is None:
            self._fundamentals = _make_fundamentals()
        return self._fundamentals

    @property
    def announcements(self):
        if self._announcements is None:
            self._announcements = _make_announcements()
        return self._announcements

    # ── 行情层 (Layer 1) ────────────────────────────
    def get_index_macd(self, code: str = "999999") -> dict:
        """指数 MACD 择时信号。"""
        return self.market.get_index_macd(code)

    def get_market_overview(self) -> dict:
        """三大指数 MACD + 实时行情快照。"""
        return self.market.get_market_overview()

    def get_batch_quotes(self, codes: list) -> dict:
        """批量实时行情：PE/PB/市值/换手率/涨跌停。"""
        return self.market.get_tencent_quotes(codes)

    # ── 信号层 (Layer 6) ────────────────────────────
    def get_hot_stocks(self) -> pd.DataFrame:
        """当日强势股 + 题材归因。"""
        if not self._enable_signals:
            return pd.DataFrame()
        try:
            return self.signals.get_hot_stocks(use_cache=True)
        except Exception:
            logger.warning("同花顺强势股抓取失败", exc_info=True)
            return pd.DataFrame()

    def get_northbound_flow(self) -> dict:
        """北向资金实时流向。"""
        if not self._enable_signals:
            return {"total_net": 0, "sh_net": 0, "sz_net": 0, "signal": "neutral"}
        try:
            return self.signals.get_northbound_flow()
        except Exception:
            logger.warning("北向资金抓取失败", exc_info=True)
            return {"total_net": 0, "sh_net": 0, "sz_net": 0, "signal": "neutral"}

    def get_daily_dragon_tiger(self, min_net_buy: float = None) -> dict:
        """当日龙虎榜汇总。"""
        if not self._enable_signals:
            return {"date": "", "total_records": 0, "stocks": []}
        try:
            return self.signals.get_daily_dragon_tiger(min_net_buy=min_net_buy)
        except Exception:
            logger.warning("龙虎榜抓取失败", exc_info=True)
            return {"date": "", "total_records": 0, "stocks": []}

    def get_dragon_tiger_detail(self, code: str) -> dict:
        """单只股票龙虎榜席位明细。"""
        if not self._enable_signals:
            return {"records": [], "seats": {"buy": [], "sell": []}, "institution": {}}
        try:
            return self.signals.get_dragon_tiger_board(code)
        except Exception:
            logger.warning(f"龙虎榜详情抓取失败 {code}", exc_info=True)
            return {"records": [], "seats": {"buy": [], "sell": []}, "institution": {}}

    def get_concept_blocks(self, code: str) -> dict:
        """百度概念板块归属（行业/概念/地域三维分类）。"""
        if not self._enable_signals:
            return {"concept_tags": [], "industry": "", "region": ""}
        try:
            return self.signals.get_concept_blocks(code)
        except Exception:
            return {"concept_tags": [], "industry": "", "region": ""}

    def get_lockup_expiry(self, code: str = None, forward_days: int = 90) -> dict:
        """限售解禁：历史 + 未来预警。"""
        if not self._enable_signals:
            return {"history": [], "upcoming": []}
        try:
            return self.signals.get_lockup_expiry(code=code, forward_days=forward_days)
        except Exception:
            logger.warning("解禁数据抓取失败", exc_info=True)
            return {"history": [], "upcoming": []}

    def build_signal_matrix(self, candidate_codes: list) -> pd.DataFrame:
        """多信号源复合评分矩阵。"""
        if not self._enable_signals:
            logger.event("data.signal_matrix", status="disabled")
            return pd.DataFrame()
        try:
            matrix = self.signals.build_signal_matrix(candidate_codes)
            logger.event("data.signal_matrix", status="ok", codes=len(candidate_codes),
                         rows=0 if matrix is None else len(matrix))
            return matrix
        except Exception:
            logger.warning("信号矩阵构建失败", exc_info=True)
            logger.event("data.signal_matrix", level=logging.ERROR, status="error",
                         codes=len(candidate_codes), exc_info=True)
            return pd.DataFrame()

    # ── 股票数据层（盘后一次计算归档，全局复用）─────

    def archive_daily(self, force: bool = False) -> dict:
        """盘后批量计算全市场共享指标并归档。

        前置条件：数据测试通过 + 新鲜度检查 → 批量算指标 → 归档。
        归档后所有模块通过 get_stock_data() 直接读取，不再各自算指标。
        """
        # 数据测试前置
        from data_sources.validator import DataValidator
        validator = DataValidator(self)
        vresult = validator.run_all(sample_size=30)
        ok, reason = validator.ok_to_archive()
        if not ok and not force:
            logger.error(f"数据测试不通过，拒绝归档: {reason}")
            logger.event("data.archive", status="rejected", reason=reason, stage="validator")
            return {"date": None, "ok": 0, "fail": 0, "error": reason}
        if not ok:
            logger.warning(f"数据测试不通过，强制归档: {reason}")
            logger.event("data.archive_forced", level=logging.WARNING, reason=reason,
                         stage="validator")

        # 新鲜度前置检查
        fresh = self.check_freshness(sample_size=30)
        if fresh["status"] != "ok" and not force:
            reason = fresh.get("advice", fresh.get("error", "数据新鲜度未通过"))
            logger.warning(f"拒绝归档: {reason}")
            logger.event("data.archive", status="rejected", reason=reason, stage="freshness")
            return {"date": None, "ok": 0, "fail": 0, "error": reason, "freshness": fresh}

        from utils.shared_indicators import SharedIndicators
        si = SharedIndicators(str(self.data_dir))
        codes = self.list_stocks()
        manifest = si.compute_daily(self.csv, codes, force=force)
        manifest["freshness"] = fresh

        # 同时归档信号矩阵（同花顺/北向/龙虎榜 — 盘后算一次，Pipeline不再逐股请求API）
        signal_file = self.data_dir / "reports" / (manifest["date"] or "latest") / "signal_matrix.csv"
        try:
            signal_file.parent.mkdir(parents=True, exist_ok=True)
            matrix = self.build_signal_matrix(codes)
            if not matrix.empty:
                matrix.to_csv(signal_file, index=False, encoding='utf-8-sig')
                manifest["signal_matrix"] = {"rows": len(matrix), "path": str(signal_file)}
                logger.info(f"信号矩阵归档: {len(matrix)} 条")
                logger.event("data.signal_matrix_archived", rows=len(matrix),
                             file=str(signal_file))
        except Exception as e:
            logger.warning(f"信号矩阵归档失败: {e}")
            logger.event("data.signal_matrix_archived", level=logging.WARNING,
                         status="error", error=f"{type(e).__name__}: {e}")

        logger.info(f"日报归档完成: {manifest['date']} | ok={manifest['ok']} fail={manifest['fail']}")
        logger.event("data.archive", status="ok", date=manifest.get("date"),
                     ok=manifest.get("ok"), fail=manifest.get("fail"),
                     forced=bool(force), signal_rows=manifest.get("signal_matrix", {}).get("rows"))
        return manifest

    def daily_ready(self) -> bool:
        """最新交易日的共享指标是否已完整归档。

        按数据日期判断而非墙钟日期：归档以数据最新交易日命名，
        周末/节假日/盘前用墙钟日期会误判为未归档，导致每次运行全市场重算。
        """
        from utils.shared_indicators import SharedIndicators
        si = SharedIndicators(str(self.data_dir))
        latest_archive = si.get_date()
        if not latest_archive:
            return False
        # 数据端最新日期（抽样大盘蓝筹，必有数据）
        try:
            probe = self.csv.read_stock('000001')
            if probe is None or probe.empty or 'date' not in probe.columns:
                return False
            data_latest = str(probe['date'].max())[:10]
            return latest_archive >= data_latest
        except Exception:
            return si.today_ready()

    def backup(self, keep_days: int = 7) -> dict:
        """备份 data/ 到 data/backups/YYYY-MM-DD.zip。保留最近N天。"""
        import shutil
        today = datetime.now().strftime('%Y-%m-%d')
        backup_dir = self.data_dir / 'backups'
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / f'{today}.zip'

        try:
            shutil.make_archive(
                str(backup_path.with_suffix('')),
                'zip',
                str(self.data_dir),
                include=lambda p: 'backups' not in p and '__pycache__' not in p
            )
            logger.info(f"数据备份: {backup_path} ({backup_path.stat().st_size/1024/1024:.0f}MB)")
        except Exception as e:
            logger.warning(f"备份失败: {e}")
            return {"error": str(e)}

        # 清理旧备份
        for f in sorted(backup_dir.glob('*.zip')):
            try:
                age = (datetime.now() - datetime.fromtimestamp(f.stat().st_mtime)).days
                if age > keep_days:
                    f.unlink()
            except Exception:
                pass

        return {"path": str(backup_path), "kept_days": keep_days}

    def _latest_archive_date(self) -> str:
        """获取最新归档日期。"""
        from utils.shared_indicators import SharedIndicators
        si = SharedIndicators(str(self.data_dir))
        return si.get_date() or "latest"

    def list_stocks(self) -> list:
        """所有可用股票代码。"""
        return self.csv.list_all_stocks()

    def get_stock_data(self, code: str) -> pd.DataFrame:
        """单只股票数据（降序，含全部共享指标）。

        优先读当天归档 → 最近归档 → 现场算（兜底）。
        归档路径: data/reports/YYYY-MM-DD/shared_indicators/{code}.csv
        """
        from utils.shared_indicators import SharedIndicators
        si = SharedIndicators(str(self.data_dir))
        df = si.load_daily(code, csv_manager=self.csv)
        if df is not None and not df.empty:
            # 确保降序（共享指标存的是升序）
            if 'date' in df.columns:
                df = df.sort_values('date', ascending=False).reset_index(drop=True)
            logger.event("data.stock_loaded", level=logging.DEBUG, code=code,
                         rows=len(df), source="archive")
            return df
        logger.event("data.stock_loaded", level=logging.DEBUG, code=code,
                     rows=0, source="empty")
        return pd.DataFrame()

    def get_stock_batch(self, codes: list, date_str: str = None) -> dict:
        """批量加载带共享指标的股票数据。

        Returns: {code: DataFrame}
        """
        from utils.shared_indicators import SharedIndicators
        si = SharedIndicators(str(self.data_dir))
        batch = si.load_daily_batch(codes, csv_manager=self.csv, date_str=date_str)
        logger.event("data.batch_loaded", level=logging.DEBUG, codes=len(codes or []),
                     loaded=len(batch or {}), date=date_str)
        return batch

    def get_stock_names(self) -> dict:
        """股票名称映射 {code: name}，带缓存。"""
        if self._names_cache:
            return self._names_cache

        names_file = self.data_dir / 'stock_names.json'
        if names_file.exists():
            try:
                self._names_cache = json.loads(names_file.read_text(encoding='utf-8'))
                logger.event("data.names", level=logging.DEBUG, source="json",
                             count=len(self._names_cache))
                return self._names_cache
            except Exception as exc:
                logger.event("data.names_corrupt", level=logging.WARNING,
                             file=str(names_file), error=str(exc)[:200])

        # 兜底：从 CSV 列表推导
        codes = self.list_stocks()
        self._names_cache = {c: f"股票{c}" for c in codes}
        logger.event("data.names", level=logging.WARNING, source="derived",
                     count=len(self._names_cache))
        return self._names_cache

    def get_market_caps(self, codes: list) -> dict:
        """批量获取实时市值（单位：元；同日缓存 + 缺码补取）。"""
        today = datetime.now().strftime('%Y-%m-%d')
        cache_file = self.data_dir / '.mcap_cache.json'

        # 加载缓存。旧版未标单位，且直接缓存腾讯的 mcap_yi（亿元）；
        # 仅对这个已知旧格式迁移，未知单位不猜测，避免静默使用错误市值。
        cached = {}
        cache_needs_write = False
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding='utf-8'))
                if data.get('date') == today:
                    raw_caps = data.get('caps', {})
                    unit = data.get('unit')
                    if isinstance(raw_caps, dict) and unit in (None, 'yi', _MCAP_CACHE_UNIT):
                        multiplier = (
                            1 if unit == _MCAP_CACHE_UNIT
                            else _TENCENT_MCAP_YI_TO_YUAN
                        )
                        cached = {
                            code: _positive_finite_number(value) * multiplier
                            for code, value in raw_caps.items()
                            if _positive_finite_number(value) > 0
                        }
                        cache_needs_write = (
                            unit != _MCAP_CACHE_UNIT
                            or data.get('version') != _MCAP_CACHE_VERSION
                        )
                    elif unit is not None:
                        logger.warning("忽略未知市值缓存单位: %s", unit)
            except Exception:
                pass

        # 缓存命中直接返回，缺失的从腾讯API补（去重后取）
        result = {}
        missing = []
        for c in dict.fromkeys(codes):
            if c in cached and cached[c] > 0:
                result[c] = cached[c]
            else:
                missing.append(c)

        new_caps = {}
        if missing:
            batch_size = 80  # 腾讯API单次上限

            def store_quotes(quotes):
                for code, quote in quotes.items():
                    value = (
                        _tencent_mcap_yi_to_yuan(quote.get('mcap_yi', 0))
                        if isinstance(quote, dict) else 0
                    )
                    if value > 0:
                        new_caps[code] = value
                        result[code] = value
                    else:
                        result[code] = cached.get(code, 0)

            for start in range(0, len(missing), batch_size):
                batch = missing[start:start + batch_size]
                try:
                    # wait_time=0.3 → 每批请求前限速，避免触发腾讯接口风控
                    quotes = self.market.get_tencent_quotes(batch, wait_time=0.3)
                    store_quotes(quotes)
                except Exception:
                    # 失败重试一次，仍失败则记录警告
                    try:
                        quotes = self.market.get_tencent_quotes(batch, wait_time=0.3)
                        store_quotes(quotes)
                    except Exception:
                        time.sleep(2)
                        logger.warning(f"市值补取失败 (batch start={start})")
                        logger.event("data.market_caps_failed", level=logging.WARNING,
                                     batch_start=start, batch_size=len(batch))
                        for c in batch:
                            result[c] = cached.get(c, 0)

        requested = len(set(codes or []))
        hits = max(requested - len(missing), 0)
        logger.event("data.market_caps", level=logging.DEBUG,
                     requested=requested, cached=hits, fetched=len(new_caps),
                     missing=len(missing),
                     hit_ratio=round(hits / requested, 3) if requested else 0)

        # 缓存和公开返回值统一使用元。即使没有缺码，也要持久化旧格式迁移。
        cached.update(new_caps)
        self._mcap_cache = cached
        self._mcap_date = today
        if cache_needs_write or new_caps:
            try:
                cache_file.write_text(
                    json.dumps({
                        'version': _MCAP_CACHE_VERSION,
                        'date': today,
                        'unit': _MCAP_CACHE_UNIT,
                        'caps': cached,
                    }, ensure_ascii=False),
                    encoding='utf-8')
            except Exception:
                pass

        return result

    # ── 新闻层 (Layer 3) ────────────────────────────
    def get_stock_news(self, code: str, limit: int = 10) -> list:
        """单只股票相关新闻。"""
        try:
            return self.news.get_stock_news(code)[:limit]
        except Exception:
            return []

    def get_financial_news(self, category: str = "A股", limit: int = 20) -> list:
        """财联社分类新闻。"""
        try:
            return self.news.get_financial_news(category=category)[:limit]
        except Exception:
            return []

    # ── 研报层 (Layer 2) ────────────────────────────
    def get_stock_reports(self, code: str, max_pages: int = 2) -> list:
        """个股研报列表。"""
        try:
            return self.research.get_stock_reports(code, max_pages=max_pages)
        except Exception:
            return []

    # ── 基础数据层 (Layer 4) ────────────────────────
    def get_finance_snapshot(self, code: str) -> dict:
        """37 字段财务快照。"""
        try:
            return self.fundamentals.get_finance_snapshot(code)
        except Exception:
            return {}

    def get_f10(self, code: str, category: str = None) -> dict:
        """F10 公司资料。"""
        try:
            return self.fundamentals.get_f10(code, category)
        except Exception:
            return {}

    # ── 公告层 (Layer 5) ────────────────────────────
    def get_announcements(self, code: str, limit: int = 10) -> list:
        """个股公告。"""
        try:
            return self.announcements.get_stock_announcements(code)[:limit]
        except Exception:
            return []

    # ── 数据新鲜度 + 多源交叉验证 ───────────────────

    def check_freshness(self, sample_size: int = 30, as_of=None,
                        probe_external: bool = True) -> dict:
        """多源抽样检查数据新鲜度。

        从 CSV / Tencent / akshare 三个源取最新日期，
        比较哪个最新、CSV 是否落后。
        """
        import random
        from utils.data_freshness import summarize_freshness
        from utils.trading_calendar import (
            CalendarCoverageError, calendar_info, latest_completed_trading_day, shanghai_now,
        )

        codes = self.list_stocks()
        if not codes:
            return {"status": "empty", "csv_fresh": False, "csv_stale_days": None,
                    "error": "无股票数据", "advice": "无股票数据，无法归档"}

        sample = random.Random(0).sample(sorted(codes), min(sample_size, len(codes)))
        today = as_of or shanghai_now()
        try:
            trading_day = latest_completed_trading_day(today)
        except CalendarCoverageError as exc:
            return {"status": "unknown", "csv_fresh": False, "csv_stale_days": None,
                    "error": str(exc), "advice": str(exc), "calendar": calendar_info()}

        # 每个样本都进入分母；不能用最新的一个文件替整个市场背书。
        csv_dates = {}
        source_errors = []
        for code in sample:
            try:
                df = self.csv.read_stock(code)
                dates = pd.to_datetime(df['date'], errors='coerce')
                if dates.notna().any():
                    csv_dates[code] = dates.max().date()
                else:
                    source_errors.append(f"csv/{code}: 无有效日期")
            except Exception as exc:
                source_errors.append(f"csv/{code}: {exc}")

        summary = summarize_freshness(csv_dates, trading_day, len(sample))
        csv_latest = summary['latest_date']
        sources = {"csv": {"status": summary['status'], "read_errors": summary['read_error_count']},
                   "tencent": {"status": "not_checked"}, "akshare": {"status": "not_checked"}}

        # 源2: Tencent 实时报价（判断是否今天有交易）
        tencent_available = False
        if probe_external:
            try:
                quotes = self.market.get_tencent_quotes(sample[:10])
                tencent_available = bool(quotes)
                sources['tencent'] = {"status": "available" if quotes else "empty"}
            except Exception as exc:
                sources['tencent'] = {"status": "failed", "error": str(exc)}
                source_errors.append(f"tencent: {exc}")

        # 源3: akshare 最新交易日
        akshare_date = None
        if probe_external:
            try:
                import akshare as ak
                df_idx = ak.stock_zh_index_daily(symbol="sh000001")
                if not df_idx.empty:
                    akshare_date = pd.to_datetime(df_idx['date']).max().date()
                sources['akshare'] = {"status": "available" if akshare_date else "empty"}
            except Exception as exc:
                sources['akshare'] = {"status": "failed", "error": str(exc)}
                source_errors.append(f"akshare: {exc}")

        # 判断新鲜度
        csv_stale_days = summary['staleness_days']
        csv_ok = summary['ok']

        report = {
            "check_time": today.strftime("%Y-%m-%d %H:%M"),
            "expected_trading_day": str(trading_day),
            "csv_latest": str(csv_latest) if csv_latest else None,
            "csv_mode_date": summary['mode_date'],
            "csv_stale_days": csv_stale_days,
            "staleness_unit": "trading_days",
            "csv_fresh": csv_ok,
            "sample": summary,
            "calendar": calendar_info(),
            "sources": sources,
            "source_errors": source_errors[:10],
            "degraded": bool(source_errors) or any(s['status'] == 'empty' for s in sources.values()),
            "tencent_live": tencent_available,
            "akshare_latest": str(akshare_date) if akshare_date else None,
            "status": summary['status'],
            "advice": "数据新鲜，可以归档" if csv_ok
                       else f"完整日线覆盖{summary['fresh_ratio']:.0%}，要求至少90%；建议检查数据后重新更新",
        }

        if not csv_ok:
            logger.warning(f"数据新鲜度: CSV众数={summary['mode_date']} 落后{csv_stale_days}个交易日 "
                           f"(预期{trading_day})")
            if akshare_date and (csv_latest is None or str(akshare_date) > csv_latest):
                report["advice"] += f" | akshare 有更新数据(到{akshare_date})，可运行 python main.py update"
        if report['degraded']:
            logger.warning(f"新鲜度检查存在数据源降级: {sources}")
            logger.event("data.freshness_degraded", level=logging.WARNING,
                         sources=sources, errors=source_errors[:5])

        logger.event("data.freshness", status=report['status'],
                     expected_trading_day=str(trading_day),
                     csv_latest=report.get('csv_latest'),
                     stale_days=csv_stale_days,
                     fresh_ratio=summary.get('fresh_ratio'),
                     degraded=report['degraded'])
        return report

    def ensure_fresh(self) -> dict:
        """检查新鲜度，如果数据不是最新的则尝试从多源获取。

        优先用 akshare 增量更新，失败则尝试 TDX。
        """
        fresh = self.check_freshness(sample_size=20)
        if fresh["status"] == "ok":
            logger.event("data.ensure_fresh", action="skip", reason="数据已是最新")
            return {"action": "skip", "reason": "数据已是最新", "freshness": fresh}

        if fresh['status'] == 'unknown':
            logger.event("data.ensure_fresh", level=logging.WARNING, action="failed",
                         reason=fresh['advice'])
            return {"action": "failed", "reason": fresh['advice'], "freshness": fresh}
        logger.info("数据新鲜度未通过，尝试自动更新...")

        # 尝试 akshare 增量更新
        try:
            from utils.akshare_fetcher import AKShareFetcher
            fetcher = AKShareFetcher(str(self.data_dir))
            codes = self.list_stocks()[:100]  # 先更新前100只验证
            updated = 0
            for code in codes:
                try:
                    fetcher.fetch_stock_update(code, days=10)
                    updated += 1
                except Exception as exc:
                    logger.event("data.ensure_fresh_stock_failed", level=logging.DEBUG,
                                 code=code, error=f"{type(exc).__name__}: {exc}")
            logger.info(f"akshare增量更新: {updated}/{len(codes)} 只")
            logger.event("data.ensure_fresh", action="updated", source="akshare",
                         updated=updated, total=len(codes))
            if updated > 50:
                fresh = self.check_freshness(sample_size=20)
                if fresh['status'] == 'ok':
                    return {"action": "updated", "source": "akshare",
                            "updated": updated, "freshness": fresh}
        except Exception as e:
            logger.warning(f"akshare自动更新失败: {e}")
            logger.event("data.ensure_fresh", level=logging.ERROR, action="failed",
                         source="akshare", error=f"{type(e).__name__}: {e}")

        return {"action": "failed", "reason": "自动更新未成功，请手动运行 python main.py update",
                "freshness": fresh}

    @staticmethod
    def _latest_trading_day(ref_date=None):
        """兼容入口：最近交易日（含交易所节假日）。"""
        from utils.trading_calendar import latest_trading_day
        return latest_trading_day(ref_date)

    # ── 数据质量校验 ────────────────────────────────
    _quality_report: dict = None

    def validate(self, force: bool = False) -> dict:
        """全量数据质量校验。

        检查项：日期新鲜度 / 覆盖率 / 异常价格 / 零成交量 / 文件完整性 / 数据断层
        结果缓存在 self._quality_report，调用方通过 .quality 属性读取。

        Returns: {check_time, total_stocks, health_score, checks: {...}, warnings, errors}
        """
        if self._quality_report is not None and not force:
            return self._quality_report

        from utils.data_quality import DataQualityChecker

        checker = DataQualityChecker(str(self.data_dir))
        report = checker.run_full_check()

        # 注入市值数据校验
        try:
            codes = self.list_stocks()
            caps = self.get_market_caps(codes[:100])  # 抽样校验
            cap_ok = sum(1 for v in caps.values() if v > 0)
            report['checks']['market_cap_coverage'] = {
                'sample': len(caps),
                'with_data': cap_ok,
                'status': 'ok' if cap_ok > 50 else 'degraded',
            }
        except Exception:
            report['checks']['market_cap_coverage'] = {'status': 'failed'}

        # 注入新鲜度检查
        try:
            report['checks']['freshness'] = self.check_freshness(sample_size=30)
        except Exception as e:
            report['checks']['freshness'] = {"status": "failed", "error": str(e)}

        # 注入交叉验证结果
        try:
            cross = self.cross_validate(sample_size=min(20, total))
            report['checks']['cross_validation'] = cross
            if cross['health'] == 'bad':
                report['errors'].append(f"交叉验证严重异常: {cross['high_severity']} 处高严重度偏差")
            elif cross['health'] == 'warn':
                report['warnings'].append(f"交叉验证轻微差异: {cross['total_discrepancies']} 处")
        except Exception as e:
            report['checks']['cross_validation'] = {"health": "failed", "error": str(e)}

        self._quality_report = report

        # 数据不合格 → 打 warning
        health = report.get('health_score', 100)
        if health < 60:
            logger.error(f"数据质量严重不达标 (health={health})")
            for err in report.get('errors', []):
                logger.error(f"  [ERROR] {err}")
        elif health < 80:
            logger.warning(f"数据质量偏低 (health={health})")
            for w in report.get('warnings', []):
                logger.warning(f"  [WARN] {w}")

        logger.event("data.validate", health_score=health,
                     total_stocks=report.get('total_stocks'),
                     errors=len(report.get('errors', [])),
                     warnings=len(report.get('warnings', [])),
                     status="error" if health < 60 else "warn" if health < 80 else "ok")
        return report

    @property
    def quality(self) -> dict:
        """获取最近一次校验报告（如果没有则自动执行）。"""
        if self._quality_report is None:
            self.validate()
        return self._quality_report

    def cross_validate(self, sample_size: int = 20, price_tolerance: float = 0.03,
                       mcap_tolerance: float = 0.15) -> dict:
        """多数据源交叉验证 — 同指标从不同源取数，比对一致性。

        验证项：
          1. 股价：TDX(CSV) vs Tencent vs akshare → 偏差 > price_tolerance 告警
          2. 市值：Tencent vs akshare fundamentals → 偏差 > mcap_tolerance 告警
          3. 股票列表：CSVManager vs akshare → 差异报告

        Returns:
          {sample_size, sources_checked, discrepancies: [...], health: 'ok'|'warn'|'bad'}
        """
        import random
        import time
        import akshare as ak

        codes = self.list_stocks()
        if not codes:
            return {"sample_size": 0, "health": "bad", "error": "无可用股票"}
        if len(codes) < sample_size:
            sample_size = len(codes)

        sample = random.sample(codes, min(sample_size, len(codes)))
        discrepancies = []
        sources = {"tdx_csv": "本地CSV(TDX)", "tencent": "腾讯行情", "akshare": "AKShare"}

        for i, code in enumerate(sample):
            # ── 源1: TDX CSV ──
            tdx_price = None
            try:
                df = self.get_stock_data(code)
                if not df.empty:
                    tdx_price = float(df.iloc[0]['close'])
            except Exception:
                pass

            # ── 源2: Tencent ──
            tencent_price = None
            tencent_mcap = None
            try:
                quotes = self.market.get_tencent_quotes([code])
                if code in quotes:
                    tencent_price = quotes[code].get('price', 0) or None
                    tencent_mcap = quotes[code].get('mcap_yi', 0) or None
            except Exception:
                pass

            # ── 源3: akshare ──
            akshare_price = None
            akshare_mcap = None
            try:
                df_ak = ak.stock_zh_a_hist(symbol=code, period="daily",
                                           start_date="20260101", end_date="20260514",
                                           adjust="qfq")
                if not df_ak.empty:
                    akshare_price = float(df_ak.iloc[-1]['收盘'])
            except Exception:
                pass

            time.sleep(0.3)  # akshare 限流

            # ── 比对 ──
            prices = {"tdx_csv": tdx_price, "tencent": tencent_price, "akshare": akshare_price}
            valid_prices = {k: v for k, v in prices.items() if v is not None and v > 0}

            if len(valid_prices) >= 2:
                p_vals = list(valid_prices.values())
                p_max, p_min = max(p_vals), min(p_vals)
                if p_max > 0:
                    pct_diff = (p_max - p_min) / p_min
                    if pct_diff > price_tolerance:
                        discrepancies.append({
                            "code": code,
                            "metric": "price",
                            "sources": {sources[k]: round(v, 2) for k, v in valid_prices.items()},
                            "pct_diff": round(pct_diff * 100, 1),
                            "severity": "high" if pct_diff > 0.05 else "medium",
                        })

            # 市值比对
            caps = {"tencent": tencent_mcap, "akshare": akshare_mcap}
            valid_caps = {k: v for k, v in caps.items() if v is not None and v > 0}
            if len(valid_caps) >= 2:
                c_vals = list(valid_caps.values())
                c_max, c_min = max(c_vals), min(c_vals)
                if c_min > 0:
                    cap_diff = (c_max - c_min) / c_min
                    if cap_diff > mcap_tolerance:
                        discrepancies.append({
                            "code": code,
                            "metric": "market_cap",
                            "sources": {sources[k]: f"{v:.1f}亿" for k, v in valid_caps.items()},
                            "pct_diff": round(cap_diff * 100, 1),
                            "severity": "medium",
                        })

            if (i + 1) % 10 == 0:
                logger.info(f"  交叉验证: [{i+1}/{len(sample)}] 已发现 {len(discrepancies)} 处差异")

        # ── 股票列表交叉验证 ──
        list_discrepancy = None
        try:
            ak_codes = set()
            df_list = ak.stock_zh_a_spot_em()
            if not df_list.empty and '代码' in df_list.columns:
                ak_codes = set(df_list['代码'].astype(str).str.zfill(6))
            csv_codes = set(codes)
            only_csv = csv_codes - ak_codes
            only_ak = ak_codes - csv_codes
            if len(only_csv) > 50 or len(only_ak) > 50:
                list_discrepancy = {
                    "in_csv_only": len(only_csv),
                    "in_akshare_only": len(only_ak),
                    "note": "本地CSV与akshare列表差异较大，可能数据不同步",
                }
        except Exception:
            pass

        # ── 汇总 ──
        high = [d for d in discrepancies if d['severity'] == 'high']
        health = "bad" if len(high) > 0 else ("warn" if len(discrepancies) > 2 else "ok")

        report = {
            "sample_size": len(sample),
            "sources_checked": list(sources.values()),
            "discrepancies": discrepancies,
            "high_severity": len(high),
            "total_discrepancies": len(discrepancies),
            "list_discrepancy": list_discrepancy,
            "health": health,
        }

        if health != "ok":
            logger.warning(f"交叉验证: {health} — {len(high)} 高严重度, {len(discrepancies)} 总差异")
            for d in high:
                logger.warning(f"  🔴 {d['code']} {d['metric']}: 偏差{d['pct_diff']}% {d['sources']}")

        logger.event("data.cross_validate", health=health, sample=len(sample),
                     discrepancies=len(discrepancies), high_severity=len(high),
                     list_mismatch=bool(list_discrepancy))
        return report
