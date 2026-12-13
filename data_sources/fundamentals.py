"""
FundamentalsDataSource: Layer 4 — 基础数据 (mootdx finance/F10 + akshare).
"""
import akshare as ak

from .base import BaseDataSource

import logging
logger = logging.getLogger(__name__)

F10_CATEGORIES = [
    "最新提示", "公司概况", "财务分析",
    "股东研究", "股本结构", "资本运作",
    "业内点评", "行业分析", "公司大事",
]


class FundamentalsDataSource(BaseDataSource):
    """Layer 4: 基础数据 — mootdx finance snapshots + F10 + akshare basics."""

    def __init__(self, cache_dir: str = "data/signal_cache"):
        super().__init__(cache_dir)
        self._tdx = None

    def _get_tdx(self):
        if self._tdx is None:
            from mootdx.quotes import Quotes
            self._tdx = Quotes.factory(market="std")
        return self._tdx

    def get_finance_snapshot(self, code: str) -> dict:
        """37-field quarterly snapshot via mootdx TCP."""
        try:
            tdx = self._get_tdx()
            data = tdx.finance(symbol=code)
            if data is None:
                return {}
            return {k: v for k, v in data.items() if v is not None}
        except Exception:
            return {}

    def get_f10(self, code: str, category: str = None) -> dict:
        """
        F10 text data. If category is None, fetch all 9 categories.
        Returns: {category_name: text} or single text string.
        """
        cats = [category] if category else F10_CATEGORIES
        result = {}
        try:
            tdx = self._get_tdx()
            for cat in cats:
                try:
                    text = tdx.F10(symbol=code, name=cat)
                    result[cat] = text or ""
                except Exception:
                    result[cat] = ""
        except Exception:
            logger.warning("Operation failed", exc_info=True)
        return result if not category else result.get(category, "")

    def get_stock_info(self, code: str) -> dict:
        """Basic stock info via akshare (market cap in yuan!)."""
        try:
            df = ak.stock_individual_info_em(symbol=code)
            if df.empty:
                return {}
            info = {}
            for _, row in df.iterrows():
                key = str(row.get("item", ""))
                val = row.get("value", "")
                if key == "总市值":
                    try:
                        val = float(val) / 1e8  # yuan → yi
                    except (ValueError, TypeError):
                        pass
                info[key] = val
            return info
        except Exception:
            return {}
