"""
AnnouncementsDataSource: Layer 5 — 公告 (巨潮 cninfo via akshare).
"""
import akshare as ak

from .base import BaseDataSource


class AnnouncementsDataSource(BaseDataSource):
    """Layer 5: 公告 — cninfo announcements."""

    def __init__(self, cache_dir: str = "data/signal_cache"):
        super().__init__(cache_dir)

    @staticmethod
    def _cninfo_market(code: str) -> str:
        """6-digit code → cninfo market name."""
        if code.startswith("6"):
            return "沪市"
        elif code.startswith("8"):
            return "北交所"
        return "深市"

    def get_announcements(self, code: str, limit: int = 50) -> list[dict]:
        """List announcements for a stock (cninfo via akshare)."""
        market = self._cninfo_market(code)
        try:
            df = ak.stock_zh_a_disclosure_report_cninfo(
                symbol=code, market=market,
            )
            if df.empty:
                return []
            df = df.head(limit)
            return df.rename(columns={
                "公告标题": "title", "公告类型": "type",
                "公告日期": "date", "公告链接": "url",
            }).to_dict(orient="records")
        except Exception:
            return []
