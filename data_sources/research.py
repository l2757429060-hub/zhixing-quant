"""
ResearchDataSource: Layer 2 — 研报检索 (东财 reportapi).
"""
import re
from pathlib import Path

from .base import BaseDataSource

import logging
logger = logging.getLogger(__name__)

REPORT_API = "https://reportapi.eastmoney.com/report/list"
PDF_TPL = "https://pdf.dfcfw.com/pdf/H3_{info_code}_1.pdf"


class ResearchDataSource(BaseDataSource):
    """Layer 2: 研报 — Eastmoney report API."""

    def __init__(self, cache_dir: str = "data/signal_cache"):
        super().__init__(cache_dir)

    def get_stock_reports(self, code: str, max_pages: int = 3) -> list[dict]:
        """
        Pull research reports for a stock.
        Returns: [{title, publishDate, orgSName, infoCode, rating,
                  predictThisYearEps, predictNextYearEps, ...}]
        """
        all_records = []
        for page in range(1, max_pages + 1):
            params = {
                "industryCode": "*", "pageSize": "100", "industry": "*",
                "rating": "*", "ratingChange": "*",
                "beginTime": "2020-01-01", "endTime": "2030-01-01",
                "pageNo": str(page), "fields": "", "qType": "0",
                "orgCode": "", "code": code, "rcode": "",
                "p": str(page), "pageNum": str(page),
                "pageNumber": str(page),
            }
            try:
                resp = self._get(REPORT_API, params=params, timeout=30, wait_time=0.3)
                d = resp.json()
                rows = d.get("data") or []
                if not rows:
                    break
                all_records.extend(rows)
                if page >= (d.get("TotalPage", 1) or 1):
                    break
            except Exception:
                break
        return all_records

    def search_reports(self, keyword: str, max_pages: int = 1) -> list[dict]:
        """Keyword search (uses code=* + filters by title)."""
        all_records = []
        for page in range(1, max_pages + 1):
            params = {
                "industryCode": "*", "pageSize": "50", "industry": "*",
                "rating": "*", "ratingChange": "*",
                "beginTime": "2024-01-01", "endTime": "2030-01-01",
                "pageNo": str(page), "fields": "", "qType": "0",
                "orgCode": "", "code": "*", "rcode": "",
                "p": str(page), "pageNum": str(page),
                "pageNumber": str(page),
            }
            try:
                resp = self._get(REPORT_API, params=params, timeout=30, wait_time=0.3)
                d = resp.json()
                rows = d.get("data") or []
                if not rows:
                    break
                keyword_lower = keyword.lower()
                filtered = [
                    r for r in rows
                    if keyword_lower in (r.get("title", "") or "").lower()
                ]
                all_records.extend(filtered)
                if page >= (d.get("TotalPage", 1) or 1):
                    break
            except Exception:
                break
        return all_records

    def download_pdf(self, info_code: str, target_dir: str = "./reports") -> str | None:
        """Download a single report PDF by infoCode."""
        if not info_code:
            return None
        target = Path(target_dir) / f"{info_code}.pdf"
        if target.exists():
            return str(target)
        url = PDF_TPL.format(info_code=info_code)
        try:
            resp = self._get(url, headers={
                "Referer": "https://data.eastmoney.com/",
            }, timeout=60)
            if resp.status_code == 200 and len(resp.content) >= 1024:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(resp.content)
                return str(target)
        except Exception:
            logger.warning("Operation failed", exc_info=True)
        return None
