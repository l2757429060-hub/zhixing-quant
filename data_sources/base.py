"""
BaseDataSource: shared HTTP session, retry, rate-limit, code helpers.
All data source classes inherit from this.
"""
import time
import functools
from pathlib import Path
from typing import Optional
from datetime import datetime

import requests
import urllib.request


SESSION_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "Chrome/117.0.0.0 Safari/537.36"
)

# Valid A-share prefixes
_VALID_PREFIXES = ("0", "3", "6", "8", "9")


class BaseDataSource:
    """Shared HTTP + cache infrastructure for all data layers."""

    def __init__(self, cache_dir: str = "data/signal_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session: Optional[requests.Session] = None
        self._last_request: float = 0.0
        self._min_interval: float = 0.3

    # ------------------------------------------------------------------
    # Session (lazy-init)
    # ------------------------------------------------------------------
    @property
    def session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update({
                "User-Agent": SESSION_UA,
            })
        return self._session

    # ------------------------------------------------------------------
    # Rate limit — 借鉴 adata SunRequests 的 wait_time 思想（参数化限速）。
    # 每个请求调用时可覆盖全局间隔：wait_time 不传 → 用 self._min_interval；
    # 显式传入则本次请求用它（单位为秒，adata 是毫秒，这里统一秒更直观）。
    # ------------------------------------------------------------------
    def _wait_if_needed(self, wait_time: float = None):
        """距上次请求不足间隔则 sleep。wait_time 覆盖默认 self._min_interval。"""
        interval = wait_time if wait_time is not None else self._min_interval
        elapsed = time.monotonic() - self._last_request
        if elapsed < interval:
            time.sleep(interval - elapsed)

    def _mark_request(self):
        self._last_request = time.monotonic()

    # ------------------------------------------------------------------
    # HTTP helpers with retry
    # ------------------------------------------------------------------
    def _get(self, url: str, params: dict = None, headers: dict = None,
             max_retries: int = 3, timeout: int = 15,
             wait_time: float = None) -> requests.Response:
        """GET with exponential backoff (1s → 2s → 4s).

        wait_time: 本次请求的限速间隔（秒），覆盖全局 self._min_interval。
        """
        merge_headers = self.session.headers.copy()
        if headers:
            merge_headers.update(headers)

        last_exc = None
        for attempt in range(max_retries):
            try:
                self._wait_if_needed(wait_time)
                resp = self.session.get(
                    url, params=params, headers=merge_headers,
                    timeout=timeout,
                )
                self._mark_request()
                resp.raise_for_status()
                return resp
            except requests.RequestException as e:
                last_exc = e
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
        raise last_exc  # type: ignore[misc]

    def _post(self, url: str, data: dict = None, headers: dict = None,
              max_retries: int = 3, timeout: int = 15,
              wait_time: float = None) -> requests.Response:
        """POST with exponential backoff."""
        merge_headers = self.session.headers.copy()
        if headers:
            merge_headers.update(headers)

        last_exc = None
        for attempt in range(max_retries):
            try:
                self._wait_if_needed(wait_time)
                resp = self.session.post(
                    url, json=data, headers=merge_headers,
                    timeout=timeout,
                )
                self._mark_request()
                resp.raise_for_status()
                return resp
            except requests.RequestException as e:
                last_exc = e
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
        raise last_exc  # type: ignore[misc]

    def _get_raw(self, url: str, encoding: str = "gbk",
                 max_retries: int = 3, timeout: int = 10,
                 wait_time: float = None) -> str:
        """urllib GET — for endpoints that need custom decode (e.g. Tencent GBK)."""
        for attempt in range(max_retries):
            try:
                self._wait_if_needed(wait_time)
                req = urllib.request.Request(url)
                req.add_header("User-Agent", SESSION_UA)
                resp = urllib.request.urlopen(req, timeout=timeout)
                self._mark_request()
                return resp.read().decode(encoding)
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        return ""  # unreachable

    # ------------------------------------------------------------------
    # Stock code helpers
    # ------------------------------------------------------------------
    @staticmethod
    def is_valid_a_stock(code: str) -> bool:
        """6-digit code starting with 0/3/6/8/9, not ST/退市 prefixes checked elsewhere."""
        return len(code) == 6 and code.isdigit() and code.startswith(_VALID_PREFIXES)

    @staticmethod
    def to_market_prefix(code: str) -> str:
        """6-digit code → exchange prefix for URL building.
        '600519' → 'sh600519', '000001' → 'sz000001', '832000' → 'bj832000'
        """
        if not code or len(code) < 6:
            return code
        if code.startswith("6"):
            return f"sh{code}"
        elif code.startswith(("8", "9")):
            return f"bj{code}"
        else:
            return f"sz{code}"

    @staticmethod
    def to_mootdx_market(code: str) -> int:
        """6-digit code → mootdx market code. 0=Shenzhen, 1=Shanghai."""
        if code.startswith(("6", "9")):
            return 1
        return 0

    @staticmethod
    def today_str() -> str:
        return datetime.now().strftime("%Y-%m-%d")

    @staticmethod
    def today_compact() -> str:
        return datetime.now().strftime("%Y%m%d")
