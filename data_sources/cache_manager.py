"""
SignalCacheManager: lightweight JSON/CSV caching with TTL enforcement.
Separate from utils/csv_manager.py — signal data is keyed by date, not stock code.
"""
import json
import time
from pathlib import Path
from typing import Optional, Any

import pandas as pd


class SignalCacheManager:
    """TTL-based cache for signal-layer data in data/signal_cache/."""

    def __init__(self, cache_dir: str = "data/signal_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # JSON cache (dict-based payloads)
    # ------------------------------------------------------------------
    def _json_path(self, name: str) -> Path:
        return self.cache_dir / f"{name}.json"

    def load_cache(self, name: str) -> Optional[dict]:
        """Load cached dict. Returns None if missing or expired."""
        path = self._json_path(name)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            expires = raw.get("_expires_at", 0)
            if expires and time.time() > expires:
                return None
            return raw.get("data", raw)
        except (json.JSONDecodeError, KeyError):
            return None

    def save_cache(self, name: str, data: dict, ttl_seconds: int = 14400):
        """Save dict with TTL (default 4h)."""
        path = self._json_path(name)
        payload = {
            "_expires_at": time.time() + ttl_seconds,
            "_saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "data": data,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, default=str),
                        encoding="utf-8")

    def is_fresh(self, name: str) -> bool:
        return self.load_cache(name) is not None

    # ------------------------------------------------------------------
    # CSV cache (tabular payloads)
    # ------------------------------------------------------------------
    def _csv_path(self, name: str) -> Path:
        return self.cache_dir / f"{name}.csv"

    def load_df(self, name: str) -> pd.DataFrame:
        path = self._csv_path(name)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)

    def save_df(self, name: str, df: pd.DataFrame):
        path = self._csv_path(name)
        df.to_csv(path, index=False, encoding="utf-8")

    def append_df(self, name: str, df: pd.DataFrame, dedup_on: str = "date"):
        """Append rows, deduplicate on a column, save back."""
        existing = self.load_df(name)
        combined = pd.concat([existing, df], ignore_index=True)
        if dedup_on in combined.columns:
            combined = combined.drop_duplicates(subset=dedup_on, keep="last")
        combined = combined.sort_values(dedup_on, ascending=False)
        self.save_df(name, combined)

    # ------------------------------------------------------------------
    # Cache key helpers
    # ------------------------------------------------------------------
    def cache_key(self, base: str, date_str: str = "") -> str:
        if date_str:
            return f"{base}_{date_str.replace('-', '')}"
        return f"{base}_{time.strftime('%Y%m%d')}"
