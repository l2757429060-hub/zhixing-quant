"""
MarketDataSource: Layer 1 — Index K-line, real-time quotes, Tencent PE/PB.
Complements (does not replace) existing TdxFetcher/AKShareFetcher.
Uses tdxpy (same protocol as TdxFetcher) for index data.
"""
import random
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

from .base import BaseDataSource

import logging
logger = logging.getLogger(__name__)

from utils.tdx_fetcher import TDX_SERVERS

INDEX_NAMES = {
    "999999": "上证指数", "399001": "深证成指",
    "399006": "创业板指", "000688": "科创50", "000300": "沪深300",
}
TENCENT_URL = "https://qt.gtimg.cn/q="


class MarketDataSource(BaseDataSource):
    """Layer 1: Index K-line, Tencent PE/PB quotes."""

    def __init__(self, cache_dir: str = "data/signal_cache"):
        super().__init__(cache_dir)
        self._tdx = None
        self._server_name = None

    def _connect_tdx(self):
        """Connect to TDX via tdxpy (same pattern as TdxFetcher)."""
        from tdxpy.hq import TdxHq_API

        if self._tdx is not None:
            try:
                self._tdx.close()
            except Exception:
                logger.warning("Operation failed", exc_info=True)

        shuffled = random.sample(TDX_SERVERS, len(TDX_SERVERS))
        for name, ip, port in shuffled:
            try:
                client = TdxHq_API()
                if client.connect(ip, port):
                    self._tdx = client
                    self._server_name = name
                    return client
            except Exception:
                continue
        raise ConnectionError("MarketDataSource: 无法连接任何 TDX 服务器")

    def _get_tdx(self):
        """Lazy-init + auto-reconnect."""
        if self._tdx is None:
            return self._connect_tdx()
        try:
            self._tdx.get_security_count(0)
            return self._tdx
        except Exception:
            self._tdx = None
            return self._connect_tdx()

    @staticmethod
    def _market_for(code: str) -> int:
        """6-digit code → tdxpy market. 0=Shenzhen, 1=Shanghai."""
        if code.startswith(("6", "9")):
            return 1
        return 0

    # ==================================================================
    # Index K-line via tdxpy TCP (same protocol as TdxFetcher)
    # ==================================================================
    def get_index_kline(self, code: str = "999999", count: int = 250) -> pd.DataFrame:
        """
        Index daily K-line.
        code: 999999=上证, 399001=深证, 399006=创业板
        Returns DataFrame sorted oldest-first.
        Columns: date, open, high, low, close, volume, amount
        """
        market = self._market_for(code)
        try:
            tdx = self._get_tdx()
            records = tdx.get_security_bars(
                category=9, market=market, code=code,
                start=0, count=count,
            )
            if not records:
                return pd.DataFrame()

            df = pd.DataFrame(records)
            df = df.rename(columns={
                "open": "open", "close": "close",
                "high": "high", "low": "low",
                "vol": "volume",
            })
            # Parse datetime from the raw date field
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
            elif "datetime" in df.columns:
                df["date"] = pd.to_datetime(df["datetime"], errors="coerce")
            elif df.index.name is None and df.index.dtype == object:
                try:
                    df["date"] = pd.to_datetime(df.index, errors="coerce")
                except Exception:
                    logger.warning("Operation failed", exc_info=True)

            if "date" not in df.columns:
                return pd.DataFrame()

            df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
            cols = ["date", "open", "high", "low", "close"]
            if "volume" in df.columns:
                cols.append("volume")
            if "amount" in df.columns:
                cols.append("amount")
            return df[[c for c in cols if c in df.columns]]
        except Exception as e:
            # Fallback: try without tdx
            return pd.DataFrame()

    def get_multi_index_kline(self, codes: list = None, count: int = 120) -> dict:
        """Batch: {code: DataFrame} for multiple indices."""
        if codes is None:
            codes = ["999999", "399001", "399006"]
        result = {}
        for c in codes:
            df = self.get_index_kline(code=c, count=count)
            if not df.empty:
                result[c] = df
        return result

    # ==================================================================
    # Index MACD (Z哥 择时信号)
    # ==================================================================
    @staticmethod
    def _calc_macd(close: pd.Series, fast: int = 12, slow: int = 26,
                   signal: int = 9) -> pd.DataFrame:
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=signal, adjust=False).mean()
        macd_hist = 2 * (dif - dea)
        return pd.DataFrame({"dif": dif, "dea": dea, "macd_hist": macd_hist})

    def get_index_macd(self, code: str = "999999", fast: int = 12,
                       slow: int = 26, signal: int = 9) -> dict:
        """
        MACD state for market timing (Z哥一票否决权).

        Returns:
          {code, name, dif, dea, macd_hist, dif_above_zero,
           signal: 'bullish'|'bearish'|'neutral', position_advice, last_date}
        """
        df = self.get_index_kline(code=code, count=120)
        if df.empty:
            return {"code": code, "error": "no data",
                    "name": INDEX_NAMES.get(code, code)}

        close = df["close"].astype(float)
        macd = self._calc_macd(close, fast=fast, slow=slow, signal=signal)
        combined = pd.concat([df[["date"]], macd], axis=1).dropna()

        if combined.empty:
            return {"code": code, "error": "not enough data after MACD calc",
                    "name": INDEX_NAMES.get(code, code)}

        latest = combined.iloc[-1]
        dif_val = float(latest["dif"])
        dea_val = float(latest["dea"])
        hist_val = float(latest["macd_hist"])

        # Days since cross
        golden_days = None
        death_days = None
        for i in range(len(combined) - 2, max(0, len(combined) - 90), -1):
            prev = combined.iloc[i]
            curr = combined.iloc[i + 1]
            if prev["dif"] <= prev["dea"] and curr["dif"] > curr["dea"]:
                golden_days = len(combined) - 1 - (i + 1)
                break
        for i in range(len(combined) - 2, max(0, len(combined) - 90), -1):
            prev = combined.iloc[i]
            curr = combined.iloc[i + 1]
            if prev["dif"] >= prev["dea"] and curr["dif"] < curr["dea"]:
                death_days = len(combined) - 1 - (i + 1)
                break

        dif_above = dif_val > 0
        if dif_above and dif_val > dea_val:
            macd_signal = "bullish"
            advice = "DIF>0 金叉区域 — 可积极操作，仓位80-100%"
        elif dif_above and dif_val <= dea_val:
            macd_signal = "neutral"
            advice = "DIF>0 但死叉 — 谨慎，减仓至50%以下"
        elif not dif_above and dif_val > dea_val:
            macd_signal = "neutral"
            advice = "DIF<0 但金叉 — 弱反弹，轻仓参与"
        else:
            macd_signal = "bearish"
            advice = "DIF<0 死叉区域 — 一票否决，不开新仓"

        return {
            "code": code,
            "name": INDEX_NAMES.get(code, code),
            "dif": round(dif_val, 4),
            "dea": round(dea_val, 4),
            "macd_hist": round(hist_val, 4),
            "dif_above_zero": dif_above,
            "golden_cross_days_ago": golden_days,
            "death_cross_days_ago": death_days,
            "signal": macd_signal,
            "position_advice": advice,
            "last_date": str(combined.iloc[-1]["date"])[:10],
        }

    # ==================================================================
    # Tencent Finance: PE / PB / 市值 / 换手率 / 涨跌停
    # ==================================================================
    def get_tencent_quotes(self, codes: list, wait_time: float = None) -> dict:
        """Batch Tencent real-time quotes (GBK encoding).

        wait_time: 本次请求的限速间隔（秒），透传给 _get_raw，
        用于批量循环调用时按调用方节奏限速（如 get_market_caps）。
        """
        if not codes:
            return {}
        prefixed = [self.to_market_prefix(c) for c in codes]
        url = TENCENT_URL + ",".join(prefixed)
        text = self._get_raw(url, encoding="gbk", timeout=10, wait_time=wait_time)

        result = {}
        for line in text.strip().split(";"):
            if not line.strip() or "=" not in line or '"' not in line:
                continue
            vals = line.split('"')[1].split("~")
            if len(vals) < 53:
                continue
            key = line.split("=")[0].split("_")[-1]
            code = key[2:]
            result[code] = {
                "name": vals[1],
                "price": float(vals[3]) if vals[3] else 0,
                "last_close": float(vals[4]) if vals[4] else 0,
                "open": float(vals[5]) if vals[5] else 0,
                "change_amt": float(vals[31]) if vals[31] else 0,
                "change_pct": float(vals[32]) if vals[32] else 0,
                "high": float(vals[33]) if vals[33] else 0,
                "low": float(vals[34]) if vals[34] else 0,
                "amount_wan": float(vals[37]) if vals[37] else 0,
                "turnover_pct": float(vals[38]) if vals[38] else 0,
                "pe_ttm": float(vals[39]) if vals[39] else 0,
                "amplitude_pct": float(vals[43]) if vals[43] else 0,
                "mcap_yi": float(vals[44]) if vals[44] else 0,
                "float_mcap_yi": float(vals[45]) if vals[45] else 0,
                "pb": float(vals[46]) if vals[46] else 0,
                "limit_up": float(vals[47]) if vals[47] else 0,
                "limit_down": float(vals[48]) if vals[48] else 0,
                "vol_ratio": float(vals[49]) if vals[49] else 0,
                "pe_static": float(vals[52]) if vals[52] else 0,
            }
        return result

    # ==================================================================
    # Market overview (Z哥 盘前/盘中快览)
    # ==================================================================
    def get_market_overview(self) -> dict:
        """One-shot snapshot: indices + MACD for all 3 major indices."""
        result = {"date": self.today_str(), "indices": {}, "macd_signals": {}}

        for code in ["999999", "399001", "399006"]:
            try:
                result["macd_signals"][code] = self.get_index_macd(code=code)
            except Exception:
                result["macd_signals"][code] = {"code": code, "error": "failed"}

        try:
            result["indices"] = self.get_tencent_quotes(["999999", "399001", "399006"])
        except Exception:
            logger.warning("Operation failed", exc_info=True)

        return result
