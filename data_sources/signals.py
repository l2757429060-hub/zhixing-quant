"""
SignalDataSource: Layer 6 — Trading signals for Z哥 strategy integration.

8 endpoints + build_signal_matrix() for composite scoring.
Sources: 同花顺 / hsgtApi / 百度PAE / 东财datacenter / akshare
All free, zero auth required.
"""
from pathlib import Path
from typing import Optional, Dict, List, Any
from datetime import datetime, timedelta
import json

import numpy as np
import pandas as pd
import requests
import akshare as ak
import logging

from .base import BaseDataSource, SESSION_UA
from .cache_manager import SignalCacheManager

logger = logging.getLogger(__name__)


THS_HOT_URL = "http://zx.10jqka.com.cn/event/api/getharden/date/{date}/orderby/date/orderway/desc/charset/GBK/"
HSGT_URL = "https://data.hexin.cn/market/hsgtApi/method/dayChart/"
BAIDU_PAE = "https://finance.pae.baidu.com"
DRAGON_TIGER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"

BAIDU_HEADERS = {
    "Host": "finance.pae.baidu.com",
    "User-Agent": SESSION_UA,
    "Accept": "application/vnd.finance-web.v1+json",
    "Origin": "https://gushitong.baidu.com",
    "Referer": "https://gushitong.baidu.com/",
}

# 百度 PAE 接口熔断器：连续 401/403 后本次进程内不再重试，
# 避免全市场逐股撞墙（5171 只 × 10s 超时会把管线拖成数小时）。
_BAIDU_BREAKER = {"fail": 0, "open": False}
_BAIDU_BREAK_THRESHOLD = 5


def _baidu_circuit_open() -> bool:
    return _BAIDU_BREAKER["open"]


def _baidu_mark_failure(exc: Exception) -> None:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status not in (401, 403):
        return
    _BAIDU_BREAKER["fail"] += 1
    if _BAIDU_BREAKER["fail"] >= _BAIDU_BREAK_THRESHOLD and not _BAIDU_BREAKER["open"]:
        _BAIDU_BREAKER["open"] = True
        logger.warning("百度PAE 连续返回 %s，本次运行内熔断，后续资金流请求全部跳过", status)


def _baidu_mark_success() -> None:
    if not _BAIDU_BREAKER["open"]:
        _BAIDU_BREAKER["fail"] = 0

HSGT_HEADERS = {
    "User-Agent": SESSION_UA,
    "Host": "data.hexin.cn",
    "Referer": "https://data.hexin.cn/",
}

DRAGON_HEADERS = {
    "User-Agent": SESSION_UA,
    "Referer": "https://data.eastmoney.com/",
}


class SignalDataSource(BaseDataSource):
    """Layer 6: Trading signals — hot stocks, northbound, industry, concept,
    fund flow, dragon-tiger, lockup expiry, daily board."""

    def __init__(self, cache_dir: str = "data/signal_cache", ttl_hours: int = 4):
        super().__init__(cache_dir)
        self._cache = SignalCacheManager(cache_dir)
        self._ttl_seconds = ttl_hours * 3600

    # ==================================================================
    # Endpoint 1: 同花顺当日强势股 + 题材归因
    # ==================================================================
    def get_hot_stocks(self, date: str = None, use_cache: bool = True) -> pd.DataFrame:
        """
        同花顺当日强势股，含人工运营题材标签 (reason tags)。
        返回 columns: 代码, 名称, 涨幅%, 换手率%, 成交额, 题材归因, 大单净量
        """
        if date is None:
            date = self.today_str()
        cache_key = f"hot_stocks_{date.replace('-', '')}"
        if use_cache:
            cached = self._cache.load_cache(cache_key)
            if cached and "stocks" in cached:
                return pd.DataFrame(cached["stocks"])

        url = THS_HOT_URL.format(date=date)
        resp = self._get(url, headers={
            "User-Agent": SESSION_UA,
        }, timeout=10)
        data = resp.json()
        if data.get("errocode", 0) != 0:
            raise RuntimeError(f"同花顺热点错误: {data.get('errormsg', '')}")

        rows = data.get("data") or []
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df = df.rename(columns={
            "code": "代码", "name": "名称", "reason": "题材归因",
            "close": "收盘价", "zhangdie": "涨跌额", "zhangfu": "涨幅%",
            "huanshou": "换手率%", "chengjiaoe": "成交额",
            "chengjiaoliang": "成交量", "ddejingliang": "大单净量",
            "market": "市场",
        })

        # Cache
        self._cache.save_cache(cache_key, {
            "stocks": df.to_dict(orient="records"),
            "date": date,
            "count": len(df),
        }, ttl_seconds=self._ttl_seconds)

        return df

    def get_hot_themes(self, date: str = None, use_cache: bool = True) -> pd.Series:
        """Extract theme frequency ranking from hot stocks reason tags."""
        df = self.get_hot_stocks(date=date, use_cache=use_cache)
        if df.empty or "题材归因" not in df.columns:
            return pd.Series(dtype=int)
        from collections import Counter
        all_tags = []
        for r in df["题材归因"].dropna():
            all_tags.extend(t.strip() for t in str(r).split("+") if t.strip())
        cnt = Counter(all_tags)
        return pd.Series(cnt, name="count").sort_values(ascending=False)

    # ==================================================================
    # Endpoint 2: 北向资金 (hsgtApi + 本地自缓存)
    # ==================================================================
    def get_northbound_flow(self) -> dict:
        """
        沪深股通实时分钟流向。单位: 亿元。
        Returns: {date, sh_net, sz_net, total_net, signal, minutes}
        """
        resp = self._get(HSGT_URL, headers=HSGT_HEADERS, timeout=10)
        d = resp.json()
        times = d.get("time", [])
        hgt_raw = d.get("hgt", [])
        sgt_raw = d.get("sgt", [])

        hgt = [v for v in hgt_raw if v is not None]
        sgt = [v for v in sgt_raw if v is not None]
        sh_net = hgt[-1] if hgt else 0.0
        sz_net = sgt[-1] if sgt else 0.0
        total = sh_net + sz_net

        signal = "neutral"
        if total > 20:
            signal = "bullish"
        elif total < -15:
            signal = "bearish"

        # Save snapshot to local CSV cache
        today = self.today_str()
        self._save_northbound_snapshot(today, sh_net, sz_net)

        return {
            "date": today,
            "sh_net": round(float(sh_net), 2),
            "sz_net": round(float(sz_net), 2),
            "total_net": round(float(total), 2),
            "signal": signal,
            "minutes": len(times),
        }

    def get_northbound_history(self, days: int = 20) -> pd.DataFrame:
        """Read local CSV cache for recent N days."""
        return self._load_northbound_history(days)

    # Helpers (mirror a-stock-data SKILL.md V2.1 pattern)
    def _northbound_cache_path(self) -> Path:
        p = Path(self.cache_dir) / "northbound_daily.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _save_northbound_snapshot(self, date: str, hgt: float, sgt: float):
        path = self._northbound_cache_path()
        rows = {}
        if path.exists():
            for line in path.read_text().strip().split("\n")[1:]:
                parts = line.split(",")
                if len(parts) == 3:
                    rows[parts[0]] = line
        rows[date] = f"{date},{hgt},{sgt}"
        with open(path, "w") as f:
            f.write("date,hgt,sgt\n")
            for d in sorted(rows.keys()):
                f.write(rows[d] + "\n")

    def _load_northbound_history(self, n: int = 20) -> pd.DataFrame:
        path = self._northbound_cache_path()
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path)
        return df.tail(n)

    # ==================================================================
    # Endpoint 3: 行业横向对比 (同花顺90行业)
    # ==================================================================
    def get_industry_comparison(self, top_n: int = 20, use_cache: bool = True) -> dict:
        """
        全行业涨跌幅排名。
        Returns: {top: [...], bottom: [...], total: int}
        """
        cache_key = "industry_compare"
        if use_cache:
            cached = self._cache.load_cache(cache_key)
            if cached and "top" in cached:
                cached["total"] = len(cached.get("top", [])) + len(cached.get("bottom", []))
                return cached

        df = ak.stock_board_industry_summary_ths()
        if df.empty:
            return {"top": [], "bottom": [], "total": 0}

        rows = []
        for i, (_, row) in enumerate(df.iterrows()):
            rows.append({
                "rank": i + 1,
                "name": row.get("板块", ""),
                "change_pct": row.get("涨跌幅", 0),
                "turnover_yi": row.get("总成交额", 0),
                "net_inflow_yi": row.get("净流入", 0) if "净流入" in df.columns else None,
                "up_count": row.get("上涨家数", 0),
                "down_count": row.get("下跌家数", 0),
                "leader": row.get("领涨股", ""),
            })

        result = {
            "top": rows[:top_n],
            "bottom": rows[-top_n:] if len(rows) > top_n else [],
            "total": len(rows),
        }
        self._cache.save_cache(cache_key, result, ttl_seconds=self._ttl_seconds)
        return result

    # ==================================================================
    # Endpoint 4: 百度概念板块归属
    # ==================================================================
    def get_concept_blocks(self, code: str) -> dict:
        """
        个股概念/行业/地域三维分类。
        Returns: {industry: [...], concept: [...], region: [...], concept_tags: [...]}
        """
        url = (
            f"{BAIDU_PAE}/api/getrelatedblock"
            f"?code={code}&market=ab&typeCode=all&finClientType=pc"
        )
        resp = self._get(url, headers=BAIDU_HEADERS, timeout=10)
        d = resp.json()
        if str(d.get("ResultCode", -1)) != "0":
            raise RuntimeError(f"百度PAE错误: {d}")

        result: dict = {"industry": [], "concept": [], "region": [], "concept_tags": []}
        for block in d.get("Result", []):
            block_type = block.get("type", "")
            for item in block.get("list", []):
                entry = {
                    "name": item.get("name", ""),
                    "change_pct": item.get("increase", ""),
                    "desc": item.get("desc", ""),
                }
                if "行业" in block_type:
                    result["industry"].append(entry)
                elif "概念" in block_type:
                    result["concept"].append(entry)
                    result["concept_tags"].append(entry["name"])
                elif "地域" in block_type:
                    result["region"].append(entry)
        return result

    def get_concept_tags(self, code: str) -> list:
        """Shortcut: returns just the concept tag names."""
        blocks = self.get_concept_blocks(code)
        return blocks.get("concept_tags", [])

    # ==================================================================
    # Endpoint 5: 百度个股资金流向
    # ==================================================================
    def get_fund_flow_history(self, code: str, days: int = 20) -> list:
        """
        日级资金流向（最近 N 交易日）。
        Returns: [{date, close, change_pct, superNetIn, largeNetIn,
                   mediumNetIn, littleNetIn, mainIn}, ...]
        """
        if _baidu_circuit_open():
            return []
        url = (
            f"{BAIDU_PAE}/vapi/v1/fundsortlist"
            f"?code={code}&market=ab&pn=0&rn={days}&finClientType=pc"
        )
        try:
            resp = self._get(url, headers=BAIDU_HEADERS, timeout=10)
        except requests.HTTPError as exc:
            _baidu_mark_failure(exc)
            return []
        _baidu_mark_success()
        d = resp.json()
        if str(d.get("ResultCode", -1)) != "0":
            return []

        rows = []
        for item in (d.get("Result") or {}).get("list", []):
            rows.append({
                "date": item.get("showtime", ""),
                "close": item.get("closepx", ""),
                "change_pct": item.get("ratio", ""),
                "superNetIn": item.get("superNetIn", ""),
                "largeNetIn": item.get("largeNetIn", ""),
                "mediumNetIn": item.get("mediumNetIn", ""),
                "littleNetIn": item.get("littleNetIn", ""),
                "mainIn": item.get("extMainIn", ""),
            })
        return rows

    def get_fund_flow_realtime(self, code: str, date: str = None) -> list:
        """分钟级资金流向。date 格式: YYYYMMDD"""
        if date is None:
            date = self.today_compact()
        if _baidu_circuit_open():
            return []
        url = (
            f"{BAIDU_PAE}/vapi/v1/fundflow"
            f"?code={code}&market=ab&date={date}&finClientType=pc"
        )
        try:
            resp = self._get(url, headers=BAIDU_HEADERS, timeout=10)
        except requests.HTTPError as exc:
            _baidu_mark_failure(exc)
            return []
        _baidu_mark_success()
        d = resp.json()
        if str(d.get("ResultCode", -1)) != "0":
            return []

        raw = (d.get("Result") or {}).get("update_data", "")
        if not raw:
            return []

        rows = []
        for segment in raw.split(";"):
            parts = segment.split(",")
            if len(parts) >= 9:
                rows.append({
                    "time": parts[0],
                    "mainForce": float(parts[2]) if parts[2] else 0,
                    "retail": float(parts[3]) if parts[3] else 0,
                    "super": float(parts[4]) if parts[4] else 0,
                    "large": float(parts[5]) if parts[5] else 0,
                    "price": float(parts[8]) if parts[8] else 0,
                })
        return rows

    # ==================================================================
    # Endpoint 6: 龙虎榜席位（个股维度）
    # ==================================================================
    def get_dragon_tiger_board(self, code: str, trade_date: str = None,
                               look_back: int = 30) -> dict:
        """
        个股龙虎榜：上榜记录 + 买卖席位 TOP5 + 机构统计。
        Returns: {records: [...], seats: {buy: [...], sell: [...]}, institution: {...}}
        """
        if trade_date is None:
            trade_date = self.today_str()
        start = datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=look_back)
        start_str = start.strftime("%Y%m%d")
        end_str = trade_date.replace("-", "")

        records = []
        seats: dict = {"buy": [], "sell": []}
        institution: dict = {}

        try:
            df = ak.stock_lhb_detail_em(start_date=start_str, end_date=end_str)
            if not df.empty:
                df_stock = df[df["代码"] == code]
                for _, row in df_stock.iterrows():
                    records.append({
                        "date": str(row.get("日期", "")),
                        "reason": row.get("解读", ""),
                        "net_buy": row.get("龙虎榜净买额", 0),
                        "turnover": row.get("换手率", 0),
                    })
        except Exception:
            logger.warning("Operation failed", exc_info=True)

        if records:
            latest_date = records[0]["date"].replace("-", "")[:8]
            try:
                df_buy = ak.stock_lhb_stock_detail_em(
                    symbol=code, date=latest_date, flag="买入"
                )
                if not df_buy.empty:
                    for _, row in df_buy.head(5).iterrows():
                        seats["buy"].append({
                            "name": row.get("营业部名称", ""),
                            "buy_amt": row.get("买入额", 0),
                            "sell_amt": row.get("卖出额", 0),
                            "net": row.get("净额", 0),
                        })
            except Exception:
                logger.warning("Operation failed", exc_info=True)
            try:
                df_sell = ak.stock_lhb_stock_detail_em(
                    symbol=code, date=latest_date, flag="卖出"
                )
                if not df_sell.empty:
                    for _, row in df_sell.head(5).iterrows():
                        seats["sell"].append({
                            "name": row.get("营业部名称", ""),
                            "buy_amt": row.get("买入额", 0),
                            "sell_amt": row.get("卖出额", 0),
                            "net": row.get("净额", 0),
                        })
            except Exception:
                logger.warning("Operation failed", exc_info=True)

        try:
            df_inst = ak.stock_lhb_jgmmtj_em(symbol=code)
            if not df_inst.empty:
                row = df_inst.iloc[0]
                institution = {
                    "buy_count": row.get("买入机构数", 0),
                    "sell_count": row.get("卖出机构数", 0),
                    "net_amount": row.get("机构净买入额", 0),
                }
        except Exception:
            logger.warning("Operation failed", exc_info=True)

        return {"records": records, "seats": seats, "institution": institution}

    # ==================================================================
    # Endpoint 7: 全市场龙虎榜（每日汇总）
    # ==================================================================
    def get_daily_dragon_tiger(self, trade_date: str = None,
                               min_net_buy: float = None) -> dict:
        """
        当日全市场龙虎榜汇总。
        Returns: {date, total_records, stocks: [{code, name, reason, ...}]}
        """
        if trade_date is None:
            trade_date = self.today_str()
        params = {
            "reportName": "RPT_DAILYBILLBOARD_DETAILSNEW",
            "columns": "ALL",
            "filter": f"(TRADE_DATE>='{trade_date}')(TRADE_DATE<='{trade_date}')",
            "pageNumber": "1",
            "pageSize": "500",
            "sortTypes": "-1",
            "sortColumns": "BILLBOARD_NET_AMT",
            "source": "WEB",
            "client": "WEB",
        }
        resp = self._get(DRAGON_TIGER_URL, params=params,
                         headers=DRAGON_HEADERS, timeout=15)
        d = resp.json()
        if not d.get("success") or not d.get("result") or not d["result"].get("data"):
            return {"date": trade_date, "total_records": 0, "stocks": [],
                    "note": "无数据（非交易日或盘后未更新）"}

        data = d["result"]["data"]
        actual_date = data[0].get("TRADE_DATE", "")[:10] if data else trade_date
        stocks = []
        for row in data:
            net_buy = (row.get("BILLBOARD_NET_AMT") or 0) / 10000
            if min_net_buy is not None and net_buy < min_net_buy:
                continue
            stocks.append({
                "code": row.get("SECURITY_CODE", ""),
                "name": row.get("SECURITY_NAME_ABBR", ""),
                "reason": row.get("EXPLANATION", ""),
                "close": row.get("CLOSE_PRICE") or 0,
                "change_pct": round(float(row.get("CHANGE_RATE") or 0), 2),
                "net_buy_wan": round(net_buy, 1),
                "buy_wan": round((row.get("BILLBOARD_BUY_AMT") or 0) / 10000, 1),
                "sell_wan": round((row.get("BILLBOARD_SELL_AMT") or 0) / 10000, 1),
                "turnover_pct": round(float(row.get("TURNOVERRATE") or 0), 2),
            })
        return {"date": actual_date, "total_records": len(stocks), "stocks": stocks}

    # ==================================================================
    # Endpoint 8: 限售解禁日历
    # ==================================================================
    def get_lockup_expiry(self, code: str = None, trade_date: str = None,
                          forward_days: int = 90) -> dict:
        """
        限售解禁：历史 + 未来90天预警。
        Returns: {history: [...], upcoming: [...]}
        """
        if trade_date is None:
            trade_date = self.today_str()

        history = []
        if code:
            try:
                df = ak.stock_restricted_release_queue_em(symbol=code)
                if not df.empty:
                    for _, row in df.head(15).iterrows():
                        history.append({
                            "date": str(row.get("解禁时间", "")),
                            "type": row.get("限售股类型", ""),
                            "shares": row.get("解禁数量", 0),
                            "ratio": row.get("实际解禁市值占总市值比例", 0),
                        })
            except Exception:
                logger.warning("Operation failed", exc_info=True)

        end_date = datetime.strptime(trade_date, "%Y-%m-%d") + timedelta(days=forward_days)
        end_str = end_date.strftime("%Y%m%d")
        today_str = trade_date.replace("-", "")

        upcoming = []
        try:
            # akshare>=1.18 签名改为 start_date/end_date；旧版仍用 date=，二者兼容
            try:
                df = ak.stock_restricted_release_detail_em(
                    start_date=today_str, end_date=today_str)
            except TypeError:
                df = ak.stock_restricted_release_detail_em(date=today_str)
            if not df.empty:
                if code:
                    df = df[df["股票代码"] == code] if "股票代码" in df.columns else df
                for _, row in df.iterrows():
                    upcoming.append({
                        "code": row.get("股票代码", code or ""),
                        "name": row.get("股票简称", ""),
                        "date": str(row.get("解禁日期", "")),
                        "type": row.get("限售股类型", ""),
                        "shares": row.get("解禁数量", 0),
                        "float_ratio": row.get("占流通股比例", 0),
                    })
        except Exception:
            logger.warning("Operation failed", exc_info=True)

        return {"history": history, "upcoming": upcoming}

    # ==================================================================
    # Z哥集成：build_signal_matrix
    # ==================================================================
    def build_signal_matrix(self, candidate_codes: list,
                            weights: dict = None) -> pd.DataFrame:
        """
        Composite scoring for Z哥 strategy ranking — continuous mapping.

        All scores are continuous (not binary):
          - Hot stock: scaled by change% percentile within the hot list
          - Northbound: scaled linearly by net flow magnitude (0–60亿)
          - Fund flow: scaled by 3-day main force net inflow (万元)
          - Dragon tiger: log-scaled by net buy amount
          - Lockup: remains binary penalty (data is inherently binary)

        Weights (configurable):
          hot_stock_weight:     30
          northbound_weight:    25
          fund_inflow_weight:   10
          dragon_tiger_weight:  20
          lockup_penalty:      -20

        Returns DataFrame: code, name, hot_score, nb_score, flow_score,
                           dt_score, lockup_score, composite_score, details
        """
        if weights is None:
            weights = {
                "hot_stock_weight": 30,
                "northbound_weight": 25,
                "fund_inflow_weight": 10,
                "dragon_tiger_weight": 20,
                "lockup_penalty": -20,
            }

        codes = list(candidate_codes)

        # ---- Hot stocks with change% ranking ----
        hot_rank: dict = {}  # code -> {pctile, reason}
        try:
            hot_df = self.get_hot_stocks(use_cache=True)
            if not hot_df.empty and "代码" in hot_df.columns and "涨幅%" in hot_df.columns:
                changes = hot_df["涨幅%"].astype(float)
                # Percentile rank within the hot list (0.0 = weakest, 1.0 = strongest)
                pctiles = changes.rank(pct=True)
                for i, (_, r) in enumerate(hot_df.iterrows()):
                    code_str = str(r.get("代码", ""))
                    hot_rank[code_str] = {
                        "pctile": float(pctiles.iloc[i]),
                        "reason": str(r.get("题材归因", "")),
                        "change": float(changes.iloc[i]),
                    }
        except Exception:
            logger.warning("Operation failed", exc_info=True)

        # ---- Northbound flow ----
        nb_flow = {}
        try:
            nb_flow = self.get_northbound_flow()
        except Exception:
            logger.warning("Operation failed", exc_info=True)

        # ---- Dragon tiger ----
        dt_stocks = {}
        try:
            dt_data = self.get_daily_dragon_tiger()
            for s in dt_data.get("stocks", []):
                dt_stocks[s["code"]] = s
        except Exception:
            logger.warning("Operation failed", exc_info=True)

        # ---- Lockup ----
        lockup_codes = set()
        try:
            lu = self.get_lockup_expiry(forward_days=30)
            for item in lu.get("upcoming", []):
                lockup_codes.add(str(item.get("code", "")))
        except Exception:
            logger.warning("Operation failed", exc_info=True)

        # ---- Build matrix with continuous scores ----
        rows = []
        for code in codes:
            name = ""
            hot_score = 0.0
            nb_score = 0.0
            flow_score = 0.0
            dt_score = 0.0
            lockup_score = 0.0
            details = []

            # Hot stock: percentile by change% (sigmoid-like, floor for presence)
            if code in hot_rank:
                info = hot_rank[code]
                # 15% baseline for being on the list + 85% scaled by change% rank
                hot_score = weights.get("hot_stock_weight", 30) * (0.15 + 0.85 * info["pctile"])
                if info["reason"]:
                    details.append(f"热点: {info['reason']} (涨幅{info['change']:.1f}%)")

            # Northbound: continuous linear by net flow magnitude
            total_net = nb_flow.get("total_net", 0)
            nb_w = weights.get("northbound_weight", 25)
            if total_net > 0:
                nb_score = nb_w * min(total_net / 60.0, 1.0)
                details.append(f"北向流入: {total_net:.1f}亿")
            elif total_net < 0:
                nb_score = nb_w * max(total_net / 30.0, -1.0)
                details.append(f"北向流出: {total_net:.1f}亿")

            # Fund flow: continuous by 3-day main force net (万元), soft-cap at ±10000万
            try:
                flow = self.get_fund_flow_history(code, days=5)
                if flow:
                    recent_main = sum(
                        float(f.get("mainIn", 0) or 0) for f in flow[:3]
                    )
                    fw = weights.get("fund_inflow_weight", 10)
                    # Continuous scaling: 0–15000万 maps to -fw to +fw
                    flow_score = fw * np.clip(recent_main / 10000.0, -1.5, 1.5)
                    if abs(recent_main) > 100:
                        details.append(f"主力3日净流入: {recent_main:.0f}万")
            except Exception:
                logger.warning("Operation failed", exc_info=True)

            # Dragon tiger: log-scale continuous by net buy amount
            if code in dt_stocks:
                s = dt_stocks[code]
                net = s.get("net_buy_wan", 0)
                dw = weights.get("dragon_tiger_weight", 20)
                if net > 0:
                    # log10: 500万→0.26, 2000万→0.46, 10000万→0.65, 50000万→0.78
                    dt_score = dw * min(np.log10(max(net, 100)) / np.log10(50000), 1.0)
                elif net < 0:
                    dt_score = -dw * 0.5 * min(np.log10(max(abs(net), 100)) / np.log10(50000), 1.0)
                details.append(f"龙虎榜: 净买{net:.0f}万 ({s.get('reason', '')[:30]})")
                name = name or s.get("name", "")

            # Lockup penalty: binary (inherently)
            if code in lockup_codes:
                lockup_score = weights.get("lockup_penalty", -20)
                details.append("⚠ 未来30天有限售解禁")

            composite = hot_score + nb_score + flow_score + dt_score + lockup_score
            rows.append({
                "code": code,
                "name": name,
                "hot_score": round(hot_score, 1),
                "nb_score": round(nb_score, 1),
                "flow_score": round(flow_score, 1),
                "dt_score": round(dt_score, 1),
                "lockup_score": round(lockup_score, 1),
                "composite_score": round(composite, 1),
                "details": " | ".join(details) if details else "",
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
        return df
