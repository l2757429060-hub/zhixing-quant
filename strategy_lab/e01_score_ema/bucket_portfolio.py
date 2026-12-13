"""4/3/3 三仓桶策略 —— 选股袖套层。

用户口径（2026-12-06）：100 万本金分 10 个仓位，
  4 仓 R1/R2 稳健产品、3 仓低波红利/中风险、3 仓政策扶持行业龙头（高风险高收益）。

本模块只负责两个「选股袖套」：
  LowVolTrendStrategy  → 低波红利代理（低波 + 长期趋势 + 绝对动量）
  PolicyLeaderStrategy → 政策行业龙头（有行业数据时按白名单，缺数据时退化为高弹性大票代理）

组合权重、R1/R2 现金收益、调仓与成本不在这里，见
reports/bucket_433_2026-12-06.md 与 scripts/backtest_bucket_portfolio.py。

口径边界（必须随结果一起引用）：
- 数据里没有货币/理财/债券行情，R1/R2 仓只能用「年化收益率假设」计息，不是真实产品收益。
- data/industry_map.json 目前只有板块名（百度接口在本机被反爬），
  policy 模式在缺行业数据时 fail-closed 返回空，不拿板块名冒充行业。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from strategy_lab.e01_score_ema.base_strategy import BaseStrategy

# 「十五五」政策方向对应的一级行业白名单（可按配置覆盖）。
# 只做行业级筛选，不构成个股推荐。
DEFAULT_POLICY_INDUSTRIES = (
    "电子", "半导体", "电力设备", "国防军工", "计算机", "通信",
    "机械设备", "医药生物", "有色金属", "基础化工",
)

BOARD_NAMES = {"沪市主板", "深市主板", "创业板", "科创板", "北交所", "未知"}


def add_features(df: pd.DataFrame, *, ma_long: int = 200, mom_days: int = 120,
                 vol_days: int = 120, amount_days: int = 20) -> pd.DataFrame:
    """在原始日线上追加本策略需要的列。输入顺序不限，输出保持输入顺序。

    所有列只用 t 日及以前的数据；调用方负责截断到 t 日。
    """
    d = df.sort_values("date").reset_index(drop=True).copy()
    c = d["close"].astype(float)
    ret = c.pct_change()
    d["ma_long"] = c.rolling(ma_long).mean()
    d["ma_long_prev"] = d["ma_long"].shift(20)
    d["vol_long"] = ret.rolling(vol_days).std() * np.sqrt(252)
    d["mom_long"] = c / c.shift(mom_days) - 1
    d["mom_mid"] = c / c.shift(60) - 1
    if "amount" in d:
        d["amt_avg"] = d["amount"].astype(float).rolling(amount_days).mean()
    else:
        d["amt_avg"] = (c * d["volume"].astype(float)).rolling(amount_days).mean()
    d["cap"] = pd.to_numeric(d.get("market_cap"), errors="coerce")
    d = d.sort_values("date", ascending=False).reset_index(drop=True)
    return d


def _clean_name(name: str) -> bool:
    if not name:
        return True
    bad = ("ST", "*ST", "退", "未知", "退市")
    return not any(k in name for k in bad)


def lowvol_pass(row: pd.Series, params: dict) -> bool:
    """低波红利袖套的单票硬条件。row 是 t 日已算好指标的一行。"""
    close = float(row.get("close", 0) or 0)
    if close <= 0 or close < params["min_price"]:
        return False
    ma = row.get("ma_long")
    vol = row.get("vol_long")
    mom = row.get("mom_long")
    amt = row.get("amt_avg")
    if pd.isna(ma) or pd.isna(vol) or pd.isna(mom) or pd.isna(amt):
        return False
    return bool(
        close > ma
        and mom > 0
        and vol <= params["max_vol"]
        and amt >= params["min_amount"]
    )


def policy_pass(row: pd.Series, params: dict, industry: str | None = None) -> bool:
    """政策行业龙头的单票硬条件。

    mode='policy' 时必须给出真实一级行业并命中白名单；行业缺失直接不通过（fail-closed）。
    mode='proxy' 不做行业判断，用「大市值 + 趋势 + 高波动」代理，结果只能叫代理口径。
    """
    close = float(row.get("close", 0) or 0)
    if close <= 0 or close < params["min_price"]:
        return False
    ma = row.get("ma_long")
    vol = row.get("vol_long")
    mom = row.get("mom_long")
    amt = row.get("amt_avg")
    cap = row.get("cap")
    if pd.isna(ma) or pd.isna(vol) or pd.isna(mom) or pd.isna(amt) or pd.isna(cap):
        return False
    if not (close > ma and mom > 0 and amt >= params["min_amount"] and cap >= params["min_cap"]):
        return False
    if not (params["min_vol"] <= vol <= params["max_vol"]):
        return False
    if params.get("mode") == "policy":
        if not industry or industry in BOARD_NAMES:
            return False
        return any(k in industry for k in params["industries"])
    return True


class _SleeveBase(BaseStrategy):
    """袖套公共实现：算指标 → 取最新一行 → 调纯函数判定 → 返回带 score 的信号。"""

    FEATURE_DEFAULTS = {"ma_long": 200, "mom_days": 120, "vol_days": 120, "amount_days": 20}

    def calculate_indicators(self, df, realtime_caps: dict = None):
        p = {**self.FEATURE_DEFAULTS, **{k: self.params[k] for k in self.FEATURE_DEFAULTS if k in self.params}}
        return add_features(df, **p)

    def _signal(self, latest: pd.Series, category: str, score: float, reasons: list[str]) -> list:
        return [{
            "date": str(latest.get("date", ""))[:10],
            "close": round(float(latest.get("close", 0)), 2),
            "category": category,
            "score": round(float(score), 4),
            "reasons": reasons,
        }]


class LowVolTrendStrategy(_SleeveBase):
    """低波红利代理：低波动 + 长期趋势 + 绝对动量（不加杠杆、不做空）。"""

    DEFAULTS = {
        "ma_long": 200, "mom_days": 120, "vol_days": 120, "amount_days": 20,
        "max_vol": 0.30, "min_amount": 3e7, "min_price": 2.0,
    }

    def __init__(self, params=None):
        merged = {**self.DEFAULTS, **(params or {})}
        super().__init__("LowVolTrendStrategy", merged)

    def select_stocks(self, df, stock_name=""):
        if df.empty or len(df) < self.params["ma_long"] + 20:
            return []
        if not _clean_name(stock_name):
            return []
        latest = df.iloc[0]
        if not lowvol_pass(latest, self.params):
            return []
        vol = float(latest["vol_long"])
        mom = float(latest["mom_long"])
        return self._signal(
            latest, "lowvol_trend", score=-vol,
            reasons=[f"低波 vol120={vol:.1%}", f"趋势 close>MA{self.params['ma_long']}",
                     f"动量 mom120={mom:+.1%}"],
        )


class PolicyLeaderStrategy(_SleeveBase):
    """政策扶持行业龙头（高风险高收益仓）。

    mode='proxy'（默认）：无行业数据时的代理口径 —— 大市值 + 长期趋势 + 高弹性。
    mode='policy'：需要传入真实一级行业（runner 通过 industry_map 注入），否则不选。
    """

    DEFAULTS = {
        "ma_long": 200, "mom_days": 120, "vol_days": 120, "amount_days": 20,
        "min_vol": 0.30, "max_vol": 0.70, "min_cap": 1e10, "min_amount": 5e7,
        "min_price": 2.0, "mode": "proxy", "industries": list(DEFAULT_POLICY_INDUSTRIES),
    }

    def __init__(self, params=None):
        merged = {**self.DEFAULTS, **(params or {})}
        super().__init__("PolicyLeaderStrategy", merged)

    def select_stocks(self, df, stock_name=""):
        if df.empty or len(df) < self.params["ma_long"] + 20:
            return []
        if not _clean_name(stock_name):
            return []
        latest = df.iloc[0]
        if not policy_pass(latest, self.params):
            return []
        return self._signal(
            latest, "policy_leader", score=float(latest["cap"]),
            reasons=[f"市值 {float(latest['cap']) / 1e8:.0f}亿",
                     f"趋势 close>MA{self.params['ma_long']}",
                     f"动量 mom120={float(latest['mom_long']):+.1%}",
                     f"弹性 vol120={float(latest['vol_long']):.1%}"],
        )
