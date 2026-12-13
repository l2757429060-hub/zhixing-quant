"""真实 ADV 锚：q-180 的参与率假设对应多少资金，1 tick 假设在多大范围内成立（q-191）。

为什么需要这一份：``reports/impact_nonlinear_2026.md``（q-180）把冲击换成平方根律后，
季度相对月度的成本优势比例不变；但那条结论里的参与率 0.5%/1%/2% 是**拍的 beta**，
beta = 组合规模 / 篮子 ADV —— 从来没有用真实成交额量过「这个 beta 到底对应多少钱」。
没有这一步，整条成本曲线就悬在一个没有单位的假设上：参数量级错一位，
平方根项的大小就错三倍。

本脚本只做三件事：

1. **量篮子**：用 ``data/<代码>.csv`` 的 ``amount`` 算每票 ADV20（20 日均额，**shift(1)**，
   不含当日，避免前视），再按两窗各自的前 30 名篮子求「篮子 ADV20 合计」的
   中位数 / P25 / P75 与**日间波动**（不是只给一个点）；
2. **反解资金**：把 q-180 的 ``p = 0.5 × 双边换手 × beta``（beta = 规模/篮子ADV）倒过来，
   给出参与率 0.5%/1%/2%/5% 各自对应的资金规模（万元/亿元），并回答
   「一次 1.9 双边换手的季度调仓，在 1% 参与率下最多能容纳多少资金」；
3. **划硬边界**：把「1 tick 滑点假设」与平方根冲击摆在同一张表上，
   给出参与率 <1% 的资金上限（两窗分别给），并解释两窗差异来自哪里。

口径（与 q-180 逐字对齐，不另造一套）：
- 成本一律按**双边单位** Σ|Δw| 计；参与率按**单边成交额 / 当日篮子 ADV20** 计；
- ``beta = 规模 / 篮子ADV``，``p = 0.5 × turn × beta``（turn 是双边换手）；
- 冲击系数沿用 q-180 的外锚 ``k = 31.62bp @ 10% 参与率``（27.2bp 反解退化，冲击余量为 0）；
- 1 tick 在双边单位上是 10.62bp（单边 21.23bp），现状固定成本 13.62bp。

闸门：
1. 自算 ADV20 必须与面板 ``adv20`` 列逐位相同（同一 ``amount``、同一 rolling 口径）；
2. 篮子名单必须与 ``hold_band.nav_with_band`` 的 ``entries_out`` 同一批票（同一次换仓），
   否则「调仓日篮子」只是另一套假设。

**样本内标注**：``2024-07~2025-06`` 是样本内区间；股票池是今天的 300 只（非 PIT），
存在生存者偏差。``promotion_allowed=false``，不改 ``strategy/``，不作为晋升或实盘依据。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import impact_nonlinear as inl  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "participation_adv_2026.md"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

ADV_WINDOW = 20            # ADV20 = 20 个交易日成交额均值
ADV_MIN_PERIODS = 5        # 与 oos_validate 同口径：至少 5 根
PARTICIPATION_GRID = (0.005, 0.010, 0.020, 0.050)   # 0.5% / 1% / 2% / 5%
QUARTER_TURN = 1.9         # 任务卡口径：季度一次双边换手 1.9
HARD_P = 0.01              # 硬边界：参与率 <1%
TICK_BP_BILATERAL = inl.TICK_BP                 # 10.62bp/双边（=21.23bp/单边）
CURRENT_FIXED_BP = inl.CURRENT_FIXED_BP         # 13.62bp/双边（佣金 + 1 tick）
K_BP = inl.K_BP                                  # 31.62bp @ 10% 参与率
ANCHOR_P = inl.ANCHOR_P                          # 10%
# 平方根冲击在「双边单位」上摊到 0.5×k×sqrt(p)；它与 1 tick 打平时的参与率
TICK_CROSSOVER_P = (TICK_BP_BILATERAL / (0.5 * K_BP)) ** 2   # ≈ 0.4512
YI = 1e8                   # 元 → 亿元
WAN = 1e4                  # 元 → 万元
GATE_TOL = 1e-6


# ——————————————————————— 1) ADV20 与篮子 ———————————————————————
def adv20_from_amount(frame: pd.DataFrame, window: int = ADV_WINDOW,
                      min_periods: int = ADV_MIN_PERIODS) -> pd.Series:
    """每票 ADV20 = 20 日均额，``shift(1)`` 后不含当日成交额（防前视）。

    与 ``scripts.oos_validate._read_stock_panel`` 里 ``df["adv20"]`` 完全同式，
    因此可以直接当闸门用（容差 1e-6）。
    """
    ordered = frame.sort_values(["code", "date"])
    rolling = (ordered.groupby("code")["amount"]
               .transform(lambda s: s.rolling(window, min_periods=min_periods).mean().shift(1)))
    return rolling.reindex(frame.index)


def adv_gate(raw: pd.DataFrame) -> dict[str, Any]:
    """闸门一：自算 ADV20 必须与面板 ``adv20`` 逐位相同。"""
    calc = adv20_from_amount(raw)
    ref = pd.to_numeric(raw["adv20"], errors="coerce")
    diff = (calc - ref).abs()
    finite = diff[np.isfinite(diff)]
    n_nonnull = int(ref.notna().sum())
    worst = float(finite.max()) if len(finite) else 0.0
    n_bad = int((finite > GATE_TOL).sum())
    return {
        "n_rows": int(len(raw)),
        "n_adv_nonnull": n_nonnull,
        "max_abs_diff": worst,
        "n_mismatch": n_bad,
        "ok": bool(n_bad == 0 and n_nonnull > 0),
    }


def adv_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """date × code 的 ADV20 矩阵（元），供篮子求和。"""
    frame = raw.dropna(subset=["adv20"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    wide = frame.pivot_table(index="date", columns="code", values="adv20", aggfunc="last")
    return wide.sort_index()


def _adv_of(adv_by_code: dict[str, pd.Series], date: pd.Timestamp, code: str) -> float:
    series = adv_by_code.get(code)
    if series is None:
        return float("nan")
    try:
        value = series.get(date)
    except (KeyError, TypeError):
        return float("nan")
    return float(value) if value is not None and np.isfinite(value) else float("nan")


def basket_adv_totals(names_by_date: dict[pd.Timestamp, list[str]],
                      adv_by_code: dict[str, pd.Series]) -> dict[pd.Timestamp, dict[str, Any]]:
    """每个交易日的篮子 ADV20 合计（元）＋缺 ADV 的票数与名单长度。"""
    out: dict[pd.Timestamp, dict[str, Any]] = {}
    for date, names in names_by_date.items():
        vals = [_adv_of(adv_by_code, date, c) for c in names]
        finite = [v for v in vals if np.isfinite(v)]
        out[date] = {
            "n_names": len(names),
            "n_missing": len(names) - len(finite),
            "total": float(np.sum(finite)) if finite else float("nan"),
        }
    return out


def top30_names(mkt: hb.Market, top_n: int) -> dict[pd.Timestamp, list[str]]:
    """每个交易日的榜单前 top_n（不含持仓约束），即「当天要建仓会买的那批票」。"""
    return {d: [c for c in (mkt.rankings.get(d) or [])[:top_n] if c in mkt.cidx]
            for d in mkt.dates}


def held_names(mkt: hb.Market, top_n: int, period: int) -> dict[pd.Timestamp, list[str]]:
    """实际持仓名单：``entries_out`` 只在调仓日追加，因此只覆盖那几天（与净值同一批票）。"""
    entries: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period, entries_out=entries)
    reb = rebalance_dates(mkt, period)
    if len(entries) != len(reb):
        raise RuntimeError(f"entries 长度 {len(entries)} 与调仓日 {len(reb)} 不一致")
    return {d: list(names) for d, names in zip(reb, entries)}


def held_daily_names(mkt: hb.Market, top_n: int, period: int) -> dict[pd.Timestamp, list[str]]:
    """把调仓日名单向前填满每个交易日：同一批持仓在两次调仓之间不变，但 ADV 每天在变。"""
    reb_names = held_names(mkt, top_n, period)
    out: dict[pd.Timestamp, list[str]] = {}
    cur: list[str] = []
    for d in mkt.dates:
        if d in reb_names:
            cur = reb_names[d]
        out[d] = cur
    return out


def rebalance_dates(mkt: hb.Market, period: int) -> list[pd.Timestamp]:
    """与 ``hold_band`` 同式的调仓日：窗口内首个交易日 + 月份切换且满足 period。"""
    step = max(1, int(period))
    first = mkt.dates[0]
    month_idx = [(d.year - first.year) * 12 + (d.month - first.month) for d in mkt.dates]
    out: list[pd.Timestamp] = []
    for i, d in enumerate(mkt.dates):
        if i == 0 or (month_idx[i] != month_idx[i - 1]
                      and (step == 1 or month_idx[i] % step == 0)):
            out.append(d)
    return out


def event_turns(turns: Sequence[float]) -> dict[str, Any]:
    """单次换仓规模画像：跳过首日建仓，只统计非零事件（与 q-180 的 event_profile 同义）。"""
    live = [t for i, t in enumerate(turns) if i > 0 and t > 0]
    if not live:
        return {"n": 0, "median": 0.0, "max": 0.0}
    return {"n": len(live), "median": float(np.median(live)), "max": float(max(live))}


# ——————————————————————— 2) 分布与资金反解 ———————————————————————
def adv_profile(values: Sequence[float]) -> dict[str, Any]:
    """篮子 ADV 合计的分布：只报有数日子；波动用 CV 与 P10/中位数比登记。"""
    arr = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"n": 0}
    q10, q25, med, q75, q90 = np.percentile(arr, [10, 25, 50, 75, 90])
    mean = float(arr.mean())
    cv = float(arr.std(ddof=1) / mean) if arr.size > 1 and mean > 0 else 0.0
    return {
        "n": int(arr.size),
        "median": float(med), "p10": float(q10), "p25": float(q25),
        "p75": float(q75), "p90": float(q90),
        "min": float(arr.min()), "max": float(arr.max()),
        "mean": mean, "cv": float(cv),
        "p10_over_median": float(q10 / med) if med > 0 else None,
        "max_over_median": float(arr.max() / med) if med > 0 else None,
        "min_over_median": float(arr.min() / med) if med > 0 else None,
    }


def participation(turn: float, beta: float) -> float:
    """q-180 的参与率公式，逐字复用：单边成交占比 = 0.5 × 双边换手 × beta。"""
    return 0.5 * turn * beta


def beta_for_participation(p: float, turn: float) -> float:
    """反解 beta = 2p / turn（规模 / 篮子ADV）。"""
    if turn <= 0:
        raise ValueError("turn 必须为正")
    return 2.0 * p / turn


def capital_for_participation(p: float, turn: float, basket_adv: float) -> float:
    """给定参与率上限、单次双边换手与篮子 ADV（元），返回可容纳资金（元）。

    推导：单边成交额 = 0.5×turn×规模；p = 单边成交额 / 篮子ADV
    → 规模 = 2p×篮子ADV / turn。
    """
    return beta_for_participation(p, turn) * basket_adv


def participation_for_capital(capital: float, turn: float, basket_adv: float) -> float:
    """资金 → 参与率，用于回代与「固定资金下有几天越线」。"""
    if basket_adv <= 0:
        raise ValueError("篮子 ADV 必须为正")
    return participation(turn, capital / basket_adv)


def cap_grid(basket_adv: float, turn: float,
             ps: Sequence[float] = PARTICIPATION_GRID) -> list[dict[str, Any]]:
    """参与率 → 资金表（元/万元/亿元）。"""
    out: list[dict[str, Any]] = []
    for p in ps:
        cap = capital_for_participation(p, turn, basket_adv)
        out.append({"p": float(p), "capital_yuan": cap,
                    "capital_wan": cap / WAN, "capital_yi": cap / YI})
    return out


def share_over_threshold(values: Sequence[float], capital: float, turn: float,
                         threshold: float = HARD_P) -> dict[str, Any]:
    """把资金固定在某个规模，数「多少个交易日的参与率会超过 threshold」。

    这是「篮子 ADV 有波动」的直接后果：拿中位数算的上限，在 ADV 偏低的日子会被击穿。
    """
    arr = np.array([v for v in values if np.isfinite(v) and v > 0], dtype=float)
    if arr.size == 0:
        return {"n": 0, "n_over": 0, "share_over": None, "p_max": None, "p_median": None}
    ps = 0.5 * turn * capital / arr
    return {
        "n": int(arr.size),
        "n_over": int((ps > threshold).sum()),
        "share_over": float((ps > threshold).mean()),
        "p_max": float(ps.max()),
        "p_median": float(np.median(ps)),
    }


def impact_bilateral_bp(p: float, k_bp: float = K_BP) -> float:
    """平方根律冲击折算到**双边单位**：0.5 × k × sqrt(p)（与 q-180 的 sqrt_cost 同式）。"""
    if p <= 0:
        return 0.0
    return 0.5 * k_bp * math.sqrt(p)


def tick_crossover_capital(basket_adv: float, turn: float,
                           p: float = TICK_CROSSOVER_P) -> float:
    """冲击与 1 tick 打平时的资金规模：0.5×k×sqrt(p) = 10.62bp 推出 p≈45.1%。"""
    return capital_for_participation(p, turn, basket_adv)


def tick_table(basket_adv: float, turn: float,
               ps: Sequence[float] = PARTICIPATION_GRID) -> list[dict[str, Any]]:
    """参与率档位 vs 冲击 / 1 tick 的比例 / 对应资金。"""
    out: list[dict[str, Any]] = []
    for p in ps:
        imp = impact_bilateral_bp(p)
        out.append({
            "p": float(p),
            "impact_bilateral_bp": imp,
            "impact_over_tick": imp / TICK_BP_BILATERAL,
            "capital_yi": capital_for_participation(p, turn, basket_adv) / YI,
        })
    out.append({
        "p": float(TICK_CROSSOVER_P),
        "impact_bilateral_bp": impact_bilateral_bp(TICK_CROSSOVER_P),
        "impact_over_tick": impact_bilateral_bp(TICK_CROSSOVER_P) / TICK_BP_BILATERAL,
        "capital_yi": tick_crossover_capital(basket_adv, turn) / YI,
        "is_crossover": True,
    })
    return out


# ——————————————————————— 3) 一个窗口的全部口径 ———————————————————————
def run_window(built: dict[str, Any], top_n: int,
               adv_by_code: dict[str, pd.Series]) -> dict[str, Any]:
    """两窗 × 三个篮子口径（任意日榜单 / 月度持仓调仓日 / 季度持仓调仓日）。"""
    mkt = built["mkt"]
    any_day = basket_adv_totals(top30_names(mkt, top_n), adv_by_code)

    variants: dict[str, Any] = {}
    series: dict[str, list[float]] = {}

    # a) 任意交易日的榜单前 30
    values = [any_day[d]["total"] for d in mkt.dates]
    series["any_day"] = values
    variants["any_day"] = {
        "label": "任意交易日榜单前 30",
        "period": None,
        "n_dates": len(mkt.dates),
        "profile": adv_profile(values),
        "missing_adv_names": int(sum(v["n_missing"] for v in any_day.values())),
        "missing_days": int(sum(1 for v in any_day.values() if v["n_missing"] > 0)),
        "n_names_per_day": int(np.median([v["n_names"] for v in any_day.values()])) if any_day else 0,
    }

    # b/c) 月度、季度真实持仓：调仓日篮子 + 同一批持仓的全窗日频篮子
    for key, label, period in (("m1", "月度路径调仓日持仓", 1), ("m3", "季度路径调仓日持仓", 3)):
        names = held_names(mkt, top_n, period)
        reb = rebalance_dates(mkt, period)
        per_date = basket_adv_totals({d: names[d] for d in reb}, adv_by_code)
        values = [per_date[d]["total"] for d in reb]
        series[key] = values
        variants[key] = {
            "label": label,
            "period": period,
            "n_dates": len(reb),
            "profile": adv_profile(values),
            "missing_adv_names": int(sum(v["n_missing"] for v in per_date.values())),
            "missing_days": int(sum(1 for v in per_date.values() if v["n_missing"] > 0)),
            "n_names_per_day": int(np.median([v["n_names"] for v in per_date.values()])) if per_date else 0,
            "n_universe_in_window": int(len(mkt.codes)),
        }

        daily = held_daily_names(mkt, top_n, period)
        daily_tot = basket_adv_totals(daily, adv_by_code)
        daily_values = [daily_tot[d]["total"] for d in mkt.dates]
        series[f"{key}_daily"] = daily_values
        variants[f"{key}_daily"] = {
            "label": f"{label.replace('调仓日持仓', '')}全窗日频",
            "period": period,
            "n_dates": len(mkt.dates),
            "profile": adv_profile(daily_values),
            "missing_adv_names": int(sum(v["n_missing"] for v in daily_tot.values())),
            "missing_days": int(sum(1 for v in daily_tot.values() if v["n_missing"] > 0)),
            "n_names_per_day": int(np.median([v["n_names"] for v in daily_tot.values()])) if daily_tot else 0,
        }

    # 实测单次换手（用于月度档资金反解，口径与 q-180 一致：单日双边换手）
    turns: dict[str, dict[str, Any]] = {}
    for period, key in ((1, "m1"), (3, "m3")):
        got: list[float] = []
        hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period, turns_out=got)
        turns[key] = event_turns(got)

    q_prof = variants["m3"]["profile"]
    m_prof = variants["m1"]["profile"]
    q_turn = float(turns["m3"].get("median") or QUARTER_TURN)
    m_turn = float(turns["m1"].get("median") or QUARTER_TURN)

    # 池内（300 只）ADV 中位的窗口中位数：把「市场水位」与「选票结构」分开
    pool_daily: list[float] = []
    for d in mkt.dates:
        vals = [v for v in (_adv_of(adv_by_code, d, c) for c in mkt.codes) if np.isfinite(v)]
        if vals:
            pool_daily.append(float(np.median(vals)))
    pool_median = float(np.median(pool_daily)) if pool_daily else float("nan")

    q_daily = variants["m3_daily"]["profile"]
    caps = {
        "quarter_median_adv": cap_grid(q_prof["median"], QUARTER_TURN),
        "quarter_p25_adv": cap_grid(q_prof["p25"], QUARTER_TURN),
        "quarter_daily_p25_adv": cap_grid(q_daily["p25"], QUARTER_TURN),
        "monthly_median_adv": cap_grid(m_prof["median"], m_turn),
    }

    cap_1pct = capital_for_participation(HARD_P, QUARTER_TURN, q_prof["median"])
    p_at_p25 = participation_for_capital(cap_1pct, QUARTER_TURN, q_prof["p25"])
    p_at_min = participation_for_capital(cap_1pct, QUARTER_TURN, q_prof["min"])
    p_at_daily_p25 = participation_for_capital(cap_1pct, QUARTER_TURN, q_daily["p25"])
    share_any_day = share_over_threshold(series["any_day"], cap_1pct, QUARTER_TURN, HARD_P)

    return {
        "variants": variants,
        "series": series,
        "turns": turns,
        "q_turn_used": q_turn,
        "m_turn_used": m_turn,
        "caps": caps,
        "cap_1pct_quarter": cap_1pct,
        "p_at_p25": p_at_p25,
        "p_at_min": p_at_min,
        "p_at_daily_p25": p_at_daily_p25,
        "pool_median_adv": pool_median,
        "share_any_day": share_any_day,
        "tick_table": tick_table(q_prof["median"], QUARTER_TURN),
        "tick_table_p25": tick_table(q_prof["p25"], QUARTER_TURN),
    }


# ——————————————————————— 4) 判读（事先写死） ———————————————————————
def _yi(v: float | None) -> str:
    return "—" if v is None else f"{v / YI:.2f}亿"


def _wan(v: float | None) -> str:
    return "—" if v is None else f"{v / WAN:,.0f}万"


def compare(rows_ref: dict[str, Any], rows_under: dict[str, Any]) -> list[str]:
    """判读规则事先写死：先报量与波动，再报边界，不做事后改写。"""
    out: list[str] = []

    ref_q = rows_ref["variants"]["m3"]["profile"]
    und_q = rows_under["variants"]["m3"]["profile"]
    ref_d = rows_ref["variants"]["m3_daily"]["profile"]
    und_d = rows_under["variants"]["m3_daily"]["profile"]

    out.append(
        "季度持仓篮子的 ADV20 合计（全窗日频，n="
        f"{ref_d['n']}/{und_d['n']} 天）：参照窗中位 {_yi(ref_d['median'])}"
        f"（P25 {_yi(ref_d['p25'])} / P75 {_yi(ref_d['p75'])}，CV {ref_d['cv']:.0%}），"
        f"独立窗中位 {_yi(und_d['median'])}（P25 {_yi(und_d['p25'])} / P75 {_yi(und_d['p75'])}，"
        f"CV {und_d['cv']:.0%}）；独立窗比参照窗低 {1 - und_d['median'] / ref_d['median']:.0%}。"
    )
    out.append(
        f"真正下单的那几天：季调仓日篮子中位 参照 {_yi(ref_q['median'])} / 独立 {_yi(und_q['median'])}，"
        f"最低 {_yi(ref_q['min'])} / {_yi(und_q['min'])}；但季调仓日只有 {ref_q['n']}/{und_q['n']} 次，"
        "分位数只作量级参考，稳健口径用上面的全窗日频。"
    )

    pool_ref = rows_ref["pool_median_adv"]
    pool_und = rows_under["pool_median_adv"]
    level = pool_und / pool_ref - 1
    conc_ref = ref_d["median"] / (30 * pool_ref)
    conc_und = und_d["median"] / (30 * pool_und)
    out.append(
        "两窗差异拆解：池内 300 只单票 ADV 中位的窗口中位数 "
        f"{_yi(pool_ref)} → {_yi(pool_und)}（{level:+.0%}），"
        f"前 30 名的平均流动性是池内中位票的 {conc_ref:.1f}× → {conc_und:.1f}×；"
        "所以两窗差的不只是市场水位，还有选票的市值结构——资金上限必须分窗报，不能取一个数。"
    )
    out.append(
        f"1% 参与率、一次 {QUARTER_TURN:g} 双边换手的季度调仓，最多容纳资金："
        f"参照窗按调仓日中位篮子 {_yi(rows_ref['cap_1pct_quarter'])}"
        f"（同窗 P25 篮子 {_yi(rows_ref['caps']['quarter_p25_adv'][1]['capital_yuan'])}，"
        f"全窗日频 P25 {_yi(rows_ref['caps']['quarter_daily_p25_adv'][1]['capital_yuan'])}），"
        f"独立窗 {_yi(rows_under['cap_1pct_quarter'])}"
        f"（P25 {_yi(rows_under['caps']['quarter_p25_adv'][1]['capital_yuan'])}，"
        f"全窗日频 P25 {_yi(rows_under['caps']['quarter_daily_p25_adv'][1]['capital_yuan'])}）。"
        "这就是 q-180 里「1% 参与率档」的金额含义：一次全额换仓只容得下这个量级。"
    )
    out.append(
        f"中位数是乐观口径：资金按中位篮子定在 {_yi(rows_ref['cap_1pct_quarter'])}，"
        f"落到同窗 P25 篮子参与率变成 {rows_ref['p_at_p25']:.2%}、全窗日频 P25 篮子 "
        f"{rows_ref['p_at_daily_p25']:.2%}、最差篮子 {rows_ref['p_at_min']:.2%}"
        f"（独立窗 {rows_under['p_at_p25']:.2%} / {rows_under['p_at_daily_p25']:.2%} / "
        f"{rows_under['p_at_min']:.2%}）；"
        "若把同一笔钱摊到任意交易日的榜单篮子上，"
        f"{rows_ref['share_any_day']['n_over']}/{rows_ref['share_any_day']['n']}"
        f"（{rows_ref['share_any_day']['share_over']:.0%}）与 "
        f"{rows_under['share_any_day']['n_over']}/{rows_under['share_any_day']['n']}"
        f"（{rows_under['share_any_day']['share_over']:.0%}）的交易日越过 1%，"
        f"最差日冲到 {rows_ref['share_any_day']['p_max']:.2%} / {rows_under['share_any_day']['p_max']:.2%}。"
        "**上限只能用 P25 篮子算**，拿中位数等于把最好的日子当常态。"
    )
    tick_ref = rows_ref["tick_table"]
    out.append(
        f"1 tick 假设的边界：1% 参与率下平方根冲击只有 "
        f"{tick_ref[1]['impact_bilateral_bp']:.2f}bp/双边，占 1 tick（{TICK_BP_BILATERAL:g}bp）的 "
        f"{tick_ref[1]['impact_over_tick']:.0%}，2%/5% 档也只到 "
        f"{tick_ref[2]['impact_over_tick']:.0%}/{tick_ref[3]['impact_over_tick']:.0%}——"
        "**「1% 就失效」在数量上不成立**：冲击与 1 tick 打平要参与率 "
        f"{TICK_CROSSOVER_P:.1%}（参照窗中位篮子对应资金 {_yi(tick_ref[-1]['capital_yi'] * YI)}），"
        "那个规模一天要吃掉篮子近一半成交额、根本成交不了。所以 1% 是**保守上限**"
        "（留出波动与拆单余量），不是 1 tick 的数学失效点；真按数学边界，1 tick 口径能撑到 45% 参与率之前。"
    )
    out.append(
        f"与 q-180 的关系：它的 beta 档位（0.5%/1%/2%）在本报告里第一次有了金额含义；"
        f"外锚 k={K_BP:.2f}bp @ {ANCHOR_P:.0%} 参与率保持不变，"
        "「平方根对月度/季度同倍加价、成本优势比例不变」的结论不因资金规模换量级，只把绝对成本整体平移。"
    )
    out.append("promotion_allowed=false：样本内拆解，不改 strategy/，不作为晋升或实盘依据。")
    return out


# ——————————————————————— 5) 渲染 ———————————————————————
def _pct(v: float | None, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    gate = payload["gate"]
    rows = payload["rows"]
    concl = payload["conclusion"]
    L: list[str] = []
    L.append("# 真实 ADV 锚：q-180 的参与率对应多少资金，1 tick 假设能撑到多大")
    L.append("")
    L.append(f"> 生成：`python research/participation_adv.py`（{meta['run_at']}，q-191）")
    L.append(f"> 参照窗 {meta['reference_window'][0]}~{meta['reference_window'][1]}｜"
             f"独立窗 {meta['under_test_window'][0]}~{meta['under_test_window'][1]}（样本内）")
    L.append(f"> 闸门：自算 ADV20 与面板 `adv20` 最大差 {gate['max_abs_diff']:.2e}"
             f"（不符 {gate['n_mismatch']} 行，容差 {GATE_TOL:.0e}）｜"
             f"篮子名单取自 `hold_band.nav_with_band` 的 entries_out（同一批票）")
    L.append(f"> ADV20 = `amount` 的 20 日均额、`shift(1)` 不含当日；成本双边单位；"
             f"1 tick = {TICK_BP_BILATERAL:g}bp/双边；固定成本 {CURRENT_FIXED_BP:g}bp。")
    L.append("")
    L.append("## 结论（读这段就够）")
    L.append("")
    for line in concl:
        L.append(f"- {line}")
    L.append("")
    L.append("## 一、口径与公式")
    L.append("")
    L.append("q-180 的参与率公式原样搬过来，只做反解：")
    L.append("")
    L.append("$$p = 0.5 \\times turn \\times \\beta,\\quad \\beta = \\frac{规模}{篮子ADV}"
             "\\;\\Longrightarrow\\; 规模 = \\frac{2\\,p \\cdot 篮子ADV}{turn}$$")
    L.append("")
    L.append(f"`turn` 是单次**双边**换手（季度按任务卡 {QUARTER_TURN:g}）；`p` 是**单边**成交额占当日篮子 "
             "ADV20 的比例；篮子 ADV 取调仓日该篮子的 ADV20 合计（每票 20 日均额先 shift(1)）。")
    L.append("")
    L.append("## 二、两窗篮子 ADV20 分布（亿元）")
    L.append("")
    L.append("| 窗口 | 篮子口径 | 天数 | 中位 | P25 | P75 | P10/中位 | 最差日/中位 | CV |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        for key in ("m3_daily", "m3", "m1", "any_day"):
            v = rows[tag]["variants"][key]
            pr = v["profile"]
            L.append(f"| {name} | {v['label']} | {pr['n']} | {_yi(pr['median'])} | "
                     f"{_yi(pr['p25'])} | {_yi(pr['p75'])} | "
                     f"{pr['p10_over_median']:.2f} | {pr['min_over_median']:.2f} | {pr['cv']:.1%} |")
    L.append("")
    L.append("两窗水位对账：池内 300 只单票 ADV 中位的窗口中位数 "
             f"{_yi(rows['reference']['pool_median_adv'])} / {_yi(rows['under_test']['pool_median_adv'])}；"
             "前 30 名平均流动性 / 池内中位票 = "
             f"{rows['reference']['variants']['m3_daily']['profile']['median'] / (30 * rows['reference']['pool_median_adv']):.1f}× / "
             f"{rows['under_test']['variants']['m3_daily']['profile']['median'] / (30 * rows['under_test']['pool_median_adv']):.1f}×。")
    L.append("")
    L.append("「季度路径持仓全窗日频」是波动主口径（n=交易日数，名字只在调仓日换）；"
             "「调仓日持仓」是真会下单的那几天；「任意交易日榜单前 30」是压力口径。")
    L.append("")
    L.append("## 三、参与率 → 资金规模（季度一次 1.9 双边换手）")
    L.append("")
    L.append("| 窗口 | 篮子基准 | 0.5% | 1% | 2% | 5% |")
    L.append("|---|---|---|---|---|---|")
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        for key, base in (("quarter_median_adv", "中位篮子（调仓日）"),
                          ("quarter_p25_adv", "P25 篮子（调仓日）"),
                          ("quarter_daily_p25_adv", "P25 篮子（全窗日频）")):
            row = rows[tag]["caps"][key]
            cells = " | ".join(f"{c['capital_wan']:,.0f}万" for c in row)
            L.append(f"| {name} | {base} | {cells} |")
    L.append("")
    L.append("### 月度路径对照（实测单次换手中位）")
    L.append("")
    L.append("| 窗口 | 月度单次换手 | 中位篮子 | 0.5% | 1% | 2% | 5% |")
    L.append("|---|---|---|---|---|---|---|")
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        mt = rows[tag]["m_turn_used"]
        row = rows[tag]["caps"]["monthly_median_adv"]
        cells = " | ".join(f"{c['capital_wan']:,.0f}万" for c in row)
        L.append(f"| {name} | {mt:.3f} | {_yi(rows[tag]['variants']['m1']['profile']['median'])} | {cells} |")
    L.append("")
    L.append("## 四、波动检验：中位数算出来的上限会被击穿")
    L.append("")
    L.append("资金统一取「季调仓日中位篮子 × 1% 参与率」，再看它在同一窗的 P25 / 最差篮子、"
             "以及任意交易日榜单篮子上对应的参与率：")
    L.append("")
    L.append("| 窗口 | 上限资金 | P25 篮子参与率 | 全窗日频 P25 参与率 | 最差篮子参与率 | 任意日越线 | 越线占比 | 最差日参与率 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        sh = rows[tag]["share_any_day"]
        L.append(f"| {name} | {_wan(rows[tag]['cap_1pct_quarter'])} | "
                 f"{_pct(rows[tag]['p_at_p25'], 2)} | {_pct(rows[tag]['p_at_daily_p25'], 2)} | "
                 f"{_pct(rows[tag]['p_at_min'], 2)} | "
                 f"{sh['n_over']}/{sh['n']} | {sh['share_over']:.0%} | {_pct(sh['p_max'], 2)} |")
    L.append("")
    L.append("季调仓日只有 6/4 次、月度 18/12 次，分位数只作量级参考；"
             "「任意日」一列是压力口径——把同一笔钱放到 ADV 分布偏低的日子，参与率立刻越线。")
    L.append("")
    L.append("## 五、1 tick 假设与平方根冲击的对账")
    L.append("")
    L.append("| 参与率 | 冲击(bp/双边) | 占 1 tick | 对应资金（参照窗中位篮子） |")
    L.append("|---|---|---|---|")
    for row in rows["reference"]["tick_table"]:
        mark = "（打平）" if row.get("is_crossover") else ""
        L.append(f"| {_pct(row['p'], 2)}{mark} | {row['impact_bilateral_bp']:.2f} | "
                 f"{row['impact_over_tick']:.0%} | {row['capital_yi']:.2f}亿 |")
    L.append("")
    L.append(f"打平点 p = (10.62 / (0.5×{K_BP:.2f}))² ≈ {TICK_CROSSOVER_P:.1%}："
             "在此之前 1 tick 是主项、平方根冲击只是小幅加价；之后冲击开始吃掉滑点假设。"
             "实务边界按 1% 取，不是按打平点取。")
    L.append("")
    L.append("## 六、限制")
    L.append("")
    for lim in meta["limitations"]:
        L.append(f"- {lim}")
    L.append("")
    return "\n".join(L) + "\n"


# ——————————————————————— 6) 入口 ———————————————————————
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真实 ADV 锚（q-191）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    gate = adv_gate(raw)
    print(f"[gate] ADV20 与面板比对：不符 {gate['n_mismatch']} 行，最大差 "
          f"{gate['max_abs_diff']:.2e}，ok={gate['ok']}", flush=True)
    if not gate["ok"]:
        print("ADV20 闸门未通过，本报告作废。", flush=True)
        return 1

    adv = adv_frame(raw)
    adv_by_code = {str(c): adv[c] for c in adv.columns}

    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    rows: dict[str, Any] = {}
    for tag, (start, end) in (("reference", qw.WINDOW_REFERENCE),
                              ("under_test", qw.WINDOW_UNDER_TEST)):
        built = qw.build_window(raw, items, start, end, args.top_n)
        rows[tag] = run_window(built, args.top_n, adv_by_code)
        for key in ("any_day", "m1", "m3"):
            pr = rows[tag]["variants"][key]["profile"]
            print(f"[{tag}:{key}] n={pr['n']} 中位 {pr['median'] / YI:.2f}亿 "
                  f"P25 {pr['p25'] / YI:.2f}亿 CV {pr['cv']:.1%}", flush=True)
        print(f"[{tag}] 1% 上限（季度 1.9） = {rows[tag]['cap_1pct_quarter'] / WAN:,.0f}万", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/participation_adv.py",
            "top_n": args.top_n,
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "n_factors": len(items),
            "adv_window": ADV_WINDOW,
            "adv_min_periods": ADV_MIN_PERIODS,
            "quarter_turn": QUARTER_TURN,
            "hard_participation": HARD_P,
            "k_bp": round(K_BP, 4),
            "anchor_p": ANCHOR_P,
            "tick_bp_bilateral": TICK_BP_BILATERAL,
            "current_fixed_bp": CURRENT_FIXED_BP,
            "tick_crossover_p": round(TICK_CROSSOVER_P, 6),
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "篮子 ADV 用 20 日均额（shift(1)）聚合，没做逐票参与率与委托簿深度；"
                "真实下单可以拆单、跨日，本报告只给「一天吃完」的上限。",
                "资金上限按单次调仓全额换手计算；实际季度调仓可以分批（q-181 在测），"
                "分批会把同一笔资金的上限按片数放大。",
                "股票池是今天的 300 只（非 PIT），两窗都受生存者偏差影响；"
                "独立窗 2024-07~2025-06 内只有 293 只有数据。",
                "ADV 与成交额都是历史量，未来流动性收缩时上限等比例下降；"
                "停牌、涨跌停、集合竞价未建模。",
                "冲击系数沿用 q-180 外锚 k=31.62bp@10%，不是本仓库实测曲线；"
                "1 tick 假设的边界为参与率 <1%（打平点约 45%，但那个规模不现实）。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "gate": gate,
        "rows": rows,
        "conclusion": compare(rows["reference"], rows["under_test"]),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
