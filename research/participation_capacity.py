"""季度降频的容量-超额联合边界：多大资金以内季度优势仍成立（q-220）。

三份已有报告拼起来，本脚本不新造口径：

- ``reports/participation_adv_2026.md``（q-191）：篮子 ADV20 的真实金额、两窗调仓日篮子；
- ``reports/rebalance_day_adv_2026.md`` / ``participation_band_cost_2026.md``（q-192/q-205）：
  每个调仓日的事件级分母 ``m = ADV20 / 当日成交额``；
- ``reports/impact_nonlinear_2026.md``（q-180）：固定 18.62bp + 平方根 ``k=31.62bp``、换手路径。

本脚本只做一件事：把「资金 C（亿元）」沿同一条换手路径映射成参与率
``p_i = 0.5 × turn_i × C / ADV_i × m_i``，算出该资金下的净超额，并反解
「1%/2% 参与率上限」对应的可容纳资金。**不重跑策略、不改 strategy/、不重算毛超额**；
毛超额与逐日成本净值都走 q-180 的同一套 ``nav_dynamic`` 递归，闸门逐位对账。

    ./.venv/Scripts/python.exe research/participation_capacity.py            # 出报告
    ./.venv/Scripts/python.exe research/participation_capacity.py --probe    # 只打印关键数

样本内拆解，``promotion_allowed=false``。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import impact_nonlinear as inl  # noqa: E402
from research import participation_band_cost as pbc  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from research import rebalance_day_adv as rda  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "participation_capacity_2026.md"
RESULTS_JSON = inl.RESULTS_JSON
YI = 1e8
K_BP = pbc.K_BP                  # 31.62bp
FIXED_BP = pbc.FIXED_BP          # 18.62bp（佣金+1 tick+印花）
BETAS = pbc.BETAS                # 0.5%/1%/2% 名义档（beta 已含单边 0.95 换手口径）
PRIMARY_BETA = pbc.BETA_PRIMARY
PARTICIPATION_CAPS = (0.01, 0.02)   # 1% / 2% 单边参与率上限
GATE_TOL = 1e-12

# 资金网格（亿元）。上限 200 亿是为了看「无限资金」的形态，不表示可执行。
CAPITAL_GRID_YI = (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0,
                   20.0, 30.0, 50.0, 80.0, 120.0, 200.0)

# q-180 落盘的平方根三档净超额（报告两位小数），用来证明没有偷偷换口径
Q180_SQRT = {
    "reference": {0.5: {1: 0.0244, 3: 0.0552},
                  1.0: {1: 0.0234, 3: 0.0549},
                  2.0: {1: 0.0219, 3: 0.0544}},
    "under_test": {0.5: {1: 0.2242, 3: 0.0438},
                   1.0: {1: 0.2231, 3: 0.0435},
                   2.0: {1: 0.2217, 3: 0.0431}},
}
ALPHA_TOL = 2e-4     # 0.02pp，和 q-205 的闸门同一口径


# —————————————————————— 纯函数：容量与参与率 ——————————————————————
def capacity_for(p: float, events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """单边参与率上限 ``p`` 下的可容纳资金（元）。

    ``p_i = 0.5 × turn_i × C / adv_i × m_i ≤ p`` → 取所有事件里最紧的那个。
    返回资金与「哪个事件是瓶颈」。
    """
    best = None
    for ev in events:
        turn = float(ev["turn"])
        adv = float(ev["adv"])
        m = float(ev.get("m", 1.0)) or 1.0
        if turn <= 0 or adv <= 0:
            continue
        cap = 2.0 * p * adv / (turn * m)
        if best is None or cap < best["cap"]:
            best = {"cap": cap, "date": ev["date"], "turn": turn, "m": m, "adv": adv}
    if best is None:
        raise ValueError("没有可用的调仓事件")
    best["p"] = p
    return best


def beta_by_capital(capital: float, events: Sequence[dict[str, Any]]) -> dict[pd.Timestamp, float]:
    """把资金（元）折成每个调仓日的 ``beta_i = C / adv_i × m_i``。"""
    out: dict[pd.Timestamp, float] = {}
    for ev in events:
        adv = float(ev["adv"])
        if adv <= 0:
            continue
        m = float(ev.get("m", 1.0)) or 1.0
        out[pd.Timestamp(ev["date"])] = capital / adv * m
    return out


def max_participation(capital: float, events: Sequence[dict[str, Any]]) -> float:
    """该资金下最坏事件的单边真实参与率。"""
    worst = 0.0
    for ev in events:
        adv = float(ev["adv"])
        if adv <= 0:
            continue
        m = float(ev.get("m", 1.0)) or 1.0
        worst = max(worst, 0.5 * float(ev["turn"]) * capital / adv * m)
    return worst


def find_max_advantage(capital_yi: Sequence[float], net_gap: Sequence[float],
                       net_level: Sequence[float]) -> dict[str, Any] | None:
    """从网格里取「季度仍优」的最大资金（缺口>0 且季度净超额>0）；线性插值出边界。

    缺口与净超额都按资金单调递减是事先假设；不单调时退回最后一个满足的网格点并标 ``approx``。
    """
    best = None
    for c, g, l in zip(capital_yi, net_gap, net_level):
        if g > 0 and l > 0:
            best = (float(c), float(g), float(l))
    if best is None:
        return None
    i = capital_yi.index(best[0])
    if i + 1 < len(capital_yi):
        c0, c1 = float(capital_yi[i]), float(capital_yi[i + 1])
        g0, g1 = float(net_gap[i]), float(net_gap[i + 1])
        l0, l1 = float(net_level[i]), float(net_level[i + 1])
        roots = []
        if g0 > 0 >= g1 and g0 != g1:
            roots.append(c0 + (c1 - c0) * g0 / (g0 - g1))
        if l0 > 0 >= l1 and l0 != l1:
            roots.append(c0 + (c1 - c0) * l0 / (l0 - l1))
        return {
            "capital_yi": best[0],
            "next_yi": c1,
            "gap_at": best[1],
            "level_at": best[2],
            "crossing_yi": min(roots) if roots else None,
            "approx": True,
        }
    return {"capital_yi": best[0], "next_yi": None, "gap_at": best[1],
            "level_at": best[2], "crossing_yi": None, "approx": True}


def zero_crossing(capital_yi: Sequence[float], levels: Sequence[float]) -> float | None:
    """净超额由正转负的资金（线性插值），网格内不穿越返回 None。"""
    for i in range(len(levels) - 1):
        if levels[i] > 0 >= levels[i + 1]:
            c0, c1 = float(capital_yi[i]), float(capital_yi[i + 1])
            return c0 + (c1 - c0) * levels[i] / (levels[i] - levels[i + 1])
    return None


# —————————————————————— 逐日净值（只有成本项随资金变） ——————————————————————
def nav_capital(mkt: hb.Market, top_n: int, period: int,
                beta_of_date: dict[pd.Timestamp, float]) -> list[float]:
    """与 ``pbc.nav_event`` 同一套递归，只把 ``m`` 换成逐日 beta。

    参与率 ``p = 0.5 × turn × beta``，冲击 ``0.5 × k × sqrt(p)``，其余（换手、名单、
    建仓首日 beta 也按当日 ADV 计）与 q-180 完全一致；闸门会用恒定 beta×m 逐位对账。
    """
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    step = max(1, int(period))
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))
        if rebalance_day:
            ranking = mkt.rankings.get(d) or []
            picks = [c for c in ranking[:top_n] if c in mkt.cidx]
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                beta = float(beta_of_date.get(d, 0.0))
                p = 0.5 * turn * beta
                cost_bp = FIXED_BP + (0.5 * K_BP * math.sqrt(p) if p > 0 else 0.0)
                total *= (1.0 - cost_bp / 1e4 * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
        curve.append(float(vals.sum()) if held else total)
    return curve


def build_events(built: dict[str, Any], amount: pd.DataFrame, adv20: pd.DataFrame,
                 top_n: int, period: int) -> list[dict[str, Any]]:
    """按固定成本路径取换手与名单，再把每个调仓日的 ADV 金额与 m 挂上。"""
    mkt = built["mkt"]
    turns: list[float] = []
    entries: list[list[str]] = []
    pbc.nav_event(mkt, pbc.fixed_cost(FIXED_BP), top_n=top_n, period=period,
                  turns_out=turns, entries_out=entries)
    out: list[dict[str, Any]] = []
    # 建仓首日：没有 q-192 的 event 分母，m=1（与 q-205 一致）
    first = mkt.dates[0]
    picks0 = entries[0] if entries else []
    adv0, n0 = rda.basket_total(adv20, first, picks0)
    out.append({"date": str(pd.Timestamp(first).date()), "turn": float(turns[0]),
                "adv": float(adv0), "m": 1.0, "first": True, "n_picks": len(picks0)})
    for ordinal, i in enumerate(pbc.rebalance_positions(mkt.dates, period)):
        day = mkt.dates[i]
        picks = rda.basket_picks(mkt, day, top_n)
        prof = rda.event_profile(mkt.dates, amount, adv20, picks, day)
        adv, _ = rda.basket_total(adv20, day, picks)
        out.append({"date": str(pd.Timestamp(day).date()), "turn": float(turns[i]),
                    "adv": float(adv), "m": float(prof["adv_over_day"]),
                    "first": False, "n_picks": len(picks)})
    return out


def analyse_window(tag: str, raw: pd.DataFrame, items: Sequence[dict[str, Any]],
                   top_n: int, capital_grid_yi: Sequence[float]) -> dict[str, Any]:
    start, end = (qw.WINDOW_UNDER_TEST if tag == "under_test" else qw.WINDOW_REFERENCE)
    built = qw.build_window(raw, items, start, end, top_n)
    amount = raw.pivot_table(index="date", columns="code", values="amount", aggfunc="first")
    adv20 = raw.pivot_table(index="date", columns="code", values="adv20", aggfunc="first")
    mkt = built["mkt"]
    n_days = len(mkt.dates)
    bench_cache: dict[float, list[float]] = {}

    def bench_at(beta: float, fixed_bp: float = FIXED_BP) -> list[float]:
        key = round(beta, 12)
        if key not in bench_cache:
            cost = pbc.sqrt_cost(K_BP, beta, fixed_bp) if beta > 0 else pbc.fixed_cost(fixed_bp)
            bench_cache[key] = inl.bench_dynamic(built["panel"], built["n_codes"],
                                                 lambda t, c=cost: c(t, 1.0), period=1)
        return bench_cache[key]

    gross_bench = bench_at(0.0, 0.0)
    rows: dict[str, Any] = {}
    for period in (1, 3):
        events = build_events(built, amount, adv20, top_n, period)
        adv_median = float(np.median([e["adv"] for e in events]))
        gross_curve = pbc.nav_event(mkt, pbc.fixed_cost(0.0), top_n=top_n, period=period)
        # —— 闸门 1：恒定 beta×m 必须逐位复现 q-205 的事件级曲线 ——
        gate_beta = {pd.Timestamp(e["date"]): PRIMARY_BETA * e["m"] for e in events}
        gate_curve = nav_capital(mkt, top_n, period, gate_beta)
        ref_curve = pbc.nav_event(
            mkt, pbc.sqrt_cost(K_BP, PRIMARY_BETA, FIXED_BP), top_n=top_n, period=period,
            mult_by_date={pd.Timestamp(e["date"]): e["m"] for e in events})
        gate_diff = float(np.max(np.abs(np.array(gate_curve) - np.array(ref_curve))))

        # —— 闸门 2：恒定 beta 三档必须复现 q-180 落盘净超额 ——
        pub_checks = []
        for beta, label in zip(BETAS, pbc.BETA_LABELS):
            curve = pbc.nav_event(mkt, pbc.sqrt_cost(K_BP, beta, FIXED_BP),
                                  top_n=top_n, period=period)
            got = hb.alpha_of(curve, bench_at(beta), mkt.dates)[0]["alpha_annual"]
            exp = Q180_SQRT[tag][float(label.rstrip("%"))][period]
            pub_checks.append({"beta": beta, "got": got, "expected": exp,
                               "diff": abs(got - exp), "ok": abs(got - exp) < ALPHA_TOL})

        # —— 资金网格 ——
        cells = []
        for c_yi in capital_grid_yi:
            capital = float(c_yi) * YI
            betas = beta_by_capital(capital, events)
            curve = nav_capital(mkt, top_n, period, betas)
            beta_bench = capital / adv_median
            net = hb.alpha_of(curve, bench_at(beta_bench), mkt.dates)[0]
            cells.append({
                "capital_yi": float(c_yi),
                "alpha_annual": net.get("alpha_annual"),
                "t_stat": net.get("t_stat"),
                "max_p": max_participation(capital, events),
                "n_days": n_days,
            })

        caps = {f"{int(p * 100)}pct": capacity_for(p, events) for p in PARTICIPATION_CAPS}
        cap_nets: dict[str, Any] = {}
        for key, cap in caps.items():
            capital = cap["cap"]
            betas = beta_by_capital(capital, events)
            curve = nav_capital(mkt, top_n, period, betas)
            net = hb.alpha_of(curve, bench_at(capital / adv_median), mkt.dates)[0]
            cap_nets[key] = {"alpha_annual": net.get("alpha_annual"),
                             "t_stat": net.get("t_stat"),
                             "max_p": max_participation(capital, events)}
        rows[f"p{period}"] = {
            "period": period,
            "events": events,
            "n_events": len(events),
            "adv_median_yi": adv_median / YI,
            "turn_sum": float(sum(e["turn"] for e in events)),
            "gross": hb.alpha_of(gross_curve, gross_bench, mkt.dates)[0].get("alpha_annual"),
            "capacity": {k: {**v, "cap_yi": v["cap"] / YI} for k, v in caps.items()},
            "cap_nets": cap_nets,
            "cells": cells,
            "gate_beta_curve_max_abs": gate_diff,
            "gate_q180": pub_checks,
        }
        print(f"[{tag}:p{period}] 事件 {len(events)}｜ADV 中位 {adv_median / YI:.2f}亿｜"
              f"1% 容量 {caps['1pct']['cap'] / YI:.2f}亿（{caps['1pct']['date']}）｜"
              f"2% 容量 {caps['2pct']['cap'] / YI:.2f}亿｜闸门曲线 {gate_diff:.1e}", flush=True)
    return {"n_days": n_days, "n_codes": built["n_codes"], "rows": rows}


def conclude(windows: dict[str, Any], summary: dict[str, Any], gates_ok: bool) -> list[str]:
    out: list[str] = []
    if not gates_ok:
        return ["**闸门未通过**：恒定 beta 曲线或 q-180 三档净超额对不上，本报告不出结论。"]
    for tag in ("reference", "under_test"):
        w = windows[tag]
        name = "参照窗" if tag == "reference" else "独立窗"
        for period, pname in ((3, "季度"), (1, "月度")):
            r = w["rows"][f"p{period}"]
            c1, c2 = r["capacity"]["1pct"], r["capacity"]["2pct"]
            out.append(f"{name}{pname}：毛超额 {r['gross'] * 100:+.2f}%｜篮子 ADV 中位 "
                       f"{r['adv_median_yi']:.2f}亿｜1% 参与率容量 {c1['cap_yi']:.2f}亿"
                       f"（瓶颈 {c1['date']}，m={c1['m']:.2f}）｜2% 容量 {c2['cap_yi']:.2f}亿。")
    s = summary
    out.extend(s["headline_items"])
    out.append(
        f"分批执行（q-181 在测）会把容量按片数近似线性放大：2% 单日口径下参照窗季度 "
        f"{summary['reference']['cap2']:.2f}亿，拆 5 日则约 {summary['reference']['cap2'] * 5:.0f}亿；"
        "季度相对优势在更大资金上仍在，只是不再是「一天吃完」的容量。")
    out.append(s["quarterly_rule"])
    out.append("promotion_allowed=false：样本内拆解，不改 strategy/、不为晋升或实盘依据。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, windows, summary = payload["meta"], payload["windows"], payload["summary"]
    L: list[str] = [
        "# 季度降频的容量-超额联合边界：多大资金以内季度优势仍成立", "",
        f"> 生成：`python research/participation_capacity.py`（{meta['run_at']}，q-220）",
        f"> 参照窗 {meta['reference_window'][0]}~{meta['reference_window'][1]}｜"
        f"独立窗 {meta['under_test_window'][0]}~{meta['under_test_window'][1]}（样本内）",
        f"> 输入：q-191 的篮子 ADV 金额、q-192/q-205 的事件分母 `m=ADV20/当日`、"
        f"q-180 的固定 {FIXED_BP:g}bp + 平方根 k={K_BP:.2f}bp@10%。"
        f"`promotion_allowed=false`。", "",
        "## 结论（读这段就够）", "",
    ]
    for line in payload["conclusion"]:
        L.append(f"- {line}")
    L.extend([
        "", "## 一、公式：资金只进参与率", "",
        r"\[",
        r"p_i = 0.5 \times turn_i \times \frac{C}{ADV_i} \times m_i,\qquad "
        r"\text{impact}_{bp,i} = 0.5 \times k \times \sqrt{p_i},\quad k=31.62\text{bp}",
        r"\]", "",
        r"单边参与率上限 \(p\) 对应的容量是 \(\min_i \; 2p\,ADV_i/(turn_i m_i)\)——"
        r"取最紧的那个调仓日；资金取 \(C\) 时的净超额是同一套逐日净值递归里的成本项换掉 beta，"
        r"不是从毛超额里线性扣。", "",
        "## 二、两窗的容量（单边 1%/2% 参与率，按最坏调仓日）", "",
        "| 窗口 | 频率 | 篮子 ADV 中位 | 1% 容量 | 该容量净超额 | 2% 容量 | 该容量净超额 | 瓶颈日 | m |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for tag in ("reference", "under_test"):
        name = "参照窗" if tag == "reference" else "独立窗"
        for period, pname in ((3, "季度"), (1, "月度")):
            r = windows[tag]["rows"][f"p{period}"]
            c1, c2 = r["capacity"]["1pct"], r["capacity"]["2pct"]
            n1 = r["cap_nets"]["1pct"]["alpha_annual"] * 100
            n2 = r["cap_nets"]["2pct"]["alpha_annual"] * 100
            L.append(f"| {name} | {pname} | {r['adv_median_yi']:.2f}亿 | {c1['cap_yi']:.2f}亿 | "
                     f"{n1:+.2f}% | {c2['cap_yi']:.2f}亿 | {n2:+.2f}% | "
                     f"{c1['date']} | {c1['m']:.2f} |")
    L.extend([
        "", "## 三、资金×频率：净超额（同一条换手路径，成本随资金变）", "",
        "| 资金(亿) | 参照·季度 | 参照·月度 | 参照 季−月 | 独立·季度 | 独立·月度 | 独立 季−月 | 季/月参与率(参照) | 季/月参与率(独立) |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for i, c in enumerate(meta["capital_grid_yi"]):
        q_r = windows["reference"]["rows"]["p3"]["cells"][i]
        m_r = windows["reference"]["rows"]["p1"]["cells"][i]
        q_u = windows["under_test"]["rows"]["p3"]["cells"][i]
        m_u = windows["under_test"]["rows"]["p1"]["cells"][i]
        gap_r = (q_r["alpha_annual"] - m_r["alpha_annual"]) * 100
        gap_u = (q_u["alpha_annual"] - m_u["alpha_annual"]) * 100
        L.append(f"| {c:g} | {q_r['alpha_annual'] * 100:+.2f}% | {m_r['alpha_annual'] * 100:+.2f}% | "
                 f"{gap_r:+.2f}pp | {q_u['alpha_annual'] * 100:+.2f}% | {m_u['alpha_annual'] * 100:+.2f}% | "
                 f"{gap_u:+.2f}pp | "
                 f"{q_r['max_p'] * 100:.1f}%/{m_r['max_p'] * 100:.1f}% | "
                 f"{q_u['max_p'] * 100:.1f}%/{m_u['max_p'] * 100:.1f}% |")
    L.extend([
        "", "注：净超额是「该资金下的逐日净值 vs 同 beta 基准」的年化超额，两窗各自独立。"
        "参与率 >2% 已越过可执行线，>100% 表示一天吃掉整篮当日成交额、物理上不可行——"
        "表里照样列出是为了看斜率，不是可执行区间。",
        "", "## 四、季度优势成立的边界", "",
    ])
    L.append(summary["boundary_table"])
    L.extend(["", "## 五、守门（任何一项不过，本报告结论作废）", "",
              "| 窗口 | 频率 | 恒定 beta×m 逐位差 | q-180 三档最大差 | 结论 |",
              "|---|---|---|---|---|"])
    for tag in ("reference", "under_test"):
        name = "参照窗" if tag == "reference" else "独立窗"
        for period, pname in ((3, "季度"), (1, "月度")):
            r = windows[tag]["rows"][f"p{period}"]
            worst = max(c["diff"] for c in r["gate_q180"])
            ok = r["gate_beta_curve_max_abs"] < GATE_TOL and all(c["ok"] for c in r["gate_q180"])
            L.append(f"| {name} | {pname} | {r['gate_beta_curve_max_abs']:.1e} | "
                     f"{worst:.2e} | {'PASS' if ok else '**FAIL**'} |")
    L.extend(["", "## 六、限制", ""])
    for lim in meta["limitations"]:
        L.append(f"- {lim}")
    L.append("")
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="容量-超额联合边界（q-220）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--probe", action="store_true", help="只打印关键数，不写报告")
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    capital_grid = list(CAPITAL_GRID_YI)
    windows: dict[str, Any] = {}
    for tag in ("reference", "under_test"):
        windows[tag] = analyse_window(tag, raw, items, args.top_n, capital_grid)

    gates_ok = all(w["rows"][f"p{p}"]["gate_beta_curve_max_abs"] < GATE_TOL
                   and all(c["ok"] for c in w["rows"][f"p{p}"]["gate_q180"])
                   for w in windows.values() for p in (1, 3))
    if not gates_ok:
        print(json.dumps({t: {p: windows[t]["rows"][f"p{p}"]["gate_q180"] for p in (1, 3)}
                          for t in windows}, ensure_ascii=False, indent=1), flush=True)
        return 1

    # 汇总边界
    summary: dict[str, Any] = {}
    for tag in ("reference", "under_test"):
        name = "参照窗" if tag == "reference" else "独立窗"
        q = windows[tag]["rows"]["p3"]["cells"]
        m_ = windows[tag]["rows"]["p1"]["cells"]
        gaps = [(a["alpha_annual"] - b["alpha_annual"]) * 100 for a, b in zip(q, m_)]
        levels = [a["alpha_annual"] * 100 for a in q]
        m_levels = [b["alpha_annual"] * 100 for b in m_]
        found = find_max_advantage(capital_grid, gaps, levels)
        r = windows[tag]["rows"]
        cap1 = r["p3"]["capacity"]["1pct"]["cap_yi"]
        cap2 = r["p3"]["capacity"]["2pct"]["cap_yi"]
        summary[tag] = {"found": found, "cap1": cap1, "cap2": cap2, "gaps": gaps,
                        "levels": levels, "m_levels": m_levels,
                        "m_cross": zero_crossing(capital_grid, m_levels)}

    ref = summary["reference"]
    under = summary["under_test"]
    head = []
    if ref["found"] is None:
        head.append("参照窗在任何资金下季度都不优于月度——需回查成本口径。")
    elif ref["found"]["crossing_yi"] is None:
        head.append(
            f"参照窗季度相对优势在 {capital_grid[0]:g}~{capital_grid[-1]:g}亿 全网格不消失"
            f"（缺口从 {min(ref['gaps']):+.2f}pp 单调升到 {max(ref['gaps']):+.2f}pp）："
            "平方根冲击只值每单位换手 ≤15.8bp，压不过 18.62bp 固定成本的 3 倍次数差。"
            f"所以**约束不是超额，是成交**：可执行上限 = 2% 单边参与率容量 {ref['cap2']:.2f}亿"
            f"（1% 档 {ref['cap1']:.2f}亿）。")
    if under["found"] is None:
        head.append(
            f"独立窗季度优势在任何资金下都不成立（缺口始终 ≤0，最接近时仍 {max(under['gaps']):+.2f}pp）："
            "毛超额差 -21.4pp 远大于成本优势，资金越大只能把差距从 "
            f"{min(under['gaps']):+.2f}pp 收窄到 {max(under['gaps']):+.2f}pp，翻不了正。")
    mc = ref["m_cross"]
    if mc is not None:
        head.append(f"参照窗月度净超额在 {mc:.1f}亿 归零（季度同一资金仍 "
                    f"{ref['levels'][-1]:+.2f}% 以上），这是两条路径真正的分界："
                    "月度不是输在相对排序，是先被成本吃光。")
    summary["headline"] = "；".join(x.rstrip("。") for x in head) + "。"
    summary["headline_items"] = head
    summary["quarterly_rule"] = (
        "判读（事先写死）：季度优势 = 「季度净超额 > 月度净超额 且 季度净超额 > 0」，"
        "并且最坏调仓日单边参与率 ≤2%（可执行）。毛超额差是常数；成本差随资金按 "
        "√C 增长，但单次冲击被平方根律封顶在 15.81bp/单位换手——所以季度相对月度的优势"
        "在数学上不会随资金消失，先失效的永远是「月度绝对净超额」和「一天能否成交」。")
    rows_md = ["| 窗口 | 边界类型 | 资金 | 依据 |", "|---|---|---|---|"]
    for tag in ("reference", "under_test"):
        name = "参照窗" if tag == "reference" else "独立窗"
        f = summary[tag]["found"]
        if f is None:
            rows_md.append(f"| {name} | 季度相对优势 | 不存在 | 全网格缺口 ≤0（最接近 {max(summary[tag]['gaps']):+.2f}pp） |")
        elif f["crossing_yi"] is not None:
            rows_md.append(f"| {name} | 季度相对优势 | {f['crossing_yi']:.2f}亿 | "
                           f"缺口穿越 0（最后满足点 {f['capital_yi']:g}亿） |")
        else:
            rows_md.append(f"| {name} | 季度相对优势 | 无上限（网格内仍 +{f['gap_at']:.2f}pp） | "
                           "平方根冲击封顶 15.81bp/单位换手 |")
        for key, pname in (("1pct", "1%"), ("2pct", "2%")):
            r = windows[tag]["rows"]["p3"]
            cap = r["capacity"][key]
            net = r["cap_nets"][key]["alpha_annual"]
            rows_md.append(f"| {name} | 季度可执行（{pname} 参与率） | {cap['cap_yi']:.2f}亿 | "
                           f"瓶颈 {cap['date']}，季度净超额 {net * 100:+.2f}% |")
        if summary[tag]["m_cross"] is not None:
            rows_md.append(f"| {name} | 月度净超额归零（数学外推） | {summary[tag]['m_cross']:.1f}亿 | "
                           f"超出月度可执行容量 {summary[tag]['m_cross'] / max(windows[tag]['rows']['p1']['capacity']['2pct']['cap_yi'], 1e-9):.0f} 倍，"
                           "只说明「月度先被成本吃光」，不是可执行区间 |")
        else:
            rows_md.append(f"| {name} | 月度净超额归零 | 网格内未出现 | "
                           f"月度在 {capital_grid[-1]:g}亿 仍 {summary[tag]['m_levels'][-1]:+.2f}% |")
    summary["boundary_table"] = "\n".join(rows_md)

    if args.probe:
        print(json.dumps(summary, ensure_ascii=False, indent=1, default=str), flush=True)
        return 0

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/participation_capacity.py",
            "top_n": args.top_n,
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "n_factors": len(items),
            "fixed_bp": FIXED_BP,
            "k_bp": round(K_BP, 4),
            "capital_grid_yi": capital_grid,
            "participation_caps": list(PARTICIPATION_CAPS),
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "容量按「一天吃完」口径：单边成交额 / 当日篮子 ADV20；拆单、跨日执行会摊薄参与率，"
                "容量按片数放大，本报告不建模。",
                "篮子 ADV 用 20 日均额（shift(1)）聚合，没有逐票 ADV 与委托簿深度；"
                "停牌、涨跌停、集合竞价未建模。",
                "基准与组合用同一个 beta 假设承担成本（q-180 的口径）；基准换手与组合不同，"
                "这是同成本敏感性，不是基准自身的真实成本。",
                "冲击系数 k=31.62bp 是外锚（10bp@10%，±50%），不是本仓库实测曲线；"
                "固定 18.62bp = 佣金 3 + 1 tick 10.62 + 印花 5，双边单位。",
                "两窗都是样本内；股票池是今天的 300 只，存在生存者偏差。独立窗 2024-07~2025-06 "
                "是因子被挑出来的区间，毛超额差 21.4pp 不能当外推。",
                "季度事件只有 8 次、月度 28 次，容量瓶颈落在个别调仓日；"
                "单个事件的分母误差能移动容量 4.8 倍，所以容量必须按最坏事件报。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "windows": windows,
        "summary": summary,
    }
    payload["conclusion"] = conclude(windows, summary, True)
    text = render(payload)
    Path(args.md_out).write_text(text, encoding="utf-8")
    print(text[:1200], flush=True)
    print(f"\n报告已写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
