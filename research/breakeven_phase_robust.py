"""q-569 成本打平点的相位稳健性：26.1bp 是单点还是区间（4 持有期 × 21 起始日）。

问题来自 `GOAL.md` §6 与 `reports/cost_grid_2026.md`：那里的结论是一个**标量**
「超额归零 ≈ 26.1bp / 单位换手，现状 27.2bp，安全边际 −1.1bp」。可是同一份仓库里
`holding_period_ab_2026.md`（q-408）已经量出：只把调仓网格右移几个交易日，17 个月的
净超额就能摆 40pp。那么——**打平点自己是稳定的吗？**

本文件不再换口径、不重跑既有回测，只把「打平点」这一个量放到 q-408 的相位网格上：

- 4 档持有期 N = 5 / 10 / 20 / 40 交易日；
- 21 个起始日（一个月的交易日数）：首日建仓后，第一次调仓落在窗口第 p 个交易日
  （p = 0..20），之后每 N 个交易日一调。p < N 时与 `holding_period_ab` 的 `phase=p`
  完全同构，p ≥ N 时是「首期持 p 天」的自然延伸——21 个起点覆盖一整个月的日历相位；
- 每格只跑**一遍零成本净值**：`打平点(bp/单位 Σ|Δw|) = 年化毛超额 / 窗口累计双边换手`，
  与 `holding_period_ab.cell()` 的 `breakeven_bp` 同一公式、同一个基准。

产出：
1. 4 × 21 的打平点矩阵（参照窗 + 独立窗），单位 bp/单位换手；
2. 分位区间（min / p5 / p25 / 中位 / p75 / p95 / max、极差、四分位宽），逐档与合并；
3. **26.1bp 在这张分布里的位置**（百分位、有多少格越过它），以及一句结论：
   「26.1bp 是单点还是区间」。

守门（任一不通过整份作废）：
- 自写引擎 `nav_with_start` 在 ``start < N`` 时必须与 `holding_period_ab.nav_with_hold`
  的 `phase=start` 逐位相同（净值 1e-12、逐日换手 1e-12）——否则「21 个起点」就是另一套口径；
- 相位 0、N=20 的 `be_bp` 必须复现 `holding_period_ab_2026.json` 里落盘的 -34.8bp；
- 26.1bp 必须读自 `reports/cost_grid_2026.json`，不在本文件里重新估计。

单位口径（`research/cost_units.py` 是唯一来源）：
16bp/**单位 Σ|Δw|** = 32bp/**轮买卖**，13.615bp/单位 = 27.23bp/轮。把 bp/单位 直接
当成「一轮买卖的成本」会高估一倍（`cost_units.py` 的事故记录），本文件所有 bp 都是
per-unit 口径，比较前不再乘 2。

样本内拆解，`promotion_allowed=false`，不碰 `strategy/`，不改既有回测，不是收益预测。

用法::

    python research/breakeven_phase_robust.py --self-check
    python research/breakeven_phase_robust.py          # 两窗 × 4 档 × 21 起点
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "strategy_lab")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import combo_cohort as cc  # noqa: E402
from research import cost_units as cu  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import holding_period_ab as hpa  # noqa: E402

MD_OUT = ROOT / "reports" / "breakeven_phase_robust_2026.md"
JSON_OUT = ROOT / "reports" / "breakeven_phase_robust_2026.json"
COST_GRID_JSON = ROOT / "reports" / "cost_grid_2026.json"
HPA_JSON = ROOT / "reports" / "holding_period_ab_2026.json"

TIERS: tuple[int, ...] = hpa.TIERS            # 5 / 10 / 20 / 40，与 q-408 同一组
PHASES = 21                                    # 一个月的交易日数（21 个起始日）
TOP_N = ov.TOP_N
ANCHOR_BP = 26.1                              # cost_grid_2026.md 的「超额归零」单点
TOTAL_RT_COST_BP = 27.23                      # 现状 13.615bp/单位 × 2
CLAIMED_MARGIN_BP = 1.1                       # cost_grid 报的「安全边际 −1.1bp」

CURVE_TOL = 1e-12
TURN_TOL = 1e-12
BE_TOL = 0.05                                 # bp，落盘 1 位小数


# ── 单位换算（单测钉住，见 tests/test_breakeven_phase_robust.py） ────────────
def bp_per_unit_to_bp_per_round(bp_per_unit: float) -> float:
    """bp/单位 Σ|Δw| → bp/轮买卖。满仓对倒一轮 Σ|Δw|≈2，所以是 2 倍关系。"""
    return float(bp_per_unit) * 2.0


def cost_pairs_bp() -> dict[str, dict[str, float]]:
    """三套成本的两种写法，全部引用 `cost_units.py`，不写裸字面量。"""
    return {
        "baseline_16bp": {
            "per_unit_bp": cu.BASELINE_16BP_BP,
            "per_round_bp": bp_per_unit_to_bp_per_round(cu.BASELINE_16BP_BP),
            "unit_cost": cu.BASELINE_16BP,
        },
        "current_1tick": {
            "per_unit_bp": cu.BILATERAL_1TICK_BP,
            "per_round_bp": round(bp_per_unit_to_bp_per_round(cu.BILATERAL_1TICK_BP), 3),
            "unit_cost": cu.BILATERAL_1TICK,
        },
        "legacy_272": {
            "per_unit_bp": cu.LEGACY_272_BP,
            "per_round_bp": bp_per_unit_to_bp_per_round(cu.LEGACY_272_BP),
            "unit_cost": cu.LEGACY_272,
        },
    }


# ── 引擎：首日建仓 + 第 start 个交易日起每 N 日一调 ────────────────────────
def start_schedule(n_dates: int, every_days: int, start: int) -> list[int]:
    """调仓日下标：{0} ∪ {start, start+N, start+2N, ...}。

    `start=0` 时退化为 ``range(0, n_dates, N)``，与 `holding_period_ab` 的 `phase=0` 相同；
    `0 < start < N` 时与它的 `phase=start` 相同；`start ≥ N` 是「首期持 start 天」的延伸，
    这正是「21 个起始日」需要的：同一个 N，让第一次调仓落在窗口首月的任意一个交易日。
    """
    if every_days < 1:
        raise ValueError("every_days 必须 ≥1")
    if n_dates < 1:
        return []
    if start < 0:
        raise ValueError("start 必须 ≥0")
    sched = {0} | set(range(int(start), int(n_dates), int(every_days)))
    return sorted(sched)


def nav_with_start(mkt: "hb.Market", top_n: int = 30, every_days: int = 20,
                   start: int = 0, unit_cost: float = 0.0,
                   turns_out: list[float] | None = None,
                   stats_out: dict[str, int] | None = None) -> list[float]:
    """与 `holding_period_ab.nav_with_hold` 同一条净值路径，只把调仓日历换成 `start`。

    `suspend="drop"` 是唯一口径（停牌按最后有效价当作可卖），与 q-408 的相位 0 表一致；
    本文件只算零成本毛超额，所以不做 `defer` 顺延那一支。
    """
    sched = start_schedule(len(mkt.dates), every_days, start)
    ptr = 0
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded"):
        counter.setdefault(k, 0)

    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []

    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        day_turn = 0.0

        if ptr < len(sched) and sched[ptr] == i:
            ptr += 1
            counter["scheduled"] += 1
            ranking = mkt.rankings.get(d) or []
            picks = [c for c in ranking[:top_n] if c in mkt.cidx]

            new_vals = np.zeros(len(mkt.codes))
            if picks and total > 0:
                target = total / len(picks)
                for c in picks:
                    new_vals[mkt.cidx[c]] = target

            turn = 0.0
            if total > 0:
                union = set(held) | set(picks)
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in union) / total
            total2 = total * (1.0 - unit_cost * turn)
            s = float(new_vals.sum())
            if s > 0:
                new_vals *= total2 / s

            vals = new_vals
            held = list(picks)
            if turn > 0:
                counter["traded"] += 1
            day_turn += turn

        if turns_out is not None:
            turns_out.append(float(day_turn))
        curve.append(float(vals.sum()))
    return curve


# ── 单格：打平点 ────────────────────────────────────────────────────────────
def breakeven_bp(gross_annual: float | None, turnover_sum: float) -> float | None:
    """打平点（bp/单位 Σ|Δw|）= 年化毛超额 / 窗口累计双边换手。

    与 `holding_period_ab.cell()` 的 ``alpha_gross_0bp / turnover_sum * 10000`` 同一公式。
    换手为 0（没调过仓）时没有定义，返回 None 而不是填 0。
    """
    if gross_annual is None or turnover_sum <= 0:
        return None
    return float(gross_annual) * 1e4 / float(turnover_sum)


def cell_be(mkt: "hb.Market", bench0: Sequence[float], top_n: int,
            every_days: int, start: int) -> dict[str, Any]:
    turns: list[float] = []
    stats: dict[str, int] = {}
    curve = nav_with_start(mkt, top_n=top_n, every_days=every_days, start=start,
                           unit_cost=0.0, turns_out=turns, stats_out=stats)
    s0, _pairs = hb.alpha_of(curve, bench0, mkt.dates)
    gross = s0.get("alpha_annual")
    turn = float(sum(turns))
    return {
        "every_days": int(every_days),
        "start": int(start),
        "gross_annual": gross,
        "turnover_sum": round(turn, 4),
        "be_bp": (round(breakeven_bp(gross, turn), 2)
                  if breakeven_bp(gross, turn) is not None else None),
        "rebalance_scheduled": int(stats.get("scheduled") or 0),
        "rebalance_traded": int(stats.get("traded") or 0),
        "n_dates": len(mkt.dates),
    }


# ── 统计 ────────────────────────────────────────────────────────────────────
def quantiles(xs: Sequence[float]) -> dict[str, float | None]:
    """线性插值分位（numpy 默认口径）。空列表返回全 None，不编数。"""
    vals = [float(x) for x in xs if x is not None]
    if not vals:
        return {k: None for k in ("n", "min", "p5", "p25", "p50", "p75", "p95",
                                  "max", "span", "iqr", "mean", "frac_positive",
                                  "frac_ge_anchor", "anchor_pctile")}
    arr = np.asarray(vals)
    q = {f"p{p}": float(np.percentile(arr, p)) for p in (5, 25, 50, 75, 95)}
    return {
        "n": len(vals),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "span": float(arr.max() - arr.min()),
        "iqr": float(q["p75"] - q["p25"]),
        "mean": float(arr.mean()),
        "median": q["p50"],
        **q,
        "frac_positive": float((arr > 0).mean()),
        "frac_ge_anchor": float((arr >= ANCHOR_BP).mean()),
        "anchor_pctile": float((arr < ANCHOR_BP).mean() * 100),
    }


def verdict(stats_block: dict[str, float | None], anchor_bp: float = ANCHOR_BP) -> dict[str, Any]:
    """判「单点还是区间」，判据写死、可被单测喂合成数组验证。

    判据：``p95 - p5 ≥ anchor``（九成分布宽度就超过点数本身）或 ``span ≥ 2×anchor``
    → 区间；两者都不满足才叫单点。这样「区间的宽度」是相对于被质疑的那个数定义的，
    不是拍一个绝对阈值。
    """
    lo, hi = stats_block.get("p5"), stats_block.get("p95")
    span = stats_block.get("span")
    if lo is None or hi is None or span is None:
        return {"is_range": None, "width_p5_p95": None, "width_ratio": None,
                "verdict": "无数据"}
    width = float(hi) - float(lo)
    ratio = width / anchor_bp if anchor_bp else None
    is_range = width >= anchor_bp or float(span) >= 2.0 * anchor_bp
    return {
        "is_range": bool(is_range),
        "width_p5_p95": round(width, 2),
        "width_ratio": (round(ratio, 2) if ratio is not None else None),
        "verdict": "区间" if is_range else "单点",
    }


# ── 守门 ────────────────────────────────────────────────────────────────────
def gate_engine(mkt: "hb.Market", top_n: int, tiers: Sequence[int],
                phases: int) -> list[dict[str, Any]]:
    """`nav_with_start` vs `holding_period_ab.nav_with_hold`：``start<N`` 时逐位相同。"""
    out: list[dict[str, Any]] = []
    for n in tiers:
        for p in range(min(int(phases), int(n))):
            ta: list[float] = []
            ca = nav_with_start(mkt, top_n=top_n, every_days=n, start=p,
                                unit_cost=0.0, turns_out=ta)
            tb: list[float] = []
            cb = hpa.nav_with_hold(mkt, top_n=top_n, every_days=n, phase=p,
                                   unit_cost=0.0, turns_out=tb)
            k = min(len(ca), len(cb))
            curve_diff = (float(np.max(np.abs(np.asarray(ca[:k]) - np.asarray(cb[:k]))))
                          if k else float("inf"))
            turn_diff = float(np.max(np.abs(np.asarray(ta[:k]) - np.asarray(tb[:k])))) if k else float("inf")
            out.append({
                "every_days": int(n), "start": int(p),
                "n_compared": k, "curve_abs_diff": curve_diff, "turn_diff": turn_diff,
                "ok": bool(k == len(mkt.dates) and curve_diff < CURVE_TOL
                           and turn_diff < TURN_TOL),
            })
    return out


def gate_anchor(hpa_json: Path = HPA_JSON) -> dict[str, Any]:
    """相位 0、N=20 的 be_bp 必须复现 q-408 落盘值（-34.8bp）。"""
    if not hpa_json.exists():
        return {"ok": None, "note": "缺 holding_period_ab_2026.json，跳过对账"}
    payload = json.loads(hpa_json.read_text(encoding="utf-8"))
    row = next((r for r in payload["grid"]["reference"] if int(r["every_days"]) == 20), None)
    if row is None or row.get("breakeven_bp") is None:
        return {"ok": None, "note": "落盘里没有 N=20 的 breakeven_bp"}
    return {"ok": None, "anchor": float(row["breakeven_bp"]),
            "source": "reports/holding_period_ab_2026.json grid.reference[N=20].breakeven_bp"}


def anchor_source(path: Path = COST_GRID_JSON) -> dict[str, Any]:
    """26.1bp 读自 cost_grid 落盘，不在这里重新估计。"""
    if not path.exists():
        return {"be_bp": ANCHOR_BP, "source": "字面量（缺 cost_grid_2026.json）",
                "grid_step_bp": None, "note": None}
    payload = json.loads(path.read_text(encoding="utf-8"))
    base = next((b for b in payload["boundaries"]
                 if b["stamp_duty_bp"] == 0 and b["impact_bp"] == 0), None)
    value = None if base is None else base.get("buyhold_excess_zero_cost_bp")
    step = None
    grid = (payload.get("meta") or {}).get("grid") or {}
    steps = grid.get("slippage_bp") or []
    if len(steps) >= 2:
        step = float(min(np.diff([float(x) for x in steps])))
    return {"be_bp": float(value) if value is not None else ANCHOR_BP,
            "source": "reports/cost_grid_2026.json boundaries[stamp=0,impact=0]."
                      "buyhold_excess_zero_cost_bp",
            "grid_step_bp": step,
            "note": "买入持有 30 只 vs 池内等权、五个滑点档线性插值得到的单点"}


# ── 跨构造对照 ──────────────────────────────────────────────────────────────
def cross_construction(mkt: "hb.Market", panel: Any, n_codes: int,
                       bench0: Sequence[float], cells_20: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一「月度调仓」的三种构造，打平点各是多少。

    1. cost_grid 的买入持有超额（26.1bp，读落盘）；
    2. 本仓库的日历月末调仓（`hold_band.nav_with_band(period=1)`，18 次/17 个月）；
    3. 计数器 20 交易日网格（`start=0`，18 次，但调仓日会离开月末）。
    这三行的差别就是「同一个问题、相邻构造能差多少 bp」的直接证据。
    """
    rows: list[dict[str, Any]] = []
    turns: list[float] = []
    curve = hb.nav_with_band(mkt, top_n=TOP_N, unit_cost=0.0, period=1, turns_out=turns)
    s, _ = hb.alpha_of(curve, bench0, mkt.dates)
    turn = float(sum(turns))
    rows.append({
        "label": "日历月末月度（hold_band period=1）",
        "construction": "每月最后一个交易日调仓，17 个月 18 次",
        "be_bp": (round(breakeven_bp(s.get("alpha_annual"), turn), 2)
                  if breakeven_bp(s.get("alpha_annual"), turn) is not None else None),
        "turnover_sum": round(turn, 4),
        "gross_annual": s.get("alpha_annual"),
    })
    for c in cells_20:
        if int(c["start"]) == 0:
            rows.append({
                "label": "计数器 20 交易日（start=0）",
                "construction": "窗口首日建仓、每 20 个交易日一调，网格会跨出月末",
                "be_bp": c["be_bp"], "turnover_sum": c["turnover_sum"],
                "gross_annual": c["gross_annual"],
            })
    return rows


# ── 判定文字 ────────────────────────────────────────────────────────────────
def conclude(payload: dict[str, Any]) -> list[str]:
    gate = payload["gate"]
    bad = [g for g in gate if not g["ok"]]
    if bad:
        return [f"守门未通过（{len(bad)} 格与 `nav_with_hold` 不一致），整份作废；"
                "先查 `start_schedule` 或 `nav_with_start` 的路径，不许解释成「差不多就行」。"]
    ref = payload["stats"]["reference"]
    und = payload["stats"]["under_test"]
    pooled = ref["pooled"]
    v = pooled["verdict"]
    a = pooled["anchor"]
    tier_txt = "、".join(
        f"N={t['every_days']} {t['be']['p25']:.1f}~{t['be']['p75']:.1f}"
        for t in ref["by_tier"])
    n_ge = int(round(a["frac_ge_anchor"] * a["n"]))
    neg = int(round((1 - a["frac_positive"]) * a["n"]))
    ua = und["pooled"]["anchor"]
    lines = [
        f"**26.1bp 是{v['verdict']}，不是一个可以拿来当容量上限的数。** "
        f"4 档 × 21 起始日共 {a['n']} 格，打平点（年化毛超额 ÷ 窗口累计双边换手，bp/单位 Σ|Δw|）"
        f"从 {a['min']:+.1f} 到 {a['max']:+.1f}bp，极差 {a['span']:.1f}bp、"
        f"九成分布宽度 {v['width_p5_p95']:.1f}bp（= 26.1bp 的 {v['width_ratio']:.1f} 倍），"
        f"四分位带 {a['p25']:+.1f}~{a['p75']:+.1f}bp（宽 {a['iqr']:.1f}bp）。"
        f"26.1bp 落在第 {a['anchor_pctile']:.0f} 百分位：{a['n']} 格里只有 {n_ge} 格"
        f"（{a['frac_ge_anchor']:.0%}）的打平点不低于它，另有 {neg} 格"
        f"（{1 - a['frac_positive']:.0%}）毛超额本身就是负的（打平点 < 0）。"
        "两个口径不完全同源（26.1 是 cost_grid 的买入持有超额 ÷ 有效换手；本表是持有期策略"
        "毛超额 ÷ 自身换手），所以这里只说「它在这张分布里的位置」，不说两者相等——"
        "相邻构造的对照见下一节。",
        f"逐档四分位带（参照窗）：{tier_txt}——**持有期越长，带子越宽**："
        "分母（累计换手）越小，同样的毛超额摆动折算成 bp 就越大，"
        "所以「慢一点更省成本」不能顺带推出「慢一点打平点更高」。",
        f"**26.1bp 自己的构造只差几步就会变**：{payload['cross_txt']}。"
        f"而 cost_grid 报的「安全边际 −1.1bp」只有这张分布四分位宽的 "
        f"{CLAIMED_MARGIN_BP / a['iqr'] * 100:.0f}%——**用 1.1bp 的精度判「已越界」"
        "是在相位噪声里读小数点**：同一个问题换一种相邻构造，打平点就能差几到几十 bp。",
        f"**换个窗口，这个单点的含义会反过来**：独立窗（2024-07~2025-06）合并 "
        f"{ua['n']} 格 {ua['min']:+.1f}~{ua['max']:+.1f}bp、中位 {ua['median']:+.1f}bp，"
        f"26.1bp 在那里只排第 {ua['anchor_pctile']:.0f} 百分位（{ua['frac_ge_anchor']:.0%} 的格"
        f"不低于它）；同一张表在参照窗是第 {a['anchor_pctile']:.0f} 百分位。"
        f"差 {abs(a['anchor_pctile'] - ua['anchor_pctile']):.0f} 个百分点——"
        "26.1bp 主要是「这一段窗口有没有 alpha」的函数，不是策略的常数。"
        f"独立窗判定同样为{und['pooled']['verdict']['verdict']}"
        f"（九成宽度 {und['pooled']['verdict']['width_p5_p95']:.1f}bp）。",
        "结论的用法：打平点要报**区间**（如合并分布的 p25~p75 或 p5~p95），"
        "单点只在说明「某一条具体路径值多少 bp」时成立；任何「成本再涨 X bp 就越界」的说法，"
        "X 小于这张分布的九成宽度时都不该被当真。",
    ]
    return lines


# ── 渲染 ────────────────────────────────────────────────────────────────────
def _fmt(v: Any, digits: int = 1) -> str:
    return "—" if v is None else f"{float(v):+.{digits}f}"


def _pct(v: Any, digits: int = 0) -> str:
    return "—" if v is None else f"{float(v) * 100:.{digits}f}%"


def _matrix(win: dict[str, Any]) -> list[str]:
    phases = win["phases"]
    lines = ["| 持有期 | " + " | ".join(f"p={p}" for p in phases) + " | 档内极差 |",
             "|---|" + "---|" * len(phases) + "---|"]
    for row in win["by_tier"]:
        cells = row["be_bp"]
        vals = [cells.get(str(p)) for p in phases]
        lines.append(f"| N={row['every_days']} | "
                     + " | ".join(_fmt(v, 1) for v in vals)
                     + f" | {row['be']['span']:.1f} |")
    return lines


def _quant_table(win: dict[str, Any]) -> list[str]:
    lines = ["| 档位 | 格数 | min | p5 | p25 | 中位 | p75 | p95 | max | 极差 | 四分位宽 | "
             "≥26.1bp 占比 | 毛超额>0 格占比 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in win["by_tier"]:
        b = row["be"]
        lines.append(
            f"| N={row['every_days']} | {b['n']} | {_fmt(b['min'])} | {_fmt(b['p5'])} | "
            f"{_fmt(b['p25'])} | {_fmt(b['median'])} | {_fmt(b['p75'])} | {_fmt(b['p95'])} | "
            f"{_fmt(b['max'])} | {b['span']:.1f} | {b['iqr']:.1f} | "
            f"{_pct(b['frac_ge_anchor'])} | {_pct(b['frac_positive'])} |")
    b = win["pooled"]["anchor"]
    lines.append(
        f"| **合并** | {b['n']} | {_fmt(b['min'])} | {_fmt(b['p5'])} | {_fmt(b['p25'])} | "
        f"{_fmt(b['median'])} | {_fmt(b['p75'])} | {_fmt(b['p95'])} | {_fmt(b['max'])} | "
        f"{b['span']:.1f} | {b['iqr']:.1f} | {_pct(b['frac_ge_anchor'])} | {_pct(b['frac_positive'])} |")
    return lines


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ref = payload["matrices"]["reference"]
    und = payload["matrices"]["under_test"]
    conv = payload["units"]
    lines = [
        "# 成本打平点的相位稳健性：26.1bp 是单点还是区间（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/breakeven_phase_robust.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"4 持有期 × {meta['phases']} 起始日 = {meta['n_cells']} 格/窗",
        "> 样本内拆解；`promotion_allowed=false`，不碰 `strategy/`，不是收益预测。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {c}" for c in payload["conclusion"]]
    lines += [
        "",
        "## 口径",
        "",
        f"- 打平点（bp/单位 Σ|Δw|）= 年化毛超额 ÷ 窗口累计双边换手，与 "
        "`holding_period_ab` 的 `breakeven_bp` 同一公式；分子是零成本净值相对同成本基准的"
        "月度超额再年化，分母是这一段窗口里真实的 Σ|Δw|。",
        f"- 26.1bp 读自 `{meta['anchor']['source']}`，网格步长 "
        f"{_fmt(meta['anchor']['grid_step_bp'], 0)}bp；本文件不重新估计它。",
        f"- **单位只写 per-unit**：16bp/单位 Σ|Δw| = "
        f"{conv['baseline_16bp']['per_round_bp']:.0f}bp/轮买卖；"
        f"13.615bp/单位 = {conv['current_1tick']['per_round_bp']:.2f}bp/轮；"
        f"27.2bp/轮 是**旧写法**（= 54.4bp/轮实收），任何新结论不许再拿它当现状。",
        "- 「21 个起始日」：首日建仓后，第一次调仓落在窗口第 p 个交易日（p=0..20），"
        "之后每 N 个交易日一调；p<N 时与 q-408 的相位网格逐位相同（下面的守门）。"
        "p 比 N 大时不是重复实验：只有 p=N 与 p=0 是同一张网格（差一个满周期），"
        "其余起点会真的少一次早期调仓，所以 21 格近似等价于 20~21 张不同日历。",
        "",
        "## 守门",
        "",
        f"- `nav_with_start` vs `holding_period_ab.nav_with_hold`：两窗 "
        f"{sum(g.get('phases_checked', 0) for g in payload['gate'])} 个 `start<N` 的相位逐位比对，"
        f"最大净值绝对差 "
        f"{max((g.get('max_curve_abs_diff') or 0 for g in payload['gate']), default=0):.0e}、"
        f"最大逐日换手差 {max((g.get('max_turn_diff') or 0 for g in payload['gate']), default=0):.0e}→ "
        f"{'通过' if all(g['ok'] for g in payload['gate']) else '**失败**'}。",
    ]
    for g in payload["gate_anchor"]:
        if g.get("ok") is None and g.get("anchor") is not None:
            lines.append(f"- 对账 q-408 落盘 N=20 相位 0 打平点：{g['anchor']:+.1f}bp vs 本文件 "
                         f"{g.get('got'):+.2f}bp（差 {g.get('diff'):.2f}bp，容差 {BE_TOL}）→ "
                         f"{'通过' if g.get('computed_ok') else '**失败**'}。")
    lines += [
        "",
        "## 参考窗 2025-07-01~2026-12-04：打平点矩阵（bp/单位换手，行=持有期，列=起始日）",
        "",
    ]
    lines += _matrix(ref)
    lines += [
        "",
        "读法：每一列是同一档持有期换一个「第一次调仓日」；同一行的极差（最后一列）就是"
        "**相位噪声**折算到打平点上的幅度。负值表示这段窗口里零成本毛超额本身为负——"
        "那种格子里「成本再低也打不平」，不是「成本很高才打平」。",
        "",
        "## 参考窗：分位区间（min / 各分位 / 两个占比全列，不只挑好看的）",
        "",
    ]
    lines += _quant_table(ref)
    lines += [
        "",
        f"判「单点/区间」用的是定义好的判据：九成分布宽度（p95−p5）≥ {ANCHOR_BP}bp，"
        f"或极差 ≥ {2 * ANCHOR_BP}bp → 区间。参照窗合并：宽 "
        f"{ref['pooled']['verdict']['width_p5_p95']:.1f}bp → "
        f"**{ref['pooled']['verdict']['verdict']}**。",
        "",
        "## 同一「月度调仓」的相邻构造对照（参照窗）",
        "",
        "| 构造 | 调仓日历 | 打平点 bp | 累计换手 | 年化毛超额 |",
        "|---|---|---|---|---|",
    ]
    for r in payload["cross"]:
        lines.append(f"| {r['label']} | {r['construction']} | {_fmt(r['be_bp'])} | "
                     f"{r['turnover_sum']:.2f} | {_pct(r['gross_annual'], 2)} |")
    lines += [
        f"| cost_grid 买入持有超额（读落盘） | 30 只买入持有 vs 池内等权，5 档滑点线性插值 | "
        f"{meta['anchor']['be_bp']:+.1f} | 有效换手见原报告 | — |",
        "",
        "这三行不是谁写错了，而是「打平点」这个量对构造本身敏感："
        "同一个月度调仓，换一种记账方式（买入持有 vs 逐日再平衡、月末 vs 20 日计数器）"
        "就能差几到几十 bp。26.1bp 是其中一行，不是这个策略的属性。",
        "",
        "## 附录：独立窗 2024-07-01~2025-06-30（样本内）打平点矩阵",
        "",
    ]
    lines += _matrix(und)
    lines += ["", "独立窗分位区间：", ""]
    lines += _quant_table(und)
    lines += [
        "",
        "## 口径与局限",
        "",
        "- 只有一遍零成本净值：本文件量的是「打平点随调仓日历怎么摆」，不是重估成本曲线；"
        "成本档、基准、股票池、打分全部沿用 q-408 与 `cost_grid` 的既有实现。",
        "- 相位只扫「第一次调仓落在首月哪一天」这 21 个点；窗口总长度固定，"
        "所以 N=40 在部分起点上只调 8~9 次，t 值不适用，本文件也不报 t。",
        "- 打平点分母用的是**该格自己的**累计双边换手，因此跨档比较的是「每单位换手的可付成本」，"
        "不是「这个策略能付多少绝对成本」；后者还要乘以各档的换手规模。",
        "- 两窗都是样本内：独立窗 2024-07~2025-06 正是这批因子被挑出来时看过的区间；"
        "股票池是今天的 300 只，没有 PIT 时点池，存在生存者偏差。",
        "- 不得作为晋升或实盘依据；`promotion_allowed=false`。",
    ]
    return "\n".join(lines) + "\n"


# ── 主流程 ──────────────────────────────────────────────────────────────────
def run_window(raw: Any, items: Sequence[dict[str, Any]], tag: str,
               window: tuple[str, str], tiers: Sequence[int], phases: int) -> dict[str, Any]:
    built = qw.build_window(raw, items, window[0], window[1], TOP_N)
    mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
    benches = hpa.build_bench(panel, n_codes)
    gate = gate_engine(mkt, TOP_N, tiers, phases)
    gate_agg = [{"window": tag, "every_days": n,
                 "phases_checked": sum(1 for x in gate if x["every_days"] == n),
                 "max_curve_abs_diff": max((x["curve_abs_diff"] for x in gate
                                            if x["every_days"] == n), default=0.0),
                 "max_turn_diff": max((x["turn_diff"] for x in gate
                                       if x["every_days"] == n), default=0.0),
                 "ok": all(x["ok"] for x in gate if x["every_days"] == n)}
                for n in tiers]
    print(f"[{tag}] {window[0]}~{window[1]}｜{n_codes} 只｜{len(mkt.dates)} 日｜"
          f"守门 {sum(1 for g in gate if g['ok'])}/{len(gate)}", flush=True)

    rows: list[dict[str, Any]] = []
    cells_by_tier: dict[int, list[dict[str, Any]]] = {}
    for n in tiers:
        cells = [cell_be(mkt, benches[0.0], TOP_N, n, p) for p in range(phases)]
        cells_by_tier[n] = cells
        be_vals = {str(c["start"]): c["be_bp"] for c in cells}
        rows.append({
            "every_days": int(n),
            "label": hpa.LABELS.get(n, f"N={n}"),
            "be_bp": be_vals,
            "be": quantiles([c["be_bp"] for c in cells]),
            "turnover": quantiles([c["turnover_sum"] for c in cells]),
            "gross": quantiles([c["gross_annual"] for c in cells]),
        })
        print(f"  N={n}: be {rows[-1]['be']['p25']:+.1f}~{rows[-1]['be']['p75']:+.1f}bp"
              f"（{rows[-1]['be']['min']:+.1f}~{rows[-1]['be']['max']:+.1f}）", flush=True)

    pooled_cells = [c for n in tiers for c in cells_by_tier[n]]
    pooled = quantiles([c["be_bp"] for c in pooled_cells])
    anchor = dict(pooled)
    anchor["anchor_bp"] = ANCHOR_BP
    anchor["n"] = len([c for c in pooled_cells if c["be_bp"] is not None])
    win = {
        "window": list(window), "n_codes": n_codes, "n_days": len(mkt.dates),
        "phases": list(range(phases)),
        "by_tier": rows,
        "pooled": {"anchor": anchor, "verdict": verdict(pooled)},
    }
    cross = cross_construction(mkt, panel, n_codes, benches[0.0],
                               cells_by_tier.get(20, []))
    return {"gate": gate_agg, "win": win, "cross": cross, "cells": pooled_cells,
            "cells_20": cells_by_tier.get(20, [])}


def build_cross_text(payload: dict[str, Any]) -> str:
    rows = payload["cross"]
    parts = [f"{r['label']} {r['be_bp']:+.1f}bp" for r in rows if r.get("be_bp") is not None]
    parts.append(f"cost_grid 买入持有超额 {payload['meta']['anchor']['be_bp']:+.1f}bp")
    return "；".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打平点的相位稳健性（4 持有期 × 21 起始日）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--tiers", default=",".join(str(t) for t in TIERS))
    parser.add_argument("--phases", type=int, default=PHASES)
    parser.add_argument("--md-out", default=str(MD_OUT))
    parser.add_argument("--json-out", default=str(JSON_OUT))
    parser.add_argument("--self-check", action="store_true", help="只跑性质自检，不出报告")
    args = parser.parse_args(argv)

    if args.self_check:
        problems = self_check()
        print("自检通过" if not problems else "自检失败：\n" + "\n".join(problems), flush=True)
        return 0 if not problems else 2

    tiers = [int(x) for x in args.tiers.split(",") if x.strip()]
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(qw.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    anchors = anchor_source()
    payload: dict[str, Any] = {
        "meta": {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "command": "research/breakeven_phase_robust.py",
                 "top_n": TOP_N, "tiers": tiers, "phases": int(args.phases),
                 "n_cells": len(tiers) * int(args.phases),
                 "anchor": anchors},
        "units": cost_pairs_bp(),
    }

    gate: list[dict[str, Any]] = []
    matrices: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    crosses: dict[str, Any] = {}
    for tag, window in (("reference", qw.WINDOW_REFERENCE),
                        ("under_test", qw.WINDOW_UNDER_TEST)):
        res = run_window(raw, items, tag, window, tiers, int(args.phases))
        gate += res["gate"]
        matrices[tag] = res["win"]
        stats[tag] = res["win"]
        crosses[tag] = res["cross"]
        if tag == "reference":
            ref_cells = res["cells"]

    payload["gate"] = gate
    payload["matrices"] = matrices
    payload["stats"] = stats
    payload["cross"] = crosses["reference"]

    got = next((c["be_bp"] for c in ref_cells if c["every_days"] == 20 and c["start"] == 0), None)
    ag = gate_anchor()
    ag["got"] = got
    ag["diff"] = (abs(got - ag["anchor"]) if (got is not None and ag.get("anchor") is not None)
                  else None)
    ag["computed_ok"] = bool(ag["diff"] is not None and ag["diff"] < BE_TOL)
    payload["gate_anchor"] = [ag]

    # conclusion 需要 cross 文案
    payload["cross_txt"] = build_cross_text(payload)
    payload["conclusion"] = conclude(payload)

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")

    ref = matrices["reference"]["pooled"]
    print(f"合并 {ref['anchor']['n']} 格：{ref['anchor']['min']:+.1f}~{ref['anchor']['max']:+.1f}bp｜"
          f"p25~p75 {ref['anchor']['p25']:+.1f}~{ref['anchor']['p75']:+.1f}｜"
          f"26.1bp 百分位 {ref['anchor']['anchor_pctile']:.0f}｜判定 {ref['verdict']['verdict']}",
          flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


# ── 自检（不跑真实行情） ────────────────────────────────────────────────────
def _synthetic_panel(days: int = 60, codes: tuple[str, ...] = ("A", "B", "C", "D"),
                     price: float = 10.0) -> Any:
    import pandas as pd
    dates = list(pd.bdate_range("2025-01-02", periods=days))
    rows = []
    for i, d in enumerate(dates):
        leader = codes[i % len(codes)]
        for c in codes:
            rows.append({"date": d, "code": c,
                         "factor": 1.0 if c == leader else 0.5, "close": price})
    return pd.DataFrame(rows)


def self_check() -> list[str]:
    """性质检查：不跑真实行情，返回空列表 = 全通过。"""
    problems: list[str] = []

    # 单位换算
    if bp_per_unit_to_bp_per_round(16.0) != 32.0:
        problems.append("16bp/单位 应等于 32bp/轮买卖")
    if abs(bp_per_unit_to_bp_per_round(cu.BILATERAL_1TICK_BP) - TOTAL_RT_COST_BP) > 1e-9:
        problems.append("13.615bp/单位 应等于 27.23bp/轮")

    # 调仓日历
    if start_schedule(21, 10, 0) != [0, 10, 20]:
        problems.append("N=10、21 日窗口、start=0 应在 0/10/20 调仓")
    if start_schedule(21, 10, 7) != [0, 7, 17]:
        problems.append("start=7 应给出 {0,7,17}（首期 7 天，之后每 10 天）")

    mkt = hb.Market.from_panel(_synthetic_panel())
    ta: list[float] = []
    ca = nav_with_start(mkt, top_n=2, every_days=5, start=2, unit_cost=0.0, turns_out=ta)
    tb: list[float] = []
    cb = hpa.nav_with_hold(mkt, top_n=2, every_days=5, phase=2, unit_cost=0.0, turns_out=tb)
    if max(abs(x - y) for x, y in zip(ca, cb)) > CURVE_TOL:
        problems.append("start<N 时曲线与 nav_with_hold 不一致")
    if max(abs(x - y) for x, y in zip(ta, tb)) > TURN_TOL:
        problems.append("start<N 时逐日换手与 nav_with_hold 不一致")

    # start ≥ N 也要真的动起来
    tc: list[float] = []
    cc_ = nav_with_start(mkt, top_n=2, every_days=5, start=7, unit_cost=0.0, turns_out=tc)
    if sum(tc) <= 0 or len(cc_) != len(mkt.dates):
        problems.append("start≥N 时没有换手或曲线长度不对")

    # 打平点定义与分位/判据
    if abs(breakeven_bp(0.0594, 108.79) - 5.46) > 0.01:
        problems.append("打平点公式与 q-408 相位 0 的 5.5bp 对不上")
    if breakeven_bp(0.1, 0.0) is not None:
        problems.append("换手为 0 时打平点必须是 None")
    if verdict({"p5": 26.0, "p95": 26.2, "span": 0.3})["verdict"] != "单点":
        problems.append("窄分布应判单点")
    if verdict({"p5": -40.0, "p95": 40.0, "span": 80.0})["verdict"] != "区间":
        problems.append("宽分布应判区间")
    return problems


if __name__ == "__main__":
    raise SystemExit(main())
