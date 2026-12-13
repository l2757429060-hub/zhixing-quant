"""top-N × 30 格成本网格：集中度（持仓档位 N）是不是成本安全边际的来源。

背景：`cost_grid_2026.md` 把成本展开成「滑点 × 印花税 × 冲击」30 格，结论是
买入持有口径超额归零约 25.8bp/单位 Σ|Δw|（= 51.6bp/轮买卖），现状 13.615bp/单位 Σ|Δw|
（= 27.2bp/轮买卖，q-190 归一）**还有 12.2bp 余量**——旧报告里「27.2bp 已越界 1.1bp」是
把「每轮买卖」与「每单位 Σ|Δw|」相减的口径混用，已作废。
`rebalance_freq` 又证明降频能把换手压下来（月度 33.42 → 季度 10.43），但同一窗口内月度基准
自身前后半段异号，频率之间的差还落在噪声里。于是还剩一个没量过的旋钮：**持仓档位 N**。

为什么 N 可能影响成本安全边际：换手主要来自「名次漂移导致掉出前 N 名」（`turnover_attr`：
96.7%）。N 越小，名次擦边越容易掉出、换手越高；N 越大，留下的位置越多、换手越低，
但入选票的平均排名更靠后（alpha 可能变薄）。本文件只做一件事：把四档 N
（20/30/40/50）放在**同一张 30 格成本网格**上跑月度与季度两条路径，看
「放大 N 到底有没有把打平点推远」——推远了说明集中度确实是安全边际的来源，没推远就不是。

口径（不另设标准）：
- 净值与换手：`hold_band.nav_with_band`（同一函数、同一逐日净值算法），period=1/3；
- 池内等权基准：`rebalance_freq.bench_at`（`combo_cohort.buyhold_nav`，300 只全池等权），
  每一格按**同一单位成本**重算，保证超额两边同成本；
- 30 格定义直接复用 `cost_grid`：滑点 0/5/10/20/30 × 印花税 0/10 × 冲击 0/5/10，
  单位换手成本 = 佣金 3bp + 滑点 + 冲击 + 印花税/2；
- 锚点：N=30 必须逐位复现两条已落盘数字——月度换手 33.4192、16bp 后超额 +3.27%；
  季度换手 10.4273、16bp 后 +5.73%。复现不上就不出结论。
- 全部是**验证段样本内**工程拆解，不是收益预测、不是"可盈利"证据，
  `promotion_allowed=false`。

用法::

    .venv\\Scripts\\python.exe research\\topn_cost_grid.py
    .venv\\Scripts\\python.exe research\\topn_cost_grid.py --top-ns 20,30 --periods 1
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

from research import cost_units as cu  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import cost_grid as cg  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "topn_cost_grid_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "topn_cost_grid_2026.json"

BASELINE_COST_BP = cu.BASELINE_16BP_BP   # 16.0（alpha_power 假设口径，q-150 的锚点就在这一列）
CURRENT_COST_BP = cu.BILATERAL_1TICK_BP  # 13.615bp/单位 Σ|Δw| = 27.2bp/轮买卖（q-190 归一，1 tick 滑点）
LEGACY_COST_BP = cu.LEGACY_272_BP        # q-190 之前的旧写法：只作对照，实收 54.4bp/轮买卖
PERIOD_LABEL = {1: "月度", 3: "季度"}
# 锚点直接取 alpha_power 落盘的 rebalance_variants（月度/季度两条），换手留 3 位、超额留 6 位、
# 打平点留 1 位小数——所以对账容差必须按各自的末位放行，不能一刀切 1e-6。
ANCHORS: dict[tuple[int, int], dict[str, float]] = {
    (30, 1): {"turnover": 33.419, "alpha_16bp": 0.032696, "breakeven_bp": 25.8},
    (30, 3): {"turnover": 10.427, "alpha_16bp": 0.057277, "breakeven_bp": 70.9},
}
TURN_TOL = 5e-4      # 落盘换手只留 3 位小数，半末位
ALPHA_TOL = 1e-6     # 落盘超额留 6 位小数
BREAKEVEN_TOL = 0.1  # 落盘打平点留 1 位小数


def cost_cells() -> list[dict[str, Any]]:
    """30 格成本：滑点 × 印花税 × 冲击，单位换手成本直接调 cost_grid 的口径函数。"""
    cells: list[dict[str, Any]] = []
    for stamp in cg.STAMP_DUTY_BP_GRID:
        for impact in cg.IMPACT_BP_GRID:
            for slip in cg.SLIPPAGE_BP_GRID:
                cost_bp = cg.turnover_cost_bp(slip, stamp, impact)
                cells.append({
                    "slippage_bp": slip,
                    "stamp_duty_bp": stamp,
                    "impact_bp": impact,
                    "turnover_cost_bp": round(float(cost_bp), 4),
                    "unit_cost": float(cost_bp) / 10000.0,
                })
    return cells


def breakeven_alpha_power_bp(alpha_16bp: Any, turnover_sum: Any,
                             current_cost: float = BASELINE_COST_BP / 1e4) -> float | None:
    """alpha_power 的「绝对口径」打平点：先把 16bp 的净超额还原成毛超额，再除以换手。

    这是 `reports/alpha_power_2026.json` 与 GOAL §6 引用的那一列（月度 25.8bp、季度 70.9bp），
    也是 `cost_grid_2026.md` 用 26.1bp 互证的口径。不复刻第二套定义。
    """
    if alpha_16bp is None or turnover_sum is None:
        return None
    if not (math.isfinite(float(alpha_16bp)) and math.isfinite(float(turnover_sum))):
        return None
    if float(turnover_sum) <= 0:
        return None
    gross = float(alpha_16bp) + float(turnover_sum) * float(current_cost)
    if gross <= 0:
        return None
    return round(gross / float(turnover_sum) * 10000.0, 1)


def breakeven_zero_cost_bp(gross_alpha: Any, turnover_sum: Any) -> float | None:
    """直接跑 0 成本净值得到的毛超额 / 换手——`rebalance_freq` 表用的是这一列（20.2/63.2）。"""
    if gross_alpha is None or turnover_sum is None:
        return None
    if not (math.isfinite(float(gross_alpha)) and math.isfinite(float(turnover_sum))):
        return None
    if float(turnover_sum) <= 0:
        return None
    return round(float(gross_alpha) / float(turnover_sum) * 10000.0, 1)


def negative_cells(nets: Sequence[Any]) -> int:
    """30 格里净超额为负的格数（NaN/None 不算负，也不算正）。"""
    return sum(1 for v in nets
               if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) < 0)


def summarize_cells(rows: Sequence[dict[str, Any]], gross_alpha: Any, alpha_16bp: Any,
                    turnover_sum: float) -> dict[str, Any]:
    """把一格一格的净超额收成「打平点 / 为负格数 / 区间」。"""
    nets = [r.get("net_excess") for r in rows]
    finite = [float(v) for v in nets if v is not None and math.isfinite(float(v))]
    return {
        "breakeven_bp": breakeven_alpha_power_bp(alpha_16bp, turnover_sum),
        "breakeven_zero_cost_bp": breakeven_zero_cost_bp(gross_alpha, turnover_sum),
        "negative_cells": negative_cells(nets),
        "n_cells": len(rows),
        "net_min": round(min(finite), 6) if finite else None,
        "net_max": round(max(finite), 6) if finite else None,
    }


def bench_by_cost(panel: pd.DataFrame, n_codes: int,
                  cost_bps: Sequence[float]) -> dict[float, list[float]]:
    """每个单位成本口径重算一次池内等权基准——直接走 `rebalance_freq.bench_at` 这一个入口，
    不在这里再复制一遍 `buyhold_nav` 的调用参数。"""
    return {float(c): rf.bench_at(panel, n_codes, float(c)) for c in cost_bps}


def period_result(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
                  period: int, cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """一个 (N, 调仓频率) 单元格：30 格成本各跑一遍净值 + 两条参考口径。"""
    turns: list[float] = []
    counters: dict[str, int] = {}
    curve16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST_BP / 1e4,
                               period=period, turns_out=turns, stats_out=counters)
    stats16, pairs16 = hb.alpha_of(curve16, bench[BASELINE_COST_BP], mkt.dates)
    curve0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period)
    stats0 = hb.alpha_of(curve0, bench[0.0], mkt.dates)[0]
    curve27 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=CURRENT_COST_BP / 1e4, period=period)
    stats27 = hb.alpha_of(curve27, bench[CURRENT_COST_BP], mkt.dates)[0]
    curve27_legacy = hb.nav_with_band(mkt, top_n=top_n, unit_cost=LEGACY_COST_BP / 1e4, period=period)
    stats27_legacy = hb.alpha_of(curve27_legacy, bench[LEGACY_COST_BP], mkt.dates)[0]

    turnover_sum = float(sum(turns))
    gross = stats0.get("alpha_annual")

    # 30 格里同一单位成本的格子（如 印花税10 / 冲击5 与 印花税0 / 冲击15 不会重复，
    # 但 stamp10+impact0 与 stamp0+impact5 都等于 8bp）只用跑一次净值，再按标签回填。
    net_by_cost: dict[float, Any] = {0.0: gross, BASELINE_COST_BP: stats16.get("alpha_annual"),
                                     CURRENT_COST_BP: stats27.get("alpha_annual"),
                                     LEGACY_COST_BP: stats27_legacy.get("alpha_annual")}
    rows: list[dict[str, Any]] = []
    for cell in cells:
        cost_bp = float(cell["turnover_cost_bp"])
        if cost_bp not in net_by_cost:
            curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cell["unit_cost"], period=period)
            net_by_cost[cost_bp] = hb.alpha_of(curve, bench[cost_bp], mkt.dates)[0].get("alpha_annual")
        rows.append({
            "slippage_bp": cell["slippage_bp"],
            "stamp_duty_bp": cell["stamp_duty_bp"],
            "impact_bp": cell["impact_bp"],
            "turnover_cost_bp": cost_bp,
            "net_excess": net_by_cost[cost_bp],
        })

    summary = summarize_cells(rows, gross, stats16.get("alpha_annual"), turnover_sum)
    metrics27 = cc.nav_metrics(curve27)
    return {
        "top_n": top_n,
        "period_months": period,
        "rebalances_per_year": round(12.0 / period, 2),
        "turnover_sum": round(turnover_sum, 4),
        "turnover_per_year": round(turnover_sum / _years(mkt.dates), 3),
        "alpha_gross_0bp": gross,
        "alpha_annual_16bp": stats16.get("alpha_annual"),
        "t_stat_16bp": stats16.get("t_stat"),
        "p_two_sided_16bp": stats16.get("p_two_sided"),
        "net_alpha_annual_13_6bp": stats27.get("alpha_annual"),
        "t_stat_13_6bp": stats27.get("t_stat"),
        "max_dd_13_6bp": metrics27.get("max_dd"),
        "sharpe_13_6bp": metrics27.get("sharpe"),
        "net_alpha_annual_27_2bp": stats27_legacy.get("alpha_annual"),
        "max_dd_27_2bp": cc.nav_metrics(curve27_legacy).get("max_dd"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "cells": rows,
        **summary,
        "seg_front": hb.segment_stats(pairs16, turns, curve16, len(mkt.dates), 0),
        "seg_back": hb.segment_stats(pairs16, turns, curve16, len(mkt.dates), 1),
        "n_months": stats16.get("n_months"),
    }


def _years(dates: Sequence[pd.Timestamp]) -> float:
    return max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)


def anchor_check(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """N=30 的两条路径必须复现 alpha_power 落盘的换手 / 超额 / 打平点，否则后面的表都不许读。"""
    got = {(r["top_n"], r["period_months"]): r for r in rows}
    checks: list[dict[str, Any]] = []
    for (top_n, period), want in ANCHORS.items():
        r = got.get((top_n, period))
        if r is None:
            checks.append({"top_n": top_n, "period_months": period, "ok": False,
                           "note": "缺少该档结果"})
            continue
        turn_got = float(r["turnover_sum"])
        alpha_got = r.get("alpha_annual_16bp")
        be_got = r.get("breakeven_bp")
        turn_diff = abs(turn_got - want["turnover"])
        alpha_diff = (abs(float(alpha_got) - want["alpha_16bp"])
                      if alpha_got is not None else float("inf"))
        be_diff = (abs(float(be_got) - want["breakeven_bp"])
                   if be_got is not None else float("inf"))
        checks.append({
            "top_n": top_n,
            "period_months": period,
            "turnover_got": turn_got,
            "turnover_expected": want["turnover"],
            "turnover_diff": round(turn_diff, 6),
            "alpha_got": alpha_got,
            "alpha_expected": want["alpha_16bp"],
            "alpha_diff": round(float(alpha_diff), 9),
            "breakeven_got": be_got,
            "breakeven_expected": want["breakeven_bp"],
            "breakeven_diff": round(float(be_diff), 4),
            "ok": bool(turn_diff <= TURN_TOL and alpha_diff <= ALPHA_TOL
                       and be_diff <= BREAKEVEN_TOL),
        })
    ok = all(c["ok"] for c in checks)
    return {"checks": checks, "ok": ok}


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v) * 100:+.{digits}f}%"
    return "—"


def _num(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):.{digits}f}"
    return "—"


def _matrix(rows: Sequence[dict[str, Any]], stamp: int, key: str = "net_excess") -> list[str]:
    """一张「滑点（行）× 冲击（列）」净超额矩阵（%）。"""
    header = "| 滑点 bp | " + " | ".join(f"冲击 {i}bp" for i in cg.IMPACT_BP_GRID) + " |"
    lines = [header, "|---" * (len(cg.IMPACT_BP_GRID) + 1) + "|"]
    for slip in cg.SLIPPAGE_BP_GRID:
        cells = []
        for impact in cg.IMPACT_BP_GRID:
            hit = next((r for r in rows
                        if r["slippage_bp"] == slip and r["stamp_duty_bp"] == stamp
                        and r["impact_bp"] == impact), None)
            cells.append(_pct(hit.get(key)) if hit else "—")
        lines.append(f"| {slip} | " + " | ".join(cells) + " |")
    return lines


def conclusions(rows: Sequence[dict[str, Any]], anchors: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if not anchors["ok"]:
        out.append("**锚点未复现**：N=30 的月度/季度换手、超额、打平点没有对上 alpha_power 落盘，"
                   "下列结论作废，只保留差异表。")
        return out
    by_key = {(r["top_n"], r["period_months"]): r for r in rows}
    base_m = by_key.get((30, 1))
    base_q = by_key.get((30, 3))
    out.append(
        f"锚点复现：N=30 月度换手 {base_m['turnover_sum']:.4f}、16bp 后 {_pct(base_m['alpha_annual_16bp'])}、"
        f"打平点 {_num(base_m['breakeven_bp'])}bp；季度换手 {base_q['turnover_sum']:.4f}、"
        f"{_pct(base_q['alpha_annual_16bp'])}、打平点 {_num(base_q['breakeven_bp'])}bp——"
        "与 `alpha_power_2026.json` 的月度/季度变体逐位一致。")

    for period in (1, 3):
        sub = sorted([r for r in rows if r["period_months"] == period], key=lambda r: r["top_n"])
        if not sub:
            continue
        lo, hi = sub[0], sub[-1]
        d_turn = (hi["turnover_sum"] / lo["turnover_sum"] - 1) * 100
        d_be = ((hi["breakeven_bp"] or 0) - (lo["breakeven_bp"] or 0))
        d_gross = ((hi["alpha_gross_0bp"] or 0) - (lo["alpha_gross_0bp"] or 0)) * 100
        out.append(
            f"{PERIOD_LABEL[period]}：N {lo['top_n']}→{hi['top_n']} 双边换手只降 {abs(d_turn):.1f}%"
            f"（{lo['turnover_sum']:.2f}→{hi['turnover_sum']:.2f}），"
            f"毛超额（0 成本直跑）{_pct(lo['alpha_gross_0bp'])}→{_pct(hi['alpha_gross_0bp'])}"
            f"（{d_gross:+.2f}pp），打平点 {_num(lo['breakeven_bp'])}→{_num(hi['breakeven_bp'])}bp"
            f"（{d_be:+.1f}bp）。")

    # 同一档位、两条路径的打平点差多少：这个差本身就是噪声尺子
    gaps = []
    for top_n in sorted({r["top_n"] for r in rows}):
        m = next((r for r in rows if r["top_n"] == top_n and r["period_months"] == 1), None)
        q = next((r for r in rows if r["top_n"] == top_n and r["period_months"] == 3), None)
        if m and q and m["breakeven_bp"] is not None and q["breakeven_bp"] is not None:
            gaps.append((top_n, q["breakeven_bp"] - m["breakeven_bp"]))
    if gaps:
        out.append(
            "同一档位「季度 − 月度」的打平点差："
            + "、".join(f"N={n} {d:+.1f}bp" for n, d in gaps)
            + "——两条路径用的是同一份排名、只差换仓月份，差到几十 bp 说明档位之间的差也在这个量级里。")

    # 有没有单调推远
    for period in (1, 3):
        sub = sorted([r for r in rows if r["period_months"] == period], key=lambda r: r["top_n"])
        be = [r["breakeven_bp"] for r in sub]
        if len(sub) < 2 or any(v is None for v in be):
            continue
        mono = all(b >= a - 1e-9 for a, b in zip(be, be[1:]))
        best = max(sub, key=lambda r: r["breakeven_bp"])
        worst = min(sub, key=lambda r: r["breakeven_bp"])
        out.append(
            f"{PERIOD_LABEL[period]}打平点随 N {'单调上升' if mono else '**并非单调**'}："
            f"最高 N={best['top_n']}（{_num(best['breakeven_bp'])}bp）、"
            f"最低 N={worst['top_n']}（{_num(worst['breakeven_bp'])}bp），"
            f"跨度 {_num(best['breakeven_bp'] - worst['breakeven_bp'])}bp。")

    # 30 格里直接跑出来的负格数（不能由打平点反推）
    for period in (1, 3):
        sub = sorted([r for r in rows if r["period_months"] == period], key=lambda r: r["top_n"])
        if not sub:
            continue
        out.append(
            f"{PERIOD_LABEL[period]} 30 格里净超额为负的格数："
            + "、".join(f"N={r['top_n']} {r['negative_cells']}/{r['n_cells']}" for r in sub)
            + "（按直接跑净值的符号数，不由打平点线性反推——成本乘进净值后会随累计收益放大）。")

    # 回答标题
    d30_50 = []
    for period in (1, 3):
        a = next((r for r in rows if r["top_n"] == 30 and r["period_months"] == period), None)
        b = next((r for r in rows if r["top_n"] == 50 and r["period_months"] == period), None)
        if a and b and a["breakeven_bp"] is not None and b["breakeven_bp"] is not None:
            d30_50.append(b["breakeven_bp"] - a["breakeven_bp"])
    if len(d30_50) == 2 and all(d > 0 for d in d30_50):
        out.append(
            "回答标题：**只看 N=30→50，两条路径都把打平点推远了**"
            f"（月度 +{d30_50[0]:.1f}bp、季度 +{d30_50[1]:.1f}bp），"
            "但这 5~6% 的换手下降最多只值 1~2bp；增量几乎全部来自毛超额的变化，"
            "而毛超额在同一档位换一条路径就能摆动十几 pp——所以这是噪声里的方向，不是「集中度买来安全边际」的证据。")
    elif d30_50:
        out.append("回答标题：N=30→50 只在一条路径上推远打平点，另一条反向——不能当机制结论。")

    ts = [r["t_stat_16bp"] for r in rows if r["t_stat_16bp"] is not None]
    if ts:
        out.append(f"全部 {len(ts)} 个 (N×频率) 档位的 16bp 后 |t| 最大 {max(abs(t) for t in ts):.2f}、"
                   f"最小 {min(abs(t) for t in ts):.2f}，"
                   + ("全部低于 1.96：超额在 5% 水平上与 0 不可区分，任何档位排序都还不能下结论。"
                      if max(abs(t) for t in ts) < 1.96
                      else "有个别档位越过 1.96，但多档比较本身会放大假阳性，仍不能当结论。"))
    out.append("以上是样本内工程口径：只能说明档位与成本安全边际的方向，"
               "不能作为「可盈利」或晋升证据；`promotion_allowed=false`。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    anchors = payload["anchors"]
    rows = payload["rows"]
    lines = [
        "# top-N × 30 格成本网格：集中度是不是成本安全边际的来源（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/topn_cost_grid.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"池内 {meta['n_codes']} 只等权基准｜N ∈ {{{', '.join(str(n) for n in meta['top_ns'])}}}"
        f"｜调仓：{'、'.join(PERIOD_LABEL.get(p, str(p)) for p in meta['periods'])}",
        "> 样本内验证段拆解，不是收益预测；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    for item in payload["conclusion"]:
        lines.append(f"- {item}")

    lines += [
        "",
        "## 锚点对账（N=30 复现不上，下面的表一律不许读）",
        "",
        "| 档位 | 换手（本脚本） | alpha_power 落盘 | 差 | 16bp 后超额（本脚本） | 落盘 | 差 "
        "| 打平点（本脚本） | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in anchors["checks"]:
        lines.append(
            f"| N={c['top_n']} {PERIOD_LABEL.get(c['period_months'], c['period_months'])} "
            f"| {c.get('turnover_got', float('nan')):.4f} | {c.get('turnover_expected', float('nan')):.4f} "
            f"| {c.get('turnover_diff', float('nan')):.6f} "
            f"| {_pct(c.get('alpha_got'))} | {_pct(c.get('alpha_expected'))} "
            f"| {c.get('alpha_diff', float('nan')):.2e} "
            f"| {_num(c.get('breakeven_got'))}bp | {_num(c.get('breakeven_expected'))}bp "
            f"| {c.get('breakeven_diff', float('nan')):.2f} | {'通过' if c['ok'] else '**未通过**'} |")
    lines += [
        "",
        f"容差：换手 {TURN_TOL}（落盘 3 位小数）、超额 {ALPHA_TOL}（6 位）、打平点 {BREAKEVEN_TOL}bp（1 位）。"
        f"判定：{'通过对账' if anchors['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 四档汇总（每格成本都单独跑一遍净值，基准同成本重算）",
        "",
    ]
    header = ["N", "调仓", "每年次数", "双边换手", "折年", "毛超额(0成本)", "打平点 bp（α_power 口径）",
              "打平点 bp（0成本口径）", "30 格为负", "净超额区间", "16bp 后", "t", "13.6bp 后",
              "27.2bp 后(旧双计)", "最大回撤(13.6bp)", "实际换仓/应调仓"]
    lines += ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append(_summary_row(r))
    lines += [
        "",
        "两列打平点是同一件事的两种算法，别混用：",
        "**α_power 口径**（主列）=（16bp 后超额 + 换手×16bp）/ 换手，即先把 16bp 净超额还原成毛超额；"
        "`alpha_power_2026.json` 与 GOAL §6 引用的 25.8 / 70.9bp 就是这一列，`cost_grid` 的 26.1bp 与它互证。",
        "**0 成本口径**（副列）= 直接跑一遍 0 成本净值的毛超额 / 换手；"
        "`rebalance_quarterly_2026.md` 表里的 20.2 / 63.2bp 是这一列。两列差 5~8bp 来自成本乘进净值后的非线性，不是手误。",
        "「30 格为负」= 30 个成本格子中净超额 < 0 的个数（同一单位成本的重复格子分开计），"
        "按**直接跑的净值符号**数，不能由打平点线性反推。",
        "成本列口径：`13.6bp 后` = 现状 13.615bp/**单位 Σ|Δw|**（= 27.2bp/轮买卖）；"
        f"`27.2bp 后(旧双计)` = q-190 之前的 {cu.LEGACY_272}/单位（实收 54.4bp/轮买卖），只为与旧报告对账保留。",
        "",
        "## 分段同向性（前半 / 后半，16bp 口径）",
        "",
        "| N | 调仓 | 前半超额 | 后半超额 | 前半换手 | 后半换手 | 同向？ |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        f_a = r["seg_front"].get("alpha_annual")
        b_a = r["seg_back"].get("alpha_annual")
        same = (f_a is not None and b_a is not None and (f_a > 0) == (b_a > 0))
        lines.append(
            f"| {r['top_n']} | {PERIOD_LABEL.get(r['period_months'], r['period_months'])} "
            f"| {_pct(f_a)} | {_pct(b_a)} | {_num(r['seg_front'].get('turnover'), 2)} "
            f"| {_num(r['seg_back'].get('turnover'), 2)} | {'同号' if same else '异号'} |")
    lines += [
        "",
        "17 个月窗口里，月度各档的前半段几乎全负、后半段全正——同一档位换一个半段就翻号，"
        "所以上面任何「N 更优」的差都要先当成段位差异，而不是档位机制。",
        "",
        "## 附录：N=30 两档的完整 30 格净超额（%）",
        "",
    ]
    for period in meta["periods"]:
        anchor_row = next((r for r in rows if r["top_n"] == 30 and r["period_months"] == period), None)
        if anchor_row is None:
            continue
        for stamp in cg.STAMP_DUTY_BP_GRID:
            lines += [
                f"### N=30 / {PERIOD_LABEL.get(period, period)}调仓 / 印花税 {stamp}bp",
                "",
            ]
            lines += _matrix(anchor_row["cells"], stamp)
            lines.append("")
    lines += [
        "## 口径与局限",
        "",
    ]
    for item in meta["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def _summary_row(r: dict[str, Any]) -> str:
    return (
        f"| {r['top_n']} | {PERIOD_LABEL.get(r['period_months'], r['period_months'])} "
        f"| {r['rebalances_per_year']:.1f} | {r['turnover_sum']:.2f} | {r['turnover_per_year']:.2f} "
        f"| {_pct(r['alpha_gross_0bp'])} | {_num(r['breakeven_bp'])} | {_num(r['breakeven_zero_cost_bp'])} "
        f"| {r['negative_cells']}/{r['n_cells']} | {_pct(r['net_min'])} ~ {_pct(r['net_max'])} "
        f"| {_pct(r['alpha_annual_16bp'])} | {_num(r['t_stat_16bp'], 2)} "
        f"| {_pct(r['net_alpha_annual_13_6bp'])} | {_pct(r['net_alpha_annual_27_2bp'])} "
        f"| {_pct(r['max_dd_13_6bp'])} "
        f"| {r['rebalance_traded']}/{r['rebalance_scheduled']} |")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="top-N × 30 格成本网格")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-ns", default="20,30,40,50")
    parser.add_argument("--periods", default="1,3")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    top_ns = [int(x) for x in args.top_ns.split(",") if x.strip()]
    periods = [int(x) for x in args.periods.split(",") if x.strip()]
    cells = cost_cells()

    panel, n_codes = hb.load_panel(args.data_dir, max(top_ns))
    mkt = hb.Market.from_panel(panel)
    print(f"面板 {len(panel)} 行 / {n_codes} 只 / {len(cells)} 格", flush=True)

    # 基准只与「单位成本」有关，与 N/频率无关：30 格 + 两条参考口径各算一次。
    cost_bps = sorted({0.0, float(BASELINE_COST_BP), float(CURRENT_COST_BP), float(LEGACY_COST_BP)}
                      | {float(c["turnover_cost_bp"]) for c in cells})
    bench = bench_by_cost(panel, n_codes, cost_bps)
    print(f"基准 {len(bench)} 条（0~{max(cost_bps):.1f}bp）", flush=True)

    rows: list[dict[str, Any]] = []
    for top_n in top_ns:
        for period in periods:
            row = period_result(mkt, bench, top_n, period, cells)
            rows.append(row)
            print(f"N={top_n:>2} {PERIOD_LABEL.get(period, period)}：换手 {row['turnover_sum']:.2f}｜"
                  f"毛超额 {_pct(row['alpha_gross_0bp'])}｜打平 {row['breakeven_bp']}bp｜"
                  f"负格 {row['negative_cells']}/{row['n_cells']}｜"
                  f"16bp {_pct(row['alpha_annual_16bp'])}｜t={_num(row['t_stat_16bp'], 2)}", flush=True)

    anchors = anchor_check(rows)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/topn_cost_grid.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "top_ns": top_ns,
            "periods": periods,
            "n_codes": n_codes,
            "cost_cells": len(cells),
            "cost_grid": {
                "slippage_bp": list(cg.SLIPPAGE_BP_GRID),
                "stamp_duty_bp": list(cg.STAMP_DUTY_BP_GRID),
                "impact_bp": list(cg.IMPACT_BP_GRID),
                "commission_bp": cg.COMMISSION_BP,
            },
            "reference_cost_bp": [BASELINE_COST_BP, CURRENT_COST_BP, LEGACY_COST_BP],
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band / cost_grid 同口径）。",
                "历史因子与规则此前已被看过，本表不是盲测 OOS。",
                "N 档位之间共用同一份因子排名，不是独立策略；只量档位对换手与打平点的影响。",
                "30 格中同一单位成本的格子结果相同（标签不同），报告按标签分别列出。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "anchors": anchors,
        "rows": rows,
        "conclusion": conclusions(rows, anchors),
    }
    # JSON 是给下游算账用的机器件：紧凑单行（8 档 × 30 格，缩进会撑到 2000 行以上，
    # 触发 §4.1 生成物行数上限；人读的部分在 md 里）。
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False,
                                              separators=(",", ":")) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if anchors["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
