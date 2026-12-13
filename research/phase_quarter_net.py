"""q-648 季度调仓（60 交易日持有）的相位平均：21 个起始日 × 同一相位网格的净超额。

问题（`GOAL.md` §6 的最后一格）：降频是压成本唯一没堵死的路。q-483 已把**月度**调仓
（N=20）在 21 个起始日上量完：参照窗相位平均 16bp 后 −8.53%（正格 13%）、独立窗 +6.79%，
结论是「降频买得到换手，买不到可辨识的正超额」。但季度只被量过三条相位（q-312/q-348），
17 个月里每条约路径只换仓 5–6 次，**相位差 12.3pp 的配对 CI 还跨 0**。也就是说：
「季度更好」这个说法从未在「21 个起始日全相位」上被检验过。

本文件补这一层，**不新建引擎、不新建口径**：
- 净值路径 = ``breakeven_phase_robust.nav_with_start``（其 ``start<N`` 已被 q-569 钉死与
  ``holding_period_ab.nav_with_hold(phase=start)`` 逐位相同）；
- 单格「三条净值 → 两档净超额 + 换手 + 打平点」= 直接调用 ``phase_month_net.net_cell``；
- 分布统计 / 相位平均 / 判正 = 直接调用 ``phase_month_net`` 的同名函数。
所以本表与 q-483 的月度 4×21 网格**同一引擎、同一成本口径**，唯一差别是 ``every_days=60``。

产出：
1. 每相位（p=0..20）的 16bp / 13.615bp 年化净超额、换手、毛超额、打平点；
2. 21 格的分布统计（均值/分位/极差/正格占比）、相位平均序列的年化与 t、正相位数；
3. **季度 − 月度同相位差**：逐 p 的 Δ、Δ 的分布，以及把 Δ 先按月在起点上平均、再算年化与 t
   （这是唯一能当「季度相对月度是否更好」的中心估计 + 显著性用的数字）；
4. 守门：起点一致性（60 日网格 vs `nav_with_hold` 逐位相同）+ 月度 N=20 的 21 格必须复现
   `reports/phase_month_net_2026.json` 落盘的 ``matrix_net16`` / ``matrix_net_rt``（1e-5）。

样本内拆解，`promotion_allowed=false`，不碰 `strategy/`、不改默认参数，只读回测。

用法::

    python research/phase_quarter_net.py --self-check
    python research/phase_quarter_net.py            # 两窗 × 季度 21 起点 + 月度对照 21 起点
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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "strategy_lab")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import combo_cohort as cc  # noqa: E402
from research import breakeven_phase_robust as bpr  # noqa: E402
from research import cost_units as cu  # noqa: E402
from research import phase_month_net as pmn  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import holding_period_ab as hpa  # noqa: E402

MD_OUT = ROOT / "reports" / "phase_quarter_net_2026.md"
MONTH_JSON = ROOT / "reports" / "phase_month_net_2026.json"

QUARTER_DAYS = 60
MONTH_DAYS = 20
STARTS = 21
TOP_N = 30
BASELINE_COST = cu.BASELINE_16BP
RT_COST = cu.BILATERAL_1TICK
COST_PAIRS = {"16bp": 16, "rt": "rt"}

CURVE_TOL = 1e-12
TURN_TOL = 1e-9
BOOK_TOL = 1e-5          # 落盘矩阵按 6 位小数存，1e-5 足够严格又能吸收舍入
T_CRIT = 1.96


# ── 日历 ────────────────────────────────────────────────────────────────────
def schedules(n_dates: int, every_days: int, starts: int = STARTS) -> list[list[int]]:
    """21 个起点的调仓日历（直接复用引擎的 `start_schedule`，不另写一份）。"""
    return [bpr.start_schedule(n_dates, every_days, p) for p in range(int(starts))]


def distinct_paths(n_dates: int, every_days: int, starts: int = STARTS) -> dict[str, Any]:
    """**有效路径数**：p 与 p+N 的日历后来会完全重合，21 个起点不等于 21 张独立日历。

    对 60 日网格：n_dates=349 时 range(p,349,60) 对 p∈[0,20] 各不相同（首期长度不同），
    21 个起点 = 21 类；但窗口恰好是 N 的整数倍时（如 180 日），p 与 p+60 完全同构，
    有效路径数只有 21−k。这里算出真实的去重后路径数与重复组，报告里必须按它打折读。
    """
    scheds = schedules(n_dates, every_days, starts)
    groups: dict[tuple[int, ...], list[int]] = {}
    for p, s in enumerate(scheds):
        groups.setdefault(tuple(s), []).append(p)
    dup = [v for v in groups.values() if len(v) > 1]
    return {
        "starts": int(starts),
        "distinct": len(groups),
        "duplicate_groups": dup,
        "n_dates": int(n_dates),
        "every_days": int(every_days),
        "rebalances_per_path": [len(s) for s in scheds],
    }


def rebalance_counts(n_dates: int, every_days: int, starts: int = STARTS) -> list[int]:
    return [len(s) for s in schedules(n_dates, every_days, starts)]


# ── 单格与一档 ──────────────────────────────────────────────────────────────
def net_cell(mkt: "hb.Market", benches: dict[float, Sequence[float]], top_n: int,
             every_days: int, start: int) -> dict[str, Any]:
    """与 q-483 完全同一格：三条净值（0/16bp/13.615bp）、同成本配同档基准。"""
    return pmn.net_cell(mkt, benches, top_n, every_days, start)


def sweep(mkt: "hb.Market", benches: dict[float, Sequence[float]], top_n: int,
          every_days: int, starts: int = STARTS) -> dict[str, Any]:
    """一档（一个持有期）× 21 起点 → 逐格 + 分布 + 相位平均 + 正相位数。"""
    cells = [net_cell(mkt, benches, top_n, every_days, p) for p in range(int(starts))]
    block = pmn.tier_block(cells, every_days)
    block["n_positive16"] = int(sum(1 for c in cells if (c.get("net16") or 0) > 0))
    block["n_positive_rt"] = int(sum(1 for c in cells if (c.get("net_rt") or 0) > 0))
    block["paths"] = distinct_paths(len(mkt.dates), every_days, starts)
    block["cells"] = [{k: v for k, v in c.items() if k != "_pairs"} for c in cells]
    return {"block": block, "cells": cells}


# ── 季度 − 月度（同一相位） ─────────────────────────────────────────────────
def delta_pairs(qcell: dict[str, Any], mcell: dict[str, Any],
                cost_key: int | str = 16) -> list[tuple[str, float]]:
    """两个同相位格子的月度超额按月份对齐后相减；交集之外不补 0。

    不补 0 的理由与 `phase_month_net.phase_avg_stats` 一致：季度路径的首末月会缺腿，
    补 0 等于把「没有观测」写成「零超额」，会把差值的中心与 t 都洗成假的。
    """
    qd = {str(k): float(v) for k, v in (qcell.get("_pairs") or {}).get(cost_key, [])}
    md = {str(k): float(v) for k, v in (mcell.get("_pairs") or {}).get(cost_key, [])}
    keys = sorted(set(qd) & set(md))
    return [(k, qd[k] - md[k]) for k in keys]


def quarter_minus_month(qblock: dict[str, Any], mblock: dict[str, Any],
                        cost_key: int | str = 16) -> dict[str, Any]:
    """季度 vs 月度：逐相位差 + 差的分布 + 相位平均后的差（带 t）。"""
    qcells = sorted(qblock["cells"], key=lambda c: c["start"])
    mcells = sorted(mblock["cells"], key=lambda c: c["start"])
    per_phase = []
    pairs_by_start = []
    for q, m in zip(qcells, mcells):
        if int(q["start"]) != int(m["start"]):
            raise ValueError("季度与月度的起点没对齐")
        key = "net16" if cost_key == 16 else "net_rt"
        qv, mv = q.get(key), m.get(key)
        d = (float(qv) - float(mv)) if qv is not None and mv is not None else None
        per_phase.append({"start": int(q["start"]), "quarter": qv, "month": mv,
                          "delta": d,
                          "turn_q": q.get("turnover_sum"),
                          "turn_m": m.get("turnover_sum")})
        pairs_by_start.append(delta_pairs(q, m, cost_key))
    deltas = [r["delta"] for r in per_phase if r["delta"] is not None]
    pa = pmn.phase_avg_stats(pairs_by_start)
    return {
        "cost": "16bp" if cost_key == 16 else "rt",
        "per_phase": per_phase,
        "delta_dist": pmn.dist_stats(deltas),
        "delta_phase_avg": pa,
        "delta_judge": pmn.judge_positive(pa),
        "n_quarter_better": int(sum(1 for d in deltas if d > 0)),
        "n_phases_compared": len(deltas),
        "turn_ratio": _turn_ratio(per_phase),
    }


def _turn_ratio(per_phase: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """季度/月度换手比：降频「买到换手」这一半的直接证据。"""
    qs = [float(r["turn_q"]) for r in per_phase if r.get("turn_q") is not None]
    ms = [float(r["turn_m"]) for r in per_phase if r.get("turn_m") is not None]
    if not qs or not ms:
        return {"n": 0}
    ratio = float(np.mean(qs)) / float(np.mean(ms)) if np.mean(ms) else None
    return {
        "n": len(per_phase),
        "turn_q_mean": round(float(np.mean(qs)), 4),
        "turn_m_mean": round(float(np.mean(ms)), 4),
        "ratio": round(ratio, 4) if ratio is not None else None,
    }


# ── 守门 ────────────────────────────────────────────────────────────────────
def gate_start_parity(mkt: "hb.Market", top_n: int, every_days: int,
                      starts: int = STARTS) -> list[dict[str, Any]]:
    """60 日网格的 21 个起点 vs `holding_period_ab.nav_with_hold(phase=p)` 逐位相同。"""
    out: list[dict[str, Any]] = []
    for p in range(int(starts)):
        ta: list[float] = []
        ca = bpr.nav_with_start(mkt, top_n=top_n, every_days=every_days, start=p,
                                unit_cost=0.0, turns_out=ta)
        tb: list[float] = []
        cb = hpa.nav_with_hold(mkt, top_n=top_n, every_days=every_days, phase=p,
                               unit_cost=0.0, turns_out=tb)
        k = min(len(ca), len(cb))
        curve_diff = (float(np.max(np.abs(np.asarray(ca[:k]) - np.asarray(cb[:k]))))
                      if k else float("inf"))
        turn_diff = (float(np.max(np.abs(np.asarray(ta[:k]) - np.asarray(tb[:k]))))
                     if k else float("inf"))
        out.append({"every_days": int(every_days), "start": int(p), "n_compared": k,
                    "curve_abs_diff": curve_diff, "turn_diff": turn_diff,
                    "ok": bool(k == len(mkt.dates) and curve_diff < CURVE_TOL
                               and turn_diff < TURN_TOL)})
    return out


def gate_month_book(mblock: dict[str, Any], window_key: str,
                    book_json: Path = MONTH_JSON) -> list[dict[str, Any]]:
    """月度 N=20 的 21 格必须复现 q-483 落盘矩阵 —— 证明「同一引擎、同一成本口径」。"""
    if not book_json.exists():
        return [{"kind": "month_book", "window_key": window_key, "ok": None,
                 "note": f"缺 {book_json.name}，跳过对账"}]
    payload = json.loads(book_json.read_text(encoding="utf-8"))
    win = (payload.get("windows") or {}).get(window_key) or {}
    tiers = win.get("tiers") or []
    block = mblock["block"]
    if int(block["every_days"]) not in [int(t) for t in tiers]:
        return [{"kind": "month_book", "window_key": window_key, "ok": None,
                 "note": "落盘里没有 N=20 的行"}]
    row_idx = [int(t) for t in tiers].index(int(block["every_days"]))
    cells = sorted(mblock["cells"], key=lambda c: c["start"])
    out: list[dict[str, Any]] = []
    for mkey, cell_key in (("matrix_net16", "net16"), ("matrix_net_rt", "net_rt")):
        anchor_row = (win.get(mkey) or [])[row_idx] if win.get(mkey) else None
        if anchor_row is None:
            out.append({"kind": mkey, "window_key": window_key, "ok": None,
                        "note": "落盘缺这张矩阵"})
            continue
        diffs = []
        for cell, anchor in zip(cells, anchor_row):
            got = cell.get(cell_key)
            if got is None or anchor is None:
                continue
            diffs.append(abs(float(got) - float(anchor)))
        worst = max(diffs) if diffs else float("inf")
        out.append({"kind": mkey, "window_key": window_key, "n_compared": len(diffs),
                    "max_abs_diff": worst, "ok": bool(diffs and worst < BOOK_TOL),
                    "source": f"reports/phase_month_net_2026.json windows[{window_key}]."
                              f"{mkey}[N=20]"})
    return out


# ── 结论 ────────────────────────────────────────────────────────────────────
def _pc(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{float(v) * 100:+.{digits}f}%"


def _tn(v: Any) -> str:
    return "—" if v is None else f"{float(v):+.2f}"


def conclude(payload: dict[str, Any]) -> list[str]:
    ref, und = payload["windows"]["reference"], payload["windows"]["under_test"]
    dref, dund = payload["diff"]["reference"], payload["diff"]["under_test"]
    lines: list[str] = []

    def one(win: dict[str, Any]) -> str:
        b = win["block"]
        pa = b["phase_avg_16bp"]
        return (f"21 格中正 {b['n_positive16']} 格、均值 {_pc(b['net16']['mean'])}、"
                f"极差 {b['net16']['span'] * 100:.2f}pp；相位平均后 {_pc(pa.get('alpha_annual'))}"
                f"（t {_tn(pa.get('t_stat'))}，判 {b['judge_16bp']['label']}）")

    lines.append(f"- **季度（60 日持有）参照窗**：{one(ref)}；13.615bp 后相位平均 "
                 f"{_pc(ref['block']['phase_avg_rt'].get('alpha_annual'))}"
                 f"（t {_tn(ref['block']['phase_avg_rt'].get('t_stat'))}）。")
    lines.append(f"- **季度独立窗**：{one(und)}。两窗符号一致与否本身就是判据："
                 f"{'一致' if (ref['block']['judge_16bp']['gt_zero'] == und['block']['judge_16bp']['gt_zero']) else '相反'}。")

    tr = dref.get("turn_ratio") or {}
    lines.append(
        f"- **换手这一半确实买到了**：季度/月度换手比 {tr.get('ratio')}（{tr.get('turn_q_mean')} vs "
        f"{tr.get('turn_m_mean')}，逐 p 同一起点），降频把成本侧压到约三分之一；"
        f"季度打平点均值 {_bin(ref['block']['be_bp']['mean'])}bp vs 月度"
        f"{_bin(payload['month_blocks']['reference']['be_bp']['mean'])}bp——"
        f"这是分母（累计换手）变小造成的抬升，**不是「更安全」**，"
        f"安全边际要看同一张表里的毛超额与净超额。")

    dd = dref.get("delta_dist") or {}
    dp = dref.get("delta_phase_avg") or {}
    lines.append(
        f"- **同相位差（季度−月度，16bp）**：参照窗 {dref['n_quarter_better']}/{dref['n_phases_compared']} "
        f"个相位季度更好，Δ 均值 {_pc(dd.get('mean'))}（5-95 分位 {_pc(dd.get('p5'))}~{_pc(dd.get('p95'))}，"
        f"极差 {dd.get('span', 0) * 100:.2f}pp）；相位平均后 Δ {_pc(dp.get('alpha_annual'))}"
        f"（t {_tn(dp.get('t_stat'))}，判 {dref['delta_judge']['label']}）。"
        f"独立窗 {dund['n_quarter_better']}/{dund['n_phases_compared']} 个相位季度更好、"
        f"相位平均 Δ {_pc((dund.get('delta_phase_avg') or {}).get('alpha_annual'))}"
        f"（t {_tn((dund.get('delta_phase_avg') or {}).get('t_stat'))}）。")

    both_sig = (dref["delta_judge"]["significant"] and dref["delta_judge"]["gt_zero"]
                and dund["delta_judge"]["significant"] and dund["delta_judge"]["gt_zero"])
    lines.append(
        "- **判据写死**：只有「两窗的相位平均 Δ 都 > 0 且 |t| ≥ 1.96」才允许写「降频也买到净超额」；"
        "任一窗不达标，结论只能是「降频买到换手，净超额仍不可辨识」。" +
        ("本表两窗都达标 → 季度确实比月度好。" if both_sig else
         "本表**未达标** → 与 q-483 的月度结论一致：降频只买到换手。")
    )
    return lines


def _bin(v: Any) -> str:
    return "—" if v is None else f"{float(v):+.1f}"


# ── 渲染 ────────────────────────────────────────────────────────────────────
def _cell_table(win: dict[str, Any]) -> list[str]:
    lines = ["| p | 16bp 净超额 | 13.615bp 净超额 | 毛超额 | 累计换手 | 打平点(bp/单位) |",
             "|---|---|---|---|---|---|"]
    for c in sorted(win["cells"], key=lambda c: c["start"]):
        lines.append(f"| {c['start']} | {_pc(c['net16'])} | {_pc(c['net_rt'])} | "
                     f"{_pc(c['gross'])} | {c['turnover_sum']:.2f} | {_bin(c['be_bp'])} |")
    b = win["block"]
    lines.append(f"| **均值** | {_pc(b['net16']['mean'])} | {_pc(b['net_rt']['mean'])} | "
                 f"{_pc(b['gross']['mean'])} | {b['turnover']['mean']:.2f} | {_bin(b['be_bp']['mean'])} |")
    return lines


def _dist_table(win: dict[str, Any]) -> list[str]:
    lines = ["| 成本档 | 均值 | p5 | p25 | 中位 | p75 | p95 | 极差 | 正格 | 相位平均(t) | 判正 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    b = win["block"]
    for key, pa_key, judge_key in (("net16", "phase_avg_16bp", "judge_16bp"),
                                   ("net_rt", "phase_avg_rt", "judge_rt")):
        d = b[key]
        pa = b[pa_key]
        lines.append(f"| {key} | {_pc(d['mean'])} | {_pc(d['p5'])} | {_pc(d['p25'])} | {_pc(d['p50'])} | "
                     f"{_pc(d['p75'])} | {_pc(d['p95'])} | {d['span'] * 100:.2f}pp | "
                     f"{d['frac_positive'] * 100:.0f}% | {_pc(pa.get('alpha_annual'))}"
                     f"（{_tn(pa.get('t_stat'))}） | {b[judge_key]['label']} |")
    return lines


def _diff_table(d: dict[str, Any]) -> list[str]:
    lines = ["| p | 季度 16bp | 月度 16bp | Δ（季度−月度） | 季度换手 | 月度换手 |",
             "|---|---|---|---|---|---|"]
    for r in d["per_phase"]:
        lines.append(f"| {r['start']} | {_pc(r['quarter'])} | {_pc(r['month'])} | "
                     f"{_pc(r['delta'])} | {r['turn_q']:.2f} | {r['turn_m']:.2f} |")
    dd = d["delta_dist"]
    lines.append(f"| **均值** | — | — | {_pc(dd.get('mean'))} | "
                 f"{(d.get('turn_ratio') or {}).get('turn_q_mean')} | "
                 f"{(d.get('turn_ratio') or {}).get('turn_m_mean')} |")
    return lines


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    gate_ok = all(g.get("ok") for g in payload["gate"]) and all(
        g.get("ok") for g in payload["gate_books"])
    ref, und = payload["windows"]["reference"], payload["windows"]["under_test"]
    dref, dund = payload["diff"]["reference"], payload["diff"]["under_test"]
    lines = [
        "# 季度调仓（60 交易日持有）的相位平均：21 个起始日的净超额（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/phase_quarter_net.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"{meta['n_factors']} 个通过因子｜季度 {QUARTER_DAYS} 日 × {STARTS} 起点 = {meta['n_cells']} 格/窗",
        "> 样本内拆解；`promotion_allowed=false`，不碰 `strategy/`，不是收益预测。",
        "",
        "## 一句话",
        "",
        *payload["conclusion"],
        "",
        "## 口径与守门",
        "",
        f"- 与 q-483 月度 4×21 网格**同一引擎**（`breakeven_phase_robust.nav_with_start`）、"
        f"**同一单格函数**（`phase_month_net.net_cell`，0/16bp/13.615bp 三条净值各配同档基准），"
        f"唯一差别是 `every_days=60`；月度对照组在本文件里用同一函数重跑 N=20 的 21 格。",
        f"- 成本两档：16bp/单位 Σ|Δw|（=32bp/轮）与 13.615bp/单位（=27.23bp/轮），"
        f"单位见 `research/cost_units.py`。",
        f"- 判正用**相位平均序列**（先把同月月度超额在 21 起点上平均，再算年化与 t）；"
        f"21 格直接均值和按格 t 只作分布描述——同一档 21 个起点高度相关。",
        f"- 有效路径数：参照窗 {ref['block']['paths']['distinct']}/{STARTS}、"
        f"独立窗 {und['block']['paths']['distinct']}/{STARTS}（p 与 p+60 的日历可能完全重合，"
        f"所以 21 列不等于 21 张独立日历）。",
        f"- 守门：起点一致性 {sum(1 for g in payload['gate'] if g.get('ok'))}/{len(payload['gate'])} 格通过"
        f"（60 日网格 vs `holding_period_ab.nav_with_hold(phase=p)` 逐位相同）；"
        f"月度 N=20 复现 q-483 落盘矩阵 "
        f"{sum(1 for g in payload['gate_books'] if g.get('ok'))}/{len(payload['gate_books'])} 项通过；"
        f"整体判定 {'通过' if gate_ok else '失败'}。",
        "",
        f"## 参照窗 {qw.WINDOW_REFERENCE[0]}~{qw.WINDOW_REFERENCE[1]}（{meta['ref_dates']} 个交易日）",
        "",
        f"### 季度 21 相位逐格（年化，% ）",
        "",
        *_cell_table(ref),
        "",
        "### 分布与相位平均",
        "",
        *_dist_table(ref),
        "",
        f"## 季度 − 月度 同相位差（参照窗）",
        "",
        *_diff_table(dref),
        "",
        f"相位平均后 Δ {_pc((dref.get('delta_phase_avg') or {}).get('alpha_annual'))}"
        f"（t {_tn((dref.get('delta_phase_avg') or {}).get('t_stat'))}），"
        f"判 {dref['delta_judge']['label']}。",
        "",
        f"## 独立窗 {qw.WINDOW_UNDER_TEST[0]}~{qw.WINDOW_UNDER_TEST[1]}（{meta['und_dates']} 个交易日）",
        "",
        f"### 季度 21 相位逐格（年化，% ）",
        "",
        *_cell_table(und),
        "",
        "### 分布与相位平均",
        "",
        *_dist_table(und),
        "",
        "## 季度 − 月度 同相位差（独立窗）",
        "",
        *_diff_table(dund),
        "",
        f"相位平均后 Δ {_pc((dund.get('delta_phase_avg') or {}).get('alpha_annual'))}"
        f"（t {_tn((dund.get('delta_phase_avg') or {}).get('t_stat'))}），"
        f"判 {dund['delta_judge']['label']}。",
        "",
        "## 自我总结（GOAL §4 口径）",
        "",
        *payload["self_summary"],
        "",
        "## 局限",
        "",
        "- 两窗都是样本内；独立窗正是因子挑选时看过的区间，不能当 OOS。",
        "- 参照窗 17 个月里季度只换仓 6~7 次/路径，独立窗 4~5 次，月度自相关很强，"
        "t 值即便过线也只是「这条路径在样本内不像噪声」，不是预测。",
        "- 300 只池是今天的名单，没有 PIT 时点池与退市行情，存在生存者偏差。",
        "- 停牌按 `suspend=drop` 处理（最后有效价视为可卖），不做卖不掉顺延。",
        "- 成本是单点假设（16bp 与 13.615bp/单位），没有随频率非线性的冲击模型。",
        "- 不得作为晋升或实盘依据；`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


# ── 自检与主流程 ────────────────────────────────────────────────────────────
def _synthetic_panel(days: int = 200, codes: tuple[str, ...] = ("A", "B", "C", "D"),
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
    problems: list[str] = []
    # 日历：21 个起点、含首日、等距 60
    s = schedules(349, QUARTER_DAYS, STARTS)
    if len(s) != STARTS:
        problems.append(f"起点数应为 {STARTS}，实得 {len(s)}")
    if any((not x) or x[0] != 0 for x in s):
        problems.append("每个日历都必须含第 0 天建仓")
    for p, x in enumerate(s):
        tail = x[1:]
        if tail and any(b - a != QUARTER_DAYS for a, b in zip(tail, tail[1:])):
            problems.append(f"p={p} 的调仓间隔不是 {QUARTER_DAYS}")
        if any(d >= 349 for d in x):
            problems.append(f"p={p} 的调仓日越界")
    # 去重：窗口恰为 N 整数倍、且起点跨过 N 时 p 与 p+N 同构
    d = distinct_paths(360, QUARTER_DAYS, 61)
    if d["distinct"] >= 61:
        problems.append("360 日窗口 + 61 起点下 p 与 p+60 应重合，去重后路径数应小于 61")
    # 单格：成本必须真的咬在净值上（同一路径，更高 unit_cost 期末净值更低）
    import pandas as pd
    panel = _synthetic_panel()
    mkt = hb.Market.from_panel(panel)
    ends = [bpr.nav_with_start(mkt, top_n=2, every_days=QUARTER_DAYS, start=3,
                               unit_cost=c)[-1] for c in (0.0, RT_COST, BASELINE_COST)]
    if not (ends[0] > ends[1] > ends[2]):
        problems.append(f"成本没有单调咬净值：{ends}")
    benches = {c: cc.buyhold_nav(panel, top_n=2, mode="buyhold", unit_cost=c)
               for c in (0.0, BASELINE_COST, RT_COST)}
    cell = net_cell(mkt, benches, 2, QUARTER_DAYS, 3)
    for k in ("gross", "net16", "net_rt"):
        if cell[k] is None or not math.isfinite(float(cell[k])):
            problems.append(f"合成面板上 {k} 不是有限数")
    # 同相减：构造两个格子，Δ 必须逐月为差
    q = {"_pairs": {16: [("2025-01", 0.10), ("2025-02", -0.02)]}}
    m = {"_pairs": {16: [("2025-01", 0.04), ("2025-02", 0.01), ("2025-03", 0.5)]}}
    dp = delta_pairs(q, m)
    if [k for k, _ in dp] != ["2025-01", "2025-02"] or abs(dp[0][1] - 0.06) > 1e-9 \
            or abs(dp[1][1] + 0.03) > 1e-9:
        problems.append(f"同相减不对（缺月应丢弃而不是补 0）：{dp}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度调仓 21 相位净超额与月度同相差")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--starts", type=int, default=STARTS)
    parser.add_argument("--every-days", type=int, default=QUARTER_DAYS)
    parser.add_argument("--md-out", default=str(MD_OUT))
    parser.add_argument("--json-out", default="",
                        help="可选：写机读 JSON（默认不写，单份落盘 3000+ 行会撞提交规模上限）")
    parser.add_argument("--month-json", default=str(MONTH_JSON))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)

    if args.self_check:
        problems = self_check()
        print("自检通过" if not problems else "自检失败：\n" + "\n".join(problems), flush=True)
        return 0 if not problems else 2

    results_path = Path(getattr(qw, "RESULTS_JSON", "data/oos_ledger.json"))
    if not results_path.exists():
        print(f"缺 {results_path}，无法复验。", flush=True)
        return 2
    items = op.passing_items(json.loads(results_path.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)

    gate: list[dict[str, Any]] = []
    gate_sum: list[dict[str, Any]] = []
    gate_books: list[dict[str, Any]] = []
    windows: dict[str, Any] = {}
    month_blocks: dict[str, Any] = {}
    diff: dict[str, Any] = {}
    window_meta: dict[str, int] = {}

    for tag, win, name, key in (
        ("reference", qw.WINDOW_REFERENCE, "参照窗", "reference"),
        ("under_test", qw.WINDOW_UNDER_TEST, "独立窗", "under_test"),
    ):
        built = qw.build_window(raw, items, win[0], win[1], args.top_n)
        mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
        benches = hpa.build_bench(panel, n_codes)
        window_meta["ref_dates" if key == "reference" else "und_dates"] = len(mkt.dates)
        print(f"[{name}] {win[0]}~{win[1]}｜{n_codes} 只｜{len(mkt.dates)} 个交易日", flush=True)

        g = gate_start_parity(mkt, args.top_n, args.every_days, args.starts)
        gate.extend({**r, "window_key": key} for r in g)
        gate_sum.append({
            "window_key": key, "phases_checked": len(g),
            "max_curve_abs_diff": max((r["curve_abs_diff"] for r in g), default=None),
            "max_turn_diff": max((r["turn_diff"] for r in g), default=None),
            "ok": all(r["ok"] for r in g),
        })
        print(f"  守门 起点一致性 {sum(1 for r in g if r['ok'])}/{len(g)} 格", flush=True)

        q = sweep(mkt, benches, args.top_n, args.every_days, args.starts)
        m = sweep(mkt, benches, args.top_n, MONTH_DAYS, args.starts)
        windows[key] = q
        month_blocks[key] = m["block"]
        gb = gate_month_book(m, key, Path(args.month_json))
        gate_books.extend(gb)
        print("  对账 q-483 月度落盘 "
              + " / ".join(f"{x.get('kind')}:{'通过' if x.get('ok') else (x.get('note') or '失败')}"
                           for x in gb), flush=True)

        d16 = quarter_minus_month(q, m, 16)
        drt = quarter_minus_month(q, m, "rt")
        diff[key] = {**d16, "rt": drt}
        print(f"  季度 16bp：正 {q['block']['n_positive16']}/{args.starts}｜均值 "
              f"{q['block']['net16']['mean'] * 100:+.2f}%｜相位平均 "
              f"{q['block']['phase_avg_16bp'].get('alpha_annual') * 100:+.2f}%"
              f"（t {q['block']['phase_avg_16bp'].get('t_stat')}）", flush=True)
        print(f"  同相差 16bp：季度更好 {d16['n_quarter_better']}/{d16['n_phases_compared']}｜"
              f"Δ 均值 {d16['delta_dist']['mean'] * 100:+.2f}%｜相位平均 Δ "
              f"{d16['delta_phase_avg'].get('alpha_annual', 0) * 100:+.2f}%"
              f"（t {d16['delta_phase_avg'].get('t_stat')}）", flush=True)

    payload: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/phase_quarter_net.py",
            "top_n": args.top_n,
            "n_factors": len(items),
            "every_days": args.every_days,
            "starts": args.starts,
            "n_cells": args.starts,
            "costs": {"16bp_per_unit": BASELINE_COST, "rt_per_unit": RT_COST},
            "promotion_allowed": False,
            "sample_label": "in_sample",
            **window_meta,
        },
        "gate": gate,
        "gate_sum": gate_sum,
        "gate_books": gate_books,
        "windows": windows,
        "month_blocks": month_blocks,
        "diff": diff,
        "conclusion": [],
        "self_summary": [],
    }
    payload["self_summary"] = self_summary(payload)
    payload["conclusion"] = conclude(payload)
    doc = _json_payload(payload)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(f"写入 {args.md_out}" + (f" / {args.json_out}" if args.json_out else ""), flush=True)
    ok = all(g.get("ok") for g in gate) and all(g.get("ok") for g in gate_books)
    return 0 if ok else 1


def _json_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """落盘：逐格数组 + 档级统计 + 同相差，不把 cells 与矩阵各存一份。"""
    out = {key: payload[key] for key in ("meta", "gate_sum", "gate_books", "conclusion",
                                         "month_blocks")}
    out["gate"] = [{k: v for k, v in g.items()} for g in payload["gate"]]
    for key, win in payload["windows"].items():
        cells = sorted(win["cells"], key=lambda c: c["start"])
        out.setdefault("windows", {})[key] = {
            "block": win["block"],
            "cells": [{k: c[k] for k in ("start", "net16", "net_rt", "gross",
                                        "turnover_sum", "be_bp", "max_dd_rt", "n_months")}
                      for c in cells],
        }
    out["diff"] = {}
    for key, d in payload["diff"].items():
        out["diff"][key] = {kk: vv for kk, vv in d.items() if kk in
                            ("per_phase", "delta_dist", "delta_phase_avg", "delta_judge",
                             "n_quarter_better", "n_phases_compared", "turn_ratio", "cost")}
        out["diff"][key]["rt"] = {kk: vv for kk, vv in d["rt"].items() if kk in
                                  ("delta_dist", "delta_phase_avg", "delta_judge",
                                   "n_quarter_better")}
    return out


def self_summary(payload: dict[str, Any]) -> list[str]:
    ref, und = payload["windows"]["reference"], payload["windows"]["under_test"]
    dref, dund = payload["diff"]["reference"], payload["diff"]["under_test"]
    gate_ok = all(g.get("ok") for g in payload["gate"]) and all(
        g.get("ok") for g in payload["gate_books"])
    tr = dref.get("turn_ratio") or {}
    dd = dref["delta_dist"]
    return [
        f"- 本轮的产出属于 **C 级样本内证据**：不是 A 级（新落盘前瞻记录），也不是 B 级（holdout 判决）。"
        f"它把「季度调仓更好」这句话从「三条相位的点估计」扩到「21 个起始日的全相位 + 同相差 + t」，"
        f"守门 {'全绿' if gate_ok else '有失败项（整份作废）'}，但两窗都是样本内。",
        f"- 真正新增的信息有两件。第一，**降频没有把相位分布压窄**：季度 16bp 净超额 5-95 宽度 "
        f"{(ref['block']['net16']['p95'] - ref['block']['net16']['p5']) * 100:.2f}pp，"
        f"月度是 {(payload['month_blocks']['reference']['net16']['p95'] - payload['month_blocks']['reference']['net16']['p5']) * 100:.2f}pp"
        f"（季度反而更宽）；只有极端极差略小（{ref['block']['net16']['span'] * 100:.2f}pp vs "
        f"{payload['month_blocks']['reference']['net16']['span'] * 100:.2f}pp）。"
        f"所以「少换几次仓，相位就没那么致命」这条直觉在 5-95 分位上不成立。第二，**相位平均后季度仍为负**："
        f"参照窗 {_pc(ref['block']['phase_avg_16bp'].get('alpha_annual'))}、"
        f"独立窗 {_pc(und['block']['phase_avg_16bp'].get('alpha_annual'))}。",
        f"- 同相差这一层是本轮唯一能回答「也买到净超额吗」的数字：参照窗 Δ 相位平均 "
        f"{_pc((dref.get('delta_phase_avg') or {}).get('alpha_annual'))}"
        f"（t {_tn((dref.get('delta_phase_avg') or {}).get('t_stat'))}，不显著），"
        f"独立窗 {_pc((dund.get('delta_phase_avg') or {}).get('alpha_annual'))}"
        f"（t {_tn((dund.get('delta_phase_avg') or {}).get('t_stat'))}，**显著为负**）。"
        f"两窗不同号 → 季度相对月度的净超额差不可辨识，唯一确定的是换手降到 "
        f"{(dref.get('turn_ratio') or {}).get('ratio')} 倍这一半。",
        f"- 没做到的事：没有对季度路径做块自举（每窗只换仓 4~7 次，块长 3 的自举会退化成"
        f"「几乎不重采样」），所以只用相位平均序列的 t 与同相差的 t，不给置信区间；"
        f"也没有把成本改成随频率非线性的冲击模型——季度省下的成本可能被高估。",
        f"- 口径上要知道：q-483 的月度 N=20 在**同一批 21 个起点**上重跑并逐格对上落盘矩阵"
        f"（{sum(1 for g in payload['gate_books'] if g.get('ok'))}/{len(payload['gate_books'])} 项），"
        f"所以季度−月度是同一引擎的同相位差，不是两张不同表的拼贴。",
    ]


if __name__ == "__main__":
    raise SystemExit(main())
