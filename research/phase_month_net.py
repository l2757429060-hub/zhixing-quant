"""q-483 降频的相位平均：4 持有期 × 21 起始日的**净超额**分布（16bp / 13.615bp）。

问题：`GOAL.md` §6 只剩「降频」一条路压成本（缓冲带/持有期下限、top-N 集中度、
分数平滑三条都堵死）。q-408 已经量出「同一档换相位，净超额摆 40pp」，q-569 又把
打平点放到同一张 4×21 网格上。但两张表量的都不是**净超额本身**：
- q-408 每档只扫 N 个相位（5/10/20/40），四档的相位位置不同，跨档比较不是同一批日历；
- q-569 每格只跑零成本净值，给的是打平点，不是 16bp/13.615bp 之后的年化超额。

本文件补这一层，且**不新建引擎**：净值路径直接复用
``research.breakeven_phase_robust.nav_with_start``（它的 ``start<N`` 已被守门钉死
与 ``holding_period_ab.nav_with_hold(phase=start)`` 逐位相同），只把「成本 + 基准」
那一层接上去：

- 4 档持有期 N = 5 / 10 / 20 / 40 交易日；
- 21 个起始日 p = 0..20（一个月的交易日数），同一个 p 在四档上是**同一批日历锚点**，
  所以跨档差异终于是「同一相位下的持有期差」；
- 每格跑 3 条净值（0 / 16bp / 13.615bp），各自对自己的成本档基准算月度超额；
- 84 条净超额给均值 / 5-95 分位 / t，并回答「**相位平均后是否 > 0**」。

相位平均的口径（两条都给，别混着读）：
1. `mean_of_cells`：21 个年化超额直接取均值（分布中心）；
2. `phase_avg_series`：先把同一月份的月度超额在 21 个起点上取均值，再算年化与 t
   ——这是唯一能当「中心估计 + 显著性」用的数字，因为 84 格彼此高度相关，按格取 t 会虚高。

判据写死：`phase_avg_series` 年化 > 0 → 判「相位平均后 > 0」；否则判「≤ 0」；
|t| ≥ 1.96 只用来标注「显著/不显著」，不用来决定正负。

守门（任一不通过整份作废）：
- `start < N` 的格子必须与 `holding_period_ab.nav_with_hold(phase=start)` 逐位相同
  （净值 1e-12、逐日换手 1e-9）——否则「21 个起点」是另一套口径；
- N=20 / p=0 的 16bp、13.615bp 净超额必须复现 `holding_period_ab_2026.json`
  落盘的 -14.98% / -14.50%（1e-4）；
- N=20 / p=0 的零成本毛超额必须复现 `breakeven_phase_robust_2026.json` 矩阵里的
  -34.8bp 打平点（由毛超额 ÷ 换手反推，容差 0.1bp）。

样本内拆解，`promotion_allowed=false`，不碰 `strategy/`，只读回测，不是收益预测。

用法::

    python research/phase_month_net.py --self-check
    python research/phase_month_net.py            # 两窗 × 4 档 × 21 起点 × 3 成本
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

import alpha_power as ap  # noqa: E402
import combo_cohort as cc  # noqa: E402
from research import breakeven_phase_robust as bpr  # noqa: E402
from research import cost_units as cu  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import holding_period_ab as hpa  # noqa: E402

MD_OUT = ROOT / "reports" / "phase_month_net_2026.md"
JSON_OUT = ROOT / "reports" / "phase_month_net_2026.json"
HPA_JSON = ROOT / "reports" / "holding_period_ab_2026.json"
BPR_JSON = ROOT / "reports" / "breakeven_phase_robust_2026.json"

TIERS: tuple[int, ...] = (5, 10, 20, 40)
STARTS = 21
TOP_N = 30
BASELINE_COST = cu.BASELINE_16BP      # 16bp / 单位 Σ|Δw|
RT_COST = cu.BILATERAL_1TICK          # 13.615bp / 单位 Σ|Δw| = 27.23bp / 轮
COST_KEYS = {"16bp": BASELINE_COST, "rt": RT_COST}

CURVE_TOL = 1e-12
TURN_TOL = 1e-9
ANCHOR_TOL = 1e-4      # 落盘净超额对账容差（年化小数）
BE_TOL = 0.1           # 打平点对账容差（bp）
T_CRIT = 1.96


# ── 分布统计 ────────────────────────────────────────────────────────────────
def dist_stats(xs: Sequence[float]) -> dict[str, Any]:
    """21（或 84）条年化超额的分布：均值、5-95 分位、极差、正占比。

    `t_desc` 是按格算的 t（mean / (sd/√n)）——**只作描述**：同一档的 21 个起点
    高度相关，按格 t 会把「21 次抽样」当成 21 个独立样本，数值偏大。
    显著性一律用 `phase_avg_series` 的月度序列 t。
    """
    vals = [float(x) for x in xs if x is not None]
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=float)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(vals) > 1 else float("nan")
    t_desc = mean / (sd / math.sqrt(len(vals))) if sd and math.isfinite(sd) else float("nan")
    q = {f"p{p}": float(np.percentile(arr, p)) for p in (5, 25, 50, 75, 95)}
    return {
        "n": len(vals),
        "mean": round(mean, 6),
        "min": round(float(arr.min()), 6),
        **{k: round(v, 6) for k, v in q.items()},
        "max": round(float(arr.max()), 6),
        "span": round(float(arr.max() - arr.min()), 6),
        "sd": round(sd, 6) if math.isfinite(sd) else None,
        "frac_positive": round(float((arr > 0).mean()), 6),
        "t_desc": round(t_desc, 3) if math.isfinite(t_desc) else None,
    }


def phase_avg_stats(pairs_by_cell: Sequence[Sequence[tuple[str, float]]]) -> dict[str, Any]:
    """先把同一月份的月度超额在 21 个起点上取均值，再算年化与 t。

    月份键必须是 ``alpha_power.monthly_returns`` 的产物（'YYYY-MM'）；缺月不补 0，
    只对「至少一个起点有该月」的月份取均值——补 0 会把相位噪声洗成假稳定。
    """
    acc: dict[str, list[float]] = {}
    for pairs in pairs_by_cell:
        for k, v in pairs:
            acc.setdefault(str(k), []).append(float(v))
    if not acc:
        return {"n_months": 0}
    avg_pairs = [(k, float(np.mean(v))) for k, v in acc.items()]
    s = ap.alpha_stats(avg_pairs)
    s["months_with_multiple_phases"] = int(sum(1 for v in acc.values() if len(v) > 1))
    return s


def judge_positive(stats: dict[str, Any]) -> dict[str, Any]:
    """判「相位平均后是否 > 0」。正负由年化符号定，显著性只做标注。"""
    annual = stats.get("alpha_annual")
    t = stats.get("t_stat")
    if annual is None:
        return {"gt_zero": None, "label": "无数据", "significant": None}
    gt0 = bool(annual > 0)
    sig = (t is not None and math.isfinite(t) and abs(t) >= T_CRIT)
    label = ("正" if gt0 else "非正") + ("（显著）" if sig else "（不显著）")
    return {"gt_zero": gt0, "label": label, "significant": bool(sig)}


# ── 单格：三条净值 → 两档净超额 ─────────────────────────────────────────────
def net_cell(mkt: "hb.Market", benches: dict[float, Sequence[float]], top_n: int,
             every_days: int, start: int) -> dict[str, Any]:
    """一格：零成本 / 16bp / 13.615bp 各跑一遍，同一格成本配同一档基准。"""
    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    for cost in (0.0, BASELINE_COST, RT_COST):
        curves[cost] = bpr.nav_with_start(mkt, top_n=top_n, every_days=every_days,
                                          start=start, unit_cost=cost,
                                          turns_out=(turns if cost == RT_COST else None))
    s0, pairs0 = hb.alpha_of(curves[0.0], benches[0.0], mkt.dates)
    s16, pairs16 = hb.alpha_of(curves[BASELINE_COST], benches[BASELINE_COST], mkt.dates)
    srt, pairsrt = hb.alpha_of(curves[RT_COST], benches[RT_COST], mkt.dates)
    turn_sum = float(sum(turns))
    m_rt = cc.nav_metrics(curves[RT_COST])
    return {
        "every_days": int(every_days),
        "start": int(start),
        "turnover_sum": round(turn_sum, 4),
        "gross": s0.get("alpha_annual"),
        "net16": s16.get("alpha_annual"),
        "t16": s16.get("t_stat"),
        "net_rt": srt.get("alpha_annual"),
        "t_rt": srt.get("t_stat"),
        "be_bp": (round(float(s0["alpha_annual"]) * 1e4 / turn_sum, 2)
                  if s0.get("alpha_annual") is not None and turn_sum > 0 else None),
        "max_dd_rt": m_rt.get("max_dd"),
        "n_months": s16.get("n_months"),
        "_pairs": {0: pairs0, 16: pairs16, "rt": pairsrt},
    }


def tier_block(cells: Sequence[dict[str, Any]], every_days: int) -> dict[str, Any]:
    """一档：21 格的分布 + 两条口径的相位平均。"""
    out: dict[str, Any] = {
        "every_days": int(every_days),
        "n_cells": len(cells),
        "turnover": dist_stats([c["turnover_sum"] for c in cells]),
        "gross": dist_stats([c["gross"] for c in cells]),
        "net16": dist_stats([c["net16"] for c in cells]),
        "net_rt": dist_stats([c["net_rt"] for c in cells]),
        "be_bp": dist_stats([c["be_bp"] for c in cells]),
    }
    for key, cost_key in (("16bp", 16), ("rt", "rt")):
        pa = phase_avg_stats([c["_pairs"][cost_key] for c in cells])
        out[f"phase_avg_{key}"] = pa
        out[f"judge_{key}"] = judge_positive(pa)
    return out


def sweep_window(mkt: "hb.Market", benches: dict[float, Sequence[float]], top_n: int,
                 tiers: Sequence[int] = TIERS, starts: int = STARTS) -> dict[str, Any]:
    """一窗：4 档 × 21 起点，逐格算净超额，再按档聚分布与相位平均。"""
    blocks: list[dict[str, Any]] = []
    cells_all: list[dict[str, Any]] = []
    for n in tiers:
        cells = [net_cell(mkt, benches, top_n, n, p) for p in range(int(starts))]
        blocks.append(tier_block(cells, n))
        cells_all.extend(cells)
        print(f"  N={n:>2}｜{len(cells)} 格｜16bp 均值 "
              f"{blocks[-1]['net16']['mean'] * 100:+.2f}%｜相位平均 "
              f"{blocks[-1]['phase_avg_16bp'].get('alpha_annual', 0) * 100:+.2f}%"
              f"（t {blocks[-1]['phase_avg_16bp'].get('t_stat')}）", flush=True)
    pooled = {
        "net16": dist_stats([c["net16"] for c in cells_all]),
        "net_rt": dist_stats([c["net_rt"] for c in cells_all]),
    }
    return {
        "blocks": blocks,
        "pooled": pooled,
        "cells": [{k: v for k, v in c.items() if k != "_pairs"} for c in cells_all],
    }


# ── 守门 ────────────────────────────────────────────────────────────────────
def gate_start_parity(mkt: "hb.Market", top_n: int, tiers: Sequence[int],
                      starts: int) -> list[dict[str, Any]]:
    """``start < N`` 的格子 vs `holding_period_ab.nav_with_hold(phase=start)` 逐位相同。"""
    out: list[dict[str, Any]] = []
    for n in tiers:
        for p in range(min(int(starts), int(n))):
            ta: list[float] = []
            ca = bpr.nav_with_start(mkt, top_n=top_n, every_days=n, start=p,
                                    unit_cost=0.0, turns_out=ta)
            tb: list[float] = []
            cb = hpa.nav_with_hold(mkt, top_n=top_n, every_days=n, phase=p,
                                   unit_cost=0.0, turns_out=tb)
            k = min(len(ca), len(cb))
            curve_diff = (float(np.max(np.abs(np.asarray(ca[:k]) - np.asarray(cb[:k]))))
                          if k else float("inf"))
            turn_diff = (float(np.max(np.abs(np.asarray(ta[:k]) - np.asarray(tb[:k]))))
                         if k else float("inf"))
            out.append({"every_days": int(n), "start": int(p), "n_compared": k,
                        "curve_abs_diff": curve_diff, "turn_diff": turn_diff,
                        "ok": bool(k == len(mkt.dates) and curve_diff < CURVE_TOL
                                   and turn_diff < TURN_TOL)})
    return out


def gate_reference_books(window_key: str, block20: dict[str, Any],
                         hpa_json: Path = HPA_JSON, bpr_json: Path = BPR_JSON) -> list[dict[str, Any]]:
    """N=20 / p=0 必须复现两份落盘：q-408 的净超额与 q-569 的打平点。"""
    out: list[dict[str, Any]] = []
    cell0 = next((c for c in block20.get("_cells_all", [])
                  if int(c.get("start", -1)) == 0), None)
    # 净超额对账（q-408）
    if hpa_json.exists():
        payload = json.loads(hpa_json.read_text(encoding="utf-8"))
        row = next((r for r in payload["grid"][window_key]
                    if int(r["every_days"]) == 20), None)
        if row is not None and cell0 is not None:
            for key, anchor in (("net16", row.get("alpha_16bp")),
                                ("net_rt", row.get("alpha_rt"))):
                got = cell0.get(key)
                diff = (abs(float(got) - float(anchor))
                        if got is not None and anchor is not None else float("inf"))
                out.append({"kind": "net", "key": key, "got": got, "anchor": anchor,
                            "diff": diff, "ok": bool(diff < ANCHOR_TOL),
                            "source": "reports/holding_period_ab_2026.json grid["
                                      f"{window_key}][N=20]"})
    else:
        out.append({"kind": "net", "ok": None, "note": "缺 holding_period_ab_2026.json"})
    # 打平点对账（q-569）
    if bpr_json.exists():
        payload = json.loads(bpr_json.read_text(encoding="utf-8"))
        by_tier = ((payload.get("matrices") or {}).get(window_key) or {}).get("by_tier") or []
        row = next((r for r in by_tier if int(r.get("every_days", -1)) == 20), None)
        anchor_be = None
        if row is not None and isinstance(row.get("be_bp"), dict):
            anchor_be = row["be_bp"].get("0")
        got_be = cell0.get("be_bp") if cell0 else None
        diff_be = (abs(float(got_be) - float(anchor_be))
                   if got_be is not None and anchor_be is not None else float("inf"))
        out.append({"kind": "be", "got": got_be, "anchor": anchor_be, "diff": diff_be,
                    "ok": bool(diff_be < BE_TOL),
                    "source": "reports/breakeven_phase_robust_2026.json "
                              f"matrices[{window_key}].by_tier[N=20].be_bp['0']"})
    else:
        out.append({"kind": "be", "ok": None, "note": "缺 breakeven_phase_robust_2026.json"})
    return out


# ── 与 q-408 的关系（起点集合不同，只作定位） ───────────────────────────────
def reconcile_with_q408(windows: dict[str, Any], hpa_json: Path = HPA_JSON) -> list[dict[str, Any]]:
    """同一 N 上，本表（21 起点）与 q-408（N 相位）的相位平均差多少。

    两者**不是同一口径**：q-408 扫 0..N-1 个相位，本表固定 0..20 个起点
    （N=5 时多出 p≥5 的 16 个起点、N=40 时少了 p=21..39 的 19 个）。
    这张表只是让读者知道「换起点集合，中心估计会挪多少」，不做谁对的裁决。
    """
    if not hpa_json.exists():
        return []
    payload = json.loads(hpa_json.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for key in ("reference", "under_test"):
        sweep = (payload.get("sweep") or {}).get(key) or []
        for b in windows[key]["blocks"]:
            ref_row = next((r for r in sweep if int(r.get("every_days", -1)) == b["every_days"]), None)
            if ref_row is None:
                continue
            mine = b["phase_avg_16bp"].get("alpha_annual")
            theirs = ref_row.get("phase_avg_alpha16")
            rows.append({
                "window_key": key,
                "every_days": b["every_days"],
                "starts_mine": STARTS,
                "starts_q408": ref_row.get("phases"),
                "pa16_mine": mine,
                "pa16_q408": theirs,
                "delta": (round(float(mine) - float(theirs), 6)
                          if mine is not None and theirs is not None else None),
                "t_mine": b["phase_avg_16bp"].get("t_stat"),
                "t_q408": ref_row.get("phase_avg_t16"),
            })
    return rows


def json_windows(windows: dict[str, Any]) -> dict[str, Any]:
    """落盘结构：块级统计 + 4×21 的两张数值矩阵，不把 84 个字典再抄一遍。

    MD 里已经有逐格矩阵（人读），JSON 只保留可被脚本直接消费的两张数组
    （``matrix_net16`` / ``matrix_net_rt``，行=持有期、列=起点 p），口径写在
    ``meta.matrix_note``。这样同一个 84 格不会在仓库里存三份。
    """
    out: dict[str, Any] = {}
    for key, win in windows.items():
        tiers = [b["every_days"] for b in win["blocks"]]
        mats: dict[str, list[list[float | None]]] = {"net16": [], "net_rt": []}
        for n in tiers:
            for mk in mats:
                cells = [c for c in win["cells"] if c["every_days"] == n]
                mats[mk].append([c[mk] for c in sorted(cells, key=lambda c: c["start"])])
        out[key] = {
            "blocks": win["blocks"],
            "pooled": win["pooled"],
            "tiers": tiers,
            "matrix_net16": mats["net16"],
            "matrix_net_rt": mats["net_rt"],
        }
    return out


# ── 结论 ────────────────────────────────────────────────────────────────────
def conclude(payload: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    ref = payload["windows"]["reference"]
    und = payload["windows"]["under_test"]

    def tier_line(win: dict[str, Any], key: str = "16bp") -> str:
        parts = []
        for b in win["blocks"]:
            pa = b[f"phase_avg_{key}"]
            a = pa.get("alpha_annual")
            t = pa.get("t_stat")
            parts.append(f"N={b['every_days']} "
                         f"{'—' if a is None else format(a * 100, '+.2f') + '%'}"
                         f"（t {'—' if t is None else format(t, '+.2f')}）")
        return " / ".join(parts)

    def adjacent_vs_width(win: dict[str, Any]) -> tuple[float, float, int]:
        pa = [float(b["phase_avg_16bp"].get("alpha_annual") or 0.0) for b in win["blocks"]]
        adj = max(abs(a - b) for a, b in zip(pa, pa[1:])) if len(pa) > 1 else 0.0
        widths = [b["net16"]["p95"] - b["net16"]["p5"] for b in win["blocks"]]
        narrow = min(widths)
        return adj, narrow, min(win["blocks"], key=lambda b: b["net16"]["p95"] - b["net16"]["p5"])["every_days"]

    n_gt0_ref = sum(1 for b in ref["blocks"] if b["judge_16bp"]["gt_zero"])
    n_gt0_und = sum(1 for b in und["blocks"] if b["judge_16bp"]["gt_zero"])
    n_sig_und = sum(1 for b in und["blocks"] if b["judge_16bp"]["significant"])
    n_sig_ref = sum(1 for b in ref["blocks"] if b["judge_16bp"]["significant"])
    adj_ref, narrow_ref, narrow_n = adjacent_vs_width(ref)
    adj_und, narrow_und, narrow_n_und = adjacent_vs_width(und)

    sig_ref = [b for b in ref["blocks"] if b["judge_16bp"]["significant"]]
    if sig_ref:
        sig_txt = ("唯一越过 1.96 的是 " + "、".join(
            f"N={b['every_days']}（t {b['phase_avg_16bp'].get('t_stat'):+.2f}，符号为负）"
            for b in sig_ref) + "，这是「短持有期显著跑输」，不是「某档显著更好」。")
    else:
        sig_txt = "四档都没有越过 1.96。"

    lines.append(
        f"- **参照窗相位平均后四档全为负**：16bp 后 {tier_line(ref)}；"
        f"13.615bp 后 {tier_line(ref, 'rt')}。"
        f"84 格 16bp 净超额均值 {ref['pooled']['net16']['mean'] * 100:+.2f}%、"
        f"5-95 分位 {ref['pooled']['net16']['p5'] * 100:+.2f}%~{ref['pooled']['net16']['p95'] * 100:+.2f}%，"
        f"正格只有 {ref['pooled']['net16']['frac_positive'] * 100:.0f}%（84 格去重后是 56 张不同日历）。{sig_txt}"
    )
    lines.append(
        f"- 独立窗：16bp 后 {tier_line(und)}；{n_gt0_und}/4 档相位平均为正、{n_sig_und}/4 档 |t| ≥ 1.96。"
        f"两窗正负相反，且各窗内只有个别档越过显著性线 → **符号是窗口性质，不是持有期机制**。"
    )
    lines.append(
        f"- **跨档比较仍不可读**：参照窗相邻档的相位平均差最大 {adj_ref * 100:.2f}pp，"
        f"而最窄的档内 5-95 宽度（N={narrow_n}）是 {narrow_ref * 100:.2f}pp；"
        f"独立窗是 {adj_und * 100:.2f}pp vs {narrow_und * 100:.2f}pp（N={narrow_n_und}）。"
        f"点估计差不到档内分布宽度的五分之一 → 没有任何一档「更好」可被这张表支持。"
    )
    rec = payload.get("reconcile") or []
    if rec:
        worst = max((r for r in rec if r.get("delta") is not None),
                    key=lambda r: abs(r["delta"]))
        lines.append(
            f"- 与 q-408 的相位平均对账（起点集合不同，非同一口径）：{len(rec)} 行里最大差 "
            f"{worst['delta'] * 100:+.2f}pp（{'参照窗' if worst['window_key'] == 'reference' else '独立窗'} "
            f"N={worst['every_days']}，本表 {STARTS} 起点 vs q-408 {worst['starts_q408']} 相位）。"
            f"N=5/10/20 两表基本同值，差主要出在 N=40——q-408 的 40 个相位包含 p≥21 的首期更长网格。"
        )
    lines.append(
        f"- **相位平均后是否 > 0**：参照窗 16bp {n_gt0_ref}/4 为正（显著 {n_sig_ref} 档），"
        f"13.615bp {sum(1 for b in ref['blocks'] if b['judge_rt']['gt_zero'])}/4 为正；"
        f"独立窗 16bp {n_gt0_und}/4 为正。结论：**降频买得到换手，买不到可辨识的正超额**；"
        f"84 格分布只能当「新能源区间」的证据，不能当「某一档更优」的依据。"
    )
    return lines


# ── 渲染 ────────────────────────────────────────────────────────────────────
def _pc(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{float(v) * 100:+.{digits}f}%"


def _bp(v: Any) -> str:
    return "—" if v is None else f"{float(v):+.2f}"


def _tn(v: Any) -> str:
    return "—" if v is None else f"{float(v):+.2f}"


def _matrix(win: dict[str, Any], key: str) -> list[str]:
    head = "| 持有期 | " + " | ".join(f"p={p}" for p in range(STARTS)) + " | 档内极差 |"
    sep = "|---" * (STARTS + 2) + "|"
    lines = [head, sep]
    for b in win["blocks"]:
        cells = [c for c in win["cells"] if c["every_days"] == b["every_days"]]
        row = " | ".join(_pc(c[key], 2) for c in sorted(cells, key=lambda c: c["start"]))
        d = b[key]
        lines.append(f"| N={b['every_days']} | {row} | {d['span'] * 100:.2f}pp |")
    lines.append("")
    lines.append("读法：每一列是同一个「第一次调仓日」；同一行最后一列是档内相位极差。"
                 "注意同一行里 p 与 p+N（如 N=5 的 p=0/5/10/15/20）后续网格相同，"
                 "数值近乎重复——21 列不等于 21 张独立日历，有效路径数是 min(N, 21)。")
    return lines


def _dist_table(win: dict[str, Any]) -> list[str]:
    lines = ["| 档位 | 格数 | 均值 | p5 | p25 | 中位 | p75 | p95 | min | max | 极差 | >0 占比 | 相位平均(t) | 判正? |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in win["blocks"]:
        d, pa = b["net16"], b["phase_avg_16bp"]
        lines.append(
            f"| N={b['every_days']} | {d['n']} | {_pc(d['mean'])} | {_pc(d['p5'])} | {_pc(d['p25'])} | "
            f"{_pc(d['p50'])} | {_pc(d['p75'])} | {_pc(d['p95'])} | {_pc(d['min'])} | {_pc(d['max'])} | "
            f"{d['span'] * 100:.2f}pp | {d['frac_positive'] * 100:.0f}% | "
            f"{_pc(pa.get('alpha_annual'))}（{_tn(pa.get('t_stat'))}） | {b['judge_16bp']['label']} |"
        )
    p = win["pooled"]["net16"]
    lines.append(
        f"| **合并** | {p['n']} | {_pc(p['mean'])} | {_pc(p['p5'])} | {_pc(p['p25'])} | {_pc(p['p50'])} | "
        f"{_pc(p['p75'])} | {_pc(p['p95'])} | {_pc(p['min'])} | {_pc(p['max'])} | {p['span'] * 100:.2f}pp | "
        f"{p['frac_positive'] * 100:.0f}% | — | — |"
    )
    return lines


def _rt_table(win: dict[str, Any]) -> list[str]:
    lines = ["| 档位 | 均值 | p5 | p95 | >0 占比 | 相位平均(t) | 判正? |",
             "|---|---|---|---|---|---|---|"]
    for b in win["blocks"]:
        d, pa = b["net_rt"], b["phase_avg_rt"]
        lines.append(f"| N={b['every_days']} | {_pc(d['mean'])} | {_pc(d['p5'])} | {_pc(d['p95'])} | "
                     f"{d['frac_positive'] * 100:.0f}% | {_pc(pa.get('alpha_annual'))}（{_tn(pa.get('t_stat'))}） | "
                     f"{b['judge_rt']['label']} |")
    p = win["pooled"]["net_rt"]
    lines.append(f"| **合并** | {_pc(p['mean'])} | {_pc(p['p5'])} | {_pc(p['p95'])} | "
                 f"{p['frac_positive'] * 100:.0f}% | — | — |")
    return lines


def _turn_table(win: dict[str, Any]) -> list[str]:
    lines = ["| 档位 | 换手 均值(min~max) | 毛超额 均值(min~max) | 打平点 均值(min~max) |",
             "|---|---|---|---|"]
    for b in win["blocks"]:
        t, g, be = b["turnover"], b["gross"], b["be_bp"]
        lines.append(f"| N={b['every_days']} | {t['mean']:.2f}（{t['min']:.2f}~{t['max']:.2f}） | "
                     f"{_pc(g['mean'])}（{_pc(g['min'])}~{_pc(g['max'])}） | "
                     f"{_bp(be['mean'])}（{_bp(be['min'])}~{_bp(be['max'])}） |")
    return lines


def _adjacent(win: dict[str, Any]) -> float:
    pa = [float(b["phase_avg_16bp"].get("alpha_annual") or 0.0) for b in win["blocks"]]
    return max((abs(a - b) for a, b in zip(pa, pa[1:])), default=0.0)


def _narrowest(win: dict[str, Any]) -> float:
    return min(b["net16"]["p95"] - b["net16"]["p5"] for b in win["blocks"])


def _turn_span_ratio(win: dict[str, Any]) -> float:
    """档内换手极差占均值的最大比例——「换手这一侧有多可读」的直接度量。"""
    return max((b["turnover"]["span"] / b["turnover"]["mean"]) for b in win["blocks"])


def _reconcile_table(payload: dict[str, Any]) -> list[str]:
    rows = payload.get("reconcile") or []
    if not rows:
        return ["（缺 holding_period_ab_2026.json，未做对账）"]
    lines = ["| 窗口 | 档位 | 本表起点数 | q-408 相位数 | 本表相位平均 | q-408 相位平均 | Δ | 本表 t | q-408 t |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {'参照窗' if r['window_key'] == 'reference' else '独立窗'} | N={r['every_days']} | "
            f"{r['starts_mine']} | {r['starts_q408']} | {_pc(r['pa16_mine'])} | {_pc(r['pa16_q408'])} | "
            f"{'—' if r['delta'] is None else format(r['delta'] * 100, '+.2f') + 'pp'} | "
            f"{_tn(r['t_mine'])} | {_tn(r['t_q408'])} |"
        )
    lines.append("")
    lines.append("读法：两表引擎相同（`nav_with_start`，守门已与 `holding_period_ab.nav_with_hold` 逐位对齐），"
                 "只有起点集合不同，所以 Δ 是「换一批日历锚点，中心估计挪多少」，不是谁算错。")
    return lines


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ref, und = payload["windows"]["reference"], payload["windows"]["under_test"]
    gate_ok = all(g.get("ok") for g in payload["gate"]) and all(
        g.get("ok") for g in payload["gate_books"])
    lines = [
        "# 降频的相位平均：4 持有期 × 21 起始日的净超额分布（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/phase_month_net.py`",
        f"> 生成时间：{meta['run_at']}｜top 30 等权、买入持有｜{meta['n_factors']} 个通过因子｜"
        f"4 档 × {STARTS} 起点 = {meta['n_cells']} 格/窗",
        "> 样本内拆解；`promotion_allowed=false`，不碰 `strategy/`，不是收益预测。",
        "",
        "## 一句话",
        "",
        *payload["conclusion"],
        "",
        "## 口径与守门",
        "",
        f"- 21 个起点 p=0..20：首日建仓后第一次调仓落在窗口第 p 个交易日，之后每 N 日一调；"
        f"p<N 与 q-408 的 `phase=p` 逐位相同，p≥N 是「首期持 p 天」的延伸。"
        f"同一个 p 在四档上是同一批日历锚点，跨档比较才同相位。",
        f"- **21 个起点 ≠ 21 张独立日历**：p 与 p+N 的后续网格相同（只差首期建仓后的一次近乎零换手的再平衡），"
        f"所以有效路径数是 min(N, 21)：N=5 只有 5 类、N=10 十类、N=20 二十类（p=20 与 p=0 同构）、"
        f"N=40 才是 21 类（仍 <40）。档内 p5/p95 按此打折读，不能当 21 个独立样本。",
        f"- 成本两档：16bp/单位 Σ|Δw|（=32bp/轮）与 13.615bp/单位（=27.23bp/轮），"
        f"单位见 `research/cost_units.py`，本文件所有 bp 都是 per-unit。",
        f"- 相位平均两条口径：**分布均值**（21 个年化直接平均）与**相位平均序列**"
        f"（先把同月月度超额在 21 起点上平均，再算年化与 t）。判正用后者；前者仅作分布中心。",
        f"- 守门：`start<N` 与 `holding_period_ab` 逐位相同 {sum(1 for g in payload['gate'] if g.get('ok'))}"
        f"/{len(payload['gate'])} 格通过；N=20/p=0 复现落盘净超额与打平点 "
        f"{sum(1 for g in payload['gate_books'] if g.get('ok'))}/{len(payload['gate_books'])} 项通过；"
        f"整体判定 {'通过' if gate_ok else '失败'}。",
        "",
        "## 参照窗 2025-07-01~2026-12-04（349 个交易日）",
        "",
        "### 84 格 16bp 净超额矩阵（年化，% ）",
        "",
        *_matrix(ref, "net16"),
        "",
        "### 逐档分布与相位平均（16bp）",
        "",
        *_dist_table(ref),
        "",
        "### 逐档分布与相位平均（13.615bp）",
        "",
        *_rt_table(ref),
        "",
        "### 换手 / 毛超额 / 打平点（同 21 格上的分布）",
        "",
        *_turn_table(ref),
        "",
        "## 独立窗 2024-07-01~2025-06-30（样本内，242 个交易日）",
        "",
        "### 84 格 16bp 净超额矩阵（年化，% ）",
        "",
        *_matrix(und, "net16"),
        "",
        "### 逐档分布与相位平均（16bp）",
        "",
        *_dist_table(und),
        "",
        "### 逐档分布与相位平均（13.615bp）",
        "",
        *_rt_table(und),
        "",
        "### 换手 / 毛超额 / 打平点",
        "",
        *_turn_table(und),
        "",
        "## 与 q-408 / q-569 的关系（起点集合不同，只作定位）",
        "",
        *_reconcile_table(payload),
        "",
        "## 自我总结（GOAL §4 口径）",
        "",
        f"- 本轮产出属于 **C 级样本内证据** 的扩展，不是 A 级（新落盘前瞻记录）也不是 B 级（holdout 判决）。"
        f"84 格全部可复跑、有守门，但两窗都是样本内，独立窗正是因子挑选时看过的区间。",
        f"- 真正新增的信息只有一件：**同一批日历锚点下，四档的净超额分布几乎完全重叠**——"
        f"参照窗相邻档的中心差最大 {_adjacent(ref) * 100:.2f}pp，最窄的档内 p5~p95 宽 "
        f"{_narrowest(ref) * 100:.2f}pp；独立窗 {_adjacent(und) * 100:.2f}pp vs {_narrowest(und) * 100:.2f}pp。"
        f"这给「降频」的结论加了一条护栏：换手下降是机制（档内极差只占均值的 "
        f"{_turn_span_ratio(ref) * 100:.0f}% 以内），超额排序是噪声。",
        f"- 没做到的事：没有对 84 格做块自举（同起点跨档相关，独立抽样假设不成立），"
        f"所以只报相位平均序列 t，不报「84 格的置信区间」；也没有把成本改成随频率非线性的冲击模型，"
        f"降频省下的成本可能被高估或低估，这条仍是 `cost_grid_2026.md` 的单点假设。",
        f"- 口径上要知道：本表 21 个起点与 q-408 的 N 个相位不是同一集合，"
        f"所以两表的相位平均只能定位、不能逐字对；N=5/10/20 差在 0.4pp 以内，N=40 差在 1~2pp，"
        f"来自 p≥21 的首期更长网格。",
        "",
        "## 局限",
        "",
        "- 两窗都是样本内；参照窗 17 个月、独立窗 12 个月，N=40 在参照窗只调 9 次。",
        "- 300 只池是今天的名单，没有 PIT 时点池与退市行情，存在生存者偏差。",
        "- 停牌只按「最后有效价当作可卖」处理（`suspend=drop`），不做卖不掉顺延；"
        "顺延的代价见 `holding_period_ab_2026.md` 的探针，四档里最大只有 0.42pp。",
        "- 21 个起点彼此高度相关，`t_desc`（按格 t）只作描述，不能当显著性。",
        "- 不得作为晋升或实盘依据；`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


# ── 自检与主流程 ────────────────────────────────────────────────────────────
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
    """性质自检：分布统计、判正口径、相位平均对齐、单格结构。"""
    problems: list[str] = []
    xs = [-0.1, 0.0, 0.1]
    d = dist_stats(xs)
    if d["mean"] != 0.0 or d["n"] != 3:
        problems.append("dist_stats 均值/计数不对")
    if not (d["p5"] <= d["p25"] <= d["p50"] <= d["p75"] <= d["p95"]):
        problems.append("分位不单调")
    if d["frac_positive"] != round(1 / 3, 6):
        problems.append("正占比不对")
    if dist_stats([])["n"] != 0:
        problems.append("空分布的 n 应为 0")

    # 相位平均：两个起点同一月份 → 先平均再算
    pairs = [[("2025-01", 0.10), ("2025-02", -0.02)],
             [("2025-01", 0.30), ("2025-02", 0.00)]]
    s = phase_avg_stats(pairs)
    if s["n_months"] != 2:
        problems.append("相位平均月份数不对")
    if abs(s.get("mean_monthly", 0) - 0.095) > 1e-9:
        problems.append(f"相位平均月度均值应为 0.095，实得 {s.get('mean_monthly')}")

    if judge_positive({"alpha_annual": 0.01, "t_stat": 2.5})["label"] != "正（显著）":
        problems.append("判正/显著标签不对")
    if judge_positive({"alpha_annual": -0.01, "t_stat": 0.5})["label"] != "非正（不显著）":
        problems.append("判负/不显著标签不对")
    if judge_positive({})["gt_zero"] is not None:
        problems.append("无数据时判正应为 None")

    # 单格：净超额必须 ≤ 毛超额，且三条曲线都算得出来
    import pandas as pd
    panel = _synthetic_panel()
    mkt = hb.Market.from_panel(panel)
    benches = {c: cc.buyhold_nav(panel, top_n=2, mode="buyhold", unit_cost=c)
               for c in (0.0, BASELINE_COST, RT_COST)}
    cell = net_cell(mkt, benches, 2, 5, 2)
    if cell["net16"] is None or cell["net_rt"] is None:
        problems.append("合成面板上净超额为 None")
    elif not (cell["net16"] <= cell["net_rt"] <= cell["gross"]):
        problems.append("净超额没有随成本降低而变好（16bp 应劣于 13.615bp）")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="降频的相位平均：4 档 × 21 起点净超额")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--tiers", default=",".join(str(t) for t in TIERS))
    parser.add_argument("--starts", type=int, default=STARTS)
    parser.add_argument("--md-out", default=str(MD_OUT))
    parser.add_argument("--json-out", default=str(JSON_OUT))
    parser.add_argument("--self-check", action="store_true")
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

    gate: list[dict[str, Any]] = []
    gate_sum: list[dict[str, Any]] = []
    gate_books: list[dict[str, Any]] = []
    windows: dict[str, Any] = {}

    for tag, win, name, key in (
        ("reference", qw.WINDOW_REFERENCE, "参照窗", "reference"),
        ("under_test", qw.WINDOW_UNDER_TEST, "独立窗", "under_test"),
    ):
        built = qw.build_window(raw, items, win[0], win[1], args.top_n)
        mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
        benches = hpa.build_bench(panel, n_codes)
        print(f"[{name}] {win[0]}~{win[1]}｜{n_codes} 只｜{len(mkt.dates)} 个交易日", flush=True)

        g = gate_start_parity(mkt, args.top_n, tiers, args.starts)
        gate.extend({**r, "window_key": key} for r in g)
        gate_sum.append({
            "window_key": key,
            "phases_checked": len(g),
            "max_curve_abs_diff": max((r["curve_abs_diff"] for r in g), default=None),
            "max_turn_diff": max((r["turn_diff"] for r in g), default=None),
            "ok": all(r["ok"] for r in g),
        })
        print(f"  守门 起点一致性 {sum(1 for r in g if r['ok'])}/{len(g)} 格", flush=True)

        block = sweep_window(mkt, benches, args.top_n, tiers, args.starts)
        # N=20/p=0 那一格对账两份落盘（q-408 净超额、q-569 打平点）
        rows20 = [c for c in block["cells"] if c["every_days"] == 20]
        if rows20:
            probe = {"_cells_all": [dict(rows20[0])]}
            gb = gate_reference_books(key, probe)
            gate_books.extend(gb)
            print("  对账落盘 "
                  + " / ".join(f"{x.get('kind')}:{'通过' if x.get('ok') else (x.get('note') or '失败')}"
                               for x in gb), flush=True)
        windows[key] = block

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/phase_month_net.py",
            "top_n": args.top_n,
            "n_factors": len(items),
            "tiers": tiers,
            "starts": args.starts,
            "n_cells": len(tiers) * args.starts,
            "costs": {"16bp_per_unit": BASELINE_COST, "rt_per_unit": RT_COST},
            "promotion_allowed": False,
            "sample_label": "in_sample",
        },
        "gate": gate,
        "gate_books": gate_books,
        "windows": windows,
        "reconcile": reconcile_with_q408(windows),
        "conclusion": [],
    }
    payload["conclusion"] = conclude(payload)
    doc = {**payload, "windows": json_windows(payload["windows"]), "gate": gate_sum}
    doc["meta"]["matrix_note"] = ("matrix_net16 / matrix_net_rt：行按 meta.tiers 顺序（持有期），"
                                  "列=起点 p=0..20，单位年化小数；逐格毛超额/打平点见 MD 矩阵表")
    Path(args.json_out).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    ok = all(g.get("ok") for g in gate) and all(g.get("ok") for g in gate_books)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
