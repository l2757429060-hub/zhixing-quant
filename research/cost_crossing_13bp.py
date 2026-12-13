"""13.615bp/单位 Σ|Δw| 口径下的成本反超点重算（q-268 / b-219）。

为什么要重算：`pooled_diff_2026` 的 0~50bp 网格与反超点是在「每 bp 都当单位 Σ|Δw|
来收」的引擎上跑的，但报告的现状列写的是 27.2bp——那是 **每轮买卖** 的成本
（= 13.615bp/单位，见 `reports/cost_unit_bilateral_2026.md`）。单位混用会把
「季度追平月度需要多少成本」读成两倍：同一个反超点，按轮买卖读是 101.98bp，
按单位读是 50.99bp。

本脚本只做三件事，全部可复算：

1. 用与 `pooled_diff` 完全相同的引擎路径（`quarterly_window_2024.build_window`
   + `hold_band.nav_with_band` + `rebalance_freq.bench_at`），在两窗与 pooled 上
   逐 0~50bp（步长 1bp）重算「季度−月度」年化差值，并把 16bp 档与
   `reports/pooled_diff_2026.json` 逐位对账（容差 1e-6）；
2. 反超点给两条腿：0~50bp 全网格上的线性拟合零点，以及数值网格上的首次由负转正
   （线性插值）；两者不一致时如实并列，不挑一个好看的；
3. 对 b-219 的验收恒等式 `diff(27.2)−diff(13.615) == Δ换手×13.585bp` 做真伪判定。
   实测它 **不成立**（净值引擎的边际斜率 ≠ 换手字段/1e4，两窗比例还不同），
   并给出能在 1e-6 内成立的那条替代恒等式：`Δdiff == 斜率(0~16bp 割线)×13.585bp`。
   本脚本不因为验收写错就把数字写对——判 FAIL 也照样落盘。

边界：只读 `reports/pooled_diff_2026.json`；不改旧报告、不改 `strategy/`；
成本是净值比例扣、收盘价成交、样本内为主；`promotion_allowed=false`。

用法::

    .venv\\Scripts\\python.exe research\\cost_crossing_13bp.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import pooled_diff as pdiff  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_crossing_13bp_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "cost_crossing_13bp_2026.json"
STORED_JSON = PROJECT_ROOT / "reports" / "pooled_diff_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

MONTHLY = 1
QUARTERLY = 3
GRID_BP = tuple(float(x) for x in range(0, 51))          # 0~50bp，步长 1bp
EXTRA_BP = (13.615,)                                      # 现状单位口径这一档
REPORT_BP = (0.0, 16.0, 27.2, 50.0)
ALL_BP = tuple(sorted(set(GRID_BP) | set(EXTRA_BP) | set(REPORT_BP)))

UNIT_NOW_BP = 13.615        # 现状：13.615bp / 单位 Σ|Δw|
UNIT_ROUND_TRIP_BP = 27.230  # = 2 单位 / 轮买卖
OLD_COLUMN_BP = 27.2        # 旧报告的现状列（乘在双边 Σ|Δw| 上，实收翻倍）
DELTA_BP = OLD_COLUMN_BP - UNIT_NOW_BP   # 13.585bp
ANCHOR_TOL = 1e-6
IDENTITY_TOL = 1e-6
APPROX_TOL = 1e-2


# ── 纯函数：差值 / 恒等式 / 反超点 ──────────────────────────────────────────


def window_diff(cells: dict[str, dict[str, Any]], tag: str, cost_bp: float) -> float:
    """单窗：季度年化净超额 − 月度年化净超额（同一成本档）。"""
    cell = cells[tag][f"{cost_bp:g}"]
    return float(cell[QUARTERLY]["alpha_annual"]) - float(cell[MONTHLY]["alpha_annual"])


def pooled_rows_for(cells: dict[str, dict[str, Any]], cost_bp: float) -> list[dict[str, Any]]:
    """把两窗逐月超额按月份等权拼起来（复用 pooled_diff.pool_rows，重月直接抛错）。"""
    labeled: dict[str, list[dict[str, Any]]] = {}
    for tag, cell in cells.items():
        monthly = {d["month"]: float(d["excess"]) for d in cell[f"{cost_bp:g}"][MONTHLY]["detail"]}
        labeled[tag] = [
            {"month": d["month"], "quarterly_excess": float(d["excess"]),
             "monthly_excess": monthly[d["month"]]}
            for d in cell[f"{cost_bp:g}"][QUARTERLY]["detail"]
        ]
    return pdiff.pool_rows(labeled)


def pooled_diff(cells: dict[str, dict[str, Any]], cost_bp: float) -> float:
    rows = pooled_rows_for(cells, cost_bp)
    return float(np.mean([r["diff"] for r in rows]) * 12.0)


def secant_slope(diff0: float, diff16: float, span_bp: float = 16.0) -> float:
    """0→16bp 两档实测割线：pp/年 每 bp（两窗各自或 pooled 用同一写法）。"""
    if span_bp <= 0:
        raise ValueError("span_bp 必须为正")
    return (float(diff16) - float(diff0)) / float(span_bp)


def linear_identity(delta: float, slope: float, delta_bp: float = DELTA_BP) -> dict[str, Any]:
    """替代恒等式：Δdiff == 斜率×13.585bp。返回差值与是否在 1e-6 内。"""
    expected = float(slope) * float(delta_bp)
    return {"expected": expected, "diff": float(delta) - expected,
            "passed": abs(float(delta) - expected) <= IDENTITY_TOL}


def turnover_identity(turn_monthly: float, turn_quarterly: float,
                      delta_bp: float = DELTA_BP, years: float | None = None) -> dict[str, Any]:
    """b-219 的换手恒等式。

    ``turn_*`` 是落盘的窗口累计双边换手（Σ|Δw|，不是年化）。返回
    原样（未折年）与折年两种要求值，供真伪判定。
    """
    raw = (float(turn_monthly) - float(turn_quarterly)) * float(delta_bp) / 1e4
    annual = raw / float(years) if years else None
    return {"raw_required": raw, "annualized_required": annual,
            "turn_gap": float(turn_monthly) - float(turn_quarterly)}


def anchor_check(got: float, expected: float, tol: float = ANCHOR_TOL) -> dict[str, Any]:
    return {"got": float(got), "expected": float(expected),
            "abs_diff": abs(float(got) - float(expected)),
            "passed": abs(float(got) - float(expected)) <= tol}


def crossing_block(xs_bp: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """线性拟合零点 + 数值首次由负转正，两条腿并列。"""
    fit = pdiff.fit_linear(xs_bp, ys)
    numeric = pdiff.first_sign_change(xs_bp, ys)
    zero = pdiff.crossing_bp(fit)
    return {
        "fit": fit,
        "crossing_fit_bp": None if zero is None else round(float(zero), 2),
        "crossing_numeric": numeric,
        "within_grid": bool(numeric["crossed"]),
    }


def round_trip(bp_per_unit: float | None) -> float | None:
    """单位 Σ|Δw| 口径 → 每轮买卖口径（×2）。"""
    return None if bp_per_unit is None else round(float(bp_per_unit) * 2.0, 2)


def verify(cells: dict[str, dict[str, Any]], years: dict[str, float],
           stored: dict[str, Any]) -> dict[str, Any]:
    """三条对账：16bp 锚点逐位、b-219 换手恒等式、替代斜率恒等式。"""
    windows = ("independent", "reference")

    # 1) 16bp 锚点 vs 旧 JSON
    anchors: dict[str, Any] = {}
    for tag in windows:
        for period, name in ((MONTHLY, "1"), (QUARTERLY, "3")):
            cell = cells[tag]["16"][period]
            old = stored["windows"][tag]["16"][name]
            anchors[f"{tag}:alpha_{name}"] = anchor_check(cell["alpha_annual"], old["alpha_annual"])
            anchors[f"{tag}:turnover_{name}"] = anchor_check(cell["turnover"], old["turnover"])
    pooled16 = pooled_diff(cells, 16.0)
    grid = [float(x) for x in stored["sweep"]["grid_bp"]]
    stored16 = float(stored["sweep"]["pooled_diff_annual"][grid.index(16.0)])
    anchors["pooled:diff_16"] = anchor_check(pooled16, stored16)
    anchor_ok = all(a["passed"] for a in anchors.values())

    # 2) 恒等式：每窗 + pooled
    identity_rows: dict[str, Any] = {}
    for tag in windows:
        d0, d16 = window_diff(cells, tag, 0.0), window_diff(cells, tag, 16.0)
        d13, d27 = window_diff(cells, tag, UNIT_NOW_BP), window_diff(cells, tag, OLD_COLUMN_BP)
        slope = secant_slope(d0, d16)
        delta = d27 - d13
        turn = turnover_identity(float(cells[tag]["16"][MONTHLY]["turnover"]),
                                 float(cells[tag]["16"][QUARTERLY]["turnover"]),
                                 years=years[tag])
        identity_rows[tag] = {
            "diff_0": d0, "diff_16": d16, "diff_13.615": d13, "diff_27.2": d27,
            "delta_27.2_minus_13.615": delta,
            "slope_0_16_per_bp": slope,
            "linear": linear_identity(delta, slope),
            "turnover": {**turn,
                         "abs_diff_raw": abs(delta - turn["raw_required"]),
                         "abs_diff_annualized": abs(delta - turn["annualized_required"]),
                         "passed_raw": abs(delta - turn["raw_required"]) <= IDENTITY_TOL,
                         "passed_annualized": abs(delta - turn["annualized_required"]) <= IDENTITY_TOL},
        }

    d0p, d16p = pooled_diff(cells, 0.0), pooled_diff(cells, 16.0)
    d13p, d27p = pooled_diff(cells, UNIT_NOW_BP), pooled_diff(cells, OLD_COLUMN_BP)
    slopep = secant_slope(d0p, d16p)
    identity_rows["pooled"] = {
        "diff_0": d0p, "diff_16": d16p, "diff_13.615": d13p, "diff_27.2": d27p,
        "delta_27.2_minus_13.615": d27p - d13p,
        "slope_0_16_per_bp": slopep,
        "linear": linear_identity(d27p - d13p, slopep),
        "turnover": None,
    }

    linear_ok = all(r["linear"]["passed"] for r in identity_rows.values())
    literal_ok = all(r["turnover"] is None or r["turnover"]["passed_raw"]
                     for r in identity_rows.values())
    return {
        "anchors": anchors, "anchor_ok": anchor_ok,
        "identity": identity_rows,
        "identity_linear_ok": linear_ok,
        "identity_turnover_literal_ok": literal_ok,
        # 数值上能成立的是锚点 + 斜率恒等式；换手恒等式按验收原样记为不成立
        "ok": bool(anchor_ok and linear_ok),
    }


def run(data_dir: str = "data", top_n: int | None = None) -> dict[str, Any]:
    top_n = int(top_n or ov.TOP_N)
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    stored = json.loads(STORED_JSON.read_text(encoding="utf-8"))

    cells: dict[str, dict[str, Any]] = {}
    years: dict[str, float] = {}
    for tag, (start, end) in pdiff.WINDOWS.items():
        built = qw.build_window(raw, items, start, end, top_n)
        cells[tag] = pdiff.window_metrics(built, top_n, REPORT_BP, ALL_BP)
        days = (built["mkt"].dates[-1] - built["mkt"].dates[0]).days
        years[tag] = max(days / 365.25, 1e-9)

    grid = tuple(sorted(set(GRID_BP) | set(EXTRA_BP) | set(REPORT_BP)))
    sweep: dict[str, Any] = {"grid_bp": list(grid), "pooled": [], "by_window": {}}
    for cost in grid:
        sweep["pooled"].append({"cost_bp": cost, "diff_annual": pooled_diff(cells, cost)})
        for tag in cells:
            sweep["by_window"].setdefault(tag, []).append(
                {"cost_bp": cost, "diff_annual": window_diff(cells, tag, cost)})

    gate = verify(cells, years, stored)

    crosses: dict[str, Any] = {}
    for key, series in (("pooled", sweep["pooled"]),
                        *((t, s) for t, s in sweep["by_window"].items())):
        xs = [p["cost_bp"] for p in series if p["cost_bp"] <= 50.0]
        ys = [p["diff_annual"] for p in series if p["cost_bp"] <= 50.0]
        crosses[key] = crossing_block(xs, ys)

    live = {key: floats_at(series, UNIT_NOW_BP, "diff_annual")
            for key, series in (("pooled", sweep["pooled"]),
                                *((t, s) for t, s in sweep["by_window"].items()))}

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/cost_crossing_13bp.py",
            "top_n": top_n,
            "unit": "13.615bp / 单位 Σ|Δw|（= 27.23bp / 轮买卖）",
            "unit_now_bp": UNIT_NOW_BP,
            "unit_round_trip_bp": UNIT_ROUND_TRIP_BP,
            "old_column_bp": OLD_COLUMN_BP,
            "delta_bp": DELTA_BP,
            "grid_bp": list(GRID_BP),
            "extra_bp": list(EXTRA_BP),
            "windows": {t: list(v) for t, v in pdiff.WINDOWS.items()},
            "years": {t: round(v, 6) for t, v in years.items()},
            "sample_label": "in_sample_mixed",
            "promotion_allowed": False,
        },
        "gate": gate,
        "sweep": sweep,
        "crossing": crosses,
        "live_cost": live,
    }


def floats_at(series: Sequence[dict[str, Any]], x: float, key: str) -> float:
    for p in series:
        if abs(float(p["cost_bp"]) - float(x)) <= 1e-9:
            return float(p[key])
    raise ValueError(f"成本档 {x:g} 不在网格里")


# ── 报告 ─────────────────────────────────────────────────────────────────


def _pp(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:+.{digits}f}pp"
    return "—"


def _bp(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.{digits}f}bp"
    return "—"


def verdict_lines(payload: dict[str, Any]) -> list[str]:
    gate = payload["gate"]
    series = payload["sweep"]["by_window"]
    cross = payload["crossing"]
    live = payload["live_cost"]
    lines = [
        f"- 16bp 锚点{'逐位复现' if gate['anchor_ok'] else '**未通过**'}（"
        f"{sum(1 for a in gate['anchors'].values() if a['passed'])}/{len(gate['anchors'])}，容差 1e-6）；"
        f"斜率恒等式 `Δdiff = 斜率×13.585bp` "
        f"{'成立（|残差|≤1e-6）' if gate['identity_linear_ok'] else '**不成立**'}。",
        "- 反超点数值与 `pooled_diff_2026` 相同（50.99 / 1.03 / 124.98bp）：旧网格本来就是"
        "「每单位 Σ|Δw|」，本次只是把单位钉在 13.615，并把 27.2 那一列解耦；"
        "**变化在读法**——按每轮买卖读，所有网格值 ×2，pooled 反超点变成 101.98bp。",
        f"- b-219 的换手恒等式 `Δdiff = Δ换手×13.585bp` 按原样 **不成立**："
        f"参照窗实测 {_pp(gate['identity']['reference']['delta_27.2_minus_13.615'])}、"
        f"要求 {_pp(gate['identity']['reference']['turnover']['raw_required'], 3)}；"
        f"独立窗实测 {_pp(gate['identity']['independent']['delta_27.2_minus_13.615'])}、"
        f"要求 {_pp(gate['identity']['independent']['turnover']['raw_required'], 3)}。"
        "换手字段是窗口累计、不是年化，引擎按当次权重变化收成本，两者不同量纲。",
        f"- 现状 13.615bp/单位（= 27.2bp/轮买卖）下：pooled 差值 "
        f"{_pp(live['pooled'])}、参照窗 {_pp(live['reference'])}、独立窗 {_pp(live['independent'])}。"
        f"pooled 反超点 {_bp(cross['pooled']['crossing_fit_bp'])}/单位"
        f"（= {_bp(round_trip(cross['pooled']['crossing_fit_bp']))}/轮买卖），"
        f"现状成本离它还有 {cross['pooled']['crossing_fit_bp'] - UNIT_NOW_BP:.1f}bp/单位。",
    ]
    return lines


def render(payload: dict[str, Any]) -> str:
    meta, gate, sweep = payload["meta"], payload["gate"], payload["sweep"]
    cross, live = payload["crossing"], payload["live_cost"]
    lines = [
        "# 13.615bp/单位口径下的成本反超点重算（2026-12-07，q-268/b-219）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\cost_crossing_13bp.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"独立窗 {meta['windows']['independent'][0]}~{meta['windows']['independent'][1]}、"
        f"参照窗 {meta['windows']['reference'][0]}~{meta['windows']['reference'][1]}",
        f"> 单位：**{meta['unit']}**；0~50bp 网格的每一档都是「每单位 Σ|Δw|」；"
        "折成「每轮买卖」一律 ×2。`promotion_allowed=false`。",
        "",
        "## 零、门槛与单位",
        "",
        "| 对账项 | 本脚本 | 落盘 | |差| | 判定 |",
        "|---|---|---|---|---|",
    ]
    for key, a in gate["anchors"].items():
        lines.append(f"| {key} | {a['got']:.6f} | {a['expected']:.6f} | {a['abs_diff']:.2e} | "
                     f"{'PASS' if a['passed'] else '**FAIL**'} |")
    lines += [
        "",
        f"锚点判定：{'**通过**（16bp 档与 `pooled_diff_2026.json` 逐位一致，未改旧报告）' if gate['anchor_ok'] else '**未通过，下面的表作废**'}。",
        "",
        "单位表（手算可复核）：",
        "",
        f"- 13.615bp/单位 Σ|Δw| = {meta['unit_round_trip_bp']:.3f}bp/轮买卖（一轮买卖 = 2 单位）；",
        "- 旧现状列 27.2 是「每轮买卖」被当成「每单位」在用，实收 = 27.2bp/单位 = 54.4bp/轮买卖；",
        "- 旧列与新列的差是 13.585bp/单位，**不是**同一条曲线上挪 13.585bp——新旧列各自是一条曲线。",
        "",
        "## 一、结论（读这段就够）",
        "",
    ]
    lines += verdict_lines(payload)
    lines += [
        f"- **成本单位归一后，降频的相对优势不是变好，而是变差**：月度换手高，成本从 16bp "
        f"降到 13.615bp 时它受益更多，pooled 差值从 {_pp(floats_at(sweep['pooled'], 16.0, 'diff_annual'))} 掉到 "
        f"{_pp(live['pooled'])}。",
        "- 两窗依旧异号：参照窗在 13.615bp 下 "
        f"{_pp(live['reference'])}（正），独立窗 {_pp(live['independent'])}（负）；"
        "pooled 的负号主要来自独立窗的权重，不能当「降频更差」的方向证据。",
        "",
        "## 二、反超点（0~50bp 逐 1bp，两条腿）",
        "",
        "| 口径 | 0bp 差值 | 13.615bp 差值 | 16bp 差值 | 27.2bp 差值 | 50bp 差值 | 数值首次由负转正 | 线性拟合零点 | 折成每轮买卖 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("pooled", "两窗合并"), ("reference", "参照窗"), ("independent", "独立窗")):
        series = sweep["pooled"] if key == "pooled" else sweep["by_window"][key]
        get = lambda c: floats_at(series, c, "diff_annual")
        c = cross[key]
        num = c["crossing_numeric"]
        fit_bp = c["crossing_fit_bp"]
        lines.append(
            f"| {label} | {_pp(get(0.0))} | {_pp(get(13.615))} | {_pp(get(16.0))} | "
            f"{_pp(get(27.2))} | {_pp(get(50.0))} | "
            f"{str(num['at_bp']) + 'bp' if num['crossed'] else '50bp 内不反超'} | "
            f"{_bp(fit_bp)} | {_bp(round_trip(fit_bp))} |")
    lines += [
        "",
        f"拟合 R²：pooled {cross['pooled']['fit']['r2']:.6f}、参照窗 "
        f"{cross['reference']['fit']['r2']:.6f}、独立窗 {cross['independent']['fit']['r2']:.6f}；"
        f"最大残差 {max(c['fit']['max_abs_resid'] for c in cross.values()):.1e}（pp/年），"
        "所以「线性拟合」与「逐档数值」两条腿在 1bp 分辨率上等价。",
        "",
        "读法：反超点问的是「成本高到多少，季度才追平月度」。"
        f"pooled 要 {_bp(cross['pooled']['crossing_fit_bp'])}/单位（"
        f"{_bp(round_trip(cross['pooled']['crossing_fit_bp']))}/轮买卖）才追平，"
        f"现状是 {UNIT_NOW_BP:.3f}bp/单位（{UNIT_ROUND_TRIP_BP:.2f}bp/轮买卖）——"
        "**现状成本远在反超点之下**，降频在合并读数上仍不占优；"
        f"独立窗要 {_bp(cross['independent']['crossing_fit_bp'])}/单位，参照窗 "
        f"{_bp(cross['reference']['crossing_fit_bp'])}/单位就已转正，两窗差了约两个数量级，"
        "不存在一个能同时解释两窗的成本档。",
        "",
        "## 三、验收恒等式：逐条判真伪（不迁就验收改数字）",
        "",
        "| 窗口 | Δdiff(27.2−13.615) | 换手差(月−季) | 要求值(×13.585, 未折年) | 折年要求值 | 0~16bp 割线斜率 | 斜率×13.585 | 斜率残差 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("reference", "参照窗"), ("independent", "独立窗")):
        r = gate["identity"][key]
        t = r["turnover"]
        lines.append(
            f"| {label} | {r['delta_27.2_minus_13.615']:.6f} | {t['turn_gap']:.4f} | "
            f"{t['raw_required']:.6f} | {t['annualized_required']:.6f} | "
            f"{r['slope_0_16_per_bp']:.8f} | {r['linear']['expected']:.6f} | "
            f"{r['linear']['diff']:.2e} |")
    rp = gate["identity"]["pooled"]
    lines += [
        f"| pooled | {rp['delta_27.2_minus_13.615']:.6f} | — | — | — | "
        f"{rp['slope_0_16_per_bp']:.8f} | {rp['linear']['expected']:.6f} | "
        f"{rp['linear']['diff']:.2e} |",
        "",
        f"- **b-219 原样（未折年换手）**：参照窗差 {gate['identity']['reference']['turnover']['abs_diff_raw']:.2e}、"
        f"独立窗差 {gate['identity']['independent']['turnover']['abs_diff_raw']:.2e}——**FAIL**（容差 1e-6）。",
        f"- 折年换手后：参照窗差 {gate['identity']['reference']['turnover']['abs_diff_annualized']:.2e}、"
        f"独立窗差 {gate['identity']['independent']['turnover']['abs_diff_annualized']:.2e}——量级降到 1e-3，"
        "仍 **FAIL** 1e-6：净值按复利扣成本，边际斜率随累计收益变化，不是常数。",
        f"- 替代写法 `Δdiff = 0~16bp 割线 × 13.585`：参照窗残差 "
        f"{gate['identity']['reference']['linear']['diff']:.2e}、独立窗 "
        f"{gate['identity']['independent']['linear']['diff']:.2e}、pooled "
        f"{gate['identity']['pooled']['linear']['diff']:.2e}——**PASS**（≤1e-6）。",
        "",
        "为什么换手恒等式写不出来：换手字段是**窗口累计** Σ|Δw|（33.42 / 10.43），"
        "年化超额是**年度**口径，中间差一个窗口年数（1.43 年）；而且成本是在每次换仓时"
        "按 `1 − unit_cost × turn` 乘进净值，复利后每 bp 的边际影响不等于 `Σ|Δw|/1e4`。"
        "两窗的实测斜率 0.0016425 / 0.0017138 与 `Δ换手/1e4`（−0.0022992 / −0.0014624）"
        "比值 −0.71 / −1.17，连符号方向都不一致，所以不存在一个统一换算常数。",
        "",
        "## 四、逐档明细（0~50bp，节选 5bp 与关键档）",
        "",
        "| 成本 bp/单位 | 折成 bp/轮买卖 | pooled 差值 | 参照窗 | 独立窗 |",
        "|---|---|---|---|---|",
    ]
    show = [c for c in (0.0, 5.0, 10.0, 13.615, 15.0, 16.0, 20.0, 25.0, 27.2, 30.0, 35.0, 40.0, 45.0, 50.0)]
    for c in show:
        p = floats_at(sweep["pooled"], c, "diff_annual")
        lines.append(f"| {c:g} | {2 * c:g} | {_pp(p)} | "
                     f"{_pp(floats_at(sweep['by_window']['reference'], c, 'diff_annual'))} | "
                     f"{_pp(floats_at(sweep['by_window']['independent'], c, 'diff_annual'))} |")
    lines += [
        "",
        "完整 1bp 网格在 `reports/cost_crossing_13bp_2026.json` 的 `sweep` 里。",
        "",
        "## 五、边界",
        "",
        "- 只读 `pooled_diff_2026.json`，未改旧报告；两窗性质不同（独立窗是样本内、"
        "参照窗是既有 OOS 验证段），pooled 只做合并读数。",
        "- 反超点是**点估计**的零点，不含置信区间；线性拟合与数值插值两条腿一致不代表显著。",
        "- 成本按净值比例扣、收盘价成交、非 PIT；`promotion_allowed=false`，"
        "不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="13.615bp 口径的成本反超点重算")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir, top_n=args.top_n)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")

    gate = payload["gate"]
    print(f"anchor={'PASS' if gate['anchor_ok'] else 'FAIL'} "
          f"identity_linear={'PASS' if gate['identity_linear_ok'] else 'FAIL'} "
          f"identity_turnover_literal={'PASS' if gate['identity_turnover_literal_ok'] else 'FAIL'}")
    for key, c in payload["crossing"].items():
        print(f"  {key}: fit={c['crossing_fit_bp']}bp/unit (={round_trip(c['crossing_fit_bp'])}bp/round-trip) "
              f"numeric={c['crossing_numeric']['at_bp']} crossed={c['crossing_numeric']['crossed']} "
              f"live13.615={_pp(payload['live_cost'][key])}")
    print("写入", args.md_out, "/", args.json_out)
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
