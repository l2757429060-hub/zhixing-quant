"""两窗合并的降频证据：28 个月逐月差值的 pooled bootstrap 与成本反超点（q-174）。

问题：q-166 在参照窗 ``2025-07-01~2026-12-04``（17 期）量到「季度−月度 = +2.46pp/年」，
q-169 在独立窗 ``2024-07-01~2025-06-30``（11 期）量到 **−18.68pp/年**——两窗异号。
于是出现一个很自然的诱惑：把 28 期拼起来跑一次 bootstrap，「样本变大、区间变窄」，
看起来就像拿到了更硬的证据。**拼起来不等于证据变强**：窗口异号、池内票数不同
（300 vs 293）、样本内 vs OOS 验证段的性质不同，这些都会被「等权拼接」抹平。

本脚本要做的不是把 28 期算成一个更漂亮的数字，而是把这层抹平后的读数与它掩盖的东西
一起登记下来：

1. 两窗各自按 ``quarterly_window_2024.build_window`` 建面板（同一套 promoted 因子、
   同一成本口径），逐月（季度−月度）差值对齐后按月份**等权拼接**成 28 期；
2. 在拼接序列上做配对 circular block bootstrap（1000 次 / 固定种子 20261207 / 块长 1,3,6），
   报 pooled 点估计、95% CI、P(>0)；
3. 0~50bp 成本网格逐档重算净值，给出每个窗口与 pooled 的差值点估计，并拟合线性反超点，
   明确「成本要到多少 bp 季度才会在这两窗任一反超月度」；
4. 两窗池内票数（300 / 293）、各自锚点、以及 28 期**并不真的连续**（缺 2025-07，
   两窗各自丢掉首月的部分月收益）全部如实登记。

判据：pooled CI 跨 0 时必须写「全部现有样本仍不能判降频为结构性优势」，
不得把 pooled 点估计的正负包装成方向。``promotion_allowed=false``，不碰 ``strategy/``。

用法::

    .venv\\Scripts\\python.exe research\\pooled_diff.py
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

from research import quarterly_window_2024 as qw  # noqa: E402
from research.bootstrap_diff import (  # noqa: E402
    BLOCKS,
    DEFAULT_SEED,
    N_BOOT,
    paired_block_bootstrap,
    paired_stats,
)
from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "pooled_diff_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "pooled_diff_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

# 窗口：independent 在前（时间更早），reference 在后（既有 OOS 验证段）
WINDOWS: dict[str, tuple[str, str]] = {
    "independent": ("2024-07-01", "2025-06-30"),
    "reference": ("2025-07-01", "2026-12-04"),
}
WINDOW_LABELS = {"independent": "独立窗 2024-07~2025-06（样本内）",
                 "reference": "参照窗 2025-07~2026-12（OOS 验证段）"}

MONTHLY = 1
QUARTERLY = 3
BASELINE_BP = 16.0
# q-239：现状单位 = 双边 13.615bp / 单位 Σ|Δw|（= 27.2bp/轮买卖）；
# 旧乘子 27.2 是 0.00272 直接乘双边换手（实收翻倍），只保留成对照列。
CURRENT_BP = 13.615
LEGACY_BP = 27.2
GROSS_BP = 0.0
REPORT_COSTS_BP = (CURRENT_BP, BASELINE_BP, LEGACY_BP, 50.0, GROSS_BP)
COST_GRID_BP = tuple(sorted({float(x) for x in range(0, 51)}
                            | {BASELINE_BP, LEGACY_BP, CURRENT_BP}))
# 0~50bp 步长 1bp；另外补上 13.615bp（现状双边单位）与 27.2bp（旧乘子·对照），
# 保证报告用的档位都在网格里
PRIMARY_BLOCK = 3
CONFIDENCE = 0.95

COST_LABELS = {
    f"{CURRENT_BP:g}": f"{CURRENT_BP:g}bp（现状，双边单位）",
    f"{BASELINE_BP:g}": f"{BASELINE_BP:g}bp（旧假设锚点）",
    f"{LEGACY_BP:g}": f"{LEGACY_BP:g}bp（旧乘子·对照）",
    "50": "50bp（网格上沿）",
    f"{GROSS_BP:g}": f"{GROSS_BP:g}bp（毛超额）",
}

NOTE_LINE = ("> 口径注记（q-239）：**已按现行单位重跑**——新增 `13.615bp（现状）` 档"
             "（双边 13.615bp / 单位 Σ|Δw| = 27.2bp/轮买卖）；`27.2bp（旧乘子·对照）` 保持旧口径不动，"
             "只作对照（0.00272 直接乘双边换手，实收 54.4bp/轮买卖）；16bp 列仍是旧假设锚点。")

# 落盘锚点（16bp）：reference 来自 alpha_power_2026.json / bootstrap_diff_2026.json，
# independent 来自 quarterly_window_2024.json（q-120）
ANCHORS: dict[str, dict[str, dict[str, float]]] = {
    "reference": {
        "monthly": {"alpha_16": 0.032696, "turnover_16": 33.4192},
        "quarterly": {"alpha_16": 0.057277, "turnover_16": 10.4273},
    },
    "independent": {
        "monthly": {"alpha_16": 0.232549, "turnover_16": 21.1192},
        "quarterly": {"alpha_16": 0.045789, "turnover_16": 6.4955},
    },
}
ANCHOR_TOL = 1e-6
ANCHOR_N_CODES = {"reference": 300, "independent": 293}

STRUCTURAL_FAIL_TEXT = "全部现有样本仍不能判降频为结构性优势"


# ── 纯函数：池化 / 成本反超 / 判决 ──────────────────────────────────────────


def month_index(label: str) -> int:
    """'YYYY-MM' → 连续的月序号，用来数「中间断了几个月」。"""
    year, month = label.split("-")
    return int(year) * 12 + int(month) - 1


def month_label(index: int) -> str:
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def pool_rows(labeled: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """按月份等权拼接两窗的逐月差值；同一个月出现两次直接抛错，不做静默覆盖。

    ``labeled``：``{窗口名: [{"month", "quarterly_excess", "monthly_excess"}, ...]}``。
    """
    rows: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for tag, detail in labeled.items():
        for item in detail:
            month = str(item["month"])
            if month in seen:
                raise ValueError(f"月份 {month} 同时出现在 {seen[month]} 与 {tag}，"
                                 "池化会重复计数，先查窗口切法")
            seen[month] = tag
            rows.append({
                "month": month,
                "window": tag,
                "quarterly_excess": float(item["quarterly_excess"]),
                "monthly_excess": float(item["monthly_excess"]),
                "diff": float(item["quarterly_excess"]) - float(item["monthly_excess"]),
            })
    rows.sort(key=lambda r: month_index(r["month"]))
    return rows


def coverage_of(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """池化序列的月份覆盖：起止、期数、中间缺哪些月（缺口如实列出）。"""
    if not rows:
        raise ValueError("空序列无从谈覆盖")
    first, last = month_index(rows[0]["month"]), month_index(rows[-1]["month"])
    present = {month_index(r["month"]) for r in rows}
    missing = [month_label(i) for i in range(first, last + 1) if i not in present]
    return {
        "first_month": rows[0]["month"],
        "last_month": rows[-1]["month"],
        "n_obs": len(rows),
        "calendar_months": last - first + 1,
        "missing_months": missing,
        "per_window": {tag: sum(1 for r in rows if r["window"] == tag)
                       for tag in sorted({r["window"] for r in rows})},
    }


def pooled_series(rows: Sequence[dict[str, Any]]) -> tuple[list[float], list[float]]:
    return [r["quarterly_excess"] for r in rows], [r["monthly_excess"] for r in rows]


def segmented_paired_bootstrap(quarterly: Sequence[float], monthly: Sequence[float],
                               segment_lengths: Sequence[int], n_boot: int = N_BOOT,
                               block: int = PRIMARY_BLOCK, seed: int = DEFAULT_SEED,
                               annualize: float = 12.0) -> dict[str, Any]:
    """按窗口分段的配对 block bootstrap：块只在各自窗口内循环，不跨窗口接缝。

    与 ``bootstrap_diff.paired_block_bootstrap`` 的区别只在抽样范围：拼接序列的
    circular 回绕会把 2024-08 与 2026-12 当邻居，那是日历上不存在的相邻性。
    """
    q = np.asarray(list(quarterly), dtype=float)
    m = np.asarray(list(monthly), dtype=float)
    if q.size != m.size or q.size == 0:
        raise ValueError("配对序列必须等长非空")
    if sum(int(x) for x in segment_lengths) != q.size:
        raise ValueError(f"分段长度和 {sum(segment_lengths)} ≠ 序列长度 {q.size}")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(m))):
        raise ValueError("序列含 nan/inf")

    rng = np.random.default_rng(int(seed))
    pieces: list[np.ndarray] = []
    offset = 0
    for n_i in segment_lengths:
        n_i = int(n_i)
        b = max(1, min(int(block), n_i))
        n_blocks = int(np.ceil(n_i / b))
        starts = rng.integers(0, n_i, size=(int(n_boot), n_blocks))
        idx = (starts[:, :, None] + np.arange(b)[None, None, :]) % n_i
        pieces.append((idx.reshape(int(n_boot), n_blocks * b)[:, :n_i] + offset))
        offset += n_i
    idx_all = np.concatenate(pieces, axis=1)

    diffs = q[idx_all].mean(axis=1) * float(annualize) - m[idx_all].mean(axis=1) * float(annualize)
    point = float((q.mean() - m.mean()) * float(annualize))
    alpha = (1.0 - CONFIDENCE) / 2.0
    lo, hi = np.quantile(diffs, [alpha, 1.0 - alpha])
    return {
        "n_obs": int(q.size),
        "block": int(block),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "segmented": True,
        "quarterly_annual": float(q.mean() * annualize),
        "monthly_annual": float(m.mean() * annualize),
        "diff_annual": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "median_annual": float(np.quantile(diffs, 0.5)),
        "p_diff_positive": float(np.mean(diffs > 0)),
        "boot_std_annual": float(diffs.std(ddof=1)) if n_boot > 1 else 0.0,
        "confidence": CONFIDENCE,
    }


def fit_linear(xs_bp: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """对 0~50bp 网格上的差值点估计做最小二乘，返回斜率（pp/年 每 bp）。"""
    x = np.asarray(list(xs_bp), dtype=float)
    y = np.asarray(list(ys), dtype=float)
    if x.size != y.size or x.size < 2:
        raise ValueError("拟合需要等长的至少两个点")
    n = x.size
    sx, sy = x.sum(), y.sum()
    sxx = float((x * x).sum())
    sxy = float((x * y).sum())
    denom = n * sxx - sx * sx
    if denom == 0:
        raise ValueError("成本网格退化（所有档位相同）")
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    fitted = slope * x + intercept
    ss_res = float(((y - fitted) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "slope_annual_per_bp": float(slope),
        "intercept_annual": float(intercept),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0,
        "max_abs_resid": float(np.max(np.abs(y - fitted))),
        "x_range_bp": [float(x.min()), float(x.max())],
    }


def crossing_bp(fit: dict[str, Any]) -> float | None:
    """斜率 >0 时，差值从负到正的零点（pp/年 与 bp 的线性模型）。"""
    slope = float(fit["slope_annual_per_bp"])
    if slope <= 0:
        return None
    return float(-fit["intercept_annual"] / slope)


def first_sign_change(xs_bp: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """数值网格上的首次由负转正（线性插值），没有就如实说 no_crossing。"""
    x = list(xs_bp)
    y = list(ys)
    for i in range(1, len(y)):
        if y[i - 1] < 0 <= y[i]:
            span = y[i] - y[i - 1]
            b = x[i - 1] + (x[i] - x[i - 1]) * (-y[i - 1] / span) if span else x[i]
            return {"crossed": True, "at_bp": round(float(b), 2),
                    "from_bp": x[i - 1], "to_bp": x[i]}
    return {"crossed": False, "at_bp": None,
            "from_bp": x[0], "to_bp": x[-1]}


def anchor_check(got: dict[str, Any], expected: dict[str, float],
                 tol: float = ANCHOR_TOL) -> dict[str, Any]:
    """一个窗口的 16bp 月度/季度锚点对账（换手 + 超额）。"""
    checks = {
        "alpha_16": abs(float(got["alpha_16"]) - expected["alpha_16"]) <= tol,
        "turnover_16": abs(float(got["turnover_16"]) - expected["turnover_16"]) <= tol,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "got": {k: round(float(got[k]), 6) for k in ("alpha_16", "turnover_16")},
            "expected": dict(expected)}


def verdict(pooled_net: float, ci_low: float, ci_high: float, p_pos: float,
            n_obs: int, missing: Sequence[str], breakeven_pooled: float | None,
            indep_net: float | None = None, ref_net: float | None = None,
            breakeven_indep: float | None = None,
            breakeven_ref: float | None = None) -> dict[str, Any]:
    """判决（纯函数）：区间跨 0 就只准说「不可判」，正负号一律不许包装成方向。"""
    includes_zero = bool(ci_low <= 0 <= ci_high)
    text_parts: list[str] = []
    if includes_zero:
        code = "indistinguishable"
        text_parts.append(
            f"pooled 差值 {pooled_net * 100:+.2f}pp/年，95% CI "
            f"[{ci_low * 100:+.2f}pp, {ci_high * 100:+.2f}pp] 跨 0、P(>0)={p_pos:.2f}："
            f"{STRUCTURAL_FAIL_TEXT}。")
    elif pooled_net > 0:
        code = "positive_but_thin"
        text_parts.append(
            f"pooled 差值 {pooled_net * 100:+.2f}pp/年、CI "
            f"[{ci_low * 100:+.2f}pp, {ci_high * 100:+.2f}pp] 不含 0——方向为正，"
            f"但 {n_obs} 期只覆盖 {n_obs} 个月、季度实际换仓次数以个位数计，"
            "仍只是两段样本内的方向一致，不构成结构性优势。")
    else:
        code = "negative"
        text_parts.append(
            f"pooled 差值 {pooled_net * 100:+.2f}pp/年、CI "
            f"[{ci_low * 100:+.2f}pp, {ci_high * 100:+.2f}pp] 不含 0 且为负——"
            "合并样本整体偏向月度，季度降频不占优。")
    if missing:
        text_parts.append(f"池化序列并不真的连续：缺 {'、'.join(missing)}（两窗各自丢首月），"
                          f"实际 {n_obs} 期而不是日历上的 {n_obs + len(missing)} 期。")
    if indep_net is not None and ref_net is not None and indep_net * ref_net < 0:
        text_parts.append(
            f"两窗点估计异号（独立窗 {indep_net * 100:+.2f}pp、参照窗 {ref_net * 100:+.2f}pp），"
            "pooled 是这两个异号读数的加权平均——合并把符号冲突抹平了，"
            "不能拿 pooled 的正负当「更可靠的方向」。")
    if breakeven_indep is not None or breakeven_ref is not None:
        parts = []
        if breakeven_ref is not None:
            parts.append(f"参照窗 {breakeven_ref:.1f}bp")
        if breakeven_indep is not None:
            parts.append(f"独立窗 {breakeven_indep:.1f}bp")
        if breakeven_pooled is not None:
            parts.append(f"pooled {breakeven_pooled:.1f}bp")
        text_parts.append("成本反超点（季度追平月度所需 bp）：" + "；".join(parts)
                          + "——逐档成本扫下来，两窗的反超点相差一个数量级以上。")
    return {"code": code, "includes_zero": includes_zero,
            "text": "".join(text_parts), "sentence": STRUCTURAL_FAIL_TEXT if includes_zero else None}


# ── 主流程 ────────────────────────────────────────────────────────────────


def window_metrics(built: dict[str, Any], top_n: int, costs_bp: Sequence[float],
                   grid_bp: Sequence[float]) -> dict[str, Any]:
    """一个窗口在给定成本档上的净值、换手与逐月超额。"""
    mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
    detail_costs = tuple(sorted({float(c) for c in (*costs_bp, *grid_bp)}))
    out: dict[str, Any] = {"n_codes": n_codes,
                           "window": [str(mkt.dates[0].date()), str(mkt.dates[-1].date())]}
    for cost in detail_costs:
        bench = rf.bench_at(panel, n_codes, cost)
        for period in (MONTHLY, QUARTERLY):
            turns: list[float] = []
            stats: dict[str, int] = {}
            curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost / 1e4, period=period,
                                     turns_out=turns, stats_out=stats)
            pairs = ap.excess(ap.monthly_returns(mkt.dates, curve),
                              ap.monthly_returns(mkt.dates, bench))
            alpha = ap.alpha_stats(pairs)
            out.setdefault(f"{cost:g}", {})[period] = {
                "alpha_annual": alpha.get("alpha_annual"),
                "t_stat": alpha.get("t_stat"),
                "n_months": alpha.get("n_months"),
                "turnover": round(float(sum(turns)), 4),
                "scheduled": stats.get("scheduled"),
                "traded": stats.get("traded"),
                "detail": [{"month": k, "excess": round(v, 6)} for k, v in pairs],
            }
    return out


def propagate(rows: Sequence[dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    """拼接序列上的配对 bootstrap：块长 1/3/6，主结果取 3；另给不跨窗的分段复核。"""
    q, m = pooled_series(rows)
    seg_lengths = [sum(1 for r in rows if r["window"] == t) for t in WINDOWS]
    boots = [paired_block_bootstrap(q, m, n_boot=n_boot, block=b, seed=seed) for b in BLOCKS]
    segmented = [segmented_paired_bootstrap(q, m, seg_lengths, n_boot=n_boot, block=b, seed=seed)
                 for b in BLOCKS]
    return {
        "quarterly_annual": boots[0]["quarterly_annual"],
        "monthly_annual": boots[0]["monthly_annual"],
        "diff_annual_point": boots[0]["diff_annual"],
        "paired_stats": paired_stats(q, m),
        "bootstrap": {f"block{b}": r for b, r in zip(BLOCKS, boots)},
        "segmented": {f"block{b}": r for b, r in zip(BLOCKS, segmented)},
        "primary": boots[BLOCKS.index(PRIMARY_BLOCK)],
        "segment_lengths": seg_lengths,
        "monthly_detail": [{"month": r["month"], "window": r["window"],
                            "quarterly_excess": round(r["quarterly_excess"], 6),
                            "monthly_excess": round(r["monthly_excess"], 6),
                            "diff": round(r["diff"], 6)} for r in rows],
        "coverage": coverage_of(rows),
    }


def run(data_dir: str = "data", top_n: int | None = None, seed: int = DEFAULT_SEED,
        n_boot: int = N_BOOT, grid_bp: Sequence[float] = COST_GRID_BP) -> dict[str, Any]:
    top_n = int(top_n or ov.TOP_N)
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    windows: dict[str, Any] = {}
    for tag, (start, end) in WINDOWS.items():
        built = qw.build_window(raw, items, start, end, top_n)
        windows[tag] = window_metrics(built, top_n, REPORT_COSTS_BP, grid_bp)
        windows[tag]["coverage"] = qw.window_coverage(raw, codes, start, end)
        windows[tag]["requested_window"] = [start, end]

    gate: dict[str, Any] = {"anchors": {}, "passports": []}
    for tag in ("reference", "independent"):
        for period, name in ((MONTHLY, "monthly"), (QUARTERLY, "quarterly")):
            row = windows[tag][f"{BASELINE_BP:g}"][period]
            got = {"alpha_16": float(row["alpha_annual"]), "turnover_16": float(row["turnover"])}
            gate["anchors"][f"{tag}:{name}"] = anchor_check(got, ANCHORS[tag][name])
        gate["passports"].append({
            "window": tag, "n_codes_got": windows[tag]["n_codes"],
            "n_codes_landed": ANCHOR_N_CODES[tag],
            "n_codes_ok": windows[tag]["n_codes"] == ANCHOR_N_CODES[tag],
        })
    gate["ok"] = all(a["passed"] for a in gate["anchors"].values()) and all(
        p["n_codes_ok"] for p in gate["passports"])

    # 逐档成本：两窗各自 + pooled 的差值点估计
    sweep: dict[str, Any] = {"grid_bp": list(grid_bp), "pooled": [], "by_window": {}}
    pooled_by_cost: dict[str, Any] = {}
    for cost in grid_bp:
        labeled: dict[str, list[dict[str, Any]]] = {}
        for tag in windows:
            cell = windows[tag][f"{cost:g}"]
            monthly = {d["month"]: float(d["excess"]) for d in cell[MONTHLY]["detail"]}
            labeled[tag] = [{"month": d["month"], "quarterly_excess": float(d["excess"]),
                             "monthly_excess": monthly[d["month"]]}
                            for d in cell[QUARTERLY]["detail"]]
        rows = pool_rows(labeled)
        pooled_by_cost[f"{cost:g}"] = {
            "rows": rows,
            "diff_annual": float(np.mean([r["diff"] for r in rows]) * 12.0),
        }
        sweep["pooled"].append({"cost_bp": cost,
                                "diff_annual": pooled_by_cost[f"{cost:g}"]["diff_annual"]})
        for tag in windows:
            q = float(windows[tag][f"{cost:g}"][QUARTERLY]["alpha_annual"])
            m = float(windows[tag][f"{cost:g}"][MONTHLY]["alpha_annual"])
            sweep["by_window"].setdefault(tag, []).append(
                {"cost_bp": cost, "diff_annual": q - m})

    breakeven: dict[str, Any] = {}
    for key, series in (("pooled", sweep["pooled"]), *((t, s) for t, s in sweep["by_window"].items())):
        fit = fit_linear([p["cost_bp"] for p in series], [p["diff_annual"] for p in series])
        cross = first_sign_change([p["cost_bp"] for p in series],
                                  [p["diff_annual"] for p in series])
        zero = crossing_bp(fit)
        breakeven[key] = {
            "fit": fit, "crossing_numeric": cross,
            "crossing_fit": None if zero is None else round(zero, 2),
            "within_grid": bool(cross["crossed"]),
        }

    pooled: dict[str, Any] = {}
    for cost in REPORT_COSTS_BP:
        pooled[f"{cost:g}"] = propagate(pooled_by_cost[f"{cost:g}"]["rows"],
                                       n_boot=n_boot, seed=seed)
    rows16 = pooled_by_cost[f"{BASELINE_BP:g}"]["rows"]

    net16 = pooled[f"{BASELINE_BP:g}"]
    prim = net16["primary"]
    verdict_block = verdict(
        float(net16["diff_annual_point"]), float(prim["ci_low"]), float(prim["ci_high"]),
        float(prim["p_diff_positive"]), int(net16["coverage"]["n_obs"]),
        net16["coverage"]["missing_months"],
        breakeven["pooled"]["crossing_fit"],
        indep_net=float(np.mean([r["diff"] for r in rows16 if r["window"] == "independent"]) * 12.0),
        ref_net=float(np.mean([r["diff"] for r in rows16 if r["window"] == "reference"]) * 12.0),
        breakeven_indep=breakeven["independent"]["crossing_fit"],
        breakeven_ref=breakeven["reference"]["crossing_fit"],
    )

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/pooled_diff.py",
            "top_n": top_n,
            "windows": {t: list(v) for t, v in WINDOWS.items()},
            "n_codes": {t: windows[t]["n_codes"] for t in windows},
            "periods": [MONTHLY, QUARTERLY],
            "report_costs_bp": list(REPORT_COSTS_BP),
            "grid_bp": list(grid_bp),
            "n_boot": n_boot,
            "seed": seed,
            "blocks": list(BLOCKS),
            "primary_block": PRIMARY_BLOCK,
            "sample_label": "in_sample_mixed",
            "promotion_allowed": False,
        },
        "gate": gate,
        "windows": windows,
        "sweep": sweep,
        "breakeven": breakeven,
        "pooled": pooled,
        "verdict": verdict_block,
    }


# ── 报告 ─────────────────────────────────────────────────────────────────


def artifact_view(payload: dict[str, Any]) -> dict[str, Any]:
    """给机器读的精简 JSON：去掉逐档重复的逐月明细与 sweeps 的包装，只留可复算的数值。"""
    wins: dict[str, Any] = {}
    for tag, w in payload["windows"].items():
        block = {"window": w["window"], "requested_window": w["requested_window"],
                 "n_codes": w["n_codes"], "coverage": w["coverage"]}
        for cost in REPORT_COSTS_BP:
            cell = w[f"{cost:g}"]
            block[f"{cost:g}"] = {
                str(period): {k: v for k, v in cell[period].items() if k != "detail"}
                for period in (MONTHLY, QUARTERLY)}
        wins[tag] = block
    pooled_view: dict[str, Any] = {}
    for cost in REPORT_COSTS_BP:
        row = payload["pooled"][f"{cost:g}"]
        entry = {k: row[k] for k in ("diff_annual_point", "quarterly_annual", "monthly_annual",
                                     "primary", "paired_stats", "bootstrap", "segmented",
                                     "coverage", "segment_lengths")}
        if cost == BASELINE_BP:
            entry["monthly_detail"] = row["monthly_detail"]
        pooled_view[f"{cost:g}"] = entry
    sweep_view = {
        "grid_bp": payload["sweep"]["grid_bp"],
        "pooled_diff_annual": [round(p["diff_annual"], 6) for p in payload["sweep"]["pooled"]],
        "by_window": {tag: [round(p["diff_annual"], 6) for p in series]
                      for tag, series in payload["sweep"]["by_window"].items()},
    }
    return {
        "meta": payload["meta"],
        "gate": payload["gate"],
        "windows": wins,
        "sweep": sweep_view,
        "breakeven": payload["breakeven"],
        "pooled": pooled_view,
        "verdict": payload["verdict"],
    }


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:+.{digits}f}pp"
    return "—"


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.{digits}f}"
    return "—"


def _width(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:.{digits}f}%"
    return "—"


def render(payload: dict[str, Any]) -> str:
    meta, gate, verdict_block = payload["meta"], payload["gate"], payload["verdict"]
    pooled = payload["pooled"]
    cov = pooled[f"{BASELINE_BP:g}"]["coverage"]
    prim = pooled[f"{BASELINE_BP:g}"]["primary"]
    lines = [
        "# 两窗合并的降频证据：28 期 pooled bootstrap 与成本反超点（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\pooled_diff.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"独立窗 {meta['windows']['independent'][0]}~{meta['windows']['independent'][1]}"
        f"（{meta['n_codes']['independent']} 只）、参照窗 "
        f"{meta['windows']['reference'][0]}~{meta['windows']['reference'][1]}"
        f"（{meta['n_codes']['reference']} 只）",
        f"> 配对重采样 {meta['n_boot']} 次、种子 {meta['seed']}、块长 {meta['blocks']}"
        f"（主结果取 {meta['primary_block']}）；成本网格 {min(meta['grid_bp']):g}~"
        f"{max(meta['grid_bp']):g}bp，步长 1bp，另补 13.615bp（现状）与 27.2bp（旧乘子·对照）两档",
        "> 两窗性质不同（独立窗是样本内、参照窗是既有 OOS 验证段），池化只做「合并读数」，"
        "`promotion_allowed=false`，不是收益预测。",
        "",
        "## 零、门槛与口径登记",
        "",
        "| 锚点（16bp） | 本脚本 | 落盘 | 判定 |",
        "|---|---|---|---|",
    ]
    for key, a in gate["anchors"].items():
        got, exp = a["got"], a["expected"]
        lines.append(f"| {key} | 超额 {_pct(got['alpha_16'])}、换手 {got['turnover_16']:.4f} | "
                     f"超额 {_pct(exp['alpha_16'])}、换手 {exp['turnover_16']:.4f} | "
                     f"{'PASS' if a['passed'] else '**FAIL**'} |")
    for p in gate["passports"]:
        lines.append(f"| {p['window']} 池内票数 | {p['n_codes_got']} | {p['n_codes_landed']} | "
                     f"{'PASS' if p['n_codes_ok'] else '**FAIL**'} |")
    lines += [
        "",
        f"口径判定：{'**通过**（数字与两窗落盘逐位一致，池内票数也与锚点相同）' if gate['ok'] else '**未通过，下面的表全部作废**'}。",
        "",
    ]
    if not gate["ok"]:
        lines += ["**BLOCKED**：门槛未过，不得读后面的池化数字。", ""]
        return "\n".join(lines) + "\n"

    lines += [
        "## 一、一句话",
        "",
        f"- pooled 16bp 差值 **{_pp(pooled[f'{BASELINE_BP:g}']['diff_annual_point'])}/年**"
        f"（95% CI [{_pp(prim['ci_low'])}, {_pp(prim['ci_high'])}]，"
        f"P(>0)={prim['p_diff_positive']:.2f}），块长 3；"
        f"27.2bp 旧乘子对照 {_pp(pooled[f'{LEGACY_BP:g}']['diff_annual_point'])}、"
        f"13.615bp 现状口径 {_pp(pooled[f'{CURRENT_BP:g}']['diff_annual_point'])}、"
        f"0bp 毛差 {_pp(pooled[f'{GROSS_BP:g}']['diff_annual_point'])}。",
        f"- 池化序列 {cov['n_obs']} 期（{cov['first_month']}~{cov['last_month']}），"
        f"**缺 {'、'.join(cov['missing_months']) if cov['missing_months'] else '无'}**"
        f"（两窗各自丢掉首月的部分月收益，所以不是日历上的连续 "
        f"{cov['calendar_months']} 个月）；"
        f"独立窗 {cov['per_window'].get('independent', 0)} 期 / 参照窗 "
        f"{cov['per_window'].get('reference', 0)} 期，按月份等权。",
        f"- 成本反超点：参照窗 **{payload['breakeven']['reference']['crossing_fit']}bp**"
        f"{'（在 0~50bp 网格内）' if payload['breakeven']['reference']['within_grid'] else '（网格外）'}、"
        f"独立窗 **{payload['breakeven']['independent']['crossing_fit']}bp**"
        f"{'（网格内）' if payload['breakeven']['independent']['within_grid'] else '（0~50bp 内达不到）'}、"
        f"pooled **{payload['breakeven']['pooled']['crossing_fit']}bp**"
        f"{'（网格内）' if payload['breakeven']['pooled']['within_grid'] else '（网格外）'}。",
        f"- **结论：{verdict_block['text']}**",
        "",
        "## 二、两窗并联读数（16bp，为什么不能只看一窗）",
        "",
        "| 窗口 | 期数 | 季度年化 | 月度年化 | 差值点估计 |",
        "|---|---|---|---|---|",
    ]
    for cost_key in (f"{BASELINE_BP:g}",):
        for tag in ("independent", "reference"):
            q = float(payload["windows"][tag][cost_key][QUARTERLY]["alpha_annual"])
            m = float(payload["windows"][tag][cost_key][MONTHLY]["alpha_annual"])
            rows_n = payload["windows"][tag][cost_key][QUARTERLY]["n_months"]
            lines.append(f"| {WINDOW_LABELS[tag]} | {rows_n} | {_pct(q)} | {_pct(m)} | "
                         f"{_pp(q - m)} |")
    indep16 = float(np.mean([r["diff"] for r in pooled[f"{BASELINE_BP:g}"]["monthly_detail"]
                             if r["window"] == "independent"]) * 12.0)
    ref16 = float(np.mean([r["diff"] for r in pooled[f"{BASELINE_BP:g}"]["monthly_detail"]
                           if r["window"] == "reference"]) * 12.0)
    lines += [
        f"| **pooled 等权拼接** | {cov['n_obs']} | — | — | "
        f"{_pp(pooled[f'{BASELINE_BP:g}']['diff_annual_point'])} |",
        "",
        f"两窗各自的单窗区间在 q-166 / q-169（均为 95%、块长 3）：参照窗 "
        f"[-18.59pp, +20.96pp]（跨 0）、独立窗 [-32.60pp, -6.05pp]（整段为负、不含 0）。"
        f"逐窗均值：独立窗 {_pp(indep16)}、参照窗 {_pp(ref16)}——"
        f"{'两窗异号，pooled 是异号读数的加权平均' if indep16 * ref16 < 0 else '两窗同号'}，"
        f"参照窗权重 {cov['per_window'].get('reference', 0)}/{cov['n_obs']}。",
        "",
        "## 三、pooled 配对 bootstrap（同一组下标同时索引季度/月度）",
        "",
        "| 成本档 | 季度年化 | 月度年化 | 差值点估计 | 95% CI | 区间宽度 | P(差>0) | 配对 t |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cost in REPORT_COSTS_BP:
        row = pooled[f"{cost:g}"]
        p = row["primary"]
        lines.append(
            f"| {COST_LABELS[f'{cost:g}']} | {_pct(row['quarterly_annual'])} | {_pct(row['monthly_annual'])} | "
            f"{_pp(row['diff_annual_point'])} | [{_pp(p['ci_low'])}, {_pp(p['ci_high'])}] | "
            f"{_width(p['ci_high'] - p['ci_low'])} | {p['p_diff_positive']:.2f} | "
            f"{_num(row['paired_stats']['t_stat'])} |")
    lines += [
        "",
        NOTE_LINE,
        "",
        "## 四、块长敏感性与「不跨接缝」的复核",
        "",
        "| 成本档 | 块长 1 | 块长 3 | 块长 6 | 分段(块长 3，不跨窗) |",
        "|---|---|---|---|---|",
    ]
    for cost in (GROSS_BP, BASELINE_BP, CURRENT_BP, LEGACY_BP):
        row = pooled[f"{cost:g}"]
        cells = []
        for b in meta["blocks"]:
            r = row["bootstrap"][f"block{b}"]
            cells.append(f"[{_pp(r['ci_low'])}, {_pp(r['ci_high'])}] P={r['p_diff_positive']:.2f}")
        seg = row["segmented"][f"block{PRIMARY_BLOCK}"]
        seg_txt = f"[{_pp(seg['ci_low'])}, {_pp(seg['ci_high'])}] P={seg['p_diff_positive']:.2f}"
        lines.append(f"| {COST_LABELS[f'{cost:g}']} | " + " | ".join(cells) + f" | {seg_txt} |")
    pooled_50 = {p["cost_bp"]: p["diff_annual"] for p in payload["sweep"]["pooled"]}[50.0]
    lines += [
        "",
        f"块长 6 在 {cov['n_obs']} 期上只剩 {int(np.ceil(cov['n_obs'] / 6))} 个块，"
        "重采样接近轮转整段序列、方差被人为压掉，是退化下界而不是「更保守」；"
        "「分段」一列把块限制在各自窗口内，避免 circular 回绕把 2024-08 和 2026-12 当邻居。",
        "",
        "## 五、成本反超点（0~50bp 逐档扫，季度何时追平月度）",
        "",
        "| 口径 | 0bp 差值 | 13.615bp 差值（现状） | 16bp 差值 | 27.2bp 差值（旧乘子·对照） | 50bp 差值 | "
        "数值首次由负转正 | 线性拟合反超点 | 0~50bp 内反超? |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("pooled", "两窗合并"), ("reference", "参照窗"), ("independent", "独立窗")):
        series = {p["cost_bp"]: p["diff_annual"] for p in
                  (payload["sweep"]["pooled"] if key == "pooled" else payload["sweep"]["by_window"][key])}
        be = payload["breakeven"][key]
        cross = be["crossing_numeric"]
        lines.append(
            f"| {label} | {_pp(series[0.0])} | {_pp(series[CURRENT_BP])} | "
            f"{_pp(series[BASELINE_BP])} | {_pp(series[LEGACY_BP])} | {_pp(series[50.0])} | "
            f"{str(cross['at_bp']) + 'bp' if cross['crossed'] else '50bp 内不反超'} | "
            f"{be['crossing_fit'] if be['crossing_fit'] is not None else '—'}bp | "
            f"{'是' if be['within_grid'] else '否'} |")
    lines += [
        "",
        "拟合只用 0~50bp 的差值点估计（成本对差值是近线性的，"
        f"线性拟合 R²：合并 {payload['breakeven']['pooled']['fit']['r2']:.4f}、"
        f"参照窗 {payload['breakeven']['reference']['fit']['r2']:.4f}、"
        f"独立窗 {payload['breakeven']['independent']['fit']['r2']:.4f}）；"
        "「反超点」是点估计的零点，不是置信区间意义上的「必然反超」。",
        "",
        f"读法：**参照窗从 {payload['breakeven']['reference']['crossing_fit']}bp 起就由负转正**，"
        f"而**独立窗要到 {payload['breakeven']['independent']['crossing_fit']}bp 才追平**——"
        "「成本到多少 bp 季度才会反超」这件事，两个窗口差了约两个数量级，"
        "所以不存在一个能同时解释两窗的成本档；"
        f"pooled 的拟合零点 {payload['breakeven']['pooled']['crossing_fit']}bp 刚好越过 50bp 网格上沿"
        f"（50bp 档差值仍为 {_pp(pooled_50)}），"
        "按验收口径记为「0~50bp 内不反超」；把成本调到 50bp 以上才让合并读数翻正，"
        "已经是在调参迁就结论，不是机制。",
        "",
        "## 六、28 期逐月明细（16bp）",
        "",
        "| 月份 | 窗口 | 季度超额 | 月度超额 | 差值 |",
        "|---|---|---|---|---|",
    ]
    for r in pooled[f"{BASELINE_BP:g}"]["monthly_detail"]:
        lines.append(f"| {r['month']} | {r['window']} | {_pct(r['quarterly_excess'])} | "
                     f"{_pct(r['monthly_excess'])} | {_pp(r['diff'])} |")
    st = pooled[f"{BASELINE_BP:g}"]["paired_stats"]
    lines += [
        "",
        f"{cov['n_obs']} 期里差值 >0 占 {st['hit_rate']:.0%}，最差 {_pp(st['worst_month'])}、"
        f"最好 {_pp(st['best_month'])}，月差波动 {_width(st['std_monthly_diff'])}。",
        "",
        "## 七、口径与局限",
        "",
        "- **池化不是「样本变大」**：两窗是两段行情，独立窗（2024-07~2025-06）还是挑因子时看过的"
        "样本内区间；把它们按月份等权拼起来，等于给样本内那段 11/28 的权重，"
        "任何「28 期比 17 期更可信」的说法都不成立。",
        "- 两窗池内票数不同（300 vs 293）、面板是 dropna 后各自建的，"
        "差值点估计只能比符号与量级，不能逐位对齐。",
        f"- 池化序列缺 {('、'.join(cov['missing_months']) or '无')}：两窗各自丢掉了首月（部分月）收益，"
        "所以 28 期并不等于 2024-08~2026-12 的 29 个月；接缝处也没有跨窗的连续观测。",
        "- 配对 bootstrap 的 circular 回绕在拼接序列上会把首尾当邻居（跨窗伪相邻），"
        "所以另给了「分段、不跨窗」的复核列；两列结论一致才能引用。",
        "- 成本按调仓日换手乘进净值，与 `quarterly_net_alpha` / `hold_band` 同一路径；"
        "不是逐笔成交模拟；反超点是点估计的零点，不含成本口径不确定性的传播。",
        "- 不改 `strategy/`、不改生产口径；`promotion_allowed=false`，不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="两窗合并的降频证据")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir, top_n=args.top_n, seed=args.seed, n_boot=args.n_boot)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(
        json.dumps(artifact_view(payload), ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")

    gate = payload["gate"]
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}")
    for k, a in gate["anchors"].items():
        print(f"  anchor {k}: {'PASS' if a['passed'] else 'FAIL'} {a['got']} vs {a['expected']}")
    print(f"  n_codes: {[(p['window'], p['n_codes_got'], p['n_codes_ok']) for p in gate['passports']]}")
    if gate["ok"]:
        for cost in (CURRENT_BP, BASELINE_BP, LEGACY_BP, GROSS_BP):
            row = payload["pooled"][f"{cost:g}"]
            p = row["primary"]
            print(f"  pooled {COST_LABELS[f'{cost:g}']} 差 {_pp(row['diff_annual_point'])}｜CI "
                  f"[{_pp(p['ci_low'])}, {_pp(p['ci_high'])}]｜P(>0)={p['p_diff_positive']:.2f}｜"
                  f"n={row['coverage']['n_obs']}")
        print("  breakeven: " + json.dumps({k: v["crossing_fit"] for k, v in
                                           payload["breakeven"].items()}, ensure_ascii=False))
        print(f"  verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"写入 {args.md_out} / {args.json_out}")
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
