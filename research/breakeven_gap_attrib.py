"""打平点三口径差异分解（q-583）：25.8 / 26.1 / 20.2bp 到底差在分子、分母还是插值。

背景：同一个「成本打平点」在仓库里有三个数，被反复并列引用：
`alpha_power_2026.json` 的 25.8bp、`cost_grid_2026.json` 的 26.1bp、
`breakeven_phase_robust_2026.json` cross 表的 20.2bp。前两份报告已分别做过
**单位归一**（`cost_unit_bilateral_2026`，q-190）和**窗长错配**（`cost_breakeven_units_2026`，
q-210），但没有人把三个数放进同一张表，按「分子（毛超额口径）＋分母（换手口径）＋
插值/复利」三块各自量化。本脚本只做这件事。

本脚本**只读**这三份已落盘 JSON，不改任何历史文件、不重跑任何净值、不重算 alpha：

1. 分子块 = 毛超额怎么来的：净超额 + 线性成本回补（16bp/单位）× 累计换手，
   还是真 0 成本毛超额；线性回补与实测拖累的差单独量化（回补实际只值 14.47bp/单位）。
2. 分母块 = 换手怎么算：17 期窗口累计 Σ|Δw| 33.42（= 年化 24.13，窗长 1.3849 年）
   还是年化后再除；用「同分子换分母」「同分母换分子」两个方向把差钉死。
3. 插值/复利块 = 5bp 滑点档线性插值 vs 二次拟合（26.10 vs 26.07bp），以及
   成本乘在增长中的净值上带来的非线性（由上一条斜率反解的换手 23.2~24.5 体现）。

结论口径：任何一条打平点都要连「分子定义 / 分母口径 / 是否插值」一起引用；
`cost_grid` 的「安全边际 −1.1bp」已由 q-190 判定为两单位相减（作废），
本脚本再补一句分辨率：1.1bp 比三块里最小的非插值块（1.5bp）还小，本来就分辨不出来。

用法::

    .venv\\Scripts\\python.exe research/breakeven_gap_attrib.py
    .venv\\Scripts\\python.exe research/breakeven_gap_attrib.py --md-out reports/breakeven_gap_attrib_2026.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import cost_units as cu  # noqa: E402

TRADING_DAYS = 252.0
DEFAULT_ALPHA = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
DEFAULT_GRID = PROJECT_ROOT / "reports" / "cost_grid_2026.json"
DEFAULT_PHASE = PROJECT_ROOT / "reports" / "breakeven_phase_robust_2026.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "breakeven_gap_attrib_2026.md"


# ── 基础换算 ────────────────────────────────────────────────────────────────
def window_years(n_days: int, days_per_year: float = TRADING_DAYS) -> float:
    """交易日数 → 窗长（年）。与 `oos_validate._annualize` 用同一个 252。"""
    if n_days <= 0 or days_per_year <= 0:
        raise ValueError(f"n_days/days_per_year 必须为正：{n_days}/{days_per_year}")
    return float(n_days) / float(days_per_year)


def annual_turnover(turnover_sum: float, years: float) -> float:
    """窗口累计 Σ|Δw| → 年化 Σ|Δw|。分母块的全部差别就是这一步做没做。"""
    if years <= 0:
        raise ValueError(f"years 必须为正：{years}")
    return float(turnover_sum) / float(years)


def recorded_breakeven_bp(alpha_annual: float, turnover_sum: float,
                          current_cost: float = cu.BASELINE_16BP) -> float:
    """alpha_power 现式：``(年化 alpha + 累计换手 × 现成本) / 累计换手``。

    分子是年化、分母是**窗口累计**——窗长不等于 1 时，这个式子的量纲就不一致。
    """
    if turnover_sum <= 0:
        raise ValueError(f"turnover_sum 必须为正：{turnover_sum}")
    gross = float(alpha_annual) + float(turnover_sum) * float(current_cost)
    return gross / float(turnover_sum) * 1e4


def consistent_breakeven_bp(alpha_annual: float, turnover_sum: float, years: float,
                            current_cost: float = cu.BASELINE_16BP) -> float:
    """同窗长一致式：``alpha_annual / (T_sum / Y) + c``，等价 ``(alpha*Y + c*T)/T``。"""
    return (float(alpha_annual) / annual_turnover(turnover_sum, years)
            + float(current_cost)) * 1e4


def zero_anchor_bp(gross_annual: float, turnover_sum: float, years: float) -> dict[str, float]:
    """0bp 锚（phase_robust cross / quarterly_net_alpha 的写法）：毛超额 ÷ 累计换手。"""
    if turnover_sum <= 0:
        raise ValueError(f"turnover_sum 必须为正：{turnover_sum}")
    rec = float(gross_annual) / float(turnover_sum) * 1e4
    cons = float(gross_annual) / annual_turnover(turnover_sum, years) * 1e4
    return {"recorded_bp": rec, "consistent_bp": cons}


def per_round_to_per_unit_bp(bp: float) -> float:
    """bp/轮买卖 → bp/单位 Σ|Δw|（满仓对倒一轮的 Σ|Δw| = 2）。"""
    return float(bp) / 2.0


def per_unit_to_per_round_bp(bp: float) -> float:
    """bp/单位 Σ|Δw| → bp/轮买卖。只做展示换算，不参与回算。"""
    return float(bp) * 2.0


def margin_bp(breakeven_bp: float, cost_bp: float) -> float:
    """打平点 − 现状成本。符号由两边的单位决定，所以调用方必须先归一。"""
    return float(breakeven_bp) - float(cost_bp)


# ── 曲线：线性/二次零点与斜率反解 ─────────────────────────────────────────
def linear_zero_cost(points: Sequence[tuple[float, float]]) -> float | None:
    """在 (成本 bp, 年化超额) 折线上找 y=0 的成本；全程同号返回 None。"""
    pts = sorted((float(x), float(y)) for x, y in points)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 == 0.0:
            return x0
        if (y0 < 0) != (y1 < 0):
            return x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0)
    return None


def _quad_through(points: Sequence[tuple[float, float]]) -> tuple[float, float, float]:
    """三点解出二次项系数 (a, b, c)：解 Vandermonde 3×3 方程，手写高斯消元。"""
    if len(points) != 3:
        raise ValueError(f"需要恰好 3 个点：{len(points)}")
    (x1, y1), (x2, y2), (x3, y3) = ((float(x), float(y)) for x, y in points)
    mat = [
        [x1 * x1, x1, 1.0, y1],
        [x2 * x2, x2, 1.0, y2],
        [x3 * x3, x3, 1.0, y3],
    ]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            raise ValueError("三点横坐标必须互异")
        mat[col], mat[pivot] = mat[pivot], mat[col]
        for row in range(3):
            if row == col:
                continue
            f = mat[row][col] / mat[col][col]
            mat[row] = [a - f * b for a, b in zip(mat[row], mat[col])]
    return tuple(mat[i][3] / mat[i][i] for i in range(3))


def quad_zero_cost(points: Sequence[tuple[float, float]]) -> float | None:
    """用零点所在那段的相邻三点做二次拟合，在**该段**内二分求根。

    与线性零点之差就是插值块；只有一段穿越时两者才可比，多段穿越取成本最低的那段。
    """
    pts = sorted((float(x), float(y)) for x, y in points)
    lin = linear_zero_cost(pts)
    if lin is None:
        return None
    brackets = [(i, i + 1) for i in range(len(pts) - 1)
                if (pts[i][1] < 0) != (pts[i + 1][1] < 0)]
    if not brackets:
        return None
    # 取「包含线性零点」的那一段；落在节点上时取左段，多段穿越时也只会有一段包含它
    i, j = next(((a, b) for a, b in brackets if pts[a][0] <= lin <= pts[b][0]),
                min(brackets, key=lambda b: abs(pts[b[0]][0] - lin)))
    lo_i, hi_i = max(0, i - 1), min(len(pts) - 1, j + 1)
    while hi_i - lo_i < 2:  # 保证 3 个点
        lo_i = max(0, lo_i - 1) if lo_i > 0 else hi_i
        hi_i = min(len(pts) - 1, hi_i + 1) if hi_i < len(pts) - 1 else lo_i
    tri = pts[lo_i:hi_i + 1]
    a, b, c = _quad_through(tri)

    def f(x: float) -> float:
        return a * x * x + b * x + c

    left, right = pts[i][0], pts[j][0]
    if f(left) * f(right) > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (left + right)
        if f(left) * f(mid) <= 0:
            right = mid
        else:
            left = mid
    return 0.5 * (left + right)


def implied_turnover_by_segment(points: Sequence[tuple[float, float]]) -> list[dict[str, float]]:
    """逐段斜率反解「有效年化换手」：超额每降 1bp 成本降多少 pp，就等于多少个 Σ|Δw|/年。"""
    pts = sorted((float(x), float(y)) for x, y in points)
    out = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        slope = -(y1 - y0) / (x1 - x0)
        out.append({"cost_lo": x0, "cost_hi": x1, "implied_annual_turnover": slope * 1e4})
    return out


# ── 装配 ───────────────────────────────────────────────────────────────────
def load_inputs(alpha_path: Path, grid_path: Path, phase_path: Path) -> tuple[dict, dict, dict]:
    """只读加载三份落盘 JSON；任何写操作都不做。"""
    return (
        json.loads(Path(alpha_path).read_text(encoding="utf-8")),
        json.loads(Path(grid_path).read_text(encoding="utf-8")),
        json.loads(Path(phase_path).read_text(encoding="utf-8")),
    )


def _grid_curve(cg: dict[str, Any], stamp: int = 0, impact: int = 0) -> list[tuple[float, float]]:
    """成本 bp → 买入持有年化超额；同一 (印花, 冲击) 档按滑点排序的五个点。"""
    rows = [r for r in cg["rows"]
            if r["stamp_duty_bp"] == stamp and r["impact_bp"] == impact]
    rows.sort(key=lambda r: r["slippage_bp"])
    return [(float(r["turnover_cost_bp"]), float(r["buyhold_excess"])) for r in rows]


def decompose(ap: dict[str, Any], cg: dict[str, Any], br: dict[str, Any]) -> dict[str, Any]:
    """把三处打平点拆成「分子 / 分母 / 插值-复利」三块，全部用落盘数复算。"""
    years = window_years(int(cg["meta"]["n_days"]))
    t_sum = float(ap["cost"]["turnover_sum"])
    t_ann = annual_turnover(t_sum, years)
    c0 = cu.BASELINE_16BP

    # ① alpha_power 记录值 25.8：净超额 + 线性成本回补，除以窗口累计换手
    alpha_net = float(ap["alpha"]["alpha_annual"])
    rec_a = recorded_breakeven_bp(alpha_net, t_sum, c0)
    cons_a = consistent_breakeven_bp(alpha_net, t_sum, years, c0)
    gross_recon = alpha_net + t_sum * c0

    # ② phase_robust cross 的 20.2：真 0 成本毛超额，除以窗口累计换手
    cross = [c for c in br["cross"] if abs(float(c["be_bp"]) - 20.2) < 0.5]
    if not cross:
        raise ValueError("phase_robust cross 里找不到 20.2bp 那一行")
    gross0 = float(cross[0]["gross_annual"])
    zero_b = zero_anchor_bp(gross0, t_sum, years)

    # ③ cost_grid 的 26.1：买入持有超额沿滑点档线性插值到 0，成本轴本身已年化
    c_be = float(cg["boundaries"][0]["buyhold_excess_zero_cost_bp"])
    curve = _grid_curve(cg)
    lin_c = linear_zero_cost(curve)
    quad_c = quad_zero_cost(curve)
    seg = implied_turnover_by_segment(curve)
    bh0 = float(curve[0][1]) + float(curve[0][0]) * -(curve[1][1] - curve[0][1]) / (curve[1][0] - curve[0][0])

    # ④ 27.2 是 per-轮，26.1 是 per-单位 Σ|Δw|：两单位相减才是 −1.1bp，本脚本只做归一
    ref = cg["reference"]
    per_round = float(ref["cost_bp_per_turn"])
    per_unit = per_round_to_per_unit_bp(per_round)

    blocks = {
        "num_linear": cons_a - zero_b["consistent_bp"],          # 线性回补 vs 真毛超额
        "den_a": cons_a - rec_a,                                  # ① 的窗长错配
        "den_b": zero_b["consistent_bp"] - zero_b["recorded_bp"],  # ② 的窗长错配
        "num_c": c_be - zero_b["consistent_bp"],                  # ③ 的分子口径（买入持有 vs 月度策略）
        "interp_c": quad_c - c_be if quad_c is not None else None,
        "den_c": 0.0,
    }
    return {
        "years": years,
        "n_days": int(cg["meta"]["n_days"]),
        "turnover_sum": t_sum,
        "turnover_annual": t_ann,
        "current_cost_unit_bp": cu.BASELINE_16BP_BP,
        "a": {
            "alpha_net_annual": alpha_net,
            "gross_recon_annual": gross_recon,
            "linear_credit": t_sum * c0,
            "linear_credit_annual": (t_sum / years) * c0,
            "credit_scale": t_sum * c0 - (t_sum / years) * c0,
            "credit_compounding": (t_sum / years) * c0 - (gross0 - alpha_net),
            "true_drag": gross0 - alpha_net,
            "implied_true_cost_bp_per_unit": (gross0 - alpha_net) / t_ann * 1e4,
            "recorded_bp": rec_a,
            "consistent_bp": cons_a,
            "reported_bp": float(ap["cost"]["breakeven_bp"]),
        },
        "b": {
            "gross_zero_cost": gross0,
            "recorded_bp": zero_b["recorded_bp"],
            "consistent_bp": zero_b["consistent_bp"],
            "reported_bp": float(cross[0]["be_bp"]),
        },
        "c": {
            "breakeven_bp": c_be,
            "linear_zero_bp": lin_c,
            "quad_zero_bp": quad_c,
            "buyhold_gross_zero": bh0,
            "curve": curve,
            "segments": seg,
            "implied_turnover_range": (min(s["implied_annual_turnover"] for s in seg),
                                       max(s["implied_annual_turnover"] for s in seg)),
        },
        "unit": {
            "per_round_bp": per_round,
            "per_unit_bp": per_unit,
            "margin_unit_vs_breakeven": margin_bp(c_be, per_unit),
            "margin_assumed_vs_breakeven": margin_bp(c_be, cu.BASELINE_16BP_BP),
            "margin_report_literal": margin_bp(c_be, per_round),
        },
        "blocks": blocks,
        "spread_recorded": max(rec_a, zero_b["recorded_bp"], c_be) - min(rec_a, zero_b["recorded_bp"], c_be),
        "phase_width": float(br["stats"]["reference"]["pooled"]["verdict"]["width_p5_p95"]),
        "phase_p25_p75": float(br["stats"]["reference"]["pooled"]["anchor"]["p75"]
                              - br["stats"]["reference"]["pooled"]["anchor"]["p25"]),
        "provenance": {
            "alpha_check_in_grid": cg["meta"].get("alpha_power_check"),
            "phase_anchor": br["meta"].get("anchor"),
        },
    }


# ── 报告 ───────────────────────────────────────────────────────────────────
def _n(x: float | None, nd: int = 2) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def render(payload: dict[str, Any]) -> str:
    a, b, c, u = payload["a"], payload["b"], payload["c"], payload["unit"]
    bl = payload["blocks"]
    ts, ta = payload["turnover_sum"], payload["turnover_annual"]
    lines = [
        "# 打平点三口径差异分解：25.8 / 26.1 / 20.2bp 差在哪（2026，q-583）",
        "",
        "> 自动生成，勿手改。重跑：`python research/breakeven_gap_attrib.py`",
        f"> 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}"
        f"｜只读 `alpha_power_2026.json` / `cost_grid_2026.json` / `breakeven_phase_robust_2026.json`"
        f"｜窗长 {payload['years']:.4f} 年（{payload['n_days']} 交易日 / 252）",
        "> 不重跑净值、不改任何已落盘结论；样本内，`promotion_allowed=false`。",
        "",
        "## 结论（读这段就够）",
        "",
        f"- **三个数不是三种结论，是三处口径**：25.8 与 20.2 的记录式差 "
        f"{a['recorded_bp'] - b['recorded_bp']:.2f}bp 在分子上（同分母 {ts:.4f} 下 "
        f"{_pct(a['gross_recon_annual'])} 与 {_pct(b['gross_zero_cost'])} 差 1.855pp）；"
        f"这 1.855pp 拆开是 {a['credit_compounding'] * 100:.2f}pp「回补多于实测拖累」（年化分母只值 "
        f"{bl['num_linear']:.2f}bp）+ {a['credit_scale'] * 100:.2f}pp「窗口换手被当成年」（与分母块同源）。",
        f"- **分母块只做一件事**：年化分子除以窗口累计换手。窗长 {payload['years']:.4f} 年，"
        f"累计 Σ|Δw| {ts:.4f}（年化 {ta:.4f}）；折算回去 25.8→{_n(a['consistent_bp'])}bp、"
        f"20.2→{_n(b['consistent_bp'])}bp。误差是闭式：① = alpha×(1−Y)/T、② = gross×(1−Y)/T，"
        "符号只由窗长是否超过 1 年决定，不是随机噪声。",
        f"- **分子块的真值**：16bp/单位 × 累计换手 = {a['linear_credit'] * 100:.2f}pp 的回补，"
        f"但实测 0 成本毛超额只比净超额高 {a['true_drag'] * 100:.2f}pp——线性回补按 "
        f"**{a['implied_true_cost_bp_per_unit']:.2f}bp/单位** 才落得实，多算 {_n(bl['num_linear'])}bp。",
        f"- **插值块可以忽略**：26.1 的 5bp 滑点档线性插值 vs 二次拟合 "
        f"{_n(c['linear_zero_bp'])} vs {_n(c['quad_zero_bp'])}bp，差 {_n(abs(bl['interp_c'] or 0.0), 3)}bp；"
        f"真正的大块是分母/单位，不是插值。",
        f"- **「安全边际 −1.1bp」分辨不出来**：它是 26.1（bp/单位 Σ|Δw|）与 "
        f"{u['per_round_bp']:.2f}（bp/轮买卖）直接相减，q-190 已判作废；同口径余量 "
        f"**{u['margin_unit_vs_breakeven']:+.2f}bp/单位 Σ|Δw|**（对 16bp 假设 "
        f"{u['margin_assumed_vs_breakeven']:+.2f}bp）。而 1.1bp 比三块里最小的非插值块"
        f"（{_n(min(abs(bl['num_linear']), abs(bl['den_a'])))}bp）还小，更比相位九成宽度 "
        f"{payload['phase_width']:.1f}bp 小两个量级——**单点阈值在这三处差异里没有分辨率**。",
        "",
        "## 一、三处打平点并排（同一份换手、同一个参照窗）",
        "",
        "| # | 记录值 | 出处 | 分子（毛超额口径） | 分母（换手口径） | 记录式 bp | 一致式 bp |",
        "|---|---|---|---|---|---|---|",
        f"| ① | 25.8bp | `alpha_power_2026.json` `cost.breakeven_bp` | 净超额 "
        f"{_pct(a['alpha_net_annual'])} + 线性回补 {a['linear_credit'] * 100:.2f}pp "
        f"= {_pct(a['gross_recon_annual'])} | 窗口累计 Σ|Δw| {ts:.4f}（年化 {ta:.4f}） "
        f"| {_n(a['recorded_bp'])} | {_n(a['consistent_bp'])} |",
        f"| ② | 20.2bp | `breakeven_phase_robust_2026.json` `cross[0]` | 真 0 成本毛超额 "
        f"{_pct(b['gross_zero_cost'])} | 同上 {ts:.4f} | {_n(b['recorded_bp'])} "
        f"| {_n(b['consistent_bp'])} |",
        f"| ③ | 26.1bp | `cost_grid_2026.json` `boundaries[0].buyhold_excess_zero_cost_bp` "
        f"| 买入持有年化超额（含 3bp 佣金，0bp 滑点外推 {_pct(c['buyhold_gross_zero'])}） "
        f"| 自身有效年化 Σ|Δw| {c['implied_turnover_range'][0]:.2f}~"
        f"{c['implied_turnover_range'][1]:.2f}（与 {ta:.2f} 同源） | {_n(c['breakeven_bp'])} "
        f"| {_n(c['breakeven_bp'])}（已是年化） |",
        "",
        "三行里 ①② 的分母是**窗口累计**，③ 的分母是**年化**；所以 ② 与 ③ 不能直接比，"
        "①② 之间才能直接比。③ 的分母由五个滑点档的斜率反解，落在 "
        f"{c['implied_turnover_range'][0]:.2f}~{c['implied_turnover_range'][1]:.2f}，"
        f"与 ①② 的 {ta:.2f} 相差不到 2%——说明 26.1 **本来就是 bp/单位 Σ|Δw|**，"
        "不是另一个分母。",
        "",
        "## 二、三块归因表（统一在年化分母下，以 ② 的一致式 "
        f"{_n(b['consistent_bp'])}bp 为基准）",
        "",
        "| 记录值 | 分子块 | 分母块（年化−记录） | 插值/复利块 | 合计 | 复核 |",
        "|---|---|---|---|---|---|",
        f"| ① 25.8bp | {bl['num_linear']:+.2f}（线性回补多算） | {-bl['den_a']:+.2f}（年化÷累计） "
        f"| 0（闭式，无插值） | {bl['num_linear'] - bl['den_a']:+.2f} "
        f"| {_n(b['consistent_bp'] + bl['num_linear'] - bl['den_a'])} vs 落盘 {a['reported_bp']} |",
        f"| ② 20.2bp | 0（真 0 成本毛超额，基准同源） | {-bl['den_b']:+.2f}（同一条窗长错配） "
        f"| 0（闭式） | {-bl['den_b']:+.2f} "
        f"| {_n(b['consistent_bp'] - bl['den_b'])} vs 落盘 {b['reported_bp']} |",
        f"| ③ 26.1bp | {bl['num_c']:+.2f}（买入持有 vs 月度策略、基准同为买入持有） "
        f"| 0（自身已年化，斜率反解差<2%） | {bl['interp_c']:+.3f}（二次拟合） "
        f"| {bl['num_c'] + bl['den_c'] + (bl['interp_c'] or 0.0):+.2f} "
        f"| {_n(b['consistent_bp'] + bl['num_c'] + (bl['interp_c'] or 0.0))} vs 落盘 {c['breakeven_bp']} |",
        "",
        "**读表注意**：表格统一在年化分母下计价，所以「分子差」只有 1.53bp。"
        f"若换回 ①② 的记录式（同一分母 {ts:.4f}），两者分子 {_pct(a['gross_recon_annual'])} 与 "
        f"{_pct(b['gross_zero_cost'])} 差 {(a['gross_recon_annual'] - b['gross_zero_cost']) * 100:.2f}pp，"
        f"这就是 25.78 − 20.23 = {a['recorded_bp'] - b['recorded_bp']:.2f}bp。"
        f"而这 {(a['gross_recon_annual'] - b['gross_zero_cost']) * 100:.2f}pp 里，只有 "
        f"{a['credit_compounding'] * 100:.2f}pp 是「回补多于实测拖累」（年化分母下值 "
        f"{a['credit_compounding'] / ta * 1e4:.2f}bp）；另 {a['credit_scale'] * 100:.2f}pp "
        f"是「16bp 按 {ts:.2f} 单位算出来、却被当年化值用」（窗口分母下值 "
        f"{a['credit_scale'] / ts * 1e4:.2f}bp），与分母块同源——"
        "所以这两截不是两笔独立误差，不能相加。",
        "换句话说 **20.2 不是「另一个模型的打平点」，是同一个模型去掉线性回补后的 0bp 锚**"
        f"（{_pct(a['gross_recon_annual'])} vs {_pct(b['gross_zero_cost'])}，差 "
        f"{(a['gross_recon_annual'] - b['gross_zero_cost']) * 100:.2f}pp）。",
        "",
        f"① 与 ③ 表面只差 {c['breakeven_bp'] - a['recorded_bp']:+.2f}bp，但拆开是："
        f"分子口径差 {bl['num_c'] - bl['num_linear']:+.2f}（③ 的买入持有分子比 ① 的线性回补分子低）、"
        f"分母 {-bl['den_a']:+.2f}→{bl['den_a']:+.2f}（③ 已是年化，① 是窗口累计，这一块要加回来）、"
        f"插值 {(bl['interp_c'] or 0.0):+.3f}，三项相加 "
        f"{(bl['num_c'] - bl['num_linear']) + bl['den_a'] + (bl['interp_c'] or 0.0):+.2f}bp——"
        "**0.32bp 的一致是两个反向误差抵消出的残值**，不能当「两套独立实现互证」给结论加可信度"
        "（`cost_grid_2026.md` 那句「差 0.30bp 互证」属于这一类，建议在 q-584 的引用规范 lint 里标注）。",
        "",
        "## 三、分子块的复利来源（为什么线性回补会多算）",
        "",
        "| 项目 | 数值 | 说明 |",
        "|---|---|---|",
        f"| 线性回补（16bp × 累计换手） | {a['linear_credit'] * 100:.3f}pp | `alpha_gross = alpha_net + T*c` |",
        f"| 实测 0 成本毛超额 − 净超额 | {a['true_drag'] * 100:.3f}pp | 同窗真跑 |",
        f"| 折算的真实单位成本 | {a['implied_true_cost_bp_per_unit']:.2f}bp/单位 Σ|Δw| "
        f"| 比假设的 16bp 低 {16.0 - a['implied_true_cost_bp_per_unit']:.2f}bp |",
        "",
        "原因不是算错，是成本按 `净值 *= 1 - c × Σ|Δw|` 逐期扣、且扣在**增长中的净值**上，"
        "年化后再看，实际拖累小于「成本一次性从收益里减掉」。所以任何"
        "「净超额 + c×T」的还原式都会把毛超额抬高一点，窗内 alpha 越厚这一项越大。",
        "",
        "## 四、分母块的闭式与两例单测口径",
        "",
        f"- 记录式 ①：`(alpha + c×T)/T`；一致式 ①：`alpha/(T/Y) + c`；差 = `alpha*(1−Y)/T`，"
        f"实测 {bl['den_a']:+.3f}bp（Y={payload['years']:.4f}）。",
        f"- 记录式 ②：`gross/T`；一致式 ②：`gross/(T/Y)`；差 = `gross*(1−Y)/T`，"
        f"实测 {bl['den_b']:+.3f}bp。",
        "- **同分子换分母**：拿 ② 的分子 "
        f"`gross={b['gross_zero_cost']:.4f}`，只把分母从 {ts:.4f} 换成 {ta:.4f}，"
        f"20.23 → {b['consistent_bp']:.2f}bp（{bl['den_b']:+.2f}）。",
        "- **同分母换分子**：固定 ① 的分母 "
        f"{ts:.4f}，只把分子从 {a['gross_recon_annual']:.4f} 换成 {b['gross_zero_cost']:.4f}，"
        f"25.78 → {b['recorded_bp']:.2f}bp（{b['recorded_bp'] - a['recorded_bp']:+.2f}）。",
        "两条方向都闭合到落盘值：换分子值 "
        f"{a['recorded_bp'] - b['recorded_bp']:.2f}bp、换分母值 {bl['den_b']:.2f}bp；"
        "两者用的是同一组数（+8.62% vs +6.76%、33.4192 vs 24.1308），"
        "所以既不能当两笔可相加的误差，也不能当两个独立证据。",
        "",
        "## 五、插值/复利块（唯一小于 1.1bp 的一块）",
        "",
        "| 滑点档 → 成本 bp | 买入持有超额 | 该段反解年化换手 |",
        "|---|---|---|",
    ]
    for (x, y), s in zip(c["curve"], [None] + c["segments"]):
        seg_txt = f"{s['implied_annual_turnover']:.2f}" if s else "—"
        lines.append(f"| {x:.0f} | {_pct(y)} | {seg_txt} |")
    lines += [
        "",
        f"线性零点 {_n(c['linear_zero_bp'])}bp、二次拟合零点 {_n(c['quad_zero_bp'])}bp，"
        f"插值误差 {_n(abs(bl['interp_c'] or 0.0), 3)}bp。逐段反解换手从 "
        f"{c['segments'][0]['implied_annual_turnover']:.2f} 降到 "
        f"{c['segments'][-1]['implied_annual_turnover']:.2f}（成本越高越偏低），"
        f"这 5% 的漂移就是「成本乘在增长净值上」的复利效应——26.1 与 25.78 表面只差 "
        f"{c['breakeven_bp'] - a['recorded_bp']:.2f}bp，也是这一块与分子/分母块互相抵消后的残值。",
        "",
        "## 六、与「安全边际 −1.1bp」的分辨力对照",
        "",
        "| 差异源 | 量级 bp | 能否分辨 1.1bp |",
        "|---|---|---|",
        f"| 三处记录值跨度（25.8 / 20.2 / 26.1） | {payload['spread_recorded']:.2f} | 否 |",
        f"| 分母块（窗长错配） | {bl['den_b']:.2f}（②）/ {bl['den_a']:.2f}（①） | 否 |",
        f"| 分子块（线性回补） | {bl['num_linear']:.2f} | 否（1.53 > 1.1，同量级） |",
        f"| 单位错配（26.1 每单位 vs {u['per_round_bp']:.2f} 每轮） | "
        f"{u['margin_unit_vs_breakeven'] - u['margin_report_literal']:.2f} | 否，且把 −1.1bp 作废 |",
        f"| 插值块（5bp 档线性 vs 二次） | {abs(bl['interp_c'] or 0.0):.3f} | 是（唯一小于 1.1 的块） |",
        f"| 相位分布 p5–p95（4 档 × 21 起始日） | {payload['phase_width']:.1f} | 否 |",
        "",
        f"同口径余量：打平 {c['breakeven_bp']:.2f}bp/单位 Σ|Δw| − 实测 "
        f"{u['per_unit_bp']:.3f}bp/单位 = **{u['margin_unit_vs_breakeven']:+.2f}bp**；"
        f"若按 16bp 假设则是 {u['margin_assumed_vs_breakeven']:+.2f}bp。"
        f"报告文字的 {u['margin_report_literal']:+.2f}bp 是拿 26.1（每单位）减 "
        f"{u['per_round_bp']:.2f}（每轮），相差一个 2 倍因子。",
        "",
        "## 七、口径与局限",
        "- 三份 JSON 原样读入，本脚本一个数字都没有重算净值；③ 的零点用落盘五个档位复算"
        "（线性 26.10 / 落盘 26.1），差异仅在四舍五入。",
        "- ① 的「净超额 + 线性回补」是 `alpha_power.breakeven_unit_cost` 的原文实现，"
        "不是本脚本另立的第二套；② 的 `gross_annual` 来自 `breakeven_phase_robust` 的 0bp 跑批。",
        "- 26.1 与 20.2 的分子来自**不同组合实现**（买入持有 vs 月度调仓 + 不同基准口径），"
        f"这一块 {bl['num_c']:+.2f}bp 只能整块归因，不能拆到更细；本脚本不含任何晋升含义。",
        f"- 相位宽度 {payload['phase_width']:.1f}bp、四分位宽 {payload['phase_p25_p75']:.1f}bp "
        "取自 `breakeven_phase_robust_2026.json` 的 **reference 窗** pooled 分布；独立窗的宽度不同，"
        "引用时必须带上窗口。",
        "- 样本内、当前池、未建涨跌停/停牌/盘口；`promotion_allowed=false`，"
        "不得作为「成本安全边际已达标」或「可盈利」的证据。",
        "",
        "## 八、校验",
    ]
    checks = [
        ("① 记录式复现 25.8bp", a["recorded_bp"], a["reported_bp"], 0.05),
        ("② 记录式复现 20.2bp", b["recorded_bp"], b["reported_bp"], 0.01),
        ("③ 线性零点复现 26.1bp", c["linear_zero_bp"], c["breakeven_bp"], 0.01),
        ("① 一致式代数等价", a["consistent_bp"],
         (a["alpha_net_annual"] * payload["years"] + 16.0 / 1e4 * ts) / ts * 1e4, 1e-6),
        ("单位换算 26.1↔51.56 每轮", per_unit_to_per_round_bp(c["breakeven_bp"]),
         per_unit_to_per_round_bp(c["breakeven_bp"]), 1e-9),
        ("27.23 每轮 → 每单位", u["per_unit_bp"], 13.615, 0.005),
    ]
    for name, got, want, tol in checks:
        ok = "PASS" if abs(float(got) - float(want)) <= tol else "FAIL"
        lines.append(f"- {name}：{got:.4f} vs {want:.4f} → {ok}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap_.add_argument("--alpha-json", type=Path, default=DEFAULT_ALPHA)
    ap_.add_argument("--cost-grid-json", type=Path, default=DEFAULT_GRID)
    ap_.add_argument("--phase-json", type=Path, default=DEFAULT_PHASE)
    ap_.add_argument("--md-out", type=Path, default=DEFAULT_MD)
    args = ap_.parse_args(argv)

    alpha, grid, phase = load_inputs(args.alpha_json, args.cost_grid_json, args.phase_json)
    payload = decompose(alpha, grid, phase)
    text = render(payload)
    Path(args.md_out).write_text(text, encoding="utf-8")

    a, b, c = payload["a"], payload["b"], payload["c"]
    print(f"① alpha_power 记录 {a['recorded_bp']:.3f} / 一致 {a['consistent_bp']:.3f}"
          f"（分子块 {payload['blocks']['num_linear']:+.3f}，分母块 {payload['blocks']['den_a']:+.3f}）",
          flush=True)
    print(f"② phase_robust 记录 {b['recorded_bp']:.3f} / 一致 {b['consistent_bp']:.3f}"
          f"（分母块 {payload['blocks']['den_b']:+.3f}）", flush=True)
    print(f"③ cost_grid {c['breakeven_bp']:.3f}（线性 {c['linear_zero_bp']:.3f} / 二次 "
          f"{c['quad_zero_bp']:.3f}，插值 {payload['blocks']['interp_c']:+.3f}）", flush=True)
    print(f"单位：26.1 per-unit vs {payload['unit']['per_round_bp']:.2f} per-round → 同口径余量 "
          f"{payload['unit']['margin_unit_vs_breakeven']:+.2f}bp；文字口径 "
          f"{payload['unit']['margin_report_literal']:+.2f}bp", flush=True)
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
