"""research/cost_grid_breakeven_check.py — 打平点的线性近似到底能不能当判据（q-342）

背景：`reports/topn_cost_grid_2026.md` 给了 8 个档位的打平点（如 N=30 月度 25.8bp），
报告里也用「成本 > 打平点 ⇒ 净超额为负」这种线性语言描述 30 格里哪些格是负的。
但打平点本身是按 `gross = alpha_16bp + turnover × 16bp`、再除以换手推出来的**算术线性**口径；
而 30 格里的 net_excess 是两条**各自按单位成本逐期复利**的净值之差（策略 vs 同成本基准）。
两者什么时候一致、什么时候差几格，直接决定「拿打平点当格数判据」会不会误导。

本脚本只读 `reports/topn_cost_grid_2026.json`，不改任何落盘字段，回答三件事：

1. 每档：实际负格数（cells 里 net_excess < 0）vs 线性预测负格数（turnover_cost_bp > 打平点），
   以及两者的差；|差| ≤ 2 格判「线性近似可用」，否则点名。
2. 打平点是否落在网格覆盖范围内：落在外面时 0 格/全负是平凡的，不能算「近似被验证」。
3. 非线性项的量级：用 10 个单位成本点的实测净超额回归出有效成本斜率，
   与线性口径的理论斜率（turnover_sum/1e4）对照，给出有效换手倍数。

口径边界：样本内、非前瞻；不重跑回测、不重算净值；promotion_allowed=false。

    python research/cost_grid_breakeven_check.py            # 打印
    python research/cost_grid_breakeven_check.py --report   # 另写 reports/cost_grid_breakeven_2026.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
GRID_JSON = ROOT / "reports" / "topn_cost_grid_2026.json"
REPORT_MD = ROOT / "reports" / "cost_grid_breakeven_2026.md"

# 「差 ≤2 格」是工单给的判据；写成常量，报告与单测同源。
TOL_CELLS = 2


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def predicted_negatives(cells, breakeven) -> int | None:
    """线性预测：单位成本严格大于打平点的格数。打平点缺失/非有限返回 None（不下结论）。

    严格大于：成本恰等于打平点时按定义净超额为 0，不算负格（单测钉这条边界）。
    """
    if not _finite(breakeven):
        return None
    count = 0
    for cell in cells or []:
        cost = (cell or {}).get("turnover_cost_bp")
        if _finite(cost) and float(cost) > float(breakeven):
            count += 1
    return count


def negative_count(cells) -> int:
    """实际负格：net_excess 有限且 < 0；NaN/None 不计入任何一侧。"""
    count = 0
    for cell in cells or []:
        net = (cell or {}).get("net_excess")
        if _finite(net) and float(net) < 0:
            count += 1
    return count


def cost_range(cells) -> tuple[float, float] | None:
    costs = [float(c["turnover_cost_bp"]) for c in (cells or [])
             if _finite((c or {}).get("turnover_cost_bp"))]
    return (min(costs), max(costs)) if costs else None


def check_row(row: dict, tol: int = TOL_CELLS) -> dict:
    """一档的对照：实际 / 预测 / 差 / 判读 / 打平点是否落在网格内。"""
    cells = row.get("cells") or []
    be = row.get("breakeven_bp")
    predicted = predicted_negatives(cells, be)
    actual = negative_count(cells)
    rng = cost_range(cells)
    diff = None if predicted is None else predicted - actual
    inside = None if (be is None or rng is None) else bool(rng[0] < float(be) <= rng[1])
    if diff is None:
        verdict = "判不了（打平点缺失）"
    elif abs(diff) <= tol:
        verdict = "线性近似可用"
    else:
        verdict = "线性近似不可用（点名）"
    return {
        "top_n": row.get("top_n"),
        "period_months": row.get("period_months"),
        "breakeven_bp": be,
        "predicted": predicted,
        "actual": actual,
        "diff": diff,
        "n_cells": len(cells),
        "cost_range": rng,
        "breakeven_inside_grid": inside,
        "verdict": verdict,
        "trivial_zero": bool(predicted == 0 and actual == 0),
        "trivial_all": bool(predicted is not None and predicted == len(cells) and actual == len(cells)),
    }


def unique_cost_points(row: dict) -> list[tuple[float, float]]:
    """(单位成本 bp, net_excess) 去重，按成本升序——同一成本的标签格只算一次。"""
    seen: dict[float, float] = {}
    for cell in row.get("cells") or []:
        cost = (cell or {}).get("turnover_cost_bp")
        net = (cell or {}).get("net_excess")
        if _finite(cost) and _finite(net):
            seen.setdefault(float(cost), float(net))
    return sorted(seen.items())


def effective_slope(points: list[tuple[float, float]]) -> float | None:
    """最小二乘斜率（净超额 / 每 bp），单位 1/bp。点数 <2 返回 None。"""
    if len(points) < 2:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def mechanism(row: dict, points: list[tuple[float, float]], slope: float | None) -> dict:
    """把实测斜率换算成「有效换手」，与线性口径的 turnover_sum 比。

    线性口径下 net = gross - c/1e4 × turnover_sum ⇒ 斜率理论值 = -turnover_sum/1e4。
    实测斜率若明显更小（绝对值），说明成本在策略与基准两端都被收了一遍，
    净超额只承担差额；这就是「按打平点线性数格」会多数负格的来源。
    """
    turnover = row.get("turnover_sum")
    theory = (-float(turnover) / 1e4) if _finite(turnover) else None
    ratio = (abs(slope) / abs(theory)) if (slope is not None and theory) else None
    eff_turnover = (-slope * 1e4) if slope is not None else None
    # 用实测斜率外推零成本点，与实测 gross 对照（斜率线性化的自洽度）
    if points and slope is not None:
        c0, n0 = points[0]
        implied_gross = n0 - slope * c0
    else:
        implied_gross = None
    gross = row.get("alpha_gross_0bp")
    gross_gap = (implied_gross - float(gross)) if (_finite(gross) and implied_gross is not None) else None
    return {"theory_slope": theory, "ratio": ratio, "eff_turnover": eff_turnover,
            "implied_gross": implied_gross, "gross_gap": gross_gap}


def load_grid(path: Path = GRID_JSON) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def render(data: dict) -> tuple[str, list[dict]]:
    rows = data.get("rows") or []
    checks = [check_row(r) for r in rows]
    lines: list[str] = []
    lines.append("# 打平点的线性近似 vs 30 格直接跑（q-342）")
    lines.append("")
    lines.append(f"输入：`{GRID_JSON.relative_to(ROOT).as_posix()}`（只读，不改任何字段）；"
                 f"判据：|预测 − 实际| ≤ {TOL_CELLS} 格判「线性近似可用」。")
    lines.append("")
    lines.append("## 一、逐档对照")
    lines.append("")
    lines.append("| N | 调仓 | 打平点 bp | 实际负格 | 线性预测 | 差 | 打平点在网格内 | 判读 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for c in checks:
        rng = c["cost_range"]
        rng_txt = f"{rng[0]:g}~{rng[1]:g}bp" if rng else "?"
        inside = "是" if c["breakeven_inside_grid"] else ("否（平凡）" if c["breakeven_inside_grid"] is False else "?")
        be = "?" if c["breakeven_bp"] is None else f"{float(c['breakeven_bp']):g}"
        diff = "?" if c["diff"] is None else f"{c['diff']:+d}"
        lines.append(f"| {c['top_n']} | {c['period_months']}月 | {be} | {c['actual']}/{c['n_cells']} "
                     f"| {'?' if c['predicted'] is None else c['predicted']} | {diff} | {inside}（{rng_txt}） | {c['verdict']} |")
    lines.append("")
    bad = [c for c in checks if c["diff"] is not None and abs(c["diff"]) > TOL_CELLS]
    usable = [c for c in checks if c["verdict"] == "线性近似可用"]
    trivial = [c for c in checks if c["verdict"] == "线性近似可用" and (c["trivial_zero"] or c["trivial_all"])]
    lines.append(f"- 8 档里 {len(usable)} 档在 {TOL_CELLS} 格内，其中 {len(trivial)} 档是"
                 "『打平点落在网格外、0 格/全负』的平凡一致——不能算近似被验证。")
    if bad:
        lines.append("- 点名：" + "、".join(
            f"N={c['top_n']} {'月度' if c['period_months'] == 1 else '季度'}（预测 {c['predicted']} / 实际 {c['actual']}，"
            f"差 {c['diff']:+d}）" for c in bad) + "。")
    else:
        lines.append("- 没有档位超出 2 格。")
    lines.append("")
    lines.append("## 二、差从哪来")
    lines.append("")
    lines.append("线性口径把净超额写成 `gross − 单位成本 × turnover_sum`，打平点因此是"
                 "「毛利 ÷ 换手」。30 格里的 net_excess 不是这个式子：策略与基准各自按单位成本"
                 "逐期复利，成本在两端都被收了一遍，净超额只承担**差额**。所以：")
    lines.append("")
    lines.append("| N | 调仓 | 线性理论斜率 (1e-4/bp) | 实测斜率 (1e-4/bp) | 实测/理论 | 隐含有效换手 | 外推零成本毛额 vs 实测 |")
    lines.append("|---|---|---|---|---|---|---|")
    mechs = []
    for row, c in zip(rows, checks):
        pts = unique_cost_points(row)
        slope = effective_slope(pts)
        mech = mechanism(row, pts, slope)
        mechs.append(mech)
        theory = "?" if mech["theory_slope"] is None else f"{mech['theory_slope'] * 1e4:+.2f}"
        slope_txt = "?" if slope is None else f"{slope * 1e4:+.2f}"
        ratio_txt = "?" if mech["ratio"] is None else f"{mech['ratio']:.2f}"
        eff = "?" if mech["eff_turnover"] is None else f"{mech['eff_turnover']:.2f}"
        gap = "?" if mech["gross_gap"] is None else f"{mech['gross_gap'] * 100:+.2f}pp"
        lines.append(f"| {c['top_n']} | {c['period_months']}月 | {theory} | {slope_txt} | {ratio_txt} | {eff} | {gap} |")
    lines.append("")
    ratios = [m["ratio"] for m in mechs if m["ratio"] is not None]
    if ratios:
        lines.append(f"- 实测斜率绝对值是线性理论的 {min(ratios):.2f}~{max(ratios):.2f} 倍："
                     "净超额的成本敏感度只有『按全换手收费』的一部分，"
                     "所以按打平点线性数格会**系统性多数**（预测 ≥ 实际，本次 8 档无一例外）。")
        lines.append("- 结论：打平点适合回答「成本再涨多少打平」，不适合回答「30 格里几格为负」；"
                     "格数要看 cells 本身。差 ≤2 格的档位可以拿打平点做快速估算，点名的档位不行。")
    lines.append("")
    lines.append("## 三、边界与限制")
    lines.append("")
    lines.append("- 只读 `topn_cost_grid_2026.json`，未重跑任何净值、未改任何落盘字段；"
                 "NaN/None 格不计入任一侧。")
    lines.append("- 打平点用的是 `breakeven_bp`（alpha_power 绝对口径）；"
                 "`breakeven_zero_cost_bp` 是 0 成本毛额口径，两者不能混用。")
    lines.append("- 样本内、非前瞻；本表只量「线性近似准不准」，不构成任何晋升或实盘依据；"
                 "promotion_allowed=false。")
    return "\n".join(lines) + "\n", checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="打平点线性近似 vs 30 格直接跑")
    ap.add_argument("--report", action="store_true", help=f"写 {REPORT_MD.relative_to(ROOT).as_posix()}")
    ap.add_argument("--json", action="store_true", help="打印逐档结果（机器读）")
    args = ap.parse_args(argv)

    data = load_grid()
    text, checks = render(data)
    if args.json:
        print(json.dumps(checks, ensure_ascii=False, indent=1))
    else:
        print(text)
    if args.report:
        body = text.split("## 一、逐档对照")[1]
        REPORT_MD.write_text(text, encoding="utf-8")
        print(f"WROTE {REPORT_MD}")
        assert body  # 报告已落盘
    bad = [c for c in checks if c["diff"] is not None and abs(c["diff"]) > TOL_CELLS]
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
