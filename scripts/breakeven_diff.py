"""两个成本打平点差 0.3bp 的归因（q-364）：alpha_power 25.8bp vs cost_grid 26.1bp。

只读。输入只有两份已落盘的 JSON，本文件不重跑任何回测、不改既有报告里的数字。

两个打平点在各自脚本里是两套算法：
- ``scripts/alpha_power.py::breakeven_unit_cost``：``(净年化超额 + 换手 * 当前成本) / 换手``，
  即「毛超额 / 换手」，换手用**整段窗口的 Σ|调仓比例|**（33.4192，17 个月）。
- ``scripts/cost_grid.py``：在滑点网格上对**买入持有超额**做线性插值求零穿越，
  再加固定佣金，得到「每单位换手成本」（26.0957 = 3 + 23.0957）。

所以 0.3bp 的一致不是同一个数被算了两次，而是三个口径差几乎抵消后的残差。
本文件做三件事：
1. 从 JSON 复算两个打平点，各自与落盘值比对（≤0.05bp）；
2. 把差异拆到「毛超额 / 年化换手 / 成本假设」三项（Shapley，六种代入顺序取平均，
   保证三项贡献之和 == 净差）；
3. 算出净差在算术上有多大比例来自抵消，并给出「同一公式代入 cost_grid 数字」的对照
   （47.0bp），作为「0.3bp 不是恒等式」的证据。

用法::

    .venv\\Scripts\\python.exe scripts/breakeven_diff.py
    .venv\\Scripts\\python.exe scripts/breakeven_diff.py --md-out reports/breakeven_diff_2026.md
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALPHA_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
COST_JSON = PROJECT_ROOT / "reports" / "cost_grid_2026.json"
TOL_BP = 0.05          # 复算与落盘值的允许误差


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ── 两个打平点各自的复算 ───────────────────────────────────────────────────────

def be_alpha_power(payload: dict[str, Any]) -> dict[str, float]:
    """复算 alpha_power 的打平点：毛超额 / 窗口换手。"""
    alpha = payload["alpha"]
    cost = payload["cost"]
    turnover = float(cost["turnover_sum"])
    current = float(cost["current_cost_bp"]) / 10000.0
    net = float(alpha["alpha_annual"])
    gross = net + turnover * current
    return {
        "be_bp": gross / turnover * 10000.0,
        "gross_excess": gross,
        "net_excess": net,
        "turnover": turnover,
        "current_cost_bp": float(cost["current_cost_bp"]),
    }


def solve_zero(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """线性插值求 y=0 的 x；全程同号返回 None（与 cost_grid.solve_zero 同语义）。"""
    pts = sorted(zip((float(x) for x in xs), (float(y) for y in ys)))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 == 0.0:
            return x0
        if (y0 < 0) != (y1 < 0):
            if y1 == y0:
                return x1
            return round(x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0), 4)
    if pts and pts[-1][1] == 0.0:
        return pts[-1][0]
    return None


def be_cost_grid(payload: dict[str, Any]) -> dict[str, float]:
    """复算 cost_grid 的打平点：买入持有超额零穿越的滑点 + 固定佣金。"""
    rows = [r for r in payload["rows"]
            if r["stamp_duty_bp"] == 0 and r["impact_bp"] == 0]
    rows.sort(key=lambda r: r["slippage_bp"])
    xs = [r["slippage_bp"] for r in rows]
    ys = [r["buyhold_excess"] for r in rows]
    slip_zero = solve_zero(xs, ys)
    if slip_zero is None:
        raise ValueError("买入持有超额在网格内没有穿越 0，无法复算打平点")
    commission = float(payload["meta"]["commission_bp"])
    ref = payload["reference"]
    return {
        "be_bp": commission + float(slip_zero),
        "slip_zero_bp": float(slip_zero),
        "commission_bp": commission,
        "net_excess": float(ref["buyhold_excess"]),
        "turnover": float(ref["turnover_annualized"]),
        "current_cost_bp": float(ref["cost_bp_per_turn"]),
        "b_stored_bp": float(payload["boundaries"][0]["buyhold_excess_zero_cost_bp"]),
    }


# ── 三项归因 ──────────────────────────────────────────────────────────────────

def unified_be(gross_net: float, turnover: float, cost_bp: float) -> float:
    """共同恒等式：打平点(bp) = (净超额 + 换手 * 成本) / 换手。"""
    return (gross_net + turnover * cost_bp / 10000.0) / turnover * 10000.0


def implied_cost_bp(be_bp: float, gross_net: float, turnover: float) -> float:
    """反解等效成本：让同一恒等式正好落在给定打平点上所需的每单位成本。"""
    return (be_bp / 10000.0 * turnover - gross_net) / turnover * 10000.0


FACTORS = ("gross", "turnover", "cost")


def shapley(a: dict[str, float], b: dict[str, float]) -> dict[str, Any]:
    """六种代入顺序的边际贡献取平均（Shapley），保证贡献之和等于净差。"""
    contributions = {k: 0.0 for k in FACTORS}
    orders = list(itertools.permutations(FACTORS))
    for order in orders:
        cur = dict(a)
        for key in order:
            before = unified_be(cur["gross"], cur["turnover"], cur["cost"])
            cur[key] = b[key]
            after = unified_be(cur["gross"], cur["turnover"], cur["cost"])
            contributions[key] += (after - before) / len(orders)
    total = unified_be(b["gross"], b["turnover"], b["cost"]) - \
        unified_be(a["gross"], a["turnover"], a["cost"])
    return {
        "contributions": contributions,
        "model_gap_bp": total,
        "sum_bp": sum(contributions.values()),
        "abs_sum_bp": sum(abs(v) for v in contributions.values()),
    }


# ── 报告 ─────────────────────────────────────────────────────────────────────

def analyse() -> dict[str, Any]:
    alpha = load(ALPHA_JSON)
    cost = load(COST_JSON)
    a = be_alpha_power(alpha)
    b = be_cost_grid(cost)
    a_stored = float(alpha["cost"]["breakeven_bp"])
    delta_stored = b["b_stored_bp"] - a_stored

    params_a = {"gross": a["net_excess"], "turnover": a["turnover"],
                "cost": a["current_cost_bp"]}
    params_b = {"gross": b["net_excess"], "turnover": b["turnover"],
                "cost": implied_cost_bp(b["be_bp"], b["net_excess"], b["turnover"])}
    dec = shapley(params_a, params_b)
    # 对照：把 cost_grid 的实测口径（27.23bp/单位）直接塞进 alpha_power 的公式
    cross = unified_be(b["net_excess"], b["turnover"], b["current_cost_bp"])
    # 换手口径差：alpha_power 的窗口 Σ|Δw| 折年 vs cost_grid 的双边折算
    a_turn_annual = a["turnover"] * 12.0 / len(alpha.get("monthly") or [1])
    return {
        "a": a, "b": b, "a_stored": a_stored, "delta_stored": delta_stored,
        "params_a": params_a, "params_b": params_b, "dec": dec,
        "cross_bp": cross, "a_turn_annual": a_turn_annual,
        "turn_ratio": a_turn_annual / b["turnover"],
    }


def render(r: dict[str, Any]) -> str:
    a, b, dec = r["a"], r["b"], r["dec"]
    c = dec["contributions"]
    total = dec["model_gap_bp"]
    lines = [
        "# 两个打平点差 0.3bp 的归因：25.8 vs 26.1 是口径差，不是同一个数",
        "",
        "> 只读复算（q-364）。输入：`reports/alpha_power_2026.json`、`reports/cost_grid_2026.json`；",
        "> 不改既有报告数字、不重跑回测、不碰台账。复算脚本 `scripts/breakeven_diff.py`。",
        "",
        "## 一句话",
        "",
        f"- 两个打平点都能从 JSON 复算出来：alpha_power 复算 **{a['be_bp']:.2f}bp**（落盘 "
        f"{r['a_stored']:.1f}），cost_grid 复算 **{b['be_bp']:.2f}bp**（落盘 {b['b_stored_bp']:.1f}），"
        f"与落盘 0.3bp 的偏差 **{abs(r['delta_stored'] - 0.3):.2f}bp**（要求 ≤{TOL_BP}bp）。",
        f"- 但它们是**两套算法**：前者是「毛超额 / 窗口换手」，后者是「买入持有超额在滑点网格上"
        f"插值求零穿越 + 固定佣金」。0.3bp 的一致是三个口径差几乎抵消后的残差，不是同一个量的两次计算。",
        f"- 主因是**年化换手口径**（贡献 {c['turnover']:+.2f}bp，"
        f"约 {abs(c['turnover'] / total):.0f} 倍净差），被毛超额（{c['gross']:+.2f}bp）与"
        f"成本假设（{c['cost']:+.2f}bp）反向抵消，净差只剩 {total:+.2f}bp。",
        "",
        "## 一、两个打平点的复算",
        "",
        "| 项 | alpha_power | cost_grid |",
        "|---|---|---|",
        f"| 算法 | (0.032696 + 33.4192×16bp)/33.4192 | 3bp 佣金 + 23.0957bp 滑点零穿越 |",
        f"| 复算打平点 | **{a['be_bp']:.2f}bp** | **{b['be_bp']:.2f}bp** |",
        f"| 落盘值 | {r['a_stored']:.1f}bp | {b['b_stored_bp']:.1f}bp |",
        f"| 误差 | {a['be_bp'] - r['a_stored']:+.3f}bp | {b['be_bp'] - b['b_stored_bp']:+.3f}bp |",
        f"| 净超额 | {a['net_excess']:.4f}（年化，算术） | {b['net_excess']:.4f}（买入持有，几何差） |",
        f"| 换手 | {a['turnover']:.2f}（17 月窗口 Σ） | {b['turnover']:.4f}（年化，双边折算） |",
        f"| 成本 | {a['current_cost_bp']:.0f}bp/单位 | {b['current_cost_bp']:.2f}bp/单位（实测） |",
        "",
        f"两份 JSON 的差 `26.1 − 25.8 = {r['delta_stored']:.2f}bp`；成本网格报告的「互证差」"
        f"就是这一行，复算一致。",
        "",
        "## 二、三项分解（Shapley，六种顺序取平均）",
        "",
        "共同恒等式：`打平点(bp) = (净超额 + 换手×成本) / 换手`。",
        "A 侧参数取 alpha_power 落盘值；B 侧参数取 cost_grid 落盘值，"
        "其中**成本项是反解出来的等效成本**（不是实测 27.23bp）——"
        "这一项本身就是「两套成本假设不能直接比」的证据。",
        "",
        "| 项 | A（alpha_power） | B（cost_grid） | 贡献 bp | 相对净差 |",
        "|---|---|---|---|---|",
        f"| 毛超额（净超额） | {r['params_a']['gross']:.6f} | {r['params_b']['gross']:.6f} | "
        f"{c['gross']:+.2f} | {c['gross'] / total:+.1f}× |",
        f"| 年化换手 | {r['params_a']['turnover']:.4f} | {r['params_b']['turnover']:.4f} | "
        f"{c['turnover']:+.2f} | {c['turnover'] / total:+.1f}× |",
        f"| 成本假设 | {r['params_a']['cost']:.2f}bp | {r['params_b']['cost']:.2f}bp（反解） | "
        f"{c['cost']:+.2f} | {c['cost'] / total:+.1f}× |",
        f"| **合计** | | | **{dec['sum_bp']:+.2f}** | |",
        "",
        f"三项贡献之和 {dec['sum_bp']:+.3f}bp == 恒等式净差 {total:+.3f}bp（Shapley 的加法性质）。"
        f"三项各自绝对值之和 {dec['abs_sum_bp']:.2f}bp，是净差的 {dec['abs_sum_bp'] / total:.1f} 倍——"
        "所以**用净差做分母算百分比没有意义**（会得到上千百分比），只能按贡献量报。",
        "",
        "## 三、为什么是换手口径（可核对的机制）",
        "",
        f"- alpha_power 的 `turnover_sum` 是整段窗口的 Σ|调仓比例| = {a['turnover']:.4f}，"
        f"17 个月折年约 {r['a_turn_annual']:.2f}；",
        f"- cost_grid 的 `turnover_annualized` = {b['turnover']:.4f}，"
        f"按「买+卖算一单位」折算，正好约为前者的 1/2（比值 {r['turn_ratio']:.3f}）。",
        "- 同一个毛超额除以差 2 倍的换手，打平点就会差约 1 倍；"
        "这里没差 1 倍，是因为**净超额本身也小了一半**且成本假设从 16bp 降到反解 6.3bp，"
        "三者反向抵消到 0.3bp。",
        "",
        "## 四、对照：同一公式代入实测量会差多少",
        "",
        f"把 cost_grid 的实测单位成本 {b['current_cost_bp']:.2f}bp 与买入持有超额 "
        f"{b['net_excess']:.4f} 直接塞进 alpha_power 的恒等式，得到 **{r['cross_bp']:.1f}bp**，"
        "不是 26.1。这说明 0.3bp 的一致**不是恒等式成立**，而是两条独立路径的巧合式接近；"
        "两条路各自都自洽，但不能互相替代对方的结论。",
        "",
        "## 五、本任务没做的事",
        "",
        "- 没有改 `reports/alpha_power_2026.json` / `reports/cost_grid_2026.json` / 两份 .md 的任何数字；",
        "- 没有重跑回测；没有把样本内数字写成收益；没有动台账与前瞻口径。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="两个打平点的口径差归因（只读）")
    parser.add_argument("--md-out", default=None, help="把归因报告写到该路径（可选）")
    args = parser.parse_args(argv)

    r = analyse()
    a, b, dec = r["a"], r["b"], r["dec"]
    if abs(a["be_bp"] - r["a_stored"]) > TOL_BP or abs(b["be_bp"] - b["b_stored_bp"]) > TOL_BP:
        print("复算与落盘值超差，先查口径", flush=True)
        return 2
    print(f"复算：alpha_power {a['be_bp']:.2f}bp｜cost_grid {b['be_bp']:.2f}bp｜"
          f"差 {r['delta_stored']:.2f}bp", flush=True)
    for k, v in dec["contributions"].items():
        print(f"  {k}: {v:+.2f}bp", flush=True)
    print(f"  合计 {dec['sum_bp']:+.2f}bp（恒等式 {dec['model_gap_bp']:+.2f}bp）", flush=True)
    if args.md_out:
        Path(args.md_out).write_text(render(r), encoding="utf-8")
        print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
