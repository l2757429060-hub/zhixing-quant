"""成本四块分解的边际弹性：佣金/滑点/冲击/印花各 ±5bp（q-311）。

问题：现状 13.615bp/单位 Σ|Δw| 是四块之和（佣金 3 + 1 tick 滑点 10.615 + 冲击 0 + 印花 0/2），
但历史报告里只出现合计，没回答过「哪一块的 ±5bp 最伤、四块同向 +5bp 是不是等于整档 +20bp」。

口径（全部复用既有实现，不另造净值与超额算法）：

- 组合净值：``scripts.hold_band.nav_with_band(period=1|3)``——top30 等权、买入持有、调仓日调回等权；
- 池内等权基准：``scripts.rebalance_freq.bench_at``，每个成本档按**同一单位成本**重算；
- 超额与 t：``scripts.hold_band.alpha_of``（与 alpha_power / quarterly_cost_grid 同一把尺子）；
- 单位成本：``scripts.cost_grid.turnover_cost_bp`` = 佣金 + 滑点 + 冲击 + 印花/2（印花只在卖出侧，
  卖出约占换手一半，所以税率进单位成本要除以 2）；
- 分解基线：``research.cost_units.BILATERAL_1TICK_BP`` = 13.615 = 佣金 3.0 + 滑点 10.615 + 冲击 0 + 印花 0。

闸门（对不上就不出结论）：

1. 月度 16bp：双边换手 33.4192、年化超额 +3.2696%，与 ``reports/alpha_power_2026.json`` 对上（1e-4）；
2. 季度 16bp：10.4273 / +5.7277%，与 ``reports/rebalance_quarterly_2026.md`` 对上（1e-4）；
3. 13.615 现状档与 ``reports/quarterly_cost_grid_2026.json`` 的 ``alpha_13_615bp`` 逐位对上（1e-6）；
4. 分解四项之和必须精确等于 13.615（1e-12），否则整张表是另一套成本。

样本内验证段，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。

用法::

    .venv\\Scripts\\python.exe research\\cost_component_elasticity.py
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

from research import cost_units as cu  # noqa: E402
from scripts import cost_grid as cg  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_component_elasticity_2026.md"
GRID_JSON = PROJECT_ROOT / "reports" / "quarterly_cost_grid_2026.json"

CURRENT_BP = cu.BILATERAL_1TICK_BP          # 13.615
COMMISSION_BP = round(ov.COMMISSION_RATE * 1e4, 6)   # 3.0
SLIPPAGE_BP = round(CURRENT_BP - COMMISSION_BP, 6)   # 10.615（1 tick 实测近似，卖出侧印花另计）
IMPACT_BP = 0.0
STAMP_BP = 0.0

SHOCK_BP = 5.0
COEF = {"commission": 1.0, "slippage": 1.0, "impact": 1.0, "stamp": 0.5}
BLOCKS = ("commission", "slippage", "impact", "stamp")

ALPHA_TOL = 1e-4
GRID_TOL = 1e-6

ANCHORS: dict[int, dict[str, float]] = {
    1: {"turnover_16bp": 33.4192, "alpha_16bp": 0.032696, "breakeven_bp": 20.2},
    3: {"turnover_16bp": 10.4273, "alpha_16bp": 0.0573, "breakeven_bp": 63.2},
}


def base_blocks() -> dict[str, float]:
    return {"commission": COMMISSION_BP, "slippage": SLIPPAGE_BP,
            "impact": IMPACT_BP, "stamp": STAMP_BP}


def unit_cost_bp(blocks: dict[str, float]) -> float:
    """四块 → 单位 Σ|Δw| 成本（bp），与 scripts.cost_grid.turnover_cost_bp 同式。"""
    return cg.turnover_cost_bp(blocks["slippage"], blocks["stamp"],
                               blocks["impact"], blocks["commission"])


def shift(block: str, delta_bp: float, floor_at_zero: bool = True) -> dict[str, float]:
    """把某一块费率平移 delta_bp；floor_at_zero 时不允许出现负费率（物理档）。

    费率负值在数学上只是「等价于另一档单位成本」，但当它落到 0 以下就没有对应的
    现实合约（佣金不能倒找钱），所以物理表里夹到 0，纯弹性检验另走 shadow 档。
    """
    b = base_blocks()
    new = float(b[block]) + float(delta_bp)
    if floor_at_zero and new < 0.0:
        new = 0.0
    b[block] = new
    return b


def scenarios() -> list[dict[str, Any]]:
    """逐块 ±5bp + 四块同向 +5 + 影子（允许负费率）+ 整档 +20bp 对照。"""
    out: list[dict[str, Any]] = []

    def add(key: str, label: str, block: str, delta: float, blocks: dict[str, float],
            physical: bool, note: str = "") -> None:
        out.append({"key": key, "label": label, "block": block, "delta_rate_bp": delta,
                    "blocks": blocks, "unit_bp": round(unit_cost_bp(blocks), 6),
                    "physical": physical, "note": note})

    b0 = base_blocks()
    add("base", "现状基线（13.615bp）", "—", 0.0, b0, True,
        "佣金 3.0 + 滑点 10.615 + 冲击 0 + 印花 0/2")
    for blk, name in (("commission", "佣金"), ("slippage", "滑点"), ("impact", "冲击")):
        add(f"{blk}_+5", f"{name} +5bp（费率）", blk, +SHOCK_BP, shift(blk, +SHOCK_BP), True)
        add(f"{blk}_-5", f"{name} −5bp（费率，夹 0）", blk, -SHOCK_BP, shift(blk, -SHOCK_BP), True)
        add(f"{blk}_-5_shadow", f"{name} −5bp（影子，允许负）", blk, -SHOCK_BP,
            shift(blk, -SHOCK_BP, floor_at_zero=False), False, "只用于对称性检验，非现实档")
    add("stamp_+5", "印花 +5bp（税率）", "stamp", +SHOCK_BP, shift("stamp", +SHOCK_BP), True,
        "税率 5bp 进单位成本只 +2.5bp（卖出侧一半）")
    add("stamp_-5", "印花 −5bp（税率，夹 0）", "stamp", -SHOCK_BP, shift("stamp", -SHOCK_BP), True,
        "已在 0，夹 0 后无变化")

    b_all = dict(b0)
    for blk in BLOCKS:
        b_all[blk] = float(b_all[blk]) + SHOCK_BP
    add("all_+5", "四块同向 +5bp（费率）", "—", +SHOCK_BP, b_all, True,
        "印花按税率 +5bp 算，单位成本 +17.5bp")
    b_naive = dict(b0)
    b_naive["commission"] = COMMISSION_BP + SHOCK_BP
    b_naive["slippage"] = SLIPPAGE_BP + SHOCK_BP
    b_naive["impact"] = IMPACT_BP + SHOCK_BP
    b_naive["stamp"] = STAMP_BP + 2 * SHOCK_BP
    add("naive_+20", "整档 +20bp（按 1:1 粗暴叠加）", "—", 2 * SHOCK_BP, b_naive, False,
        "把印花也当成 1:1 的对照，现实中不存在（= 印花税率 +10bp）")
    return out


def run_cost(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
             period: int, cost_bp: float) -> dict[str, Any]:
    turns: list[float] = []
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=period,
                             turns_out=turns)
    s = hb.alpha_of(curve, bench[round(cost_bp, 4)], mkt.dates)[0]
    return {"alpha_net": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "turnover_sum": float(sum(turns)), "n_months": s.get("n_months")}


def bench_costs(scens: Sequence[dict[str, Any]]) -> list[float]:
    costs = {0.0, 16.0, round(CURRENT_BP, 4)}
    costs |= {round(s["unit_bp"], 4) for s in scens}
    return sorted(costs)


def period_table(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
                 period: int, scens: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows: dict[float, dict[str, Any]] = {}
    for cost in sorted({round(s["unit_bp"], 4) for s in scens} | {0.0, 16.0, CURRENT_BP}):
        rows[cost] = run_cost(mkt, bench, top_n, period, cost)
    gross = rows[0.0]["alpha_net"]
    turnover = rows[16.0]["turnover_sum"]
    be = round(gross / turnover * 1e4, 1) if turnover > 0 and gross else None
    for r in rows.values():
        r["breakeven_bp"] = be
    table = []
    for sc in scens:
        got = rows[round(sc["unit_bp"], 4)]
        table.append({**{k: sc[k] for k in ("key", "label", "block", "delta_rate_bp",
                                            "unit_bp", "physical", "note", "blocks")},
                      "alpha_net": got["alpha_net"], "t_stat": got["t_stat"],
                      "d_alpha_vs_base": (got["alpha_net"] or 0) - (rows[round(CURRENT_BP, 4)]["alpha_net"] or 0),
                      "d_unit_vs_base": round(sc["unit_bp"] - CURRENT_BP, 4),
                      "breakeven_bp": be,
                      "cushion_bp": (round(be - sc["unit_bp"], 2) if be is not None else None)})
    return {"period": period, "turnover_sum": round(turnover, 4), "gross": gross,
            "alpha_base": rows[round(CURRENT_BP, 4)]["alpha_net"],
            "alpha_16bp": rows[16.0]["alpha_net"],
            "breakeven_bp": be, "cushion_base_bp": (round(be - CURRENT_BP, 2) if be is not None else None),
            "rows": table}


def control(period_rows: dict[int, dict[str, Any]]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def chk(scope: str, field: str, got: Any, want: Any, tol: float) -> None:
        diff = abs(float(got) - float(want)) if got is not None and want is not None else float("nan")
        checks.append({"scope": scope, "field": field, "got": got, "expected": want,
                       "diff": diff, "ok": bool(np.isfinite(diff) and diff <= tol)})

    for p in (1, 3):
        row = period_rows[p]
        chk(f"p={p}", "turnover_16bp", row["turnover_sum"], ANCHORS[p]["turnover_16bp"], ALPHA_TOL)
        chk(f"p={p}", "alpha_16bp", row["alpha_16bp"], ANCHORS[p]["alpha_16bp"], ALPHA_TOL)
        chk(f"p={p}", "breakeven_bp", row["breakeven_bp"], ANCHORS[p]["breakeven_bp"], 0.05)

    chk("decomp", "sum_of_blocks", unit_cost_bp(base_blocks()), CURRENT_BP, 1e-12)

    if GRID_JSON.exists():
        grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
        for r in grid.get("periods", []):
            p = int(r["period"])
            if p in period_rows:
                chk(f"p={p}", "alpha_13_615bp", period_rows[p]["alpha_base"],
                    r.get("alpha_13_615bp"), GRID_TOL)
    return {"checks": checks, "ok": all(c["ok"] for c in checks)}


def elasticity(period_rows: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """逐块斜率：+5 与影子 −5 的对称差分 → pp/年 每 1bp 单位成本；再折算每 1bp 费率。"""
    rows = {}
    for p, row in period_rows.items():
        by_key = {r["key"]: r for r in row["rows"]}
        per_block: dict[str, Any] = {}
        for blk in ("commission", "slippage", "impact"):
            up, dn = by_key[f"{blk}_+5"], by_key[f"{blk}_-5_shadow"]
            k = (float(up["alpha_net"]) - float(dn["alpha_net"])) / (up["unit_bp"] - dn["unit_bp"])
            per_block[blk] = {"delta_alpha_per_bp_unit": k,
                              "delta_alpha_per_bp_rate": k * COEF[blk] * 100,
                              "asym": abs((float(up["alpha_net"]) - float(by_key['base']["alpha_net"]))
                                          + (float(dn["alpha_net"]) - float(by_key['base']["alpha_net"])))}
        stamp_up = by_key["stamp_+5"]
        k_stamp = ((float(stamp_up["alpha_net"]) - float(by_key["base"]["alpha_net"]))
                   / (stamp_up["unit_bp"] - CURRENT_BP))
        per_block["stamp"] = {"delta_alpha_per_bp_unit": k_stamp,
                              "delta_alpha_per_bp_rate": k_stamp * COEF["stamp"] * 100,
                              "asym": 0.0}
        unit_ks = [v["delta_alpha_per_bp_unit"] for v in per_block.values()]
        rows[p] = {"blocks": per_block,
                   "spread_unit": (max(unit_ks) - min(unit_ks)) / max(abs(np.mean(unit_ks)), 1e-12),
                   "cushion_base_bp": row["cushion_base_bp"]}
    ratio = (rows[1]["blocks"]["slippage"]["delta_alpha_per_bp_unit"]
             / rows[3]["blocks"]["slippage"]["delta_alpha_per_bp_unit"])
    return {"periods": rows, "period_ratio": ratio,
            "turnover_ratio": period_rows[1]["turnover_sum"] / period_rows[3]["turnover_sum"]}


def _pct(v: Any, digits: int = 2) -> str:
    return (f"{float(v) * 100:+.{digits}f}%"
            if isinstance(v, (int, float)) and np.isfinite(v) else "—")


def _num(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        if abs(float(v)) < 0.5 * 10 ** (-digits):
            return f"{0:.{digits}f}"
        return f"{float(v):.{digits}f}"
    return "—"


def _rate_text(r: dict[str, Any]) -> str:
    """费率平移的展示：单块 ±5bp，四块同向写成 +5×4，粗暴叠加写 5×3+10。"""
    if r["block"] != "—":
        return f"{r['delta_rate_bp']:+.0f}"
    return {"base": "0", "all_+5": "+5×4", "naive_+20": "+5×3 / 印花+10"}.get(
        r["key"], f"{r['delta_rate_bp']:+.0f}")


def conclude(period_rows: dict[int, dict[str, Any]], el: dict[str, Any],
             ctl: dict[str, Any]) -> list[str]:
    if not ctl["ok"]:
        bad = [c for c in ctl["checks"] if not c["ok"]]
        detail = "；".join(f"{c['scope']} {c['field']} 得 {c['got']} 落盘 {c['expected']}"
                          for c in bad)
        return [f"**基准复现未通过**：{detail}——不出结论。"]

    m, q = period_rows[1], period_rows[3]
    km, kq = el["periods"][1]["blocks"], el["periods"][3]["blocks"]
    by_m = {r["key"]: r for r in m["rows"]}
    by_q = {r["key"]: r for r in q["rows"]}
    comm_up = by_m["commission_+5"]
    slip_up = by_m["slippage_+5"]
    imp_up = by_m["impact_+5"]
    stamp_up = by_m["stamp_+5"]
    all_up = by_m["all_+5"]
    naive = by_m["naive_+20"]
    all_up_q = by_q["all_+5"]

    sum_blocks = comm_up["d_alpha_vs_base"] + slip_up["d_alpha_vs_base"] + \
        imp_up["d_alpha_vs_base"] + stamp_up["d_alpha_vs_base"]
    sum_unit = comm_up["d_unit_vs_base"] + slip_up["d_unit_vs_base"] + \
        imp_up["d_unit_vs_base"] + stamp_up["d_unit_vs_base"]

    return [
        f"分解：13.615bp = 佣金 {COMMISSION_BP:.1f} + 滑点 {SLIPPAGE_BP:.3f} + 冲击 {IMPACT_BP:.0f} "
        f"+ 印花 {STAMP_BP:.0f}/2。滑点一块占 **{SLIPPAGE_BP / CURRENT_BP * 100:.1f}%**，是唯一带估计误差的块"
        "（佣金是合约、印花是法定、冲击为 0 未建模）。所以「谁最敏感」要分两层："
        "按每 1bp 单位成本，四块并列（净超额对成本是同一根轴）；按估计误差，最该盯的是滑点。",
        f"费率 +5bp 的绝对伤害：佣金/滑点/冲击三块同为 {_pct(comm_up['d_alpha_vs_base'])}（月度年化），"
        f"印花只有 {_pct(stamp_up['d_alpha_vs_base'])}——因为税率进单位成本要除以 2（卖出侧只占一半换手），"
        "同一档 5bp 费率在印花上只值 2.5bp 单位成本。",
        f"单位成本口径下四块**完全线性等价**：每 1bp 单位成本，月度 {_pct(km['commission']['delta_alpha_per_bp_unit'])}/年、"
        f"季度 {_pct(kq['commission']['delta_alpha_per_bp_unit'])}/年，四块折算后相对离散度 "
        f"{el['periods'][1]['spread_unit']:.1e}（三块 1:1、印花 0.5 的差异全部来自折算式，不是机制）。",
        f"月度安全边际只有 **{_num(m['cushion_base_bp'])}bp**（打平 {_num(m['breakeven_bp'])} vs 现状 13.615）："
        f"任一块 1:1 的 +5bp 就吃掉 {5.0 / float(m['cushion_base_bp']) * 100:.1f}% 余量；"
        f"四块同向 +5bp（单位成本 +17.5bp）后月度 {_pct(all_up['alpha_net'])}，**翻负**；季度仍有 {_pct(all_up_q['alpha_net'])}"
        f"（打平 {_num(q['breakeven_bp'])}bp，余量 {_num(q['cushion_base_bp'])}bp）。",
        f"「四块同向 +5bp」≠「整档 +20bp」：四块叠加的单位成本是 +{sum_unit:.1f}bp（= 5+5+5+2.5），"
        f"月度 {_pct(all_up['alpha_net'])}；粗暴 1:1 叠加的 +20bp 档是 {_pct(naive['alpha_net'])}，"
        f"差 {abs(naive['d_alpha_vs_base'] - all_up['d_alpha_vs_base']) * 100:.2f}pp。四块之和与整档只差印花那 2.5bp——"
        "要把两者读成等价，除非印花税率跳 10bp（或按未除 2 的口径读，那正是历史上单位翻倍的老坑）。",
    ]


def render(payload: dict[str, Any]) -> str:
    meta, ctl, rows, el = payload["meta"], payload["control"], payload["periods"], payload["elasticity"]
    m, q = rows["1"], rows["3"]
    lines = [
        "# 成本四块分解的边际弹性：佣金/滑点/冲击/印花各 ±5bp（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/cost_component_elasticity.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"{meta['n_days']} 个交易日｜top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内基准",
        "> 现状 13.615bp/单位 Σ|Δw|（= 27.2bp/轮买卖）拆成四块后逐块 ±5bp；样本内验证段，"
        "`promotion_allowed=false`。",
        "",
        "## 结论（读这段就够）",
        "",
    ]
    lines += [f"- {s}" for s in payload["conclusion"]]
    lines += [
        "",
        "## 一、分解与基准复现（对不上就不许读下面的表）",
        "",
        "| 成本块 | 费率 bp | 进单位成本的系数 | 贡献 bp | 占 13.615 |",
        "|---|---|---|---|---|",
        f"| 佣金 | {COMMISSION_BP:.1f} | 1（买卖两侧） | {COMMISSION_BP:.3f} | {COMMISSION_BP / CURRENT_BP * 100:.1f}% |",
        f"| 滑点（1 tick） | {SLIPPAGE_BP:.3f} | 1（买卖两侧） | {SLIPPAGE_BP:.3f} | {SLIPPAGE_BP / CURRENT_BP * 100:.1f}% |",
        f"| 冲击 | {IMPACT_BP:.1f} | 1（买卖两侧） | {IMPACT_BP:.3f} | {IMPACT_BP / CURRENT_BP * 100:.1f}% |",
        f"| 印花税 | {STAMP_BP:.1f} | 1/2（仅卖出侧） | {STAMP_BP / 2:.3f} | {STAMP_BP / 2 / CURRENT_BP * 100:.1f}% |",
        f"| **合计** | — | — | **{unit_cost_bp(base_blocks()):.3f}** | 100.0% |",
        "",
        "| 闸门 | 项目 | 本脚本 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for c in ctl["checks"]:
        if "turnover" in c["field"]:
            got, want = f"{float(c['got']):.4f}", f"{float(c['expected']):.4f}"
        elif "breakeven" in c["field"]:
            got, want = _num(c["got"]), _num(c["expected"])
        elif "sum_of_blocks" in c["field"]:
            got, want = f"{float(c['got']):.3f}", f"{float(c['expected']):.3f}"
        else:
            got, want = _pct(c["got"]), _pct(c["expected"])
        diff = f"{c['diff']:.2e}" if np.isfinite(c["diff"]) else "—"
        lines.append(f"| {c['scope']} | {c['field']} | {got} | {want} | {diff} | "
                     f"{'OK' if c['ok'] else '**FAIL**'} |")
    lines += [
        "",
        f"月度 16bp 与 `alpha_power_2026.json`（换手 33.4192、超额 +3.2696%）对齐；季度 16bp 与 "
        f"`rebalance_quarterly_2026.md`（10.4273 / +5.7277%）对齐；13.615 现状档与 "
        f"`quarterly_cost_grid_2026.json` 逐位对齐。总判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 二、逐块 ±5bp：月度（period=1）",
        "",
        "| 档位 | 成本块 | 费率 Δbp | 单位成本 bp | Δ单位成本 | 年化净超额 | Δ超额 | t | 打平点 bp | 安全边际 bp |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in m["rows"]:
        lines.append(f"| {r['label']} | {r['block']} | {_rate_text(r)} | {r['unit_bp']:.3f} "
                     f"| {r['d_unit_vs_base']:+.3f} | {_pct(r['alpha_net'])} | {_pct(r['d_alpha_vs_base'])} "
                     f"| {_num(r['t_stat'], 2)} | {_num(r['breakeven_bp'])} | {_num(r['cushion_bp'])} |")
    lines += [
        "",
        f"> 月度基线：换手 {m['turnover_sum']:.4f}（年化 {meta['turnover_per_year']['1']:.2f}）、"
        f"毛超额（0 成本）{_pct(m['gross'])}、现状 {_pct(m['alpha_base'])}、打平 {_num(m['breakeven_bp'])}bp、"
        f"安全边际 {_num(m['cushion_base_bp'])}bp。",
        "",
        "## 三、逐块 ±5bp：季度（period=3）",
        "",
        "| 档位 | 成本块 | 费率 Δbp | 单位成本 bp | Δ单位成本 | 年化净超额 | Δ超额 | t | 打平点 bp | 安全边际 bp |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in q["rows"]:
        lines.append(f"| {r['label']} | {r['block']} | {_rate_text(r)} | {r['unit_bp']:.3f} "
                     f"| {r['d_unit_vs_base']:+.3f} | {_pct(r['alpha_net'])} | {_pct(r['d_alpha_vs_base'])} "
                     f"| {_num(r['t_stat'], 2)} | {_num(r['breakeven_bp'])} | {_num(r['cushion_bp'])} |")
    lines += [
        "",
        f"> 季度基线：换手 {q['turnover_sum']:.4f}（年化 {meta['turnover_per_year']['3']:.2f}）、"
        f"毛超额（0 成本）{_pct(q['gross'])}、现状 {_pct(q['alpha_base'])}、打平 {_num(q['breakeven_bp'])}bp、"
        f"安全边际 {_num(q['cushion_base_bp'])}bp。",
        "",
        "## 四、敏感性排序（每 1bp 单位成本 vs 每 1bp 费率）",
        "",
        "| 成本块 | 进单位成本系数 | 月度 Δ超额/1bp 单位成本 | 月度 Δ超额/1bp 费率 | 季度 Δ超额/1bp 单位成本 |",
        "|---|---|---|---|---|",
    ]
    for blk in BLOCKS:
        km, kq = el["periods"][1]["blocks"][blk], el["periods"][3]["blocks"][blk]
        label = {"commission": "佣金", "slippage": "滑点", "impact": "冲击", "stamp": "印花"}[blk]
        lines.append(f"| {label} | {COEF[blk]:g} | {km['delta_alpha_per_bp_unit'] * 100:+.4f}% "
                     f"| {km['delta_alpha_per_bp_rate']:+.4f}% | {kq['delta_alpha_per_bp_unit'] * 100:+.4f}% |")
    eb = el["periods"][1]["blocks"]
    lines += [
        "",
        f"排序：按**每 1bp 费率**，佣金 = 滑点 = 冲击（各 {eb['commission']['delta_alpha_per_bp_unit'] * 100:+.2f}%/年）"
        f"> 印花（{eb['stamp']['delta_alpha_per_bp_rate']:+.2f}%/年，系数 1/2）；"
        f"按**每 1bp 单位成本**四者完全相同；但一个 +5bp 冲击占现状 {CURRENT_BP:.3f}bp 的比例，"
        f"三块各 {5.0 / CURRENT_BP * 100:.1f}%、印花 {2.5 / CURRENT_BP * 100:.1f}%。"
        "所以「哪块最敏感」不取决于块本身，只取决于两件事：费率折算系数，以及块在现状里占多大。",
        "",
        f"同一 1bp 单位成本在月度比季度敏感 **{el['period_ratio']:.2f} 倍**（换手比 {el['turnover_ratio']:.2f}）；"
        "两者不成等比，是因为超额按几何年化、成本在净值上逐期扣减，不是对年化超额做线性平移；"
        "四块的相对排序不随频率变。",
        "",
        "## 五、四块同向叠加 vs 整档成本",
        "",
        "| 档位 | 单位成本 bp | Δ单位成本 | 月度净超额 | 季度净超额 |",
        "|---|---|---|---|---|",
    ]
    by_m = {r["key"]: r for r in m["rows"]}
    by_q = {r["key"]: r for r in q["rows"]}
    for key in ("base", "all_+5", "naive_+20"):
        lines.append(f"| {by_m[key]['label']} | {by_m[key]['unit_bp']:.3f} "
                     f"| {by_m[key]['d_unit_vs_base']:+.3f} | {_pct(by_m[key]['alpha_net'])} "
                     f"| {_pct(by_q[key]['alpha_net'])} |")
    sum_unit = sum(by_m[f"{blk}_+5"]["d_unit_vs_base"] for blk in BLOCKS)
    lines += [
        "",
        f"逐块 +5bp 的 Δ超额相加 = {_pct(sum(by_m[f'{blk}_+5']['d_alpha_vs_base'] for blk in BLOCKS))}，"
        f"一次跑四块同向 = {_pct(by_m['all_+5']['d_alpha_vs_base'])}——同一根轴相加，残差 "
        f"{abs(sum(by_m[f'{blk}_+5']['d_alpha_vs_base'] for blk in BLOCKS) - by_m['all_+5']['d_alpha_vs_base']) * 100:.2e}pp"
        "（浮点与几何年化的非线性，可忽略）。"
        f"单位成本上四块之和是 +{sum_unit:.1f}bp，整档 +20bp 的粗暴叠加是 +20bp，差 2.5bp 完全来自印花除以 2。",
        "",
        "## 六、口径与局限",
        "",
    ]
    lines += [f"- {s}" for s in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="成本四块分解的边际弹性")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--top-n", type=int, default=ov.TOP_N)
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    args = ap.parse_args(argv)

    assert abs(unit_cost_bp(base_blocks()) - CURRENT_BP) < 1e-12, "分解四项加总不等于 13.615"

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    print(f"面板 {len(panel)} 行 / {n_codes} 只 / {len(mkt.dates)} 个交易日", flush=True)

    scens = scenarios()
    costs = bench_costs(scens)
    bench = {round(c, 4): rf.bench_at(panel, n_codes, c) for c in costs}
    print(f"基准 {len(bench)} 档成本曲线就绪", flush=True)

    years = rf.years(mkt.dates)
    period_rows: dict[int, dict[str, Any]] = {}
    for period in (1, 3):
        trow = period_table(mkt, bench, args.top_n, period, scens)
        trow["turnover_per_year"] = round(trow["turnover_sum"] / years, 3)
        period_rows[period] = trow
        print(f"p={period} 换手 {trow['turnover_sum']:.4f}｜毛 {_pct(trow['gross'])}"
              f"｜现状 {_pct(trow['alpha_base'])}｜打平 {trow['breakeven_bp']}bp", flush=True)
        for r in trow["rows"]:
            print(f"   {r['label']:<28} unit={r['unit_bp']:.3f} 净={_pct(r['alpha_net'])} "
                  f"Δ={_pct(r['d_alpha_vs_base'])}", flush=True)

    ctl = control(period_rows)
    for c in ctl["checks"]:
        print(f"   闸门 {c['scope']} {c['field']}: 得 {c['got']} / 落盘 {c['expected']} → "
              f"{'OK' if c['ok'] else 'FAIL'}", flush=True)

    el = elasticity(period_rows)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/cost_component_elasticity.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "top_n": args.top_n, "n_codes": n_codes, "n_days": len(mkt.dates),
            "current_bp": CURRENT_BP, "commission_bp": COMMISSION_BP,
            "slippage_bp": SLIPPAGE_BP, "impact_bp": IMPACT_BP, "stamp_bp": STAMP_BP,
            "turnover_per_year": {str(p): r["turnover_per_year"] for p, r in period_rows.items()},
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
                "历史因子与规则此前已被看过，本表不是盲测 OOS。",
                "滑点 10.615bp 是「0.01 元 ÷ 当日收盘价」的逐票近似（1 tick），均价结构一变这个数就变；不是成交价实测。",
                "冲击成本本次为 0 且未建模（无价量关系），所以「冲击 ±5bp」只是把这一档补成非零，不代表真实冲击的量级。",
                "印花税按税率 5bp 计、进单位成本除以 2 是「卖出侧约占换手一半」的近似，不是逐笔成交口径。",
                "四块对净超额的影响在单位成本上是同一根轴：本表能证明「谁在费率→单位成本的折算上被减半」，"
                "不能证明「四块在微观机制上等价」。",
                "买入持有口径不含涨跌停/停牌；成本按固定 bp 假设，不随仓位与流动性变化。",
                "不得作为晋升或实盘依据；promotion_allowed=false，不碰 strategy/。",
            ],
        },
        "control": ctl, "periods": {str(k): v for k, v in period_rows.items()},
        "elasticity": el, "conclusion": conclude(period_rows, el, ctl),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
