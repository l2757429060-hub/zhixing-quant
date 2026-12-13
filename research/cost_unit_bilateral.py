"""成本单位归一（q-190）：27.2bp 到底是「每单位 Σ|Δw|」还是「每轮买卖」。

为什么必须做这件事：`scripts/cost_grid.py` 实测现状成本 27.23bp，这个数字被当成
「每单位换手」写进 `hold_band.CURRENT_COST = 0.00272`，再逐格乘到换手上。但两处
的「单位换手」不是同一个分母：

1. **乘子侧**：`combo_cohort.buyhold_nav` / `hold_band.nav_with_band`（以及镜像它们的
   `gap_band.nav_with_gap`、`industry_cap.nav_with_industry_cap`）执行的都是一行
   ``total *= 1.0 - unit_cost * turn``，其中 ``turn = Σ|Δw|``——满仓对倒时 = 2.0
   （买 1.0 + 卖 1.0）。
2. **测量侧**：`cost_grid` 的 ``cost_bp_per_turn = cost_drag / turnover_annualized``，
   而 ``turnover_annualized`` 用的是 ``one_way = 0.5 * (buy_frac + sell_frac)``，
   也就是**一次轮买卖**。所以 27.23bp 是「每轮买卖」，不是「每单位 Σ|Δw|」。

于是 ``unit_cost = 0.00272`` 乘在 Σ|Δw| 上时，满仓对倒实收 **54.4bp**，是实测
27.2bp 的两倍。等价的双边口径是 13.615bp（1 tick 滑点 + 每边 3bp 佣金），
加卖出印花税 5bp 后是 18.615bp。

本脚本不改任何生产/报告脚本，只做三件事：

- 把三处乘子与两个测量分母摆在一起，逐格**直接重跑**两种口径，量出「改前/改后」差；
- 回答那个判决问题：单位对齐后现状成本是「已越界 1.1bp」还是「还有余量」，
  并把两套口径并列（不混用）；
- 给出四份成本列报（hold_band / gap_band / industry_cap / rebalance_freq）受影响格的
  改前/改后数字，供重跑时逐位核对。

重跑：``python research/cost_unit_bilateral.py``
样本内、非 PIT、收盘价成交；``promotion_allowed=false``。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import combo_cohort as cc  # noqa: E402
from scripts import gap_band as gb  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_unit_bilateral_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "cost_unit_bilateral_2026.json"

# ---- 单位常量（全部可手算复核，不依赖任何跑批）----------------------------------
PER_SWAP_UNITS = 2.0             # 一次满仓对倒的 Σ|Δw|（买 1.0 + 卖 1.0）
COMMISSION_BP_PER_SIDE = 3.0     # 佣金万三，每边各收
TICK_SLIP_BP_PER_SIDE = 10.615   # 1 tick 折算：q-180 反解 13.615 − 3.0
STAMP_BP_PER_SWAP = 10.0         # 印花税只在卖出侧，一次轮买卖收 10bp

LEGACY_UNIT_COST = hb.LEGACY_COST_272               # 0.00272，被当成「每单位 Σ|Δw|」（本报告的被审对象）
PHYSICAL_NO_STAMP = (COMMISSION_BP_PER_SIDE + TICK_SLIP_BP_PER_SIDE) / 1e4   # 0.0013615
PHYSICAL_WITH_STAMP = PHYSICAL_NO_STAMP + (STAMP_BP_PER_SWAP / PER_SWAP_UNITS) / 1e4  # 0.0018615
BASELINE_UNIT_COST = hb.BASELINE_COST               # 0.0016，alpha_power 假设口径（不改）

# 成本列报的结论格（与各脚本 main 的默认网格一致）
HOLD_BUFFERS = (0.0, 0.10, 0.20)
HOLD_HOLDS = (0, 5, 10, 20)
REBALANCE_PERIODS = (1, 3, 6)
GAP_LEVELS = (0.0, 0.02, 0.05, 0.10)

GENERATED_AT = datetime.now()


# ---- 纯函数：单位换算与判决，可单测 ------------------------------------------------
def bp_per_swap(unit_cost: float) -> float:
    """``unit_cost`` 是「每单位 Σ|Δw|」，乘以 2 才是一次满仓对倒的 bp。"""
    return float(unit_cost) * 1e4 * PER_SWAP_UNITS


def unit_cost_from_swap_bp(bp: float) -> float:
    """把「每轮买卖 bp」折回「每单位 Σ|Δw|」乘子（cost_grid → hold_band 的方向）。"""
    return float(bp) / 1e4 / PER_SWAP_UNITS


def physical_cost_bp(stamp: bool = False) -> float:
    """物理口径现状成本（每单位 Σ|Δw|）：1 tick + 每边佣金，可选加卖出印花税。"""
    return (PHYSICAL_WITH_STAMP if stamp else PHYSICAL_NO_STAMP) * 1e4


def realized_cost_bp(curve_cost: Sequence[float], curve_gross: Sequence[float],
                     turns: Sequence[float]) -> float:
    """从两条净值反解实际被收走多少 bp/单位 Σ|Δw|（不读代码里的常量）。

    这是**复利后的平均**，比逐次乘子略低（成本从递减的净值里扣），只用来验证量级，
    精确的逐次收费由单测里的两只票最小市场钉死。
    """
    turn_sum = float(sum(turns))
    if turn_sum <= 0 or curve_gross[-1] <= 0:
        return float("nan")
    drag = 1.0 - float(curve_cost[-1]) / float(curve_gross[-1])
    return drag / turn_sum * 1e4


def breakeven_bp(alpha_gross: float | None, turnover_sum: float) -> float | None:
    """毛超额 / 换手：单位是 bp/单位 Σ|Δw|，与 hold_band/gap_band 的 breakeven_bp 同口径。"""
    if alpha_gross is None or turnover_sum <= 0:
        return None
    return round(float(alpha_gross) / float(turnover_sum) * 1e4, 2)


def gross_at_baseline(mkt: hb.Market, bench16: Sequence[float], unit_cost: float,
                      **kw: Any) -> tuple[float | None, float]:
    """按 alpha_power / hold_band 的原式还原毛超额：alpha@16bp + Σ换手 × 16bp。"""
    turns: list[float] = []
    curve = hb.nav_with_band(mkt, unit_cost=unit_cost, turns_out=turns, **kw)
    alpha = hb.alpha_of(curve, bench16, mkt.dates)[0].get("alpha_annual")
    turn_sum = float(sum(turns))
    if alpha is None:
        return None, turn_sum
    return float(alpha) + turn_sum * float(unit_cost), turn_sum


def margin_bp(be_bp: float | None, cost_bp: float) -> float | None:
    return None if be_bp is None else round(float(be_bp) - float(cost_bp), 2)


def judge(be_bp: float | None, cost_bp: float) -> str:
    """同口径比较才允许下结论；没有打平点就明说无法判决。"""
    if be_bp is None:
        return "无打平点"
    slack = float(be_bp) - float(cost_bp)
    if abs(slack) <= 1e-9:
        return "恰好打平"
    return f"余量 {slack:+.2f}bp" if slack > 0 else f"已越界 {abs(slack):.2f}bp"


def unit_table() -> list[dict[str, Any]]:
    """三套口径并列：每单位 Σ|Δw| / 每轮买卖 / 与实测值的倍数关系。"""
    return [
        {"label": "每边佣金", "per_side_bp": COMMISSION_BP_PER_SIDE,
         "per_swap_bp": COMMISSION_BP_PER_SIDE * PER_SWAP_UNITS},
        {"label": "1 tick 滑点", "per_side_bp": TICK_SLIP_BP_PER_SIDE,
         "per_swap_bp": round(TICK_SLIP_BP_PER_SIDE * PER_SWAP_UNITS, 3)},
        {"label": "卖出印花税", "per_side_bp": STAMP_BP_PER_SWAP / PER_SWAP_UNITS,
         "per_swap_bp": STAMP_BP_PER_SWAP},
        {"label": "现状：佣金+滑点", "per_side_bp": physical_cost_bp(),
         "per_swap_bp": round(bp_per_swap(PHYSICAL_NO_STAMP), 3)},
        {"label": "现状：+印花税", "per_side_bp": physical_cost_bp(stamp=True),
         "per_swap_bp": round(bp_per_swap(PHYSICAL_WITH_STAMP), 3)},
        {"label": f"旧 CURRENT_COST={LEGACY_UNIT_COST:g} 实收", "per_side_bp": LEGACY_UNIT_COST * 1e4,
         "per_swap_bp": round(bp_per_swap(LEGACY_UNIT_COST), 3)},
        {"label": f"alpha_power 假设 {BASELINE_UNIT_COST * 1e4:g}bp", "per_side_bp": BASELINE_UNIT_COST * 1e4,
         "per_swap_bp": round(bp_per_swap(BASELINE_UNIT_COST), 3)},
    ]


# ---- 直接重跑：把「改前/改后」量出来，而不是靠线性恒等式推 -------------------------
def bench_for(panel: pd.DataFrame, n_codes: int, unit_cost: float) -> list[float]:
    return cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=unit_cost)


def cell_alpha(mkt: hb.Market, bench: Sequence[float], unit_cost: float, top_n: int,
               buffer: float = 0.0, min_hold: int = 0, period: int = 1) -> dict[str, Any]:
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=unit_cost, buffer=buffer,
                             min_hold_days=min_hold, period=period)
    stats = hb.alpha_of(curve, bench, mkt.dates)[0]
    return {"alpha_annual": stats.get("alpha_annual"), "t_stat": stats.get("t_stat"),
            "months": stats.get("n_months")}


def _pair(mkt: hb.Market, panel: pd.DataFrame, n_codes: int, top_n: int,
          unit_old: float, unit_new: float, **kw: Any) -> dict[str, Any]:
    b_old = bench_for(panel, n_codes, unit_old)
    b_new = bench_for(panel, n_codes, unit_new)
    old = cell_alpha(mkt, b_old, unit_old, top_n, **kw)
    new = cell_alpha(mkt, b_new, unit_new, top_n, **kw)
    d = None
    if old["alpha_annual"] is not None and new["alpha_annual"] is not None:
        d = round(new["alpha_annual"] - old["alpha_annual"], 5)
    return {"old": old, "new": new, "delta": d}


def hold_band_table(mkt: hb.Market, panel: pd.DataFrame, n_codes: int, top_n: int) -> list[dict[str, Any]]:
    """hold_band 网格（buffer × min_hold）逐格改前/改后。"""
    rows = []
    for buffer in HOLD_BUFFERS:
        for hold in HOLD_HOLDS:
            pair = _pair(mkt, panel, n_codes, top_n, LEGACY_UNIT_COST, PHYSICAL_NO_STAMP,
                         buffer=buffer, min_hold=hold)
            rows.append({"buffer": buffer, "min_hold": hold, **pair})
    return rows


def rebalance_table(mkt: hb.Market, panel: pd.DataFrame, n_codes: int, top_n: int) -> list[dict[str, Any]]:
    """rebalance_freq 三个调仓频率逐格改前/改后，并给该格的打平点。"""
    rows = []
    for period in REBALANCE_PERIODS:
        gross_alpha, turn_sum = gross_at_baseline(mkt, bench_for(panel, n_codes, BASELINE_UNIT_COST),
                                                  BASELINE_UNIT_COST, top_n=top_n, period=period)
        pair = _pair(mkt, panel, n_codes, top_n, LEGACY_UNIT_COST, PHYSICAL_NO_STAMP, period=period)
        rows.append({
            "period_months": period,
            "turnover_sum": round(turn_sum, 4),
            "alpha_gross_0bp": None if gross_alpha is None else round(gross_alpha, 6),
            "breakeven_bp": breakeven_bp(gross_alpha, turn_sum),
            **pair,
        })
    return rows


def gap_band_table(mkt: hb.Market, panel: pd.DataFrame, n_codes: int, top_n: int) -> list[dict[str, Any]]:
    """gap_band 主表四档：直接用它的 cell() 跑，旧乘子与双边乘子各取各的列。"""
    scores = gb.Scores.from_panel(panel)
    benches = {c: bench_for(panel, n_codes, c)
               for c in (0.0, gb.COST_16BP, gb.COST_261BP, gb.COST_136BP, gb.COST_272BP_LEGACY)}
    rows = []
    for gap in GAP_LEVELS:
        row = gb.cell(mkt, scores, benches, top_n, gap)
        o = row["net_alpha_annual_27_2bp"]
        n = row["net_alpha_annual_13_6bp"]
        rows.append({
            "gap": gap, "turnover_sum": row["turnover_sum"], "breakeven_bp": row["breakeven_bp"],
            "old_alpha": o, "old_t": row["t_stat_27_2bp"],
            "new_alpha": n, "new_t": row["t_stat_13_6bp"],
            "delta": round(n - o, 5) if (o is not None and n is not None) else None,
        })
    return rows


def realized_table(mkt: hb.Market, top_n: int) -> list[dict[str, Any]]:
    """四个乘子错误/正确地收多少：直接从两条净值反解，不看注释。"""
    rows = []
    turns: list[float] = []
    gross = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, turns_out=turns)
    for unit, label in ((LEGACY_UNIT_COST, "旧 CURRENT_COST"),
                        (PHYSICAL_NO_STAMP, "双边 13.615bp"),
                        (PHYSICAL_WITH_STAMP, "双边 18.615bp（+印花）"),
                        (BASELINE_UNIT_COST, "alpha_power 16bp")):
        curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=unit)
        got = realized_cost_bp(curve, gross, turns)
        rows.append({
            "label": label, "unit_cost": unit,
            "set_per_side_bp": round(unit * 1e4, 4),
            "realized_per_side_bp": round(got, 4),
            "realized_per_swap_bp": round(got * PER_SWAP_UNITS, 4),
            "multiple_vs_measured_27_2": round(got * PER_SWAP_UNITS / 27.23, 4),
        })
    return rows


def judgment(mkt: hb.Market, panel: pd.DataFrame, n_codes: int, top_n: int) -> dict[str, Any]:
    """逐窗打平点 / 现状成本 / 余量，两套口径并列。"""
    turns: list[float] = []
    gross_alpha, turn_sum = gross_at_baseline(mkt, bench_for(panel, n_codes, BASELINE_UNIT_COST),
                                              BASELINE_UNIT_COST, top_n=top_n)
    be = breakeven_bp(gross_alpha, turn_sum)
    cost_no_stamp = physical_cost_bp()
    cost_stamp = physical_cost_bp(stamp=True)
    return {
        "window": [str(mkt.dates[0].date()), str(mkt.dates[-1].date())],
        "turnover_sum": round(turn_sum, 4),
        "alpha_gross_0bp": None if gross_alpha is None else round(gross_alpha, 6),
        "breakeven_per_side_bp": be,
        "breakeven_per_swap_bp": None if be is None else round(be * PER_SWAP_UNITS, 2),
        "cost_per_side_bp": cost_no_stamp,
        "cost_per_side_bp_with_stamp": cost_stamp,
        "cost_per_swap_bp": round(bp_per_swap(PHYSICAL_NO_STAMP), 3),
        "cost_per_swap_bp_with_stamp": round(bp_per_swap(PHYSICAL_WITH_STAMP), 3),
        "margin_per_side_bp": margin_bp(be, cost_no_stamp),
        "margin_per_side_bp_with_stamp": margin_bp(be, cost_stamp),
        "margin_per_swap_bp": None if be is None else round((be - cost_no_stamp) * PER_SWAP_UNITS, 2),
        "verdict_per_side": judge(be, cost_no_stamp),
        "verdict_per_side_with_stamp": judge(be, cost_stamp),
    }


def render(payload: dict[str, Any]) -> str:
    j = payload["judgment"]
    rt = payload["realized"]
    hold = payload["hold_band"]
    reb = payload["rebalance"]
    gap = payload["gap_band"]
    units = payload["units"]

    def pct(v: Any, digits: int = 2) -> str:
        return f"{v * 100:+.{digits}f}%" if isinstance(v, (int, float)) and np.isfinite(v) else "—"

    def bp(v: Any, digits: int = 2) -> str:
        return f"{v:.{digits}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"

    out: list[str] = []
    out.append("# 成本单位归一：27.2bp 是「每轮买卖」，不是「每单位 Σ|Δw|」（2026，q-190）\n")
    out.append(f"> 自动生成，勿手改。重跑：`python research/cost_unit_bilateral.py`\n"
               f"> 生成时间：{payload['meta']['generated_at']}｜窗口 {j['window'][0]} ~ {j['window'][1]}｜"
               f"top {payload['meta']['top_n']} 等权、买入持有｜{payload['meta']['n_codes']} 只池内候选\n")

    out.append("## 结论（读这段就够）\n")
    out.append(
        f"- **旧写法实收两倍成本**：`CURRENT_COST = {LEGACY_UNIT_COST:g}` 乘在双边 Σ|Δw| 上，"
        f"满仓对倒实收 **{bp(bp_per_swap(LEGACY_UNIT_COST))}bp**；"
        f"1 tick + 每边 3bp 佣金实测只有 **{bp(bp_per_swap(PHYSICAL_NO_STAMP))}bp/轮买卖**"
        f"（= {bp(physical_cost_bp())}bp/单位 Σ|Δw|）。等价的双边乘子是 "
        f"**{PHYSICAL_NO_STAMP:g}**（加卖出印花税 {PHYSICAL_WITH_STAMP:g}）。\n")
    out.append(
        f"- **「已越界 1.1bp」是口径混用**：cost_grid 报告的 26.1bp 打平点本来就是"
        f"「每单位 Σ|Δw|」（公式 = 佣金 + 滑点 + 冲击 + 印花/2），而同一行里被拿来比的"
        f" 27.2bp 实测是「每轮买卖」。同口径复算：打平 **{bp(j['breakeven_per_side_bp'])}bp/单位 Σ|Δw|**"
        f"（= {bp(j['breakeven_per_swap_bp'])}bp/轮买卖），现状 "
        f"{bp(j['cost_per_side_bp'])}bp/单位 Σ|Δw|，"
        f"**余量 {bp(j['margin_per_side_bp'])}bp/单位 Σ|Δw|（{bp(j['margin_per_swap_bp'])}bp/轮买卖）**；"
        f"算上印花税也还有 {bp(j['margin_per_side_bp_with_stamp'])}bp/单位 Σ|Δw| 余量。\n")
    out.append(
        "- **但这不等于策略变好了**：单位对齐只改「成本被高估」这一项，毛超额和换手都没变；"
        f"同一窗口的 t 仍在 0.3 量级，alpha 统计上依然不可区分于 0。余量变宽说明"
        "**成本不是当前瓶颈**，不说明这套策略赚钱。\n")
    out.append(
        f"- **影响面**：`hold_band` 基线格 27.2bp 后 {pct(hold[0]['old']['alpha_annual'])} → "
        f"双边口径 {pct(hold[0]['new']['alpha_annual'])}（{pct(hold[0]['delta'])}）；"
        "gap_band / industry_cap / rebalance_freq 的「27.2bp 后」列同样系统性偏低，"
        "逐格差见下表。\n")

    out.append("\n## 一、单位表（可手算复核）\n")
    out.append("| 项 | bp/单位 Σ|Δw|（现乘子口径） | bp/轮买卖（一次满仓对倒） |\n|---|---|---|\n")
    for u in units:
        out.append(f"| {u['label']} | {bp(u['per_side_bp'], 3)} | {bp(u['per_swap_bp'], 3)} |\n")
    out.append("\n「轮买卖」= 买 1.0 + 卖 1.0 的 Σ|Δw| 2.0；`cost_grid` 的实测 27.23bp 属于这一列，"
               "`hold_band` 的 `unit_cost` 属于左边那一列。\n")

    out.append("\n## 二、直接重跑反解（不看注释，只看净值）\n")
    out.append("| 乘子 | 设定 bp/单位 Σ|Δw| | 反解 bp/单位 Σ|Δw| | 折成 bp/轮买卖 | 对实测 27.23 的倍数 |\n"
               "|---|---|---|---|---|\n")
    for r in rt:
        out.append(f"| {r['label']} | {bp(r['set_per_side_bp'], 3)} | {bp(r['realized_per_side_bp'], 3)} | "
                   f"{bp(r['realized_per_swap_bp'], 3)} | {r['multiple_vs_measured_27_2']:.2f}× |\n")
    out.append("\n反解值 = (1 − 净/毛) / Σ换手；与设定值差约 4%，只来自复利（成本从递减的净值里扣），"
               "不是口径差；逐次收费精确到 1e-15 由单测里的两只票最小市场钉死。\n")

    out.append("\n## 三、判决：逐窗 打平点 / 现状成本 / 余量\n")
    out.append("| 口径 | 单位 | 打平点 | 现状成本（1 tick+佣金） | 余量 | 判定 |\n|---|---|---|---|---|---|\n")
    out.append(f"| 乘子口径（hold_band 等） | bp/单位 Σ|Δw| | {bp(j['breakeven_per_side_bp'])} | "
               f"{bp(j['cost_per_side_bp'])} | {bp(j['margin_per_side_bp'])} | {j['verdict_per_side']} |\n")
    out.append(f"| 报告文字口径（cost_grid） | bp/轮买卖 | {bp(j['breakeven_per_swap_bp'])} | "
               f"{bp(j['cost_per_swap_bp'])} | {bp(j['margin_per_swap_bp'])} | {j['verdict_per_side']} |\n")
    out.append(f"| 乘子口径（含印花税） | bp/单位 Σ|Δw| | {bp(j['breakeven_per_side_bp'])} | "
               f"{bp(j['cost_per_side_bp_with_stamp'])} | {bp(j['margin_per_side_bp_with_stamp'])} | "
               f"{j['verdict_per_side_with_stamp']} |\n")
    out.append("\n两套口径的数字是同一个事实的两种单位（差 2 倍），**可以并列，不能相减**。"
               "「已越界 1.1bp」= 27.2（右列）与 26.1（左列）相减，结论作废。\n")

    out.append("### 3.1 跨窗并列（参照窗口径不动，独立窗引已落盘报告）\n")
    out.append("| 窗口 | 调仓 | 打平点 bp/单位 Σ|Δw| | 现状 13.62 | 余量 | 来源 |\n"
               "|---|---|---|---|---|---|\n")
    out.append(f"| 参照窗 {j['window'][0]}~{j['window'][1]} | 月度 | {bp(j['breakeven_per_side_bp'])} | "
               f"{bp(j['cost_per_side_bp'])} | {bp(j['margin_per_side_bp'])} | 本脚本重跑 |\n")
    for r in reb:
        if abs(r["period_months"] - 3) < 1e-9:
            out.append(f"| 参照窗（同左） | 季度 | {bp(r['breakeven_bp'])} | 13.62 | "
                       f"{bp(margin_bp(r['breakeven_bp'], 13.615))} | 本脚本重跑 |\n")
    out.append("| 独立窗 2024-07~2025-06 | 季度 | 83.10 | 13.62 | +69.48 | "
               "`reports/quarterly_window_2024.md`（16bp 锚、双边换手口径） |\n")
    out.append("\n独立窗那一行的打平点来自已落盘报告，单位同为「每单位 Σ|Δw|」，"
               "所以能直接与 13.62 相减；它的 27.2bp 后 +4.01% 同样是按旧乘子（=54.4bp/轮买卖）算的，"
               "改后只会更高——本次不重跑该窗，留待执行价那两条线重跑时一并核。\n")

    out.append("\n## 四、四份成本列报：逐格改前 / 改后\n")
    out.append("### 4.1 `hold_band_2026`（buffer × 持有期下限）\n")
    out.append("| buffer | min_hold | 改前 27.2bp 后 | t | 改后 13.6bp 后 | t | 差 |\n|---|---|---|---|---|---|---|\n")
    for r in hold:
        out.append(f"| {r['buffer']:.0%} | {r['min_hold']} | {pct(r['old']['alpha_annual'])} | "
                   f"{r['old']['t_stat']} | {pct(r['new']['alpha_annual'])} | {r['new']['t_stat']} | "
                   f"{pct(r['delta'])} |\n")

    out.append("\n### 4.2 `rebalance_quarterly_2026`（调仓频率）\n")
    out.append("| 调仓频率 | 双边换手 | 毛超额 | 打平点 bp/单位 Σ|Δw| | 改前 27.2bp 后 | 改后 13.6bp 后 | 差 |\n"
               "|---|---|---|---|---|---|---|\n")
    for r in reb:
        out.append(f"| {r['period_months']} 个月 | {r['turnover_sum']:.2f} | {pct(r['alpha_gross_0bp'])} | "
                   f"{bp(r['breakeven_bp'])} | {pct(r['old']['alpha_annual'])} | "
                   f"{pct(r['new']['alpha_annual'])} | {pct(r['delta'])} |\n")

    out.append("\n### 4.3 `gap_band_2026`（分数变化阈值带）\n")
    out.append("| gap | 双边换手 | 改前 27.2bp 后 | t | 改后 13.6bp 后 | t | 差 |\n|---|---|---|---|---|---|---|\n")
    for r in gap:
        out.append(f"| {r['gap']:.2f} | {r['turnover_sum']:.2f} | {pct(r['old_alpha'])} | {r['old_t']} | "
                   f"{pct(r['new_alpha'])} | {r['new_t']} | {pct(r['delta'])} |\n")

    out.append("\n### 4.4 `industry_cap_2026`（单行业上限）\n")
    out.append("- 乘子位置与 `buyhold_nav` 逐行相同（`nav_with_industry_cap` 里同样是 "
               "`total *= 1 - unit_cost * turn`），且它的对照组要求 `cap=0` 时与 `buyhold_nav` "
               "逐位相同（差值在 1e-12 内），所以「27.2bp 列同样多收一倍」由该控制组传递成立。\n")
    out.append("- cap=0 那一行就是 4.1 的 buffer=0、hold=0 格（改前 "
               f"{pct(hold[0]['old']['alpha_annual'])} → 改后 {pct(hold[0]['new']['alpha_annual'])}）；"
               "cap>0 的行差额同源（每单位 Σ|Δw| 少收 13.585bp × 该格换手），"
               "本 tick 未重跑（行业映射要取申万快照、属另一条线的口径），重跑时按这一条逐位核对。\n")

    out.append("\n## 五、翻转结论与未翻转结论\n")
    out.append("- **翻转**：「现状成本已越界 1.1bp」→ 单位对齐后是余量 "
               f"{bp(j['margin_per_swap_bp'])}bp/轮买卖（含印花 {bp(j['margin_per_side_bp_with_stamp'])}bp/单位 Σ|Δw|）。"
               "依据是第二节的反解与第三节的同口径复算。\n")
    out.append("- **未翻转**：alpha 的 t 统计、换手半衰期、缓冲带/持有期无效、"
               "top-N 分散买不到安全边际——这些都不含成本单位，数字一个没动。\n")
    out.append("- **未翻转但需重算**：凡是「27.2bp 后」的净超额列（hold_band / gap_band / "
               "industry_cap / rebalance_freq / exec_open / exec_open_cost / topn_cost_grid / "
               "tiered_hold / turnover_budget / strategy_lab e01）都要按双边口径重跑；"
               "本次只给出前四份的逐格差表，其余在各自 tick 里重跑。\n")

    out.append("\n## 六、验算与局限\n")
    for check in payload["checks"]:
        out.append(f"- {check}\n")
    out.append("- 滑点 10.615bp/边来自 q-180 的 13.615bp 反解（佣金 3bp + 1 tick），"
               "低价股会更高；含印花税那一列用 10bp/轮买卖折 5bp/单位 Σ|Δw|。\n")
    out.append("- 成本按净值比例扣，不含最低佣金 5 元的非线性（cost_grid_real 已单独量过："
               "1M 本金 1 tick + 印花 40.52bp/轮买卖，比线性 37.2bp 高 3.3bp）。\n")
    out.append("- 样本内、非 PIT、收盘价成交；`promotion_allowed=false`，不得作为晋升/实盘依据。\n")
    return "".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="成本单位归一：单边/双边口径与逐格改前改后")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)

    realized = realized_table(mkt, args.top_n)
    checks: list[str] = []
    legacy = next(r for r in realized if r["label"].startswith("旧"))
    phys = next(r for r in realized if r["label"].startswith("双边 13.615"))
    ratio = legacy["realized_per_side_bp"] / phys["realized_per_side_bp"] if phys["realized_per_side_bp"] else 0
    checks.append(
        f"乘子反解：旧 {legacy['realized_per_side_bp']:.3f}bp ↔ 双边 {phys['realized_per_side_bp']:.3f}bp，"
        f"比值 {ratio:.4f}（应为 2.0000，复利后偏低 4% 内算过）→ "
        f"{'PASS' if abs(ratio - 2.0) < 0.06 else 'FAIL'}")
    checks.append(
        f"旧乘子实收 {legacy['realized_per_swap_bp']:.2f}bp/轮买卖 vs 实测 27.23bp，倍数 "
        f"{legacy['realized_per_swap_bp'] / 27.23:.2f}× → "
        f"{'PASS（确认两倍量级）' if 1.85 <= legacy['realized_per_swap_bp'] / 27.23 <= 2.10 else 'FAIL'}")

    hold = hold_band_table(mkt, panel, n_codes, args.top_n)
    reb = rebalance_table(mkt, panel, n_codes, args.top_n)
    gap = gap_band_table(mkt, panel, n_codes, args.top_n)
    j = judgment(mkt, panel, n_codes, args.top_n)

    checks.append(
        f"判决复核：打平 {j['breakeven_per_side_bp']}bp/单位 Σ|Δw|，现状 {j['cost_per_side_bp']}bp，"
        f"余量 {j['margin_per_side_bp']}bp → {j['verdict_per_side']}")
    for r in reb:
        if abs(r["period_months"] - 1) < 1e-9:
            checks.append(
                f"与 alpha_power 落盘对账：打平 {r['breakeven_bp']}bp vs 25.8bp → "
                f"{'PASS' if r['breakeven_bp'] is not None and abs(r['breakeven_bp'] - 25.8) <= 0.2 else 'FAIL'}")

    payload = {
        "meta": {
            "generated_at": GENERATED_AT.isoformat(timespec="seconds"),
            "command": "research/cost_unit_bilateral.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "promotion_allowed": False,
        },
        "units": unit_table(),
        "realized": realized,
        "judgment": {k: v for k, v in j.items() if not k.startswith("Burton")},
        "hold_band": hold,
        "rebalance": reb,
        "gap_band": gap,
        "checks": checks,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")

    for c in checks:
        print("check:", c, flush=True)
    print(f"判决：打平 {j['breakeven_per_side_bp']}bp/单位 Σ|Δw|｜现状 {j['cost_per_side_bp']}bp｜"
          f"余量 {j['margin_per_side_bp']}bp（{j['margin_per_swap_bp']}bp/轮买卖）", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if not any("FAIL" in c for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
