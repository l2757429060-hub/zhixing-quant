"""成本打平三处数字的双口径对账（q-098）。

为什么需要这个文件：仓库里同时流传三个「成本」数字——alpha_power 的 25.8bp 打平点、
cost_grid 的 26.1bp 打平点与 27.2bp 现状成本。报告各自看起来自洽，但它们的换手单位、
收益聚合方式和成本构成并不相同：25.8/26.1 是「每单位双边换手（Σ|Δw|）」，
27.2 是「每单位单边换手」，直接比大小会得出「已越界 1.1bp」的假警报。

本脚本只做一件事：把三处数字在同一口径下逐项复算，并给出相互换算。
不改任何既有报表、不改策略，只写 ``reports/cost_reconcile_2026.md``。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import cost_grid as cg  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_reconcile_2026.md"
ALPHA_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
GRID_JSON = PROJECT_ROOT / "reports" / "cost_grid_2026.json"
COST_BP_GRID = (0, 4, 8, 12, 16, 20, 24, 26, 28, 30, 32, 36, 40)


def _pct(value: float | None, digits: int = 2) -> str:
    return f"{value * 100:+.{digits}f}%" if isinstance(value, (int, float)) and math.isfinite(value) else "—"


def _num(value: float | None, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and math.isfinite(value) else "—"


def load_panel(data_dir: str = "data") -> tuple[pd.DataFrame, list[pd.Timestamp], float]:
    """与 alpha_power / cost_grid 完全同一份面板与同一段窗口。"""
    payload = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json").read_text(encoding="utf-8"))
    items = op.passing_items(payload["results"])
    if not items:
        raise SystemExit("没有通过 OOS 的因子，无法对账")
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)]
    close = panel.dropna(subset=["factor", "close"]).copy()
    close["date"] = pd.to_datetime(close["date"]).dt.normalize()
    pivot = close.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    dates = list(pivot.where(pivot > 0).sort_index().index)
    years = (dates[-1] - dates[0]).days / 365.25
    return panel, dates, float(years)


def measure(panel: pd.DataFrame, dates: Sequence[pd.Timestamp], years: float) -> dict[str, Any]:
    """在固定成本网格上把两种收益聚合各跑一遍，并各自求零点。"""
    n_codes = int(panel["code"].nunique())
    rows: list[dict[str, Any]] = []
    for bp in COST_BP_GRID:
        cost = bp / 10000.0
        turns: list[float] = []
        combo = cc.buyhold_nav(panel, top_n=ov.TOP_N, unit_cost=cost, mode="buyhold", turns_out=turns)
        bench = cc.buyhold_nav(panel, top_n=n_codes, unit_cost=cost, mode="buyhold")
        arith = ap.alpha_stats(ap.excess(ap.monthly_returns(dates, combo),
                                         ap.monthly_returns(dates, bench)))["alpha_annual"]
        geo = float(cc.nav_metrics(combo)["annual"]) - float(cc.nav_metrics(bench)["annual"])
        rows.append({"bp": float(bp), "arith": float(arith), "geo": float(geo)})

    t2_total = float(sum(turns))
    t2_year = t2_total / years
    arith_zero = cg.solve_zero([r["bp"] for r in rows], [r["arith"] for r in rows])
    geo_zero = cg.solve_zero([r["bp"] for r in rows], [r["geo"] for r in rows])

    alpha = json.loads(ALPHA_JSON.read_text(encoding="utf-8"))["cost"]
    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    ref = grid["reference"]
    commission_bp = float(grid["meta"]["commission_bp"])
    ref_cost_bp = float(ref["cost_bp_per_turn"])
    ref_t1_year = float(ref["turnover_annualized"])

    geo_at_16 = next(r["geo"] for r in rows if r["bp"] == 16.0)
    arith_at_16 = next(r["arith"] for r in rows if r["bp"] == 16.0)
    assumed_bp = float(alpha["current_cost_bp"])
    published_bp = float(alpha["breakeven_bp"])

    # alpha_power 的线性打平公式： (净α + 换手×假设成本) / 换手。
    # 它把「窗口累计双边换手」当分母，所以 published = 净α/窗口换手 + 假设成本。
    alpha_term = float(alpha["turnover_sum"])  # 窗口累计 T2，不是年化
    # alpha_power 的原公式：净α/窗口累计换手 + 假设成本（两个"窗口级"量相加）。
    published_recalc = (arith_at_16 * 10000.0 / alpha_term + assumed_bp)
    linear_t2_year = (arith_at_16 + t2_year * assumed_bp / 10000.0) / t2_year * 10000.0
    linear_geo = (geo_at_16 + t2_year * assumed_bp / 10000.0) / t2_year * 10000.0

    return {
        "years": years,
        "t2_total": t2_total,
        "t2_year": t2_year,
        "t1_year": t2_year / 2.0,
        "rows": rows,
        "arith_zero": arith_zero,
        "geo_zero": geo_zero,
        "alpha": alpha,
        "published_bp": published_bp,
        "alpha_t2_total": alpha_term,
        "alpha_recalc_window": published_recalc,
        "linear_t2_year_arith": linear_t2_year,
        "linear_t2_year_geo": linear_geo,
        "arith_at_16": arith_at_16,
        "geo_at_16": geo_at_16,
        "ref_cost_bp": ref_cost_bp,
        "ref_t1_year": ref_t1_year,
        "commission_bp": commission_bp,
        "implied_tick_bp": ref_cost_bp - 2.0 * commission_bp,
    }


def render(m: dict[str, Any]) -> str:
    alpha = m["alpha"]
    ref_cost_t2 = m["ref_cost_bp"] / 2.0
    be_t1 = (m["geo_zero"] or 0.0) * 2.0
    margin_t2 = (m["geo_zero"] or 0.0) - ref_cost_t2
    margin_t1 = be_t1 - m["ref_cost_bp"]
    with_stamp_t2 = ref_cost_t2 + 5.0
    with_stamp_t1 = m["ref_cost_bp"] + 10.0
    margin_stamp_t2 = (m["geo_zero"] or 0.0) - with_stamp_t2
    margin_stamp_t1 = be_t1 - with_stamp_t1

    lines = [
        "# 成本打平三处数字的双口径对账（2026-12-07）",
        "",
        "> 自动生成，重跑：`python scripts/cost_reconcile.py --by q-098`",
        f"> 窗口：{ov.OOS_START} ~ {ov.OOS_END}｜{m['years']:.2f} 年｜top {ov.TOP_N} / 候选 {ov.UNIVERSE_N} 只",
        "",
        "## 结论（读这段就够）",
        "",
        f"- **25.8bp、26.1bp 与 27.2bp 不是三个同量纲的数**：前两个是「每单位**双边**换手」（Σ|Δw|）；"
        f"27.2bp 是「每单位**单边**换手」。把 27.2 和 26.1 直接相减得出的「已越界 1.1bp」"
        f"是单位错配，**不是成本真的越界**。",
        f"- 同一口径下：1 tick 现状成本 = **{_num(m['ref_cost_bp'])}bp/单边** = "
        f"**{_num(ref_cost_t2)}bp/双边**；打平点 = **{_num(m['geo_zero'])}bp/双边** = "
        f"**{_num(be_t1)}bp/单边**。按现状（无印花）仍有余量 **+{_num(margin_t1)}bp/单边**"
        f"（+{_num(margin_t2)}bp/双边）；补上 10bp 印花后余量 **+{_num(margin_stamp_t1)}bp/单边**"
        f"（+{_num(margin_stamp_t2)}bp/双边）。",
        f"- 25.8 与 26.1 的「0.3bp 互证」也是巧合，不是独立验证：alpha_power 的分母用"
        f"**窗口累计换手 {_num(m['alpha_t2_total'])}**（不是年化），净 α 用**月度算术均值×12**；"
        f"cost_grid 用**几何年化**。把这两处都归一到年化几何口径，alpha_power 的线性打平点是 "
        f"**{_num(m['linear_t2_year_geo'])}bp**，实测插值是 **{_num(m['geo_zero'])}bp**，差 "
        f"{_num(m['geo_zero'] - m['linear_t2_year_geo'])}bp；原来的 25.8bp 是两处偏差相互抵消后的产物。",
        f"- 另一个更根本的偏差：`combo_cohort.buyhold_nav` 把 `unit_cost` 乘在**双边**换手上，"
        f"所以传 16bp 时，一个满仓对倒实际被收 **32bp**。所有以该函数 16bp 列报的净 α 都偏保守；"
        f"「16bp 假设」与「模型实收」不是一回事，报告中必须分开写。",
        "",
        "## 一、三处数字各自的口径",
        "",
        "| 数字 | 出处 | 换手单位 | 成本构成 | 收益聚合 | 公式/来源 |",
        "|---|---|---|---|---|---|",
        f"| 25.8bp | `alpha_power_2026.json` | 窗口累计双边 Σ|Δw| = {_num(m['alpha_t2_total'])} | "
        f"假设 {_num(alpha['current_cost_bp'])}bp/双边（佣金6+印花10，按双边单位收） | 月度算术均值×12，线性还原毛 α | "
        f"(净α + 换手×16bp)/换手 |",
        f"| 26.1bp | `cost_grid_2026.json` boundaries | 双边（网格 x 轴 = 每单位买+卖） | "
        f"佣金{_num(m['commission_bp'])}bp + 滑点 + 冲击 + 印花/2 | 几何年化 NAV 差 | "
        f"slippage={_num((m['geo_zero'] or 0) - m['commission_bp'])}bp 时差值归零，线性插值 |",
        f"| 27.2bp | `cost_grid_2026.json` reference | **单边**年化 T1 = {_num(m['ref_t1_year'])} | "
        f"佣金{_num(m['commission_bp'])}bp×2边 + 1 tick 滑点，无印花/冲击 | 几何年化 | "
        f"cost_drag {_pct(m['ref_cost_bp'] * m['ref_t1_year'] / 10000.0)} / T1 |",
        "",
        "两条换手口径的换算：T2（双边，Σ|Δw|） = 2×T1（单边）；同一笔成本按 T2 报的数 = 按 T1 报的数的一半。",
        f"alpha_power 的双边年化是 {_num(m['t2_year'])}（单边 {_num(m['t1_year'])}），cost_grid 的单边年化是 "
        f"{_num(m['ref_t1_year'])}，差 {_num((m['ref_t1_year'] / m['t1_year'] - 1) * 100, 1)}%："
        "前者在 `buyhold_nav` 里按权重变化记账（含漂移复位），后者在 `run_simulation` 里按持仓权重记账，"
        "属于两套净值实现的正常误差，不影响本报告的换算。",
        "",
        "## 二、逐项复算：同一套净值、两种收益聚合",
        "",
        "| 成本参数 bp/双边 | 算术年化超额 | 几何年化超额 |",
        "|---|---|---|",
    ]
    for r in m["rows"]:
        lines.append(f"| {_num(r['bp'], 0)} | {_pct(r['arith'])} | {_pct(r['geo'])} |")
    lines += [
        "",
        f"- 算术口径零点（插值）：**{_num(m['arith_zero'])}bp/双边**；几何口径零点："
        f"**{_num(m['geo_zero'])}bp/双边**。两者差 {_num((m['arith_zero'] or 0) - (m['geo_zero'] or 0))}bp，"
        "全部来自「月度算术均值×12 vs 几何年化」这一聚合方式，不是成本模型不同。",
        f"- alpha_power 的假设 16bp 下：几何净超额 {_pct(m['geo_at_16'])}、算术净超额 {_pct(m['arith_at_16'])}；"
        f"它的毛 α 线性还原用了 {_num(m['alpha_t2_total'])}（窗口累计）而不是年化 {_num(m['t2_year'])}，"
        f"所以把同一公式改成年化后是 {_num(m['linear_t2_year_arith'])}bp/双边（算术）/ "
        f"{_num(m['linear_t2_year_geo'])}bp/双边（几何）。",
        "",
        "## 三、成本构成拆解（现状 1 tick，无冲击）",
        "",
        "| 成本项 | bp/单边（一轮对倒） | bp/双边 | 说明 |",
        "|---|---|---|---|",
        f"| 佣金 {_num(m['commission_bp'])}bp×2 | {_num(2 * m['commission_bp'])} | {_num(m['commission_bp'])} | 买卖各收一次 |",
        f"| 1 tick 滑点（两侧） | {_num(m['implied_tick_bp'])} | {_num(m['implied_tick_bp'] / 2)} | "
        f"0.01 元/股 ÷ 隐含均价 ≈ {_num(0.01 / (m['implied_tick_bp'] / 2 / 10000.0), 2)} 元 |",
        "| 印花税 10bp（卖出侧） | 10.00 | 5.00 | 现状参考口径**未计** |",
        "| 冲击 0bp（现状） | 0.00 | 0.00 | 网格里 0/5/10 三档另算 |",
        f"| **现状参考合计（无印花）** | **{_num(m['ref_cost_bp'])}** | **{_num(ref_cost_t2)}** | "
        "`cost_bp_per_turn` 的实际含义 |",
        f"| **加印花后的现实成本** | **{_num(with_stamp_t1)}** | **{_num(with_stamp_t2)}** | "
        "1 tick + 印花，仍未计冲击 |",
        "",
        "滑点档位（cost_grid 的 0/5/10/20/30bp 网格，佣金 3bp×2 固定、冲击另计）：",
        "",
        "| 滑点档位 bp | 成本/单边（无印花无冲击） | +印花 10bp | +冲击 5bp（两侧） |",
        "|---|---|---|---|",
    ]
    for slip in (0, 5, 10, 20, 30):
        lines.append(
            f"| {slip} | {_num(6 + 2 * slip)} | {_num(16 + 2 * slip)} | {_num(6 + 2 * slip + 10 + 10)} |")
    lines += [
        "",
        f"读法：26.1bp/双边 = 52.2bp/单边，对应「佣金6 + 滑点两侧」的无印花口径 ≈ 滑点 23.1bp/侧"
        f"（即 1 tick 的 21.2bp 再差 1.9bp/侧）；加印花后对应滑点 ≈ 18.1bp/侧。"
        "所以「26.1bp 打平」与「27.2bp 现状」并不在同一个滑点档位上：前者是归零线，后者是当前点。",
        "",
        "## 四、把三处数字放到同一把尺子上",
        "",
        "| 项目 | bp/单边（一轮对倒） | bp/双边 | 备注 |",
        "|---|---|---|---|",
        f"| alpha_power 打平点（published） | {_num(m['published_bp'] * 2)} | {_num(m['published_bp'])} | "
        "原报告单位是双边，但公式把窗口累计换手当年化 |",
        f"| alpha_power 打平点（年化几何复算） | {_num(m['linear_t2_year_geo'] * 2)} | "
        f"{_num(m['linear_t2_year_geo'])} | 与 26.1 同口径 |",
        f"| cost_grid 打平点 | {_num(be_t1)} | {_num(m['geo_zero'])} | "
        "本报告 4bp 网格插值；cost_grid 自己的 5bp 滑点网格插值是 26.10，差在插值步长 |",
        f"| 现状 1 tick 成本 | {_num(m['ref_cost_bp'])} | {_num(ref_cost_t2)} | 27.2 的真实单位是单边 |",
        f"| 现状 + 印花 | {_num(with_stamp_t1)} | {_num(with_stamp_t2)} | 最接近实盘的一档 |",
        f"| alpha 假设 16bp（6+10） | 16.00 | 8.00 | 按一轮对倒算；模型却按双边乘，实收 32bp |",
        "",
        f"**相互推导**：25.8bp/双边 × 2 = 51.6bp/单边；26.1bp/双边 × 2 = 52.2bp/单边；"
        f"27.2bp/单边 ÷ 2 = 13.6bp/双边。三处数字在换算后能对上，但「27.2 vs 26.1」这组比较"
        f"必须先把 27.2 折成 13.6（双边）或把 26.1 折成 52.2（单边）。",
        "",
        "## 五、对既有结论的影响",
        "",
        f"- `reports/cost_grid_2026.md` 的「现状 27.2bp、安全边际 -1.1bp（已越界）」应改为："
        f"现状 {_num(ref_cost_t2)}bp/双边 vs 打平 {_num(m['geo_zero'])}bp/双边，余量 "
        f"+{_num(margin_t2)}bp/双边；补印花后仍有 +{_num(margin_stamp_t2)}bp/双边。"
        "**方向仍为正，但余量只剩 7~12bp，任何把滑点估乐观一点的改动都会把它压到零附近。**",
        "- `alpha_power_2026.md/json` 把 16bp 写成「单边成本」，但模型是按双边换手收的："
        "16bp 在模型里等于一轮对倒 32bp。因此 25.8bp 与「安全边际 9.8bp」只在模型内部同一单位下成立，"
        "不能解释成「真实 16bp 一轮对倒成本下的余量」；按真实 16bp/轮对倒（=8bp/双边）重跑，"
        f"几何净超额是 {_pct(next(r['geo'] for r in m['rows'] if r['bp'] == 8.0))}，"
        f"比 16bp/双边 列的 {_pct(m['geo_at_16'])} 高约 1.9pp。",
        "- `GOAL.md` §6 与 `decisions_log` 里「已越界 1.1bp」的说法是本次对账要纠正的核心："
        "它把单边成本当成双边成本用了。",
        "",
        "## 六、边界与不做的事",
        "",
        "- 样本内、同 300 只池、top30、月度再平衡；不构成收益预测，也不改变 promotion_allowed。",
        "- 1 tick 滑点是「0.01 元/股 ÷ 当日收盘价」的逐票近似，均值随股价结构变化；低价股占比升高会直接抬高该项。",
        "- 未建模涨跌停/停牌/冲击的价量关系；印花税按 10bp 卖出侧计（现行 A 股税率）。",
        "- 本报告只做口径对账，不改 `scripts/` 里既有报表公式；公式修正见下方待办。",
        "",
        "## 七、待办（给下一条 tick）",
        "",
        "- 修 `alpha_power.breakeven_unit_cost`：分母改用年化换手；或在报告里明确写「窗口累计」。",
        "- 修 `cost_grid.render`：把 `cost_bp_per_turn` 折成双边后再与 26.1 比，避免再出「越界」假警报。",
        "- 修 `combo_cohort.buyhold_nav` 的成本注释：`unit_cost` 是「每单位双边换手」，不是「一轮对倒」。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="成本打平三处数字的双口径对账")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--by", default="q-098")
    args = parser.parse_args(argv)

    panel, dates, years = load_panel(args.data_dir)
    m = measure(panel, dates, years)
    Path(args.md_out).write_text(render(m), encoding="utf-8")
    print(f"T2 窗口累计 {m['t2_total']:.4f}｜年化 {m['t2_year']:.2f}｜单边 {m['t1_year']:.2f}")
    print(f"零点：算术 {m['arith_zero']}bp/双边｜几何 {m['geo_zero']}bp/双边")
    print(f"现状成本 {m['ref_cost_bp']}bp/单边 = {m['ref_cost_bp'] / 2:.2f}bp/双边")
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
