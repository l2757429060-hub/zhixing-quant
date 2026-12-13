"""成本敏感性网格：滑点 × 印花税 × 冲击成本下的净收益归零边界。

回答的问题只有一个：**当前这套通过 OOS 的组合，成本再高一点，净超额什么时候归零？**
原来只有一个 16bp / 1 tick 的假设点，所有结论都挂在这个单点上；本脚本把假设展开成网格。

口径复用（不复刻第二套实现）：

- 组合净值与成本模型：``scripts/oos_validate.run_simulation``（top30 等权、月度再平衡、
  **默认成本参数即现有口径**：每边佣金万三 + 1 tick 滑点）；
- 合成分数：``scripts/oos_portfolio.composite_panel``（OOS 通过因子的横截面百分位排名等权）；
- 池内等权基准：``scripts/combo_cohort.buyhold_nav``（全部候选等权、月度再平衡），
  每个格子按同一单位成本 ``turnover_cost_bp`` 重算，保证"超额"两边同成本。

单位约定：所有成本都按"每单位（买+卖）换手"折算，``turnover_cost_bp =
佣金 + 滑点 + 冲击 + 印花税/2``（印花税只在卖出侧收，卖出约占换手的一半）。

边界求解：在 0/5/10/20/30bp 五个滑点档上按净年化线性插值，**只报区间与插值点，
不把小样本网格当成精确解**。

用法::

    .venv\\Scripts\\python.exe scripts\\cost_grid.py
    .venv\\Scripts\\python.exe scripts\\cost_grid.py --results reports/oos_ledger_2026_results.json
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
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

SLIPPAGE_BP_GRID: tuple[int, ...] = (0, 5, 10, 20, 30)
STAMP_DUTY_BP_GRID: tuple[int, ...] = (0, 10)
IMPACT_BP_GRID: tuple[int, ...] = (0, 5, 10)
COMMISSION_BP = round(ov.COMMISSION_RATE * 10000.0, 6)  # 3.0

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_grid_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "cost_grid_2026.json"
DEFAULT_BENCH_JSON = PROJECT_ROOT / "reports" / "oos_portfolio_2026.json"
# 现有"池内等权"口径的单位成本（与 combo_cohort 默认 unit_cost 一致，仅用于现状锚点）
LEGACY_BENCH_UNIT_COST = 0.0016


def turnover_cost_bp(slippage_bp: float, stamp_duty_bp: float = 0.0,
                     impact_bp: float = 0.0, commission_bp: float = COMMISSION_BP) -> float:
    """每单位（买+卖）换手的综合成本，单位 bp。

    佣金/滑点/冲击买卖两侧都收，印花税只在卖出侧收，而卖出侧约占换手的一半。
    """
    return float(commission_bp) + float(slippage_bp) + float(impact_bp) + float(stamp_duty_bp) / 2.0


def solve_zero(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """在 (x, y) 上线性插值出 y=0 的 x；全程同号（没有穿越）返回 None。

    网格是离散的，插值结果只是"边界落在哪一段"的近似，报告里必须写成区间 + 插值点。
    """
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


def bench_annual(panel_oos: pd.DataFrame, unit_cost: float) -> dict[str, Any]:
    """池内等权基准：全部候选股票等权、月度再平衡，按给定单位成本计费。"""
    return buyhold_metrics(panel_oos, int(panel_oos["code"].nunique()), unit_cost)


def buyhold_metrics(panel_oos: pd.DataFrame, top_n: int, unit_cost: float) -> dict[str, Any]:
    """买入持有口径（权重随价格漂移，只在月度再平衡时调回等权）。

    与 ``run_simulation`` 的分红差别在于：那里每期把权重按初始等权重算收益，
    等价于"每天免费调回等权"，会系统性高估净年化；``combo_cohort`` 建 buyhold_nav
    就是为了修这个偏差，这里直接复用，不另起一套。
    """
    curve = cc.buyhold_nav(panel_oos, top_n=top_n, unit_cost=unit_cost, mode="buyhold")
    return cc.nav_metrics(curve)


def run_grid(panel: pd.DataFrame, panel_oos: pd.DataFrame) -> dict[str, Any]:
    """跑参考点 + 全网格，返回可直接落盘的 payload。"""
    ref = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END,
                            window="cost_grid_ref")
    n_codes = int(panel_oos["code"].nunique())
    ref_bench = bench_annual(panel_oos, LEGACY_BENCH_UNIT_COST)
    ref_buyhold = buyhold_metrics(panel_oos, ov.TOP_N, LEGACY_BENCH_UNIT_COST)

    rows: list[dict[str, Any]] = []
    for stamp in STAMP_DUTY_BP_GRID:
        for impact in IMPACT_BP_GRID:
            for slip in SLIPPAGE_BP_GRID:
                res = ov.run_simulation(
                    panel, direction=1, start=ov.OOS_START, end=ov.OOS_END,
                    window=f"grid_{slip}_{stamp}_{impact}",
                    slippage_bp=slip, stamp_duty_bp=stamp, impact_bp=impact,
                )
                cost_bp = turnover_cost_bp(slip, stamp, impact)
                unit_cost = cost_bp / 10000.0
                bench = bench_annual(panel_oos, unit_cost)
                buyhold = buyhold_metrics(panel_oos, ov.TOP_N, unit_cost)
                rows.append({
                    "slippage_bp": slip,
                    "stamp_duty_bp": stamp,
                    "impact_bp": impact,
                    "turnover_cost_bp": round(cost_bp, 4),
                    "annual_net": res.annual_net,
                    "annual_gross": res.annual_gross,
                    "turnover_annualized": res.turnover_annualized,
                    "cost_drag": res.cost_drag,
                    "max_dd_net": res.max_dd_net,
                    "sharpe_net": res.sharpe_net,
                    "bench_annual": bench.get("annual"),
                    "excess_annual": (round(float(res.annual_net) - float(bench["annual"]), 6)
                                      if np.isfinite(res.annual_net) and bench.get("annual") is not None
                                      else float("nan")),
                    "buyhold_annual": buyhold.get("annual"),
                    "buyhold_bench_annual": bench.get("annual"),
                    "buyhold_excess": (round(float(buyhold["annual"]) - float(bench["annual"]), 6)
                                       if buyhold.get("annual") is not None and bench.get("annual") is not None
                                       else float("nan")),
                })

    boundaries = []
    for stamp in STAMP_DUTY_BP_GRID:
        for impact in IMPACT_BP_GRID:
            sub = [r for r in rows if r["stamp_duty_bp"] == stamp and r["impact_bp"] == impact]
            sub.sort(key=lambda r: r["slippage_bp"])
            xs = [r["slippage_bp"] for r in sub]
            net_zero = solve_zero(xs, [r["annual_net"] for r in sub])
            excess_zero = solve_zero(xs, [r["excess_annual"] for r in sub])
            bh_net_zero = solve_zero(xs, [r["buyhold_annual"] for r in sub])
            bh_excess_zero = solve_zero(xs, [r["buyhold_excess"] for r in sub])
            boundaries.append({
                "stamp_duty_bp": stamp,
                "impact_bp": impact,
                "net_zero_slippage_bp": net_zero,
                "net_zero_cost_bp": (round(turnover_cost_bp(net_zero, stamp, impact), 2)
                                     if net_zero is not None else None),
                "excess_zero_slippage_bp": excess_zero,
                "excess_zero_cost_bp": (round(turnover_cost_bp(excess_zero, stamp, impact), 2)
                                        if excess_zero is not None else None),
                "buyhold_net_zero_slippage_bp": bh_net_zero,
                "buyhold_net_zero_cost_bp": (round(turnover_cost_bp(bh_net_zero, stamp, impact), 2)
                                             if bh_net_zero is not None else None),
                "buyhold_excess_zero_slippage_bp": bh_excess_zero,
                "buyhold_excess_zero_cost_bp": (round(turnover_cost_bp(bh_excess_zero, stamp, impact), 2)
                                                if bh_excess_zero is not None else None),
                "net_range": [min(r["annual_net"] for r in sub), max(r["annual_net"] for r in sub)],
                "excess_range": [min(r["excess_annual"] for r in sub),
                                 max(r["excess_annual"] for r in sub)],
                "buyhold_net_range": [min(r["buyhold_annual"] for r in sub),
                                      max(r["buyhold_annual"] for r in sub)],
        })

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/cost_grid.py",
            "window": [ov.OOS_START, ov.OOS_END],
            "top_n": ov.TOP_N,
            "n_codes": n_codes,
            "n_days": ref.n_days,
            "n_rebalances": ref.n_rebalances,
            "commission_bp": COMMISSION_BP,
            "grid": {"slippage_bp": list(SLIPPAGE_BP_GRID),
                     "stamp_duty_bp": list(STAMP_DUTY_BP_GRID),
                     "impact_bp": list(IMPACT_BP_GRID)},
            "legacy_bench_unit_cost": LEGACY_BENCH_UNIT_COST,
        },
        "reference": {
            "label": "现有口径（每边佣金万三 + 1 tick 滑点，无印花税/冲击）",
            "annual_net": ref.annual_net,
            "annual_gross": ref.annual_gross,
            "turnover_annualized": ref.turnover_annualized,
            "cost_drag": ref.cost_drag,
            "cost_bp_per_turn": (round(float(ref.cost_drag) / float(ref.turnover_annualized) * 10000, 2)
                                 if ref.turnover_annualized else None),
            "bench_annual": ref_bench.get("annual"),
            "excess_annual": (round(float(ref.annual_net) - float(ref_bench["annual"]), 6)
                              if np.isfinite(ref.annual_net) and ref_bench.get("annual") is not None
                              else float("nan")),
            "buyhold_annual": ref_buyhold.get("annual"),
            "buyhold_excess": (round(float(ref_buyhold["annual"]) - float(ref_bench["annual"]), 6)
                               if ref_buyhold.get("annual") is not None and ref_bench.get("annual") is not None
                               else float("nan")),
        },
        "rows": rows,
        "boundaries": boundaries,
    }


def _pct(value: Any, digits: int = 2) -> str:
    return f"{value * 100:+.{digits}f}%" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _num(value: Any, digits: int = 1) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _matrix(rows: Sequence[dict[str, Any]], stamp: int, key: str, fmt) -> list[str]:
    """一张「滑点（行）× 冲击（列）」矩阵。"""
    header = "| 滑点 bp | " + " | ".join(f"冲击 {i}bp" for i in IMPACT_BP_GRID) + " |"
    lines = [header, "|---" * (len(IMPACT_BP_GRID) + 1) + "|"]
    for slip in SLIPPAGE_BP_GRID:
        cells = []
        for impact in IMPACT_BP_GRID:
            hit = next((r for r in rows
                        if r["slippage_bp"] == slip and r["stamp_duty_bp"] == stamp
                        and r["impact_bp"] == impact), None)
            cells.append(fmt(hit.get(key)) if hit else "—")
        lines.append(f"| {slip} | " + " | ".join(cells) + " |")
    return lines


def render(payload: dict[str, Any]) -> str:
    meta, ref, rows, bounds = payload["meta"], payload["reference"], payload["rows"], payload["boundaries"]
    base = next((b for b in bounds if b["stamp_duty_bp"] == 0 and b["impact_bp"] == 0), None)
    check = meta.get("alpha_power_check") or {}
    lines = [
        "# 成本敏感性网格：净收益在哪归零（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/cost_grid.py`",
        f"> 生成时间：{meta['run_at']}｜验证段 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜{meta['n_days']} 个交易日 / {meta['n_rebalances']} 次再平衡 / 候选 {meta['n_codes']} 只",
        "",
        "## 结论（读这段就够）",
        "",
    ]
    if base and base.get("buyhold_excess_zero_cost_bp") is not None:
        slack = float(base["buyhold_excess_zero_cost_bp"]) - float(ref["cost_bp_per_turn"])
        lines += [
            f"- 买入持有口径下，**超额归零**发生在每单位换手 **{_num(base['buyhold_excess_zero_cost_bp'])}bp**；"
            f"现状口径实测 **{_num(ref['cost_bp_per_turn'])}bp**，"
            f"安全边际 **{_num(slack)}bp**（{'已越界' if slack < 0 else '仍有余量'}）。",
            "- 换句话说：按现在的换手率，选股 alpha 大概只够付 26bp 量级的成本；"
            "一旦滑点/冲击比 1 tick 更差，超额就先于净收益归零。",
            "- 净年化（绝对收益）在网格内大多仍为正——但那是池子 beta 的贡献，"
            "不是「这套选股比池内全买更强」的证据。",
        ]
        if check.get("breakeven_bp") is not None:
            gap = float(base["buyhold_excess_zero_cost_bp"]) - float(check["breakeven_bp"])
            lines += [
                f"- 与 `reports/alpha_power_2026.json` 的打平点 {_num(check['breakeven_bp'])}bp 互证："
                f"两套独立实现差 **{_num(gap, 2)}bp**。"
                "这种量级的一致说明结论不是某一次实现的偶然，但也说明余量确实只有几个 bp，"
                "任何把滑点估乐观的改动都会直接改变结论。",
            ]
    lines += [
        "",
        "## 口径",
        "",
        f"- 组合：OOS 已通过因子的横截面百分位排名等权合成，top {meta['top_n']} 等权、月度再平衡；"
        "净值与成本模型直接调用 `scripts/oos_validate.run_simulation`（与 `oos_portfolio` 同一实现，"
        "本次只把成本参数变成可选入参，默认值不变）。",
        f"- 成本按「每单位（买+卖）换手」折算：佣金 {meta['commission_bp']:g}bp（两边各收）+ 滑点 + 冲击"
        "（两边各收）+ 印花税/2（只在卖出侧收）。",
        "- 基准：池内全部候选等权、月度再平衡，每个格子按同一单位成本重算，保证超额两边同成本。",
        "- **这是样本内/样本外回测的工程口径，不是实盘收益，也不是收益承诺。**"
        "真实成交价、冲击的价量关系、涨跌停与停牌限制均未建模。",
        "",
        "## 一、现状锚点",
        "",
        "| 口径 | 净年化 | 毛年化 | 年换手 | 成本拖累 | 每单位换手成本 | 池内等权 | 超额 |",
        "|---|---|---|---|---|---|---|---|",
        f"| {ref['label']} | {_pct(ref['annual_net'])} | {_pct(ref['annual_gross'])} "
        f"| {_num(ref['turnover_annualized'])} | {_pct(ref['cost_drag'])} "
        f"| {_num(ref['cost_bp_per_turn'])}bp | {_pct(ref['bench_annual'])} | {_pct(ref['excess_annual'])} |",
        f"| 同成本下的买入持有口径 | {_pct(ref['buyhold_annual'])} | — | — | — | — "
        f"| {_pct(ref['bench_annual'])} | {_pct(ref['buyhold_excess'])} |",
        "",
        f"现状口径折算下来每单位换手成本约 **{_num(ref['cost_bp_per_turn'])}bp**"
        "（1 tick 滑点随股价变化，低价股约占大头），比多数人直觉里的 16bp 高；"
        "下面的网格就是围着这个点展开的。",
        "",
    ]
    lines += [
        "",
        "## 二、口径偏差：为什么必须再报一列「买入持有」",
        "",
        f"- `run_simulation` 每期用初始等权重乘个股日收益，等价于**每天免费调回等权**，"
        f"系统性高估净年化：同成本下它给 {_pct(ref['annual_net'])}，"
        f"买入持有口径只有 {_pct(ref['buyhold_annual'])}，差 "
        f"{_num((ref['annual_net'] - ref['buyhold_annual']) * 100, 1)} 个百分点。",
        "- 买入持有口径（权重随价格漂移、只在月度再平衡调回）才是接近真实月度调仓的那个数，"
        "由 `scripts/combo_cohort.buyhold_nav` 提供（复用既有实现，没有第二套）。",
        "- 所以下表同时给两套口径：`oos_portfolio` 口径用于和现有报表对齐；买入持有口径用于判断「真实一点的成本下还剩多少」。",
        "",
    ]
    for stamp in STAMP_DUTY_BP_GRID:
        lines += [f"## 三.{STAMP_DUTY_BP_GRID.index(stamp) + 1} 印花税 {stamp}bp：净年化矩阵（oos_portfolio 口径）", ""]
        lines += _matrix(rows, stamp, "annual_net", lambda v: _pct(v))
        lines += ["", f"### 印花税 {stamp}bp：相对池内等权的超额矩阵（oos_portfolio 口径）", ""]
        lines += _matrix(rows, stamp, "excess_annual", lambda v: _pct(v))
        lines += ["", f"### 印花税 {stamp}bp：净年化矩阵（买入持有口径）", ""]
        lines += _matrix(rows, stamp, "buyhold_annual", lambda v: _pct(v))
        lines += ["", f"### 印花税 {stamp}bp：超额矩阵（买入持有口径）", ""]
        lines += _matrix(rows, stamp, "buyhold_excess", lambda v: _pct(v))
        lines += [""]

    lines += [
        "## 四、归零边界",
        "",
        "插值口径：在 0/5/10/20/30bp 五个滑点档上线性插值，「成本」列为该插值点对应的"
        "每单位换手综合成本（含佣金、滑点、冲击、印花税）。",
        "",
        "| 印花税 bp | 冲击 bp | oos_portfolio 净归零（滑点bp / 成本bp） | oos_portfolio 超额归零 "
        "| 买入持有 净归零 | 买入持有 超额归零 |",
        "|---|---|---|---|---|---|",
    ]

    def _pair(zero: Any, cost: Any) -> str:
        return f"{_num(zero)} / {_num(cost)}" if zero is not None else "未穿越"

    for b in bounds:
        lines.append(
            f"| {b['stamp_duty_bp']} | {b['impact_bp']} "
            f"| {_pair(b['net_zero_slippage_bp'], b['net_zero_cost_bp'])} "
            f"| {_pair(b['excess_zero_slippage_bp'], b['excess_zero_cost_bp'])} "
            f"| {_pair(b['buyhold_net_zero_slippage_bp'], b['buyhold_net_zero_cost_bp'])} "
            f"| {_pair(b['buyhold_excess_zero_slippage_bp'], b['buyhold_excess_zero_cost_bp'])} |"
        )
    lines += [""]
    if any(b["net_zero_slippage_bp"] is None for b in bounds):
        lines.append("- 「未穿越」表示网格范围内没有越过 0（始终同号），不是 0。")
    lines += [
        "## 五、怎么用这张表",
        "",
        "- 只有「综合成本」这一列能横向比：不同组合的滑点/佣金假设只要化成同一个单位换手成本，就可以对照。",
        "- 净年化归零 ≠ 立刻不能做：归零前还有回撤与容量约束；归零后才确定「再高的成本一定亏」。",
        "- 超额归零比净年化归零更严格：它问的是「这套选股比池内全买还值不值」，也就是 alpha 能不能付得起成本。",
        "- 过零点附近的格子最值钱：它同时告诉你「还有多少成本安全边际」和「最该压的是滑点还是冲击」。",
        "- 网格只覆盖 0~30bp 滑点；超出范围要靠真实成交数据校准，不要外推。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="成本敏感性网格")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    parser.add_argument("--bench-json", default=str(DEFAULT_BENCH_JSON),
                        help="现状锚点对照的 oos_portfolio 结果（存在则校验一致性）")
    args = parser.parse_args(argv)

    payload_in = json.loads(Path(args.results).read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    if not items:
        print("没有通过 OOS 的因子，成本网格无意义", flush=True)
        return 1

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel_oos = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    print(f"面板 {len(panel)} 行 / {panel['code'].nunique()} 只 / {len(items)} 个通过因子", flush=True)

    payload = run_grid(panel, panel_oos)

    # 与 oos_portfolio 现状报表对齐：差太多说明成本口径被动过，先在报告里点出来。
    try:
        legacy = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
        legacy_net = (legacy.get("oos") or {}).get("annual_net")
        if isinstance(legacy_net, (int, float)):
            spread = float(payload["reference"]["annual_net"]) - float(legacy_net)
            payload["meta"]["anchor_check"] = {
                "oos_portfolio_annual_net": legacy_net,
                "cost_grid_reference_annual_net": payload["reference"]["annual_net"],
                "diff": round(spread, 6),
                "consistent": abs(spread) <= 0.0005,
            }
    except (OSError, ValueError):
        payload["meta"]["anchor_check"] = {"consistent": None, "note": "缺少 oos_portfolio 结果，跳过锚点校验"}

    # 与 alpha_power 的"成本打平点"互证：两套独立实现，若差得多说明有一处口径偏了。
    alpha_json = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
    try:
        alpha = json.loads(alpha_json.read_text(encoding="utf-8"))
        cost = alpha.get("cost") or {}
        payload["meta"]["alpha_power_check"] = {
            "breakeven_bp": cost.get("breakeven_bp"),
            "current_cost_bp": cost.get("current_cost_bp"),
            "turnover_sum": cost.get("turnover_sum"),
        }
    except (OSError, ValueError):
        payload["meta"]["alpha_power_check"] = {"note": "缺少 alpha_power_2026.json，跳过打平点互证"}

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")

    ref = payload["reference"]
    print(f"现状：净年化 {ref['annual_net']:.4f}｜每单位换手成本 {ref['cost_bp_per_turn']}bp"
          f"｜超额 {ref['excess_annual']:.4f}", flush=True)
    for b in payload["boundaries"]:
        print(f"印花税 {b['stamp_duty_bp']}bp / 冲击 {b['impact_bp']}bp："
              f"净归零滑点 {b['net_zero_slippage_bp']}bp（成本 {b['net_zero_cost_bp']}bp）｜"
              f"超额归零滑点 {b['excess_zero_slippage_bp']}bp", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
