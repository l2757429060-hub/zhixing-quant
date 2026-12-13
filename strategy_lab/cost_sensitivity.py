"""strategy_lab/cost_sensitivity.py — 交易成本敏感性：单边 5/10/20/30bp 四档（q-407）。

问题：现有报告里的成本都是「点估计」——13.615bp 现状、16bp alpha_power 假设、
27.2bp 旧口径，但没人量过「超额对成本的斜率」和「超额归零的临界成本」。
本脚本在**同一份名单、同一套调仓日、同一份池内等权基准**上只变单边成本，
把「成本每加 1bp 吃掉多少年化超额」和「加到哪里超额归零」算成一条可复算的曲线。

口径（与生产同源，不另立一套）：
- 名单/调仓日：与 `alpha_power` / `hold_band` / `weight_scheme_ab` 同一套——
  合成分 top30、月度首个交易日调仓，五年窗 2021-12-01~2026-12-04；
- 成本函数：`unit_cost × Σ|Δw|`（每腿各收一次，所以档位值即**单边**费率），
  与 `weight_scheme_ab.nav_with_weights` 逐位同源，不新写净值引擎；
- 基准：同成本的池内等权买入持有（`rebalance_freq.bench_at`），四档各自配自己的基准；
- 换手与成本无关（权重分数不随总资产缩放），所以四档的 Σ|Δw| 必须逐档相同，
  脚本里当断言跑，不同就是实现跑偏。

守门（任一不过 → 不出结论）：
1. 参照窗（2025-07-01~2026-12-04）13.615bp 必须复现 `alpha_power` 落盘
   （换手 33.4192、净超额 +3.27%、t=0.309）；
2. 五年窗 16bp 等权档必须与官方 `quarterly_permutation_test.nav_from_picks` 逐位相同。

临界成本：对「净年化超额 = 0」做二分（每次重新跑一遍完整净值，不用线性外推），
容差 0.01bp；区间端点不换号则返回 None 并写明「四档内未见归零」。

口径：样本内工程检验，不是收益预测；`promotion_allowed=false`；不碰 `strategy/`。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\cost_sensitivity.py
    .venv\\Scripts\\python.exe strategy_lab\\cost_sensitivity.py --costs 5,10,20,30
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import quarterly_permutation_test as qp  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402
from strategy_lab import weight_scheme_ab as ws  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_sensitivity_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "cost_sensitivity_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

COSTS_BP: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0)   # 单边费率，四档
PROD_COST_BP = 13.615                                   # 现状参照（只做锚点，不进四档）
WINDOW = ws.WINDOW                                      # 五年窗
TOP_N = ws.TOP_N
PERIOD = ws.PERIOD
WARMUP_DAYS = ws.WARMUP_DAYS
CRIT_LO, CRIT_HI = 0.0, 200.0                           # 临界成本搜索区间（bp）
CRIT_TOL = 0.01                                         # 0.01bp
TURN_PARITY_TOL = 1e-9                                  # 四档换手必须逐位相同
MAX_BISECT = 80

TIER_CN = {5.0: "0.05%", 10.0: "0.10%", 20.0: "0.20%", 30.0: "0.30%"}


# ---------------------------------------------------------------- 成本代数（纯函数）
def cost_drag_fraction(cost_bp: float, turnover_sum: float) -> float:
    """成本拖累占净值的比例（未复合）：``单边费率 × Σ|Δw|``。

    与净值引擎里的 ``total *= (1 - unit_cost * turn)`` 同口径；
    逐期复合的差异由重跑净值兜住，这里只用于拆解与线性对照。
    """
    return float(cost_bp) / 1e4 * float(turnover_sum)


def cost_share_of_gross(gross_alpha: float | None, cost_bp: float,
                        turnover_per_year: float) -> float | None:
    """年化成本拖累占年化毛超额的比例；毛超额 ≤0 时无意义，返回 None。

    注意口径：``gross_alpha`` 是**年化**超额，``turnover_per_year`` 必须是**年化**换手，
    拿五年累计换手去比会把比例放大到假的天文数字（本脚本第一版就踩过这个坑）。
    """
    if gross_alpha is None or not math.isfinite(float(gross_alpha)) or float(gross_alpha) <= 0:
        return None
    return cost_drag_fraction(cost_bp, turnover_per_year) / float(gross_alpha)


def linear_breakeven_bp(gross_alpha: float | None, turnover_per_year: float) -> float | None:
    """线性外推的归零成本：年化毛超额 / 年化换手（bp）。真值由二分真净值给出，这个只做对照。"""
    if gross_alpha is None or not math.isfinite(float(gross_alpha)):
        return None
    if float(turnover_per_year) <= 0 or float(gross_alpha) <= 0:
        return None
    return float(gross_alpha) / float(turnover_per_year) * 1e4


def marginal_decay(row_lo: Mapping[str, Any], row_hi: Mapping[str, Any]) -> float | None:
    """相邻两档之间「每加 1bp 净超额掉多少」（小数点/年化，负值=变差）。"""
    a_lo = row_lo.get("alpha_annual")
    a_hi = row_hi.get("alpha_annual")
    c_lo = row_lo.get("cost_bp")
    c_hi = row_hi.get("cost_bp")
    if None in (a_lo, a_hi, c_lo, c_hi):
        return None
    if float(c_hi) == float(c_lo):
        return None
    return (float(a_hi) - float(a_lo)) / (float(c_hi) - float(c_lo))


def solve_zero_crossing(alpha_of_cost: Callable[[float], float | None],
                        lo: float = CRIT_LO, hi: float = CRIT_HI,
                        tol: float = CRIT_TOL, max_iter: int = MAX_BISECT) -> dict[str, Any]:
    """净超额对成本的零点二分。

    ``alpha_of_cost`` 返回对应成本下的净年化超额；端点缺失/不换号 → ``value=None``
    （四档内没归零，或毛超额本来就不是正的，两种情况必须分开报）。
    """
    f_lo, f_hi = alpha_of_cost(lo), alpha_of_cost(hi)
    if f_lo is None or f_hi is None:
        return {"value": None, "reason": "端点缺失", "lo": lo, "hi": hi,
                "f_lo": f_lo, "f_hi": f_hi, "iterations": 0}
    f_lo, f_hi = float(f_lo), float(f_hi)
    if f_lo <= 0:
        return {"value": None, "reason": "起点毛超额已不为正", "lo": lo, "hi": hi,
                "f_lo": f_lo, "f_hi": f_hi, "iterations": 0}
    if f_hi > 0:
        return {"value": None, "reason": "区间上端仍未归零", "lo": lo, "hi": hi,
                "f_lo": f_lo, "f_hi": f_hi, "iterations": 0}
    a, b = float(lo), float(hi)
    it = 0
    while b - a > tol and it < max_iter:
        m = 0.5 * (a + b)
        f_m = alpha_of_cost(m)
        if f_m is None:
            return {"value": None, "reason": "二分中途缺值", "lo": lo, "hi": hi,
                    "f_lo": f_lo, "f_hi": f_hi, "iterations": it}
        it += 1
        if float(f_m) > 0:
            a = m
        else:
            b = m
    return {"value": round(0.5 * (a + b), 2), "reason": "ok", "lo": lo, "hi": hi,
            "f_lo": f_lo, "f_hi": f_hi, "iterations": it}


# ---------------------------------------------------------------- 窗口 / 单档净值
def load_window(data_dir: str, start: str = WINDOW[0], end: str = WINDOW[1],
                top_n: int = TOP_N) -> dict[str, Any]:
    """五年窗：名单、调仓日、价格矩阵与基准面板一次备好，四档复用同一份 picks。"""
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(start) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(end))].copy()
    payload_in = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])

    win = ws.main_window(raw, items, start, end, top_n)
    mkt, nav_start = win["mkt"], win["nav_start"]
    indices = ws.rebalance_indices(mkt, nav_start)
    picks = ws.picks_by_rebalance(mkt, indices, top_n)
    # 等权 —— 只改成本这一根轴，权重构造保持基线
    weights = {d: ws.equal_weights(p) for d, p in picks.items()}
    return {"raw": raw, "items": items, "mkt": mkt, "nav_start": nav_start,
            "picks": picks, "weights": weights, "panel_inside": win["panel_inside"],
            "n_codes": win["n_codes"], "coverage": qw.window_coverage(raw, codes, start, end)}


def bench_at(win: Mapping[str, Any], cost_bp: float) -> list[float]:
    """同成本档的池内等权买入持有基准。"""
    return rf.bench_at(win["panel_inside"], win["n_codes"], float(cost_bp))


def run_cost(win: Mapping[str, Any], cost_bp: float) -> dict[str, Any]:
    """跑单档：净值 → 超额/换手/成本拖累/占毛超额比。"""
    mkt, nav_start = win["mkt"], win["nav_start"]
    run = ws.nav_with_weights(mkt, win["weights"], win["picks"], float(cost_bp) / 1e4, nav_start)
    stats = ws.evaluate(run["curve"], bench_at(win, cost_bp), mkt.dates[nav_start:],
                        run["turns"], run["name_turns"], run["reweight_turns"], float(cost_bp))
    stats["cost_drag_pct"] = None      # run() 用毛净值回填
    stats["cost_share_of_gross"] = None
    stats["turns_ok"] = None
    return stats


def run_gross(win: Mapping[str, Any]) -> dict[str, Any]:
    """零成本净值（毛口径），用来算成本拖累与成本占超额比。"""
    return ws.nav_with_weights(win["mkt"], win["weights"], win["picks"], 0.0, win["nav_start"])


def run_curve(win: Mapping[str, Any], cost_bp: float) -> Sequence[float]:
    """只要净值曲线（成本拖累用，避开重复算统计量）。"""
    return ws.nav_with_weights(win["mkt"], win["weights"], win["picks"],
                               float(cost_bp) / 1e4, win["nav_start"])["curve"]


def turnover_of(win: Mapping[str, Any]) -> dict[str, Any]:
    """零成本跑一遍拿 Σ|Δw|（换手与成本无关，四档必须共用同一份）。"""
    run = run_gross(win)
    return {"turnover_sum": round(float(sum(run["turns"])), 4),
            "name_turnover_sum": round(float(sum(run["name_turns"])), 4),
            "reweight_turnover_sum": round(float(sum(run["reweight_turns"])), 4),
            "turns": [float(t) for t in run["turns"]]}


# ---------------------------------------------------------------- 主流程
def run(data_dir: str, costs: Sequence[float] = COSTS_BP,
        with_gates: bool = True) -> dict[str, Any]:
    win = load_window(data_dir)
    mkt, nav_start, picks = win["mkt"], win["nav_start"], win["picks"]

    gates: dict[str, Any] = {}
    if with_gates:
        gates["reference"] = ws.gate_reference(win["raw"], win["items"])
        gates["parity"] = ws.gate_parity(mkt, picks, nav_start)
        gates["passed"] = bool(gates["reference"]["passed"] and gates["parity"]["ok"])

    turn = turnover_of(win)
    dates_window = mkt.dates[nav_start:]
    years = max((pd.Timestamp(dates_window[-1]) - pd.Timestamp(dates_window[0])).days / 365.25, 1e-9)
    turn_per_year = turn["turnover_sum"] / years
    rows: dict[str, Any] = {}
    for cost in costs:
        stats = run_cost(win, cost)
        assert abs(float(stats["turnover_sum"]) - turn["turnover_sum"]) <= TURN_PARITY_TOL, (
            f"换手随成本变化：{stats['turnover_sum']} vs {turn['turnover_sum']}（实现跑偏）")
        stats["turns_ok"] = True
        rows[_key(cost)] = stats

    gross = run_gross(win)
    gross_curve = np.asarray(gross["curve"], dtype=float)
    gross_stats, _ = hb.alpha_of(gross["curve"], bench_at(win, 0.0), dates_window)
    gross_alpha = gross_stats.get("alpha_annual")
    gross_metrics = ws.cc.nav_metrics(gross["curve"])
    gross_row = {"cost_bp": 0.0, "alpha_annual": gross_alpha,
                 "t_stat": gross_stats.get("t_stat"),
                 "annualized_return": qp.annualized(gross["curve"], dates_window),
                 "max_dd": gross_metrics.get("max_dd"),
                 "sharpe": gross_metrics.get("sharpe"),
                 "turnover_sum": turn["turnover_sum"], "cost_drag_pct": 0.0,
                 "cost_share_of_gross": 0.0}
    for key, stats in rows.items():
        curve = np.asarray(run_curve(win, float(stats["cost_bp"])), dtype=float)
        n = min(curve.size, gross_curve.size)
        drag = 1.0 - float(curve[n - 1]) / max(float(gross_curve[n - 1]), 1e-12)
        stats["cost_drag_pct"] = round(drag, 6)
        stats["cost_share_of_gross"] = _round(
            cost_share_of_gross(gross_alpha, float(stats["cost_bp"]), turn_per_year))

    # 现状锚点（13.615bp，不进四档）：看真实费率落在曲线哪一段
    anchor = run_cost(win, PROD_COST_BP)
    anchor_curve = np.asarray(run_curve(win, PROD_COST_BP), dtype=float)
    n = min(anchor_curve.size, gross_curve.size)
    anchor["cost_drag_pct"] = round(
        1.0 - float(anchor_curve[n - 1]) / max(float(gross_curve[n - 1]), 1e-12), 6)
    anchor["cost_share_of_gross"] = _round(
        cost_share_of_gross(gross_alpha, PROD_COST_BP, turn_per_year))

    def alpha_at(cost_bp: float) -> float | None:
        stats = run_cost(win, cost_bp)
        return stats.get("alpha_annual")

    crit = solve_zero_crossing(alpha_at)
    crit["linear_estimate_bp"] = _round(linear_breakeven_bp(gross_alpha, turn_per_year), 2)

    decay = []
    order = sorted(rows, key=lambda k: float(rows[k]["cost_bp"]))
    chain = [gross_row] + [rows[k] for k in order]
    for prev, cur in zip(chain, chain[1:]):
        decay.append({"from_bp": prev["cost_bp"], "to_bp": cur["cost_bp"],
                      "per_bp": _round(marginal_decay(prev, cur)),
                      "alpha_delta": _round((cur["alpha_annual"] or 0.0) - (prev["alpha_annual"] or 0.0))})

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(WINDOW),
            "ref_window": list(ws.REF_WINDOW),
            "universe_n": int(ov.UNIVERSE_N),
            "n_codes": win["n_codes"],
            "top_n": TOP_N, "period": PERIOD,
            "rebalances": len(picks),
            "costs_bp": [float(c) for c in costs],
            "prod_cost_bp": PROD_COST_BP,
            "years": round(years, 4),
            "turnover_per_year": round(turn_per_year, 4),
            "cost_convention": "unit_cost × Σ|Δw|，档位值即单边费率",
            "promotion_allowed": False,
        },
        "gates": gates,
        "coverage": {k: v for k, v in win["coverage"].items() if k != "thin_codes"},
        "coverage_thin_n": len(win["coverage"]["thin_codes"]),
        "turnover": {k: v for k, v in turn.items() if k != "turns"},
        "gross": gross_row,
        "anchor_prod_cost": anchor,
        "rows": rows,
        "decay": decay,
        "critical_cost": crit,
        "verdict": verdict(gross_row, rows, crit, anchor),
    }


def verdict(gross: Mapping[str, Any], rows: Mapping[str, Any],
            crit: Mapping[str, Any], anchor: Mapping[str, Any]) -> dict[str, Any]:
    """事先写死判据：只报「四档里超额还剩多少 / 在哪归零 / 现状费率吃掉几成」，
    任何结论都不写成可盈利，也不改生产参数。"""
    order = sorted(rows.values(), key=lambda r: float(r["cost_bp"]))
    low, high = order[0], order[-1]
    zero = crit.get("value")
    cur = float(anchor.get("alpha_annual") or 0.0)
    parts = [
        f"毛超额 {float(gross.get('alpha_annual') or 0.0) * 100:+.2f}%，"
        f"单边 {low['cost_bp']:g}bp 时 {float(low['alpha_annual'] or 0.0) * 100:+.2f}%，"
        f"单边 {high['cost_bp']:g}bp 时 {float(high['alpha_annual'] or 0.0) * 100:+.2f}%"
    ]
    if zero is not None:
        parts.append(f"超额归零的临界单边成本约 {zero:g}bp"
                     f"（线性外推 {crit.get('linear_estimate_bp')}bp，差 <5% 说明成本项近乎线性）")
    else:
        parts.append(f"四档内未见归零（{crit.get('reason')}）")
    if anchor.get("cost_bp"):
        parts.append(f"现状 13.615bp 落在 {cur * 100:+.2f}%，"
                     f"成本吃掉毛超额 {float(anchor.get('cost_share_of_gross') or 0.0) * 100:.1f}%")
    return {"code": "cost_sensitivity_only", "text": "；".join(parts) + "。"}


def _key(cost: float) -> str:
    return f"{float(cost):g}"


def _round(v: Any, digits: int = 6) -> Any:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return round(float(v), digits)


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v):.{digits}f}"


def _pct_abs(v: Any, digits: int = 2) -> str:
    """损耗类指标只报幅度，不带正号（带 + 会读成收益）。"""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:.{digits}f}%"

def render(payload: Mapping[str, Any]) -> str:
    meta = payload["meta"]
    gates = payload.get("gates") or {}
    rows = [payload["gross"]] + sorted(payload["rows"].values(), key=lambda r: float(r["cost_bp"]))
    anchor = payload["anchor_prod_cost"]
    crit = payload["critical_cost"]
    lines: list[str] = []
    lines.append("# 交易成本敏感性：单边 5/10/20/30bp（q-407）")
    lines.append("")
    lines.append(f"生成 {meta['generated_at']}｜窗口 {meta['window'][0]}~{meta['window'][1]}"
                 f"（{meta['years']:.2f} 年）｜{meta['n_codes']} 只可交易池｜top{meta['top_n']}"
                 f"｜月度调仓 {meta['rebalances']} 次｜年化换手 {meta['turnover_per_year']:.2f}"
                 f"｜成本口径：{meta['cost_convention']}")
    lines.append("")
    lines.append("## 一句话")
    lines.append("")
    lines.append(payload["verdict"]["text"])
    lines.append("")
    if gates:
        gr, gp = gates.get("reference", {}), gates.get("parity", {})
        lines.append("## 守门")
        lines.append("")
        lines.append(f"- 参照窗复现 `alpha_power` 落盘：换手 {_num(gr.get('got', {}).get('turnover'), 4)}"
                     f"（期望 33.4192）、16bp 净超额 {_pct(gr.get('got', {}).get('alpha_16'), 4)}"
                     f"（期望 +3.2696%）、t {_num(gr.get('got', {}).get('t_16'), 3)}（期望 0.309）"
                     f" → {'PASS' if gr.get('passed') else 'FAIL'}")
        lines.append(f"- 五年窗 16bp 等权 vs 官方 `nav_from_picks`：净值最大绝对差 "
                     f"{gp.get('curve_max_abs_diff'):.2e}、逐日换手最大差 "
                     f"{gp.get('turnover_max_abs_diff'):.2e} → {'PASS' if gp.get('ok') else 'FAIL'}")
        lines.append("")
    lines.append("## 四档曲线")
    lines.append("")
    lines.append("| 单边成本 | 年化 | 净超额 | t | Σ换手 | 五年累计拖累 | 占毛超额 | 最大回撤 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        label = "0（毛）" if float(r["cost_bp"]) == 0.0 else f"{r['cost_bp']:g}bp"
        share = r.get("cost_share_of_gross")
        share_txt = "—" if share is None else f"{float(share) * 100:.1f}%"
        lines.append(f"| {label} | {_pct(r.get('annualized_return'))} | {_pct(r.get('alpha_annual'))}"
                     f" | {_num(r.get('t_stat'), 3)} | {_num(r.get('turnover_sum'), 2)}"
                     f" | {_pct_abs(r.get('cost_drag_pct'))} | {share_txt}"
                     f" | {_pct(r.get('max_dd'))} |")
    lines.append("")
    lines.append("## 超额衰减（每加 1bp 吃掉多少年化）")
    lines.append("")
    lines.append("| 区间 | Δ净超额 | 每 bp |")
    lines.append("|---|---|---|")
    for d in payload["decay"]:
        lines.append(f"| {d['from_bp']:g} → {d['to_bp']:g}bp | {_pct(d['alpha_delta'])} "
                     f"| {_pct(d['per_bp'], 4)}/bp |")
    lines.append("")
    lines.append("## 临界成本（净超额归零）")
    lines.append("")
    lines.append(f"- 二分（每次重跑完整净值，容差 {CRIT_TOL:g}bp）："
                 f"**{crit.get('value') if crit.get('value') is not None else '未归零'}**"
                 + ("bp" if crit.get("value") is not None else f"（{crit.get('reason')}）"))
    lines.append(f"- 线性对照 年化毛超额/年化换手：{_num(crit.get('linear_estimate_bp'), 2)}bp")
    lines.append(f"- 现状锚点 13.615bp：净超额 {_pct(anchor.get('alpha_annual'))}，"
                 f"成本吃掉年化毛超额 {float(anchor.get('cost_share_of_gross') or 0.0) * 100:.1f}%"
                 f"（五年累计净值损耗 {_pct_abs(anchor.get('cost_drag_pct'))}）")
    lines.append("")
    lines.append("## 读法 / 边界")
    lines.append("")
    lines.append("- 成本项近乎线性：四档的净超额差基本等于「Δ单边 × 年化换手」，"
                 "所以临界成本约等于年化毛超额除以年化换手；"
                 "非线性残差来自逐期复合，已在二分里跑真净值。")
    lines.append("- 这是**样本内**五年工程的成本压力测试，不是收益预测："
                 "13.615bp/16bp 是报告口径，不是真实成交费率；滑点、冲击成本、"
                 "涨跌停与停牌不可成交的情况都没进这条曲线。")
    lines.append("- 名单与调仓日全程固定（等权），只动成本一根轴；"
                 "换手恒定是断言，四档逐位相同。")
    lines.append("- `promotion_allowed=false`，不改生产参数、不碰 `strategy/`。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="交易成本敏感性（q-407）")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--costs", default=",".join(f"{c:g}" for c in COSTS_BP))
    ap_.add_argument("--out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    ap_.add_argument("--no-gates", action="store_true", help="跳过守门（调试用，不出结论）")
    args = ap_.parse_args(argv)
    costs = tuple(float(c) for c in args.costs.split(",") if c.strip())
    payload = run(args.data_dir, costs, with_gates=not args.no_gates)
    Path(args.out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                              default=str), encoding="utf-8")
    print(f"窗口 {WINDOW[0]}~{WINDOW[1]}｜调仓 {payload['meta']['rebalances']} 次"
          f"｜{payload['meta']['years']:.2f} 年｜毛超额 {_pct(payload['gross']['alpha_annual'])}"
          f"｜Σ换手 {payload['turnover']['turnover_sum']:.2f}"
          f"（年化 {payload['meta']['turnover_per_year']:.2f}）")
    for key, r in sorted(payload["rows"].items(), key=lambda kv: float(kv[1]["cost_bp"])):
        print(f"  单边 {r['cost_bp']:g}bp：净超额 {_pct(r['alpha_annual'])}"
              f"｜t {_num(r['t_stat'], 2)}｜五年累计拖累 {_pct_abs(r['cost_drag_pct'])}"
              f"｜占毛 {float(r['cost_share_of_gross'] or 0) * 100:.1f}%")
    crit = payload["critical_cost"]
    print(f"  现状 13.615bp：净超额 {_pct(payload['anchor_prod_cost']['alpha_annual'])}"
          f"｜占毛 {float(payload['anchor_prod_cost']['cost_share_of_gross'] or 0) * 100:.1f}%")
    print(f"  临界成本 {crit['value']}bp（线性 {crit['linear_estimate_bp']}bp，{crit['reason']}）")
    if payload.get("gates"):
        print(f"  守门 {'PASS' if payload['gates']['passed'] else 'FAIL'}")
    print(f"报告：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
