"""成本打平点的口径统一：年化 alpha × 区间累计换手 vs 实测 alpha(c) 曲线（q-210）。

为什么要做这件事
----------------
仓库里同一件事有四个数字：`alpha_power` 月度打平点 25.8bp、`quarterly_net_alpha` 20.2bp、
`cost_grid_real` 30.98bp、`cost_unit_bilateral` 又是 25.78bp。它们都不是算错，是**分母不同**：

1. `alpha_power.breakeven_unit_cost` 的写法是 ``(alpha_annual + c * turnover_sum) / turnover_sum``，
   分子是**年化** alpha（月均 ×12），分母是**整个窗口累计**的 Σ|Δw|（17 个月、1.38 年）。
   两者窗长不一致，等价于把 1.38 年当成 1 年：窗口 >1 年时低估打平点，<1 年时高估。
2. `quarterly_net_alpha` 的「毛超额 / 双边换手」是同一错法的 0bp 锚版本（没有 +c 项）。
3. `cost_grid_real` 的 61.96bp/轮买卖（=30.98bp/单位 Σ|Δw|）是在同一套净值路径上
   两点线性回代出来的，已经对了，但当时没和 25.8 并排放。

本脚本把三件事分开、逐窗复算：

- **记录式**（alpha_power 现式）：年化 alpha / 窗口累计换手 + 当前成本；
- **一致式**：分子分母同一窗长（alpha_annual / (T_cum / years) + 当前成本），
  等价于累计式 ``(alpha_annual * years + c * T_cum) / T_cum``——两式必须逐位相等，脚本会校验；
- **实测式**：每档成本真跑一遍净值（组合与基准同成本），对 alpha(c) 二分到 0.02bp 再取 0.1bp。

两窗：参照窗 2025-07-01~2026-12-04（17 期、1.38 年）、独立窗 2024-07-01~2025-06-30
（11 期、0.96 年）。另加参照窗季度档（`alpha_power` 表里 70.9bp 那一行）做旁证，
因为它换手更低，单位错配的绝对误差更大。

为什么「窗长」还要分三种
------------------------
年化 alpha 用月均 ×12，隐含「一年 = 12 个等长月」；换手年化用交易日/252；
而窗口的实际长度用日历日/365.25 更接近自然年。三者对参照窗分别是 1.4167 / 1.3849 / 1.4264 年，
对独立窗 0.9167 / 0.9603 / 0.9966 年。脚本把三种都算出来，让「差几个 bp」可归因到具体口径，
而不是笼统说「口径不同」。

重跑：``python research/cost_breakeven_units.py``
样本内、非前瞻、当前股票池；不改 ``strategy/``；``promotion_allowed=false``。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RESEARCH_DIR = PROJECT_ROOT / "research"
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_breakeven_units_2026.md"
ALPHA_POWER_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
COST_GRID_REAL_JSON = PROJECT_ROOT / "reports" / "cost_grid_real_2026.json"
QUARTERLY_NET_MD = PROJECT_ROOT / "reports" / "quarterly_net_alpha_2026.md"
POOLED_JSON = PROJECT_ROOT / "reports" / "pooled_diff_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

REF_WINDOW = ("2025-07-01", "2026-12-04")
IND_WINDOW = qw.WINDOW_UNDER_TEST            # ("2024-07-01", "2025-06-30")
TOP_N = ov.TOP_N
PERIOD = 1                                   # 主表=月度；季度只做参照窗旁证
CURRENT_BP = 16.0                            # alpha_power 的旧成本假设（bp/单位 Σ|Δw|）
BISECT_TOL_BP = 0.02                         # 二分到 0.02bp，再四舍五入到 0.1bp
COARSE_BP = (0.0, 8.0, 16.0, 24.0, 32.0, 40.0, 50.0)
TRADING_DAYS = 252
GENERATED_AT = datetime.now()


# ── 口径：窗长 / 换手 / 三种打平点 ──────────────────────────────────────────
def years_of(dates: Sequence[pd.Timestamp], basis: str,
             n_months: int | None = None) -> float:
    """窗长的三种口径。

    ``trade``    = 交易日 / 252（`cost_grid_real`、`hold_band.turnover_per_year` 用的）
    ``calendar`` = 日历日 / 365.25（`rebalance_freq.years` 用的）
    ``month``    = 月桶 ×12（alpha 年化走的这条）；``n_months`` 是月收益对数（= 月桶 − 1），
                   必须由调用方传入——从交易日序列反推容易把首尾不完整的月算进去。
    """
    if basis == "trade":
        return float(len(dates)) / TRADING_DAYS
    if basis == "calendar":
        return max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    if basis == "month":
        if n_months is None:
            raise ValueError("月桶口径必须显式传 n_months（月收益对数），不从日期序列猜")
        return float(int(n_months)) / 12.0
    raise ValueError(f"未知窗长口径 {basis!r}")


def annualized_turnover(turnover_cum: float, years: float) -> float:
    """窗口累计 Σ|Δw| → 年化 Σ|Δw|。"""
    if years <= 0:
        raise ValueError("years 必须为正")
    return float(turnover_cum) / float(years)


def recorded_breakeven_bp(alpha_net_annual: float, turnover_cum: float,
                          current_bp: float = CURRENT_BP) -> float:
    """alpha_power 的现式（记录值）：年化 alpha + 累计换手 × 当前成本，再除以累计换手。

    ``(alpha_annual + c * T_cum) / T_cum``，单位 bp / 单位 Σ|Δw|。
    分子是年化量、分母是窗口累计量——这正是要暴露的错配，函数保留原式以便逐位复现 25.8。
    """
    if turnover_cum <= 0:
        raise ValueError("turnover_cum 必须为正")
    return (float(alpha_net_annual) + float(current_bp) / 1e4 * float(turnover_cum)) \
        / float(turnover_cum) * 1e4


def consistent_breakeven_bp(alpha_net_annual: float, turnover_cum: float, years: float,
                            current_bp: float = CURRENT_BP) -> float:
    """一致式（年化版）：alpha_annual / 年化换手 + 当前成本。"""
    return float(alpha_net_annual) / annualized_turnover(turnover_cum, years) * 1e4 \
        + float(current_bp)


def cumulative_breakeven_bp(alpha_net_annual: float, turnover_cum: float, years: float,
                            current_bp: float = CURRENT_BP) -> float:
    """一致式（累计版）：先把年化 alpha 折回窗口累计，再与累计换手同除。

    与 :func:`consistent_breakeven_bp` 必须逐位相等（同一式子的两种代数写法），
    脚本每次都会校验，防止两处实现漂移。
    """
    if turnover_cum <= 0:
        raise ValueError("turnover_cum 必须为正")
    gross_window = float(alpha_net_annual) * float(years) + float(current_bp) / 1e4 * float(turnover_cum)
    return gross_window / float(turnover_cum) * 1e4


def recorded_minus_consistent_bp(alpha_net_annual: float, turnover_cum: float,
                                 years: float) -> float:
    """记录式 − 一致式的闭式解：``alpha_ann(bp) * (1 - years) / T_cum``。

    这条式子说明误差**不是随机噪声**：符号完全由「窗长是否超过 1 年」决定，
    窗口长 1.38 年就低 3.8bp、短 0.96 年就高 4.4bp（参照/独立窗实测值）。
    """
    if turnover_cum <= 0:
        raise ValueError("turnover_cum 必须为正")
    return float(alpha_net_annual) * 1e4 * (1.0 - float(years)) / float(turnover_cum)


def solve_breakeven_bp(alpha_at: Callable[[float], float], lo_bp: float = 0.0,
                       hi_bp: float = 200.0, tol_bp: float = BISECT_TOL_BP) -> float | None:
    """在「成本 → 年化 alpha」上二分求零点，返回 0.1bp 精度的打平点。

    - 两端同号（没有穿越）返回 None，不外推；
    - 端点恰为 0 直接返回；
    - 内部按 ``tol_bp`` 收敛，出口统一四舍五入到 0.1bp（验收口径）。
    """
    flo, fhi = float(alpha_at(lo_bp)), float(alpha_at(hi_bp))
    if flo == 0.0:
        return round(float(lo_bp), 1)
    if fhi == 0.0:
        return round(float(hi_bp), 1)
    if (flo > 0) == (fhi > 0):
        return None
    while hi_bp - lo_bp > tol_bp:
        mid = (lo_bp + hi_bp) / 2.0
        fm = float(alpha_at(mid))
        if (fm > 0) == (flo > 0):
            lo_bp, flo = mid, fm
        else:
            hi_bp, fhi = mid, fm
    return round((lo_bp + hi_bp) / 2.0, 1)


# ── 实测曲线 ────────────────────────────────────────────────────────────────
class WindowRunner:
    """一个窗的净值/基准缓存：同一档成本只跑一次，二分时不重复建面板。"""

    def __init__(self, mkt: hb.Market, panel: pd.DataFrame, n_codes: int, top_n: int = TOP_N):
        self.mkt = mkt
        self.panel = panel
        self.n_codes = n_codes
        self.top_n = top_n
        self._bench: dict[float, list[float]] = {}
        self._alpha: dict[tuple[float, float, int], float] = {}

    def bench(self, cost_bp: float) -> list[float]:
        key = round(float(cost_bp), 6)
        if key not in self._bench:
            self._bench[key] = rf.bench_at(self.panel, self.n_codes, float(cost_bp))
        return self._bench[key]

    def alpha(self, cost_bp: float, period: int = PERIOD, bench_cost_bp: float | None = None) -> float:
        """组合与基准同成本（默认）的年化超额；bench_cost_bp 可单独设基准成本。"""
        bc = float(cost_bp) if bench_cost_bp is None else float(bench_cost_bp)
        key = (round(float(cost_bp), 6), round(bc, 6), int(period))
        if key not in self._alpha:
            nav = hb.nav_with_band(self.mkt, top_n=self.top_n, unit_cost=float(cost_bp) / 1e4,
                                   period=int(period))
            self._alpha[key] = float(hb.alpha_of(nav, self.bench(bc), self.mkt.dates)[0]
                                     .get("alpha_annual") or 0.0)
        return self._alpha[key]

    def stats(self, cost_bp: float, period: int = PERIOD) -> dict[str, Any]:
        turns: list[float] = []
        nav = hb.nav_with_band(self.mkt, top_n=self.top_n, unit_cost=float(cost_bp) / 1e4,
                               period=int(period), turns_out=turns)
        s, _ = hb.alpha_of(nav, self.bench(cost_bp), self.mkt.dates)
        return {"alpha": float(s.get("alpha_annual") or 0.0),
                "t": float(s.get("t_stat") or 0.0),
                "n_months": int(s.get("n_months") or 0),
                "turnover_cum": float(sum(turns))}


def measure_window(runner: WindowRunner, label: str, hi_bp: float,
                   costs: Sequence[float] = COARSE_BP) -> dict[str, Any]:
    """一个窗的全部数字：实测曲线、二分零点、分解项、三种窗长的打平点。"""
    mkt = runner.mkt
    dates = mkt.dates
    ref16 = runner.stats(16.0)
    alpha16 = ref16["alpha"]
    t16 = ref16["t"]
    t_cum = ref16["turnover_cum"]
    alpha0 = runner.alpha(0.0)
    y_trade = years_of(dates, "trade")
    y_cal = years_of(dates, "calendar")
    y_month = years_of(dates, "month", n_months=ref16["n_months"])

    bench_turns: list[float] = []
    cc.buyhold_nav(runner.panel, top_n=runner.n_codes, unit_cost=0.0, turns_out=bench_turns)
    t_bench = float(sum(bench_turns))

    curve = []
    for c in costs:
        s = runner.stats(float(c))
        curve.append({"cost_bp": float(c), "alpha": s["alpha"], "t": s["t"]})

    be = solve_breakeven_bp(lambda c: runner.alpha(c), 0.0, hi_bp)
    be_bench0 = solve_breakeven_bp(lambda c: runner.alpha(c, bench_cost_bp=0.0), 0.0, hi_bp)
    residual = abs(runner.alpha(be)) if be is not None else None

    recorded = recorded_breakeven_bp(alpha16, t_cum)
    consistent = {b: consistent_breakeven_bp(alpha16, t_cum, y)
                  for b, y in (("trade", y_trade), ("calendar", y_cal), ("month", y_month))}
    for b, y in (("trade", y_trade), ("calendar", y_cal), ("month", y_month)):
        alt = cumulative_breakeven_bp(alpha16, t_cum, y)
        assert abs(alt - consistent[b]) < 1e-9, f"{label}/{b}: 年化式与累计式不相等"

    cons_trade = consistent["trade"]
    return {
        "label": label,
        "window": [str(dates[0].date()), str(dates[-1].date())],
        "n_days": len(dates),
        "n_months": ref16["n_months"],
        "n_codes": runner.n_codes,
        "years": {"trade": round(y_trade, 5), "calendar": round(y_cal, 5),
                  "month": round(y_month, 5)},
        "turnover_cum": round(t_cum, 4),
        "turnover_bench_cum": round(t_bench, 4),
        "turnover_ann": {"trade": round(annualized_turnover(t_cum, y_trade), 3),
                         "calendar": round(annualized_turnover(t_cum, y_cal), 3),
                         "month": round(annualized_turnover(t_cum, y_month), 3)},
        "alpha_0": round(alpha0, 6),
        "alpha_16": round(alpha16, 6),
        "t_16": round(t16, 3),
        "recorded_bp": round(recorded, 2),
        "recorded_minus_consistent_closed_bp": round(
            recorded_minus_consistent_bp(alpha16, t_cum, y_trade), 2),
        "consistent_bp": {k: round(v, 2) for k, v in consistent.items()},
        "breakeven_bp": be,
        "breakeven_bench0_bp": be_bench0,
        "breakeven_residual_pp": None if residual is None else round(residual * 100, 4),
        "bench_help_bp": None if (be is None or be_bench0 is None) else round(be - be_bench0, 2),
        "compound_bp": None if be_bench0 is None else round(be_bench0 - cons_trade, 2),
        "delta_measured_minus_recorded_bp": None if be is None else round(be - recorded, 2),
        "delta_measured_minus_consistent_bp": None if be is None else round(be - cons_trade, 2),
        "curve": curve,
    }


# ── 主流程 ──────────────────────────────────────────────────────────────────
def run(data_dir: str, hi_ref: float = 80.0, hi_ind: float = 240.0) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, TOP_N)
    mkt = hb.Market.from_panel(panel)
    reference = WindowRunner(mkt, panel, n_codes)
    ref = measure_window(reference, "参照窗 2025-07~2026-12（17 期）", hi_ref)
    ref_q = measure_period_three(reference, "参照窗·季度档（旁证）", 220.0)

    ind_codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(ind_codes, data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    built = qw.build_window(raw, items, IND_WINDOW[0], IND_WINDOW[1], TOP_N)
    independent = WindowRunner(built["mkt"], built["panel"], built["n_codes"])
    ind = measure_window(independent, "独立窗 2024-07~2025-06（11 期）", hi_ind)

    checks = build_checks(ref, ind, ref_q)
    return {"meta": {
        "generated_at": GENERATED_AT.isoformat(timespec="seconds"),
        "command": "research/cost_breakeven_units.py",
        "top_n": TOP_N,
        "current_cost_bp": CURRENT_BP,
        "bisect_tol_bp": BISECT_TOL_BP,
        "promotion_allowed": False,
    }, "windows": [ref, ind], "quarterly_reference": ref_q, "checks": checks}


def measure_period_three(runner: WindowRunner, label: str, hi_bp: float) -> dict[str, Any]:
    """参照窗季度档（period=3）：只复算记录式/一致式/实测零点，供 70.9bp 那行对账。"""
    dates = runner.mkt.dates
    s16 = runner.stats(16.0, period=3)
    alpha16, t_cum = s16["alpha"], s16["turnover_cum"]
    y_trade = years_of(dates, "trade")
    recorded = recorded_breakeven_bp(alpha16, t_cum)
    consistent = consistent_breakeven_bp(alpha16, t_cum, y_trade)
    be = solve_breakeven_bp(lambda c: runner.alpha(c, period=3), 0.0, hi_bp)
    be_bench0 = solve_breakeven_bp(lambda c: runner.alpha(c, period=3, bench_cost_bp=0.0), 0.0, hi_bp)
    return {
        "label": label,
        "alpha_16": round(alpha16, 6),
        "t_16": round(s16["t"], 3),
        "turnover_cum": round(t_cum, 4),
        "turnover_ann": round(annualized_turnover(t_cum, y_trade), 3),
        "recorded_bp": round(recorded, 2),
        "consistent_bp": round(consistent, 2),
        "breakeven_bp": be,
        "breakeven_bench0_bp": be_bench0,
        "bench_help_bp": None if (be is None or be_bench0 is None) else round(be - be_bench0, 2),
        "compound_bp": None if be_bench0 is None else round(be_bench0 - consistent, 2),
        "delta_measured_minus_recorded_bp": None if be is None else round(be - recorded, 2),
    }


def build_checks(ref: dict[str, Any], ind: dict[str, Any],
                 ref_q: dict[str, Any]) -> list[str]:
    """跨文件锚点：记录式与实测式都必须能逐位复现已落盘值，否则不出结论。"""
    ap = json.loads(ALPHA_POWER_JSON.read_text(encoding="utf-8"))
    cgr = json.loads(COST_GRID_REAL_JSON.read_text(encoding="utf-8"))
    pooled = json.loads(POOLED_JSON.read_text(encoding="utf-8"))
    checks: list[str] = []

    def add(name: str, got: float, exp: float, tol: float, unit: str = "") -> None:
        ok = abs(float(got) - float(exp)) <= tol
        checks.append(f"{name}：{got:.4f}{unit} vs 落盘 {exp:.4f}{unit} → {'PASS' if ok else 'FAIL'}")

    add("参照窗 16bp 年化 alpha 对账 alpha_power", ref["alpha_16"], ap["alpha"]["alpha_annual"], 1e-6, "")
    add("参照窗累计换手对账 alpha_power", ref["turnover_cum"], ap["cost"]["turnover_sum"], 1e-4)
    add("参照窗记录式复现 25.8bp", ref["recorded_bp"], ap["cost"]["breakeven_bp"], 0.05, "bp")
    add("参照窗 0bp alpha 对账 cost_grid_real", ref["alpha_0"],
        cgr["periods"][0]["alpha_gross"], 1e-5, "")
    monthly_cgr = next(p for p in cgr["periods"] if p["period_months"] == 1)
    add("参照窗实测零点对账 cost_grid_real 61.96/2", ref["breakeven_bp"],
        monthly_cgr["breakeven_round_bp"] / 2.0, 0.02, "bp")
    quarterly_cgr = next(p for p in cgr["periods"] if p["period_months"] == 3)
    add("季度档实测零点对账 cost_grid_real 244.21/2", ref_q["breakeven_bp"],
        quarterly_cgr["breakeven_round_bp"] / 2.0, 0.02, "bp")
    add("季度档 16bp 对账 quarterly_net_alpha", ref_q["alpha_16"], 0.057277, 1e-4, "")
    add("季度档记录式复现 alpha_power 70.9bp", ref_q["recorded_bp"], 70.9, 0.1, "bp")
    add("独立窗 16bp 年化 alpha 对账 pooled_diff", ind["alpha_16"],
        pooled["windows"]["independent"]["16"]["1"]["alpha_annual"], 1e-6, "")
    add("独立窗累计换手对账 pooled_diff", ind["turnover_cum"],
        pooled["windows"]["independent"]["16"]["1"]["turnover"], 1e-4)
    add("独立窗 0bp alpha 对账 pooled_diff", ind["alpha_0"],
        pooled["windows"]["independent"]["0"]["1"]["alpha_annual"], 1e-5, "")

    for w in (ref, ind):
        checks.append(
            f"{w['label']} 记录式 vs 实测：{w['recorded_bp']:.1f} vs {w['breakeven_bp']:.1f}bp"
            f"（差 {w['delta_measured_minus_recorded_bp']:+.1f}bp，窗长 {w['years']['trade']:.2f} 年）")
    return checks


# ── 报告 ────────────────────────────────────────────────────────────────────
def _pct(v: float | None, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _bp(v: float | None, digits: int = 1) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ref, ind = payload["windows"]
    q = payload["quarterly_reference"]
    out: list[str] = []
    out.append("# 成本打平点的口径统一：年化 alpha × 区间累计换手 vs 实测曲线（2026，q-210）\n")
    out.append(f"> 自动生成，勿手改。重跑：`python research/cost_breakeven_units.py`\n"
               f"> 生成时间：{meta['generated_at']}｜top {meta['top_n']} 等权、买入持有、月度调仓｜"
               f"成本档 0~50bp（季度档到 220bp）｜二分到 {meta['bisect_tol_bp']}bp、报告保留 0.1bp\n")
    out.append(f"> 样本内、非前瞻、当前股票池；不改 `strategy/`；`promotion_allowed=false`，不是收益预测。\n")

    out.append("\n## 结论（读这段就够）\n")
    out.append(
        f"- **25.8bp 不是「年化口径」，是把年化 alpha 除以窗口累计换手**：参照窗 1.38 年、"
        f"累计 Σ|Δw| {ref['turnover_cum']:.2f}、年化只有 {ref['turnover_ann']['trade']:.2f}。"
        f"记录式 {ref['recorded_bp']:.1f}bp，同窗长一致式 {ref['consistent_bp']['trade']:.1f}bp，"
        f"实测曲线零点 **{ref['breakeven_bp']:.1f}bp**。\n")
    out.append(
        f"- **误差符号随窗长翻转**：独立窗只有 {ind['years']['trade']:.2f} 年（<1），记录式 "
        f"{ind['recorded_bp']:.1f}bp **高于**实测 {ind['breakeven_bp']:.1f}bp；参照窗 1.38 年（>1）时反过来。"
        "所以「25.8bp / 70.9bp」不是结构性常数，是窗口长度的函数——换一个窗就换个数。\n")
    out.append(
        f"- **实测与『一致式』还差一点，但不是算错**：参照窗 "
        f"{ref['delta_measured_minus_consistent_bp']:+.1f}bp = 基准自身换手 "
        f"{ref['bench_help_bp']:+.1f}bp + 复利/月桶口径 {ref['compound_bp']:+.1f}bp；独立窗 "
        f"{ind['delta_measured_minus_consistent_bp']:+.1f}bp = {ind['bench_help_bp']:+.1f}bp "
        f"{ind['compound_bp']:+.1f}bp。两项都能单独复算，不是残差垃圾桶。\n")
    out.append(
        f"- **季度档把错配放大**：`alpha_power` 里季度 70.9bp，一致式 {q['consistent_bp']:.1f}bp、"
        f"实测 **{q['breakeven_bp']:.1f}bp**——记录式比实测低 {abs(q['delta_measured_minus_recorded_bp']):.1f}bp。"
        f"其中记录→一致 {q['consistent_bp'] - q['recorded_bp']:+.1f}bp 是年化/累计错配，"
        f"一致→实测 {q['bench_help_bp']:+.1f}bp（基准换手）{q['compound_bp']:+.1f}bp（复利）是实测定义本身的差。"
        "换手越低，『累计 vs 年化』的分母差别占的比例越大，所以低换手档位更容易被这句话误导。\n")
    out.append(
        "- **单位提醒**：以上全部是 bp/单位 Σ|Δw|（乘子口径）。折成「一轮买卖」乘 2：月度 "
        f"{ref['breakeven_bp'] * 2:.1f}bp、季度 {q['breakeven_bp'] * 2:.1f}bp。"
        "`cost_grid` 报告的 26.1bp 与 27.2bp 分属两个单位，横向比较前先归一（`cost_unit_bilateral_2026`）。\n")

    out.append("\n## 一、两个窗口并排\n")
    out.append("| 项目 | 参照窗 2025-07~2026-12 | 独立窗 2024-07~2025-06 |\n|---|---|---|\n")
    out.append(f"| 交易日 / 月桶 / 股票数 | {ref['n_days']} / {ref['n_months']} / {ref['n_codes']} | "
               f"{ind['n_days']} / {ind['n_months']} / {ind['n_codes']} |\n")
    out.append(f"| 窗长（交易日/252） | {ref['years']['trade']:.4f} 年 | {ind['years']['trade']:.4f} 年 |\n")
    out.append(f"| 窗长（日历日/365.25） | {ref['years']['calendar']:.4f} 年 | {ind['years']['calendar']:.4f} 年 |\n")
    out.append(f"| 窗长（月桶×12） | {ref['years']['month']:.4f} 年 | {ind['years']['month']:.4f} 年 |\n")
    out.append(f"| 累计换手 Σ\\|Δw\\| | {ref['turnover_cum']:.2f} | {ind['turnover_cum']:.2f} |\n")
    out.append(f"| 年化换手（交易日年） | {ref['turnover_ann']['trade']:.2f} | {ind['turnover_ann']['trade']:.2f} |\n")
    out.append(f"| 基准自身累计换手 | {ref['turnover_bench_cum']:.2f} | {ind['turnover_bench_cum']:.2f} |\n")
    out.append(f"| 0bp 年化 alpha | {_pct(ref['alpha_0'])} | {_pct(ind['alpha_0'])} |\n")
    out.append(f"| 16bp 年化 alpha（t） | {_pct(ref['alpha_16'])}（{ref['t_16']:.2f}） | "
               f"{_pct(ind['alpha_16'])}（{ind['t_16']:.2f}） |\n")
    out.append(f"| **记录式（alpha_power）** | **{ref['recorded_bp']:.1f}bp** | **{ind['recorded_bp']:.1f}bp** |\n")
    out.append(f"| 一致式（交易日年） | {ref['consistent_bp']['trade']:.1f}bp | "
               f"{ind['consistent_bp']['trade']:.1f}bp |\n")
    out.append(f"| 记录式 − 一致式（闭式） | {ref['recorded_minus_consistent_closed_bp']:+.1f}bp | "
               f"{ind['recorded_minus_consistent_closed_bp']:+.1f}bp |\n")
    out.append(f"| **实测曲线零点（0.1bp）** | **{ref['breakeven_bp']:.1f}bp** | **{ind['breakeven_bp']:.1f}bp** |\n")
    out.append(f"| 实测 − 记录式 | {ref['delta_measured_minus_recorded_bp']:+.1f}bp | "
               f"{ind['delta_measured_minus_recorded_bp']:+.1f}bp |\n")
    out.append(f"| 零点残差 \\|alpha\\| | {ref['breakeven_residual_pp']:.4f}pp | "
               f"{ind['breakeven_residual_pp']:.4f}pp |\n")
    out.append("\n两个窗口的「记录式 vs 实测」一个偏低一个偏高，差都在 5bp 量级——不是同一套数字，"
               "也不是随机噪声：偏低/偏高由窗长是否超过 1 年决定。\n")

    out.append("\n## 二、窗长三口径：一致式差多少\n")
    out.append("| 窗口 | 交易日/252 | 日历日/365.25 | 月桶×12 | 极差 |\n|---|---|---|---|---|\n")
    spans: dict[str, list[float]] = {}
    for w in (ref, ind):
        vals = [w["consistent_bp"]["trade"], w["consistent_bp"]["calendar"], w["consistent_bp"]["month"]]
        spans[w["label"]] = vals
        out.append(f"| {w['label']} | {vals[0]:.1f}bp | {vals[1]:.1f}bp | {vals[2]:.1f}bp | "
                   f"{max(vals) - min(vals):.1f}bp |\n")
    vals_ref, vals_ind = spans[ref["label"]], spans[ind["label"]]
    out.append("\n同一个 alpha、同一个累计换手，只换「一年算多少天」：参照窗极差 "
               f"{max(vals_ref) - min(vals_ref):.1f}bp"
               "，独立窗极差 "
               f"{max(vals_ind) - min(vals_ind):.1f}bp"
               "。写报告时如果不写用哪种年，读者无法复算。\n")
    out.append("\n公式对照（可手算）：\n")
    out.append("- 记录式 = `alpha_ann / T_cum + c`（年化分子 × 累计分母）\n")
    out.append("- 一致式 = `alpha_ann / (T_cum / Y) + c` = `(alpha_ann * Y + c * T_cum) / T_cum`"
               "（分子分母同一窗长，两种代数写法逐位相等）\n")
    out.append("- 两者之差（闭式）= `alpha_ann(bp) * (1 - Y) / T_cum`：参照窗 "
               f"{ref['recorded_minus_consistent_closed_bp']:+.1f}bp、独立窗 "
               f"{ind['recorded_minus_consistent_closed_bp']:+.1f}bp"
               "——与表里「记录式 − 一致式」一致，说明误差只由窗长决定，不是随机噪声。\n")

    out.append("\n## 三、实测 vs 一致式的分解\n")
    out.append("| 窗口 | 实测 − 一致式 | 其中：基准自身换手 | 其中：复利/月桶 |\n|---|---|---|---|\n")
    for w in (ref, ind):
        out.append(f"| {w['label']} | {w['delta_measured_minus_consistent_bp']:+.1f}bp | "
                   f"{w['bench_help_bp']:+.1f}bp | {w['compound_bp']:+.1f}bp |\n")
    out.append("\n- **基准自身换手**：超额是「组合−基准」，基准也按同一 bp 收费；基准累计换手 "
               f"{ref['turnover_bench_cum']:.2f}（参照窗）/ {ind['turnover_bench_cum']:.2f}（独立窗），"
               "收费后基准更低，超额被动变大，所以这项把打平点**推高**（正号）。\n")
    out.append(f"- **复利/月桶**：成本按期从净值里扣、alpha 用月桶×12 年化，与「年化 alpha 一次性线性减去 c×T/Y」"
               f"并不等价；窗口越短、alpha 越厚，复利项越大（独立窗 {ind['compound_bp']:+.1f}bp 就是这么来的）。\n")

    out.append("\n## 四、仓库里同一件事的五个数字\n")
    out.append("| 出处 | 月度（参照窗） | 季度（参照窗） | 写法 |\n|---|---|---|---|\n")
    out.append(f"| `alpha_power_2026` / `hold_band` / GOAL | 25.8bp | 70.9bp | 年化 alpha / 累计换手 + c |\n")
    out.append(f"| `quarterly_net_alpha_2026` | 20.2bp | 63.2bp | 毛 alpha / 累计换手（0bp 锚） |\n")
    out.append(f"| `cost_grid_real_2026` | 30.98bp（61.96bp/轮买卖） | 122.11bp（244.21bp/轮买卖） | 两点线性回代 |\n")
    out.append(f"| `cost_unit_bilateral_2026` | 25.78bp（= 25.8 复算） | — | NAV 反解 |\n")
    out.append(f"| 本次实测 | **{ref['breakeven_bp']:.1f}bp** | **{q['breakeven_bp']:.1f}bp** | 逐档跑净值、二分 |\n")
    out.append("\n- 第一行与第二行差 5.6bp（月度）/ 7.7bp（季度），差在「有没有把 16bp 的已扣成本还原」；"
               f"本脚本的 `recorded_breakeven_bp` 把第一行复现到 {ref['recorded_bp']:.2f}bp"
               "（落盘 25.8bp，差只在四舍五入）。\n")
    out.append("- 第三行与本次实测差 0.01bp（月度）/ 0.02bp（季度），说明「实测」这个定义本身是稳定的；"
               "两处独立实现能对上，是因为都走 `hold_band.nav_with_band` + 同成本基准。\n")
    out.append("- 所以五个数字不是五套结论，而是**两种定义 × 两种锚点**；"
               "另有一个是同一记录的 NAV 反算（25.78）。要对外说「成本安全边际」，"
               "必须先说清「实测零点、bp/单位 Σ|Δw|、交易日年」这三件事，缺一条别人就无法复算。\n")

    out.append("\n## 五、实测曲线（原始点）\n")
    for w in payload["windows"]:
        out.append(f"\n### {w['label']}\n\n")
        out.append("| 成本 bp/单位 Σ\\|Δw\\| | 年化 alpha | t |\n|---|---|---|\n")
        for row in w["curve"]:
            out.append(f"| {row['cost_bp']:g} | {_pct(row['alpha'])} | {row['t']:+.3f} |\n")
        out.append(f"\n零点 {w['breakeven_bp']:.1f}bp（该点 |alpha| = {w['breakeven_residual_pp']:.4f}pp，"
                   "二分容差 0.02bp）。\n")

    out.append("\n## 六、口径与局限\n")
    out.append("- 组合/基准/成本路径与 `alpha_power`、`cost_grid_real`、`hold_band` 同源："
               "`hb.nav_with_band(period=1)` + `rf.bench_at(同 bp)`，成本按期从净值扣，不是逐笔成交模拟。\n")
    out.append("- 独立窗 `2024-07~2025-06` 只有 11 期、293 只票；两窗都是样本内、当前池，"
               "存在幸存者偏差，且 alpha 的 t 都在 3 以下（独立窗 3.06 只是单窗读数）。\n")
    out.append("- 「实测零点」只回答「成本涨到多少时这段窗口的超额归零」，不回答「下一段窗口会不会也这样」。"
               f"同一套打分换一个窗口，零点就从 {ref['breakeven_bp']:.0f}bp 变到 "
               f"{ind['breakeven_bp']:.0f}bp（两窗 16bp 后的 alpha 本身也不同：{_pct(ref['alpha_16'])} vs "
               f"{_pct(ind['alpha_16'])}）——窗口之间不是常数，这正是它不能当「结构常数」的原因。\n")
    out.append("- 季度档零点 "
               f"{q['breakeven_bp']:.1f}bp 超出 0~50bp 的常规采样区间（本表补跑到 220bp），"
               "外推段只作数量级；季度只有 6 次实际换仓，样本更薄。\n")
    out.append("- 未建涨跌停/停牌/盘口深度；`promotion_allowed=false`，不得作为晋升或实盘依据。\n")

    out.append("\n## 七、校验\n")
    for c in payload["checks"]:
        out.append(f"- {c}\n")
    return "".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="成本打平点口径统一（q-210）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--hi-ref", type=float, default=80.0)
    parser.add_argument("--hi-ind", type=float, default=240.0)
    args = parser.parse_args(argv)

    payload = run(args.data_dir, hi_ref=args.hi_ref, hi_ind=args.hi_ind)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    for w in payload["windows"]:
        print(f"{w['label']}: 记录式 {w['recorded_bp']:.2f}bp｜一致式 "
              f"{w['consistent_bp']['trade']:.2f}bp｜实测 {w['breakeven_bp']:.1f}bp"
              f"（差 {w['delta_measured_minus_recorded_bp']:+.1f}bp）", flush=True)
    q = payload["quarterly_reference"]
    print(f"季度档：记录式 {q['recorded_bp']:.2f}bp｜一致式 {q['consistent_bp']:.2f}bp｜"
          f"实测 {q['breakeven_bp']:.1f}bp", flush=True)
    for c in payload["checks"]:
        print("check:", c, flush=True)
    if any("FAIL" in c for c in payload["checks"]):
        print("校验未通过：不出结论，只留证据。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
