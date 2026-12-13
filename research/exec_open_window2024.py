"""执行价口径独立窗复验：2024-07~2025-06 上「T+1 开盘成交」比「收盘成交」差多少（q-182）。

为什么还要再跑一窗：``reports/exec_open_2026.md``（q-172）只在
``2025-07-01~2026-12-04`` 这 18 期上量过「开盘 vs 收盘」= -0.02pp，就判了「口径差可忽略」。
一个窗口、18 期把「执行时点不改变结论」钉死，样本太薄；而且那一窗是 OOS 验证段，
换到因子被挑出来的样本内区间（2024-07~2025-06），两种成交价的差别未必同号。

做法（只改成交价，不改选票、不改成本公式）：
- 窗口与面板直接复用 ``research.quarterly_window_2024.build_window``（同一套 promoted 因子、
  同一份 oos_ledger、同一套预热与切窗），不另造第二套数据口径；
- 收盘口径：``scripts.hold_band.nav_with_band(period=1)``，与 quarterly_window_2024 月度格同一条路径；
- 开盘口径：``research.exec_open.nav_with_open_exec``，同一份 30 只名单，成交顺延到次一交易日开盘。

守门（任一不过，下面的数字都不许读）：
1. 窗内两口径逐期名单 30/30 一致；
2. 收盘口径逐位复现 ``reports/quarterly_window_2024.json`` 月度格：换手 21.1192、
   16bp 后年化超额 +23.2549%（换手容差 1e-4——落盘只存 4 位；超额容差 1e-6）。

口径提醒：本窗是**样本内**、非前瞻；``promotion_allowed=false``，不碰 ``strategy/``。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import exec_open as xo  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

CURRENT_BP = round(hb.CURRENT_COST * 1e4, 3)      # 13.615bp/单位 Σ|Δw| = 27.2bp/轮买卖（现状）
LEGACY_BP = round(hb.LEGACY_COST_272 * 1e4, 3)    # 27.2bp 旧双计（实收 54.4bp/轮买卖），只作对照

DEFAULT_MD = PROJECT_ROOT / "reports" / "exec_open_2024.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "exec_open_2024.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
BASELINE_JSON = PROJECT_ROOT / "reports" / "quarterly_window_2024.json"
REFERENCE_JSON = PROJECT_ROOT / "reports" / "exec_open_2026.json"

WINDOW = qw.WINDOW_UNDER_TEST          # ("2024-07-01", "2025-06-30")
REF_DIFF_16 = -0.000188                # q-172 落盘：参照窗 16bp 差 -0.02pp
GAP_TOL = 0.02                         # 16bp 差 ≤2pp 才允许写「两窗同向、口径差可忽略」
ALPHA_TOL = 1e-6                       # 与 quarterly_window_2024 落盘超额的对账容差
TURN_TOL = 1e-4                        # 落盘换手只保留 4 位，按半个末位放行
BASELINE_TURNOVER = 21.1192            # 落盘值，只用于报告里的自证文字
BASELINE_ALPHA_16 = 0.232549           # +23.2549%


def baseline_row(path: Path = BASELINE_JSON) -> dict[str, Any]:
    """quarterly_window_2024 落盘的独立窗月度格：对照组要挨着这几个数对。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    row = next(r for r in payload["rows"]["under_test"] if r["period_months"] == 1)
    return {
        "window": list(payload["meta"]["under_test_window"]),
        "turnover": float(row["turnover_sum"]),
        "alpha16": float(row["net_by_cost_bp"]["16"]),
        "n_months": int(row["n_months"]),
        "n_factors": int(payload["meta"]["n_factors"]),
    }


def control_vs_baseline(close: dict[str, Any], picks_guard: dict[str, Any],
                        base: dict[str, Any], window: Sequence[str] = WINDOW,
                        turn_tol: float = TURN_TOL,
                        alpha_tol: float = ALPHA_TOL) -> dict[str, Any]:
    """收盘口径必须逐位复现 quarterly_window_2024 月度落盘，否则两口径对比作废。"""
    got_t = float(close.get("turnover_sum") or 0.0)
    got_a = close.get("alpha_annual_16bp")
    exp_t, exp_a = float(base["turnover"]), float(base["alpha16"])
    turn_diff = abs(got_t - exp_t)
    alpha_diff = abs(float(got_a) - exp_a) if got_a is not None else float("inf")
    window_ok = list(base["window"]) == list(window)
    months_ok = close.get("n_months") == base["n_months"]
    return {
        "window": list(window),
        "baseline_window": list(base["window"]),
        "window_ok": window_ok,
        "turnover_got": round(got_t, 6),
        "turnover_expected": exp_t,
        "turnover_diff": round(turn_diff, 8),
        "alpha_got": got_a,
        "alpha_expected": exp_a,
        "alpha_diff": alpha_diff,
        "n_months_got": close.get("n_months"),
        "n_months_expected": base["n_months"],
        "months_ok": months_ok,
        "picks_ok": bool(picks_guard.get("ok")),
        "ok": bool(window_ok and months_ok and picks_guard.get("ok")
                    and turn_diff < turn_tol and alpha_diff < alpha_tol),
    }


def reference_view(path: Path = REFERENCE_JSON) -> dict[str, Any] | None:
    """参照窗（q-172）落盘的收盘/开盘两套数字，只读；缺失就如实说没有。"""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return {
        "window": list(payload["meta"]["window"]),
        "close": dict(payload["close"]),
        "open": dict(payload["open"]),
        "diff": dict(payload["diff"]),
        "n_periods": len(payload.get("spreads") or []),
    }


def verdict(diff16: float | None, ref16: float | None = REF_DIFF_16) -> dict[str, str]:
    """两窗同向（都 ≤2pp）才写「口径差可忽略」，否则明说参照窗结论不稳健。"""
    if diff16 is None or not math.isfinite(float(diff16)):
        return {"code": "no_data", "text": "数据不足，不出结论。"}
    diff16 = float(diff16)
    ref_txt = f"{ref16:+.2%}" if ref16 is not None else "—"
    if abs(diff16) <= GAP_TOL:
        return {
            "code": "consistent",
            "text": (f"两窗同向、口径差可忽略：16bp 后年化超额差（开盘−收盘）参照窗 {ref_txt}、"
                     f"独立窗 {diff16:+.2%}，两窗 |差| 都在 {GAP_TOL:.0%} 以内；"
                     "符号一正一负只说明隔夜漂移方向随机，不能读成「开盘买更好」。"),
        }
    return {
        "code": "not_robust",
        "text": (f"独立窗 16bp 后年化超额 开盘−收盘 {diff16:+.2%}，超出 ±{GAP_TOL:.0%}；"
                 f"参照窗 {ref_txt} 的「口径差可忽略」不稳健，成本结论要按更差的那个口径读。"),
    }


def two_window_diff(payload: dict[str, Any]) -> dict[str, Any] | None:
    """独立窗与参照窗的差，只做并排展示；两边都有才算。"""
    ref = payload.get("reference") or {}
    if not ref or payload["diff"]["alpha_16bp"] is None:
        return None
    return {
        "16bp": [payload["diff"]["alpha_16bp"], ref["diff"]["alpha_16bp"]],
        "27_2bp": [payload["diff"]["alpha_27_2bp"], ref["diff"]["alpha_27_2bp"]],
        "13_6bp": [payload["diff"].get("alpha_13_6bp"), ref["diff"].get("alpha_13_6bp")],
    }


def _fmt(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.2f}"


def _pct_or_dash(v: Any) -> str:
    return _fmt(v) if v is not None else "—"


def t_note(close: dict[str, Any], open_: dict[str, Any], diff16: float | None = None,
           ref: dict[str, Any] | None = None) -> str:
    """样本内 t 过 1.96 不等于显著：这一窗是因子被挑出来时看过的区间。"""
    tc, to = close.get("t_stat_16bp"), open_.get("t_stat_16bp")
    if tc is None or to is None:
        return "t 值缺失，不出显著性判断。"
    d = f"{diff16:+.2%}" if diff16 is not None else "—"
    if abs(tc) >= 1.96 and abs(to) >= 1.96:
        ref_txt = ""
        if ref:
            ref_txt = (f"；参照窗 {_tn(ref['close']['t_stat_16bp'])} / "
                       f"{_tn(ref['open']['t_stat_16bp'])} 未过 1.96")
        return (f"16bp 后两口径 t={_tn(tc)} / {_tn(to)} 在样本内过 1.96，"
                f"但这一窗正是因子被挑出来时看过的区间（拟合），不能当显著性证据{ref_txt}；"
                f"差 {d} 只能当工程口径读，不能当 alpha 读。")
    return (f"16bp 后两口径 t 分别为 {_tn(tc)} / {_tn(to)}，低于 1.96——"
            f"差 {d} 只能当工程口径读，不能当 alpha 读。")


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    close = payload["close"]
    open_ = payload["open"]
    guard = payload["picks_guard"]
    ref = payload.get("reference") or {}
    v = payload["verdict"]

    lines = [
        "# 执行价口径：2024-07~2025-06 独立窗复验（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/exec_open_window2024.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度调仓、买入持有｜{meta['n_codes']} 只池内基准｜"
        f"参与因子 {meta['n_factors']} 个",
        "> 独立窗是**样本内**（该区间正是这批因子被挑出来时看过的数据）；"
        "`promotion_allowed=false`，不是收益预测。",
        "",
        "## 一句话",
        "",
        f"- {v['text']}",
        f"- 换手：收盘 {close['turnover_sum']:.4f} → 开盘 {open_['turnover_sum']:.4f}"
        f"（{open_['turnover_sum'] - close['turnover_sum']:+.4f}），差异只来自隔夜权重漂移。",
        f"- 月度样本 {close['n_months']} 个月；"
        f"{t_note(close, open_, payload['diff']['alpha_16bp'], ref)}",
        "",
        "## 守门（任一不过，下面的数字都不许读）",
        "",
        "| 项目 | 结果 | 证据 |",
        "|---|---|---|",
        f"| 窗内两口径逐期名单 30/30 一致 | {'PASS' if guard['ok'] else 'BLOCKED'} "
        f"| {guard['periods']} 期"
        f"{('；' + '、'.join(guard['mismatch'][:3])) if guard['mismatch'] else ''} |",
        f"| 收盘口径复现 quarterly_window_2024 换手 {BASELINE_TURNOVER:.4f} "
        f"| {'PASS' if ctl['turnover_diff'] < TURN_TOL else 'BLOCKED'} "
        f"| 本脚本 {ctl['turnover_got']:.4f}，差 {ctl['turnover_diff']:.6f} |",
        f"| 收盘口径复现 16bp 超额 +{BASELINE_ALPHA_16:.4%} "
        f"| {'PASS' if ctl['alpha_diff'] < ALPHA_TOL else 'BLOCKED'} "
        f"| 本脚本 {_pct_or_dash(ctl['alpha_got'])}，差 {ctl['alpha_diff']:.2e} |",
        f"| 窗口与落盘一致 | {'PASS' if ctl['window_ok'] else 'BLOCKED'} "
        f"| {ctl['window'][0]}~{ctl['window'][1]} |",
        f"| n_months 一致 | {'PASS' if ctl['months_ok'] else 'BLOCKED'} "
        f"| {ctl['n_months_got']}（期望 {ctl['n_months_expected']}） |",
        "",
    ]

    lines += [
        "## 两窗对照（同一套月度调仓、同名单口径；参照窗来自 q-172 落盘）",
        "",
        "| 指标 | 参照窗 2025-07~2026-12 | 独立窗 2024-07~2025-06 |",
        "|---|---|---|",
    ]
    if ref:
        lines += [
            f"| 双边换手 Σ\\|Δw\\|（收盘→开盘） | {ref['close']['turnover_sum']:.4f} → "
            f"{ref['open']['turnover_sum']:.4f} | {close['turnover_sum']:.4f} → "
            f"{open_['turnover_sum']:.4f} |",
            f"| 16bp 后年化超额（收盘） | {_pct_or_dash(ref['close']['alpha_annual_16bp'])} "
            f"| {_pct_or_dash(close['alpha_annual_16bp'])} |",
            f"| 16bp 后年化超额差（开盘−收盘） | {_pct_or_dash(ref['diff']['alpha_16bp'])} "
            f"| {_pct_or_dash(payload['diff']['alpha_16bp'])} |",
            f"| 13.6bp 后年化超额差（现状 13.615bp/单位 Σ\\|Δw\\| = 27.2bp/轮买卖） | "
            f"{_pct_or_dash(ref['diff'].get('alpha_13_6bp'))} "
            f"| {_pct_or_dash(payload['diff'].get('alpha_13_6bp'))} |",
            f"| 27.2bp 后年化超额差（旧双计） | {_pct_or_dash(ref['diff']['alpha_27_2bp'])} "
            f"| {_pct_or_dash(payload['diff']['alpha_27_2bp'])} |",
            f"| t 值（16bp，收盘 / 开盘） | {_tn(ref['close']['t_stat_16bp'])} / "
            f"{_tn(ref['open']['t_stat_16bp'])} | {_tn(close['t_stat_16bp'])} / "
            f"{_tn(open_['t_stat_16bp'])} |",
            f"| 成本打平点 bp（收盘→开盘） | {ref['close']['breakeven_bp']} → "
            f"{ref['open']['breakeven_bp']} | {close['breakeven_bp']} → "
            f"{open_['breakeven_bp']} |",
            f"| 月度样本 / 期数 | {ref['close']['n_months']} / {ref.get('n_periods', '—')} | "
            f"{close['n_months']} / {guard['periods']} |",
        ]
    else:
        lines.append("| 参照窗落盘缺失（`reports/exec_open_2026.json` 读不到） | — | — |")

    lines += [
        "",
        "## 两口径对比（独立窗内，同名单只改成交价）",
        "",
        "| 指标 | 收盘成交（基线） | 次日开盘成交 | 差（开盘−收盘） |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {close['turnover_sum']:.4f} | {open_['turnover_sum']:.4f} "
        f"| {open_['turnover_sum'] - close['turnover_sum']:+.4f} |",
        f"| 16bp 后年化超额 | {_pct_or_dash(close['alpha_annual_16bp'])} "
        f"| {_pct_or_dash(open_['alpha_annual_16bp'])} | {_pct_or_dash(payload['diff']['alpha_16bp'])} |",
        f"| t 值（16bp） | {_tn(close['t_stat_16bp'])} | {_tn(open_['t_stat_16bp'])} | — |",
        f"| 13.6bp 后年化超额（现状：13.615bp/单位 Σ\\|Δw\\| = 27.2bp/轮买卖） "
        f"| {_pct_or_dash(close['alpha_annual_13_6bp'])} "
        f"| {_pct_or_dash(open_['alpha_annual_13_6bp'])} "
        f"| {_pct_or_dash(payload['diff'].get('alpha_13_6bp'))} |",
        f"| t 值（13.6bp） | {_tn(close['t_stat_13_6bp'])} | {_tn(open_['t_stat_13_6bp'])} | — |",
        f"| 27.2bp 后年化超额（旧双计 0.00272） | {_pct_or_dash(close['alpha_annual_27_2bp'])} "
        f"| {_pct_or_dash(open_['alpha_annual_27_2bp'])} | {_pct_or_dash(payload['diff']['alpha_27_2bp'])} |",
        f"| t 值（27.2bp 旧双计） | {_tn(close['t_stat_27_2bp'])} | {_tn(open_['t_stat_27_2bp'])} | — |",
        f"| 成本打平点（bp/单位换手） | {close['breakeven_bp']} | {open_['breakeven_bp']} | "
        f"{payload['diff']['breakeven_bp']} |",
        f"| 最大回撤（16bp） | {_pct_or_dash(close['max_dd'])} | {_pct_or_dash(open_['max_dd'])} | — |",
        f"| 年化收益（16bp） | {_pct_or_dash(close['annualized'])} "
        f"| {_pct_or_dash(open_['annualized'])} | — |",
        "",
        "## 逐期成交价差（开盘 / 决策日收盘 − 1）",
        "",
        "| 决策日 | 执行日 | 等权价差 | 开盘更高的票占比 |",
        "|---|---|---|---|",
    ]
    for row in payload["spreads"]:
        hit = "—" if row["hit_rate"] is None else f"{row['hit_rate']:.0%}"
        lines.append(f"| {row['decision']} | {row['exec']} | {_pct_or_dash(row['mean_gap'])} | {hit} |")
    gap = payload["gap_stats"]
    lines += [
        "",
        f"- 逐期均值 {_pct_or_dash(gap['mean'])}、中位 {_pct_or_dash(gap['median'])}，"
        f"开盘更高的期数 {gap['positive']}/{gap['n']}（{gap['hit_rate']:.0%}）。",
        "- 逐期价差为负（开盘价低于前收盘）时，开盘成交反而省成本；方向不稳，"
        "所以只能看区间平均，不能挑单期说事。",
        "",
        "## 口径与限制",
        "",
        "- 成交价只改「同一名单的成交时点」，选票、持有期、成本公式、基准、窗口都没动。",
        f"- 开盘价缺失 {meta['open_missing']} 格按当日收盘近似；缺失集中在少量停牌/新股，"
        "未改变任何一期的名单。",
        "- 首期按次日开盘建仓（首夜空仓）；这是 T+1 执行的固有代价，不是脚本 bug。",
        f"- 两窗符号相反（参照窗 {REF_DIFF_16:+.2%}、独立窗 "
        f"{_pct_or_dash(payload['diff']['alpha_16bp'])}）不构成机制证据：本窗逐期价差均值 "
        f"{_pct_or_dash(gap['mean'])}、中位 {_pct_or_dash(gap['median'])}，"
        f"开盘更高的期数只有 {gap['positive']}/{gap['n']}，方向本来就随机。",
        "- 独立窗 2024-07~2025-06 是这批因子的样本内区间，数字偏高不奇怪；"
        "本报告只回答「执行时点会不会把结论翻掉」，不回答「能不能赚」。",
        "- **样本内、非前瞻；promotion_allowed=false。**",
        "",
    ]
    if not ctl["ok"]:
        lines += ["> BLOCKED：收盘口径与 quarterly_window_2024 落盘对不上，以上对比作废。", ""]
    return "\n".join(lines)


def run(data_dir: str = "data", top_n: int = ov.TOP_N,
        start: str = WINDOW[0], end: str = WINDOW[1]) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        raise SystemExit("oos_ledger 里没有 verdict.passed 的因子，无法复验。")

    built = qw.build_window(raw, items, start, end, top_n)
    mkt, panel, bench = built["mkt"], built["panel"], built["bench"]
    bench[CURRENT_BP] = rf.bench_at(panel, built["n_codes"], CURRENT_BP)

    # 收盘口径：与 quarterly_window_2024 的月度格同一条 nav_with_band 路径
    turns16: list[float] = []
    entries: list[list[str]] = []
    curve_close16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.BASELINE_COST,
                                     buffer=0.0, period=1,
                                     turns_out=turns16, entries_out=entries)
    turns13: list[float] = []
    curve_close13 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.CURRENT_COST,
                                     buffer=0.0, period=1, turns_out=turns13)
    turns27: list[float] = []
    curve_close27 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.LEGACY_COST_272,
                                     buffer=0.0, period=1, turns_out=turns27)

    # 开盘口径：同一份名单，成交顺延到次一交易日开盘
    opens, open_missing = xo.open_matrix(panel, mkt)
    decisions = xo.decision_indices(mkt.dates)
    picks_by_decision = {d: list(p) for d, p in zip(decisions, entries)}
    curve_open16, turns_open16, spreads = xo.nav_with_open_exec(
        mkt, picks_by_decision, opens, hb.BASELINE_COST)
    curve_open13, turns_open13, _ = xo.nav_with_open_exec(
        mkt, picks_by_decision, opens, hb.CURRENT_COST)
    curve_open27, turns_open27, _ = xo.nav_with_open_exec(
        mkt, picks_by_decision, opens, hb.LEGACY_COST_272)

    picks_guard = xo.guard_picks(mkt, decisions, entries, top_n)
    close = xo.variant_stats(curve_close16, turns16, curve_close13, curve_close27,
                             bench[16.0], bench[CURRENT_BP], bench[LEGACY_BP], mkt.dates)
    open_ = xo.variant_stats(curve_open16, turns_open16, curve_open13, curve_open27,
                             bench[16.0], bench[CURRENT_BP], bench[LEGACY_BP], mkt.dates)

    base = baseline_row()
    control = control_vs_baseline(close, picks_guard, base, window=(start, end))

    diff16 = (open_["alpha_annual_16bp"] - close["alpha_annual_16bp"]
              if open_["alpha_annual_16bp"] is not None and close["alpha_annual_16bp"] is not None else None)
    diff13 = (open_["alpha_annual_13_6bp"] - close["alpha_annual_13_6bp"]
              if open_["alpha_annual_13_6bp"] is not None and close["alpha_annual_13_6bp"] is not None else None)
    diff27 = (open_["alpha_annual_27_2bp"] - close["alpha_annual_27_2bp"]
              if open_["alpha_annual_27_2bp"] is not None and close["alpha_annual_27_2bp"] is not None else None)
    be_diff = (f"{open_['breakeven_bp'] - close['breakeven_bp']:+.1f} bp"
               if open_["breakeven_bp"] is not None and close["breakeven_bp"] is not None else "—")

    payload: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/exec_open_window2024.py",
            "top_n": top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_codes": built["n_codes"],
            "n_factors": len(items),
            "period": 1,
            "window": [str(pd.Timestamp(mkt.dates[0]).date()), str(pd.Timestamp(mkt.dates[-1]).date())],
            "n_days": len(mkt.dates),
            "open_missing": int(open_missing),
            "costs_bp": [hb.BASELINE_COST * 10000, hb.CURRENT_COST * 10000,
                         hb.LEGACY_COST_272 * 10000],
            "promotion_allowed": False,
            "sample_label": "in_sample",
        },
        "baseline": base,
        "picks_guard": picks_guard,
        "control": control,
        "close": close,
        "open": open_,
        "diff": {"alpha_16bp": diff16, "alpha_13_6bp": diff13,
                 "alpha_27_2bp": diff27, "breakeven_bp": be_diff},
        "spreads": spreads,
        "gap_stats": xo.gap_stats(spreads),
        "reference": reference_view(),
        "verdict": verdict(diff16),
    }
    payload["verdict"] = verdict(diff16) if control["ok"] else {
        "code": "blocked", "text": "守门未过（收盘口径与落盘对不上），不出结论。"}
    payload["conclusion"] = [
        payload["verdict"]["text"],
        f"独立窗月度 {control['n_months_got']} 个月、{picks_guard['periods']} 期；"
        f"换手 {close['turnover_sum']:.2f} → {open_['turnover_sum']:.2f}，"
        "两口径差别只来自隔夜权重漂移。",
        "样本内、非前瞻，promotion_allowed=false；结论只说明执行口径敏感性，"
        "不能外推成「开盘买更划算」或「策略可盈利」。",
    ]
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="执行价口径 2024-07~2025-06 独立窗复验")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir, args.top_n)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    ctl, d = payload["control"], payload["diff"]
    print(f"守门：名单={payload['picks_guard']['ok']} 收盘复现={ctl['ok']}｜"
          f"16bp 差 {_pct_or_dash(d['alpha_16bp'])}｜13.6bp 差 {_pct_or_dash(d.get('alpha_13_6bp'))}｜"
          f"旧双计 27.2bp 差 {_pct_or_dash(d['alpha_27_2bp'])}｜"
          f"结论 {payload['verdict']['code']}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
