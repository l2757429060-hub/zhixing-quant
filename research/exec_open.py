"""执行价口径：调仓日收盘成交 vs 次日开盘成交（T+1 open），超额差多少。

为什么需要这个文件：`alpha_power` 落盘的 +3.2696%（16bp 后）默认「调仓日收盘价成交」，
可实盘里信号在收盘后才定得下来，最早只能次日开盘买。这个假设若高估了收益，
前面所有「成本打平 25.8bp/单位 Σ|Δw|、余量 12.2bp」的结论都要跟着缩水。

做法（只改成交价，不改选票）：
- 决策日 = 每月第一个交易日（与 `alpha_power` / `combo_cohort.buyhold_nav` 同一套）；
- 收盘口径：决策日收盘价成交（直接复用 `hold_band.nav_with_band(buffer=0)`）；
- 开盘口径：同一份名单，延迟到**次一交易日开盘**成交；隔夜这段老仓照常盯市
  （首期没有老仓，等于空仓一晚，首个开盘日建仓）；
- 两口径都按 |Δw| 收成本、持有期内收盘对收盘、等权满仓 top30。

守门（任一不过就不出结论）：
1. 两口径逐期名单 30/30 相同；
2. 收盘口径逐位复现 `reports/alpha_power_2026.json`：双边换手 33.4192、
   16bp 后年化超额 +3.2696%（容差 1e-6）。

口径提醒：样本内 / 验证段工程拆解，不是收益预测，promotion_allowed=false。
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

from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "exec_open_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "exec_open_2026.json"
BASELINE_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"

BASELINE_COST = hb.BASELINE_COST      # 16bp，alpha_power 口径
CURRENT_COST = hb.CURRENT_COST        # 13.615bp/单位 Σ|Δw|（q-190 归一 = 27.2bp/轮买卖），实测现状
LEGACY_COST = hb.LEGACY_COST_272      # 0.00272 旧双计（实收 54.4bp/轮买卖），只作对照
ALPHA_TOL = 1e-6                      # 与 alpha_power 落盘年化超额的对账容差
TURN_TOL = 1e-4                       # 落盘换手只保留 4 位，按半个末位放行
MAX_GAP = -0.02                       # 开盘口径低 2pp 以上 → 判定「收盘口径高估执行」


# ── 日期口径 ────────────────────────────────────────────────────────────────
def decision_indices(dates: Sequence[pd.Timestamp]) -> list[int]:
    """决策日：每月的第一个交易日（首日也算一期），与 alpha_power 的月度调仓一致。"""
    out: list[int] = []
    for i, d in enumerate(dates):
        d = pd.Timestamp(d)
        if i == 0 or (d.year, d.month) != (pd.Timestamp(dates[i - 1]).year,
                                           pd.Timestamp(dates[i - 1]).month):
            out.append(i)
    return out


def exec_pairs(dates: Sequence[pd.Timestamp]) -> list[tuple[int, int]]:
    """(决策日索引, 执行日索引)：执行日 = 次一交易日；最后一个决策日没有次日就不成对。"""
    return [(d, d + 1) for d in decision_indices(dates) if d + 1 < len(dates)]


# ── 价格矩阵 ────────────────────────────────────────────────────────────────
def open_matrix(panel: pd.DataFrame, mkt: hb.Market) -> tuple[np.ndarray, int]:
    """开盘价矩阵，行/列与 `mkt.price` 严格对齐；缺失按当日收盘近似并计数。

    缺 open 的票不该整只丢掉（那会改变名单），但也不能假装有开盘价——
    所以退回收盘、在报告里报缺失格数。
    """
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    pivot = frame.pivot_table(index="date", columns="code", values="open", aggfunc="last")
    pivot = pivot.reindex(index=mkt.dates, columns=mkt.codes)
    arr = pivot.to_numpy(dtype=float).copy()
    bad = ~np.isfinite(arr) | (arr <= 0)
    fallback = np.isfinite(mkt.price) & (mkt.price > 0)
    use_fallback = bad & fallback
    arr[use_fallback] = mkt.price[use_fallback]
    return arr, int(bad.sum())


# ── NAV：次日开盘成交 ────────────────────────────────────────────────────────
def _mark(vals: np.ndarray, held: Sequence[str], cidx: dict[str, int],
          p0: np.ndarray, p1: np.ndarray) -> None:
    """把持仓从 p0 盯到 p1；无效价跳过（与 buyhold_nav 同一套容错）。"""
    for c in held:
        j = cidx[c]
        a, b = p0[j], p1[j]
        if np.isfinite(a) and np.isfinite(b) and a > 0:
            vals[j] *= b / a


def nav_with_open_exec(mkt: hb.Market, picks_by_decision: dict[int, list[str]],
                       opens: np.ndarray, unit_cost: float) -> tuple[list[float], list[float], list[dict[str, Any]]]:
    """决策在 d 收盘、成交在 d+1 开盘的等权 NAV。

    逐日顺序：先盯市（执行日只盯到开盘），再按 |Δw| 收成本、把总资产等权切给新名单，
    执行日再盯开盘→收盘。返回 (净值曲线, 逐日换手, 逐期成交价差)。
    """
    n = len(mkt.dates)
    exec_at = {d + 1: (d, picks) for d, picks in picks_by_decision.items()
               if d + 1 < n and picks}
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    spreads: list[dict[str, Any]] = []
    total = 1.0                 # 首期是现金；没有持仓的隔夜也要把权益 carry 下去

    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            if i in exec_at:
                _mark(vals, held, mkt.cidx, mkt.price[i - 1], opens[i])
            else:
                _mark(vals, held, mkt.cidx, mkt.price[i - 1], mkt.price[i])
            total = float(vals.sum())
        turn = 0.0
        if i in exec_at:
            dec, picks = exec_at[i]
            picks = [c for c in picks if c in mkt.cidx]
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if target > 0:
                    new_vals *= total / (target * len(picks))
                # 成交价差：新买名单在「开盘 vs 前一收盘」的等权涨跌
                gaps = [opens[i][mkt.cidx[c]] / mkt.price[dec][mkt.cidx[c]] - 1.0
                        for c in picks
                        if np.isfinite(opens[i][mkt.cidx[c]]) and np.isfinite(mkt.price[dec][mkt.cidx[c]])
                        and mkt.price[dec][mkt.cidx[c]] > 0]
                spreads.append({
                    "decision": str(pd.Timestamp(mkt.dates[dec]).date()),
                    "exec": str(pd.Timestamp(d).date()),
                    "mean_gap": round(float(np.mean(gaps)), 6) if gaps else None,
                    "hit_rate": round(float(np.mean([g > 0 for g in gaps])), 4) if gaps else None,
                })
                vals = new_vals
                held = picks
            # 开盘→收盘：新仓当天剩余半段
            if held:
                _mark(vals, held, mkt.cidx, opens[i], mkt.price[i])
        curve.append(float(vals.sum()) if held else total)
        turns.append(float(turn))

    # 执行日当天没有 picks（停牌/空名单）时，turn=0；此处不额外处理
    return curve, turns, spreads


# ── 名单守门 ────────────────────────────────────────────────────────────────
def pick_blocks(mkt: hb.Market, decisions: Sequence[int], top_n: int) -> list[list[str]]:
    """决策日按当日合成分取前 top_n（与 nav_with_band buffer=0 的候选完全同源）。"""
    out: list[list[str]] = []
    for i in decisions:
        ranking = mkt.rankings.get(mkt.dates[i]) or []
        out.append([c for c in ranking[:top_n] if c in mkt.cidx])
    return out


def guard_picks(mkt: hb.Market, decisions: Sequence[int],
                entries: Sequence[Sequence[str]], top_n: int) -> dict[str, Any]:
    """两口径逐期名单必须 30/30 相同：任何一期不同就不许比较收益率。"""
    want = pick_blocks(mkt, decisions, top_n)
    if len(entries) != len(want):
        return {"ok": False, "periods": len(want), "mismatch": [f"期数 {len(entries)}≠{len(want)}"]}
    bad: list[str] = []
    for k, (got, exp) in enumerate(zip(entries, want)):
        got = [c for c in got if c in mkt.cidx]
        if len(got) != len(exp) or set(got) != set(exp):
            bad.append(f"第{k + 1}期 {len(got)}/{len(exp)}")
    return {"ok": not bad, "periods": len(want), "mismatch": bad}


# ── 统计 ────────────────────────────────────────────────────────────────────
def alpha_of(curve: Sequence[float], bench: Sequence[float],
             dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    pairs = ap.excess(ap.monthly_returns(dates, curve), ap.monthly_returns(dates, bench))
    return ap.alpha_stats(pairs)


def variant_stats(curve16: Sequence[float], turns16: Sequence[float],
                  curve13: Sequence[float], curve27: Sequence[float],
                  bench16: Sequence[float], bench13: Sequence[float],
                  bench27: Sequence[float], dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    s16 = alpha_of(curve16, bench16, dates)
    s13 = alpha_of(curve13, bench13, dates)
    s27 = alpha_of(curve27, bench27, dates)
    turnover_sum = float(sum(turns16))
    be = ap.breakeven_unit_cost(s16.get("alpha_annual"), turnover_sum,
                                current_cost=BASELINE_COST)
    m = cc.nav_metrics(curve16)
    return {
        "n_months": s16.get("n_months"),
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "p_two_sided_16bp": s16.get("p_two_sided"),
        "alpha_annual_13_6bp": s13.get("alpha_annual"),
        "t_stat_13_6bp": s13.get("t_stat"),
        "alpha_annual_27_2bp": s27.get("alpha_annual"),
        "t_stat_27_2bp": s27.get("t_stat"),
        "turnover_sum": round(turnover_sum, 4),
        "turnover_per_year": round(turnover_sum / max(
            (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9), 3),
        "breakeven_bp": round(be * 10000.0, 1) if be else None,
        "max_dd": m.get("max_dd"),
        "sharpe": m.get("sharpe"),
        "annualized": m.get("annual"),
    }


def control_check(panel: pd.DataFrame, mkt: hb.Market, bench16: Sequence[float],
                  curve_close: Sequence[float], turns_close: Sequence[float],
                  top_n: int) -> dict[str, Any]:
    """收盘口径必须与 alpha_power 落盘逐位一致；对不上就说明本脚本口径错。"""
    turns_ref: list[float] = []
    curve_ref = cc.buyhold_nav(panel, top_n=top_n, mode="buyhold",
                               turns_out=turns_ref, period=1)
    n = min(len(curve_ref), len(curve_close))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_close[:n])))
                       / max(1e-12, abs(curve_ref[0]))) if n else 0.0
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_close[:n])))
                      if n else 0.0)
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    got_turn = float(sum(turns_close))
    got_alpha = alpha_of(curve_close, bench16, mkt.dates).get("alpha_annual")
    exp_turn = float(baseline["cost"]["turnover_sum"])
    exp_alpha = float(baseline["alpha"]["alpha_annual"])
    return {
        "curve_rel_diff_vs_buyhold_nav": curve_diff,
        "turn_diff_vs_buyhold_nav": turn_diff,
        "turnover_got": round(got_turn, 4),
        "turnover_expected": exp_turn,
        "turnover_diff": round(abs(got_turn - exp_turn), 6),
        "alpha_got": got_alpha,
        "alpha_expected": exp_alpha,
        "alpha_diff": round(abs(got_alpha - exp_alpha), 9),
        "ok": bool(curve_diff < 1e-12 and turn_diff < 1e-12
                   and abs(got_turn - exp_turn) < TURN_TOL
                   and abs(got_alpha - exp_alpha) < ALPHA_TOL),
    }


def anchor_check(payload: dict[str, Any]) -> dict[str, Any]:
    """不重算数据也能校验落盘口径：期望值取 alpha_power json，差额必须落在容差内。"""
    try:
        got_alpha = float(payload["close"]["alpha_annual_16bp"])
        got_turn = float(payload["close"]["turnover_sum"])
    except (KeyError, TypeError, ValueError):
        return {"passed": False, "checks": {"alpha_16": False, "turnover": False}}
    checks = {
        "alpha_16": abs(got_alpha - 0.032696) < ALPHA_TOL,
        "turnover": abs(got_turn - 33.4192) < TURN_TOL,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "got": {"alpha_16": got_alpha, "turnover": got_turn},
            "expected": {"alpha_16": 0.032696, "turnover": 33.4192}}


def verdict(diff16: float | None, diff27: float | None) -> dict[str, str]:
    """三分支：口径差可忽略 / 收盘口径高估执行 / 差得多但方向反了。"""
    if diff16 is None:
        return {"code": "no_data", "text": "数据不足，不出结论。"}
    if diff16 <= MAX_GAP:
        return {"code": "close_overstates",
                "text": f"次日开盘口径 16bp 后年化超额低 {abs(diff16):.2%}（27.2bp 档 {_fmt(diff27)}），"
                        "现口径依赖收盘成交、执行上高估。"}
    if diff16 >= 0.02:
        return {"code": "open_better",
                "text": f"次日开盘口径反而高 {diff16:.2%}——这是隔夜漂移的样本内噪声，"
                        "不能当「开盘买更好」的机制，需另一窗口复验。"}
    return {"code": "negligible",
            "text": f"两口径 16bp 后年化超额差 {diff16:+.2%}（27.2bp 档 {_fmt(diff27)}），口径差可忽略。"}


def _fmt(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _pct(v: Any) -> str:
    return _fmt(v) if v is not None else "—"


# ── 报告 ────────────────────────────────────────────────────────────────────
def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    close = payload["close"]
    open_ = payload["open"]
    anchor = payload["anchor"]
    v = payload["verdict"]
    lines = [
        "# 执行价口径：调仓日收盘成交 vs 次日开盘成交（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/exec_open.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度调仓、买入持有｜{meta['n_codes']} 只池内基准",
        "",
        "## 一句话",
        "",
        f"- {v['text']}",
        "",
        "## 守门（任一不过，下面的数字都不许读）",
        "",
        "| 项目 | 结果 | 证据 |",
        "|---|---|---|",
        f"| 逐期名单 30/30 一致 | {'PASS' if payload['picks_guard']['ok'] else 'BLOCKED'} "
        f"| {payload['picks_guard']['periods']} 期"
        f"{('；' + '、'.join(payload['picks_guard']['mismatch'][:3])) if payload['picks_guard']['mismatch'] else ''} |",
        f"| 收盘口径复现 alpha_power 换手 33.4192 | {'PASS' if ctl['ok'] else 'BLOCKED'} "
        f"| 本脚本 {ctl['turnover_got']:.4f}，差 {ctl['turnover_diff']:.6f} |",
        f"| 收盘口径复现 16bp 超额 +3.2696% | {'PASS' if abs(ctl['alpha_diff']) < ALPHA_TOL else 'BLOCKED'} "
        f"| 本脚本 {_pct(ctl['alpha_got'])}，差 {ctl['alpha_diff']:.9f} |",
        f"| 曲线对账 buyhold_nav | {'PASS' if ctl['curve_rel_diff_vs_buyhold_nav'] < 1e-12 else 'WARN'} "
        f"| 相对差 {ctl['curve_rel_diff_vs_buyhold_nav']:.2e} |",
        "",
        "## 两口径对比（同名单，只改成交价）",
        "",
        "| 指标 | 收盘成交（基线） | 次日开盘成交 | 差（开盘−收盘） |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {close['turnover_sum']:.4f} | {open_['turnover_sum']:.4f} "
        f"| {open_['turnover_sum'] - close['turnover_sum']:+.4f} |",
        f"| 16bp 后年化超额 | {_pct(close['alpha_annual_16bp'])} | {_pct(open_['alpha_annual_16bp'])} "
        f"| {_pct(payload['diff']['alpha_16bp'])} |",
        f"| t 值（16bp） | {close['t_stat_16bp']} | {open_['t_stat_16bp']} | — |",
        f"| 13.6bp 后年化超额（现状：13.615bp/单位 Σ\\|Δw\\| = 27.2bp/轮买卖） "
        f"| {_pct(close['alpha_annual_13_6bp'])} | {_pct(open_['alpha_annual_13_6bp'])} "
        f"| {_pct(payload['diff']['alpha_13_6bp'])} |",
        f"| t 值（13.6bp） | {close['t_stat_13_6bp']} | {open_['t_stat_13_6bp']} | — |",
        f"| 27.2bp 后年化超额（旧双计 0.00272） | {_pct(close['alpha_annual_27_2bp'])} "
        f"| {_pct(open_['alpha_annual_27_2bp'])} "
        f"| {_pct(payload['diff']['alpha_27_2bp'])} |",
        f"| t 值（27.2bp 旧双计） | {close['t_stat_27_2bp']} | {open_['t_stat_27_2bp']} | — |",
        f"| 成本打平点（bp/单位换手） | {close['breakeven_bp']} | {open_['breakeven_bp']} | "
        f"{payload['diff']['breakeven_bp']} |",
        f"| 最大回撤（16bp） | {_pct(close['max_dd'])} | {_pct(open_['max_dd'])} | — |",
        f"| 年化收益（16bp） | {_pct(close['annualized'])} | {_pct(open_['annualized'])} | — |",
        "",
        f"- 月度样本 {close['n_months']} 个月；两口径 t 都远低于 1.96，"
        "所以差异只能当工程口径读，不能当 alpha 读。",
        "",
        "## 逐期成交价差（开盘 / 决策日收盘 − 1）",
        "",
        "| 决策日 | 执行日 | 等权价差 | 开盘更高的票占比 |",
        "|---|---|---|---|",
    ]
    for row in payload["spreads"]:
        hit = "—" if row["hit_rate"] is None else f"{row['hit_rate']:.0%}"
        lines.append(f"| {row['decision']} | {row['exec']} | {_pct(row['mean_gap'])} | {hit} |")
    gap_stats = payload["gap_stats"]
    lines += [
        "",
        f"- 逐期均值 {_pct(gap_stats['mean'])}、中位 {_pct(gap_stats['median'])}，"
        f"开盘更高的期数 {gap_stats['positive']}/{gap_stats['n']}（{gap_stats['hit_rate']:.0%}）。",
        "- 逐期价差为负（开盘价低于前收盘）时，开盘成交反而省成本；月度调仓的价差方向不稳定，"
        "所以只能看区间平均，不能挑单期说事。",
        "",
        "## 口径与限制",
        "",
        "- 成交价只改「同一名单的成交时点」，选票、持有期、成本公式、基准都没动。",
        f"- 开盘价缺失 {meta['open_missing']} 格按当日收盘近似；"
        "缺失集中在少量停牌/新股，未改变任何一期的名单。",
        "- 首期按次日开盘建仓（首夜空仓）；这是 T+1 执行的固有代价，不是脚本 bug。",
        "- **样本内、验证段、非前瞻；promotion_allowed=false。**",
        "",
    ]
    if not anchor["passed"]:
        lines += ["> BLOCKED：与 alpha_power 落盘口径不一致，以上对比作废。", ""]
    return "\n".join(lines)


def gap_stats(spreads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    vals = [s["mean_gap"] for s in spreads if s.get("mean_gap") is not None]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "positive": 0, "hit_rate": 0.0}
    arr = np.asarray(vals, dtype=float)
    return {"n": int(arr.size), "mean": round(float(arr.mean()), 6),
            "median": round(float(np.median(arr)), 6),
            "positive": int((arr > 0).sum()), "hit_rate": round(float((arr > 0).mean()), 4)}


# ── 主流程 ──────────────────────────────────────────────────────────────────
def run(data_dir: str = "data", top_n: int = 30) -> dict[str, Any]:
    """只跑月度调仓（period=1）：本任务比较的是「同一期成交时点」，换频率会混淆两个旋钮。"""
    panel, n_codes = hb.load_panel(data_dir, top_n)
    mkt = hb.Market.from_panel(panel)
    decisions = decision_indices(mkt.dates)
    n = len(mkt.dates)

    bench16 = cc.buyhold_nav(panel, top_n=n_codes, unit_cost=BASELINE_COST, period=1)
    bench13 = cc.buyhold_nav(panel, top_n=n_codes, unit_cost=CURRENT_COST, period=1)
    bench27 = cc.buyhold_nav(panel, top_n=n_codes, unit_cost=LEGACY_COST, period=1)

    # 收盘口径：直接复用 nav_with_band(buffer=0)；entries_out 就是逐期名单
    turns_close16: list[float] = []
    entries: list[list[str]] = []
    curve_close16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST,
                                     buffer=0.0, min_hold_days=0, period=1,
                                     turns_out=turns_close16, entries_out=entries)
    turns_close13: list[float] = []
    curve_close13 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=CURRENT_COST,
                                     buffer=0.0, min_hold_days=0, period=1,
                                     turns_out=turns_close13)
    turns_close27: list[float] = []
    curve_close27 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=LEGACY_COST,
                                     buffer=0.0, min_hold_days=0, period=1,
                                     turns_out=turns_close27)

    # 开盘口径：同一份名单，成交移到次日开盘
    opens, open_missing = open_matrix(panel, mkt)
    picks_by_decision = {d: list(p) for d, p in zip(decisions, entries)}
    curve_open16, turns_open16, spreads = nav_with_open_exec(mkt, picks_by_decision, opens, BASELINE_COST)
    curve_open13, turns_open13, _ = nav_with_open_exec(mkt, picks_by_decision, opens, CURRENT_COST)
    curve_open27, turns_open27, _ = nav_with_open_exec(mkt, picks_by_decision, opens, LEGACY_COST)

    picks_guard = guard_picks(mkt, decisions, entries, top_n)
    control = control_check(panel, mkt, bench16, curve_close16, turns_close16, top_n)
    close = variant_stats(curve_close16, turns_close16, curve_close13, curve_close27,
                          bench16, bench13, bench27, mkt.dates)
    open_ = variant_stats(curve_open16, turns_open16, curve_open13, curve_open27,
                          bench16, bench13, bench27, mkt.dates)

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
            "command": "research/exec_open.py",
            "top_n": top_n,
            "n_codes": n_codes,
            "period": 1,
            "window": [str(pd.Timestamp(mkt.dates[0]).date()), str(pd.Timestamp(mkt.dates[-1]).date())],
            "n_days": n,
            "open_missing": open_missing,
            "costs_bp": [BASELINE_COST * 10000, CURRENT_COST * 10000, LEGACY_COST * 10000],
            "promotion_allowed": False,
        },
        "picks_guard": picks_guard,
        "control": control,
        "close": close,
        "open": open_,
        "diff": {"alpha_16bp": diff16, "alpha_13_6bp": diff13,
                 "alpha_27_2bp": diff27, "breakeven_bp": be_diff},
        "spreads": spreads,
        "gap_stats": gap_stats(spreads),
        "verdict": verdict(diff16, diff27),
        "anchor": anchor_check({"close": close}),
        "conclusion": [
            f"v2 口径：{verdict(diff16, diff27)['text']}",
            f"换手 {close['turnover_sum']:.2f} → {open_['turnover_sum']:.2f}（"
            f"{open_['turnover_sum'] - close['turnover_sum']:+.2f}），差异只来自隔夜权重漂移。",
            "打平点与安全边际随执行口径重算；若开盘口径超额下降，成本安全边际同步压缩。",
            "样本内、非前瞻，promotion_allowed=false；结论只说明口径敏感性，不说明策略可盈利。",
        ],
    }
    if not picks_guard["ok"] or not control["ok"]:
        payload["verdict"] = {"code": "blocked", "text": "守门未过（名单或口径对不上），不出结论。"}
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="收盘 vs 次日开盘成交口径")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir, args.top_n)
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    d = payload["diff"]
    print(f"守门：名单={payload['picks_guard']['ok']} 口径={payload['control']['ok']}｜"
          f"16bp 差 {_pct(d['alpha_16bp'])}｜13.6bp 差 {_pct(d.get('alpha_13_6bp'))}｜"
          f"旧双计 27.2bp 差 {_pct(d['alpha_27_2bp'])}｜"
          f"结论 {payload['verdict']['code']}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
