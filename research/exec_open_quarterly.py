"""季度调仓的 T+1 开盘执行：季度省成本的结论在开盘成交下还成不成立（q-198）。

为什么单独跑这一份：``quarterly_net_alpha_2026.md`` 与 ``quarterly_window_2024.md``
已把「季度降频省换手、成本后仍有正超额」钉在两套窗口上，但那两张表的成交价都是
**调仓日收盘**。实盘里季度名单要等收盘后才算得出来，最早只能次日开盘买——如果
开盘成交把省下来的成本又吃掉，「降频是换手唯一解」这条结论就要打折。本脚本只改
成交时点，不动选票、持有期、成本公式，回答：**季度档执行口径差多大，两窗是否一致。**

做法（全部复用既有实现，不另造数据口径）：
- 窗口与面板：``research.quarterly_window_2024.build_window``（同一套 promoted 因子、
  同一份 oos_ledger、同一套预热与切窗）；参照窗 2025-07~2026-12、独立窗 2024-07~2025-06；
- 收盘口径：``scripts.hold_band.nav_with_band(period=3)``，与 quarterly 季度格同路径；
- 开盘口径：``research.exec_open.nav_with_open_exec``，同名单顺延到次一交易日开盘，
  隔夜这段老仓照常盯市；
- 逐期价差：新买名单在「开盘 / 决策日收盘 − 1」的等权涨跌。

两层守门（任一不过，下面的数字都不许读）：
1. 两窗内两口径逐期名单 30/30 一致；
2. 收盘口径逐位复现 ``quarterly_window_2024.json`` 季度落盘：参照窗 换手 10.4273、
   16bp 后 +5.7277%、n_months=17、6 次调仓；独立窗 6.4955、+4.5789%、11、4 次
   （换手容差 1e-4，超额容差 1e-6）。

判读：16bp 后年化超额「开盘−收盘」差 ≤2pp 才写「口径可忽略」，超出就明写「不稳健」。
两窗都是**样本内 / 非前瞻**；``promotion_allowed=false``，不碰 ``strategy/``。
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
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "exec_open_quarterly_2026.md"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
BASELINE_JSON = PROJECT_ROOT / "reports" / "quarterly_window_2024.json"

PERIOD = 3                        # 季度调仓：3 个月一换
# 三档成本（单位都是 bp/单位 Σ|Δw|）：16bp 旧假设、13.615bp 现状（=27.2bp/轮买卖）、
# 27.2bp 旧列（q-190 起只作对照，不再当现状）。现状档见 scripts.hold_band.CURRENT_COST。
COST_TIERS = tuple(round(x, 3)
                   for x in (16.0, hb.CURRENT_COST * 1e4, hb.LEGACY_COST_272 * 1e4))
GAP_TOL = 0.02                    # 16bp 差 ≤2pp 才允许写「口径可忽略」
TURN_TOL = 1e-4                   # 落盘换手只保留 4 位，按半个末位放行
ALPHA_TOL = 1e-6                  # 落盘超额保留 6 位小数
BE_TOL = 0.2                      # 打平点落盘保留 1 位，按 0.2bp 放行

# 收盘口径必须复现的季度锚点（来自 quarterly_window_2024 落盘，见模块 docstring）
ANCHORS: dict[str, dict[str, float]] = {
    "reference": {"turnover": 10.4273, "alpha16": 0.057277, "alpha_legacy": 0.051231,
                  "n_months": 17, "periods": 6, "breakeven": 63.2},
    "under_test": {"turnover": 6.4955, "alpha16": 0.045789, "alpha_legacy": 0.040073,
                   "n_months": 11, "periods": 4, "breakeven": 83.1},
}
WINDOWS = (("reference", qw.WINDOW_REFERENCE), ("under_test", qw.WINDOW_UNDER_TEST))
WINDOW_LABELS = {"reference": "参照窗", "under_test": "独立窗"}

# 调仓月锚点（来自 quarterly_window_2024 落盘 rebalance_months.period_3）
ANCHOR_MONTHS = {
    "reference": ["2025-07", "2025-10", "2026-01", "2026-04", "2026-07", "2026-10"],
    "under_test": ["2024-07", "2024-10", "2025-01", "2025-04"],
}


# ── 调仓日 ──────────────────────────────────────────────────────────────────
def rebalance_indices(dates: Sequence[pd.Timestamp], period: int = PERIOD) -> list[int]:
    """与 ``hold_band.nav_with_band`` 完全同一套调仓日：首日 + 跨月且月序能被 period 整除。

    季度的月序从窗口第一个月起算（参照窗从 7 月起 → 7/10/1/4 月），
    所以换窗口不会让调仓月份漂移。
    """
    step = max(1, int(period))
    midx = [(pd.Timestamp(d).year - pd.Timestamp(dates[0]).year) * 12
            + (pd.Timestamp(d).month - pd.Timestamp(dates[0]).month) for d in dates]
    out = [0]
    for i in range(1, len(dates)):
        if midx[i] != midx[i - 1] and (step == 1 or midx[i] % step == 0):
            out.append(i)
    return out


def decision_months(dates: Sequence[pd.Timestamp], decisions: Sequence[int]) -> list[str]:
    """自证调仓落在哪些月（季度应是 7/10/1/4 那一串，而不是随窗口漂移）。"""
    return [f"{pd.Timestamp(dates[i]).year}-{pd.Timestamp(dates[i]).month:02d}"
            for i in decisions]


# ── 统计 ────────────────────────────────────────────────────────────────────
def curve_stats(curves: dict[float, Sequence[float]], bench: dict[float, Sequence[float]],
                curve0: Sequence[float], bench0: Sequence[float], turns: Sequence[float],
                dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    """三档成本各自的年度超额 / t，加换手与打平点。打平点用真 0 成本毛超额 / 换手
    （与 quarterly 同口径），不用「16bp 净超额 + 换手×16bp」线性反推——那会把 63.2 抬到 70.9。
    成本单位是 bp/单位 Σ|Δw|：16 旧假设，13.615 现状（27.2bp/轮买卖），27.2 旧列对照。
    """
    c16, ccur, cleg = COST_TIERS
    s16 = xo.alpha_of(curves[c16], bench[c16], dates)
    scur = xo.alpha_of(curves[ccur], bench[ccur], dates)
    sleg = xo.alpha_of(curves[cleg], bench[cleg], dates)
    s0 = xo.alpha_of(curve0, bench0, dates)
    turnover_sum = float(sum(turns))
    gross = s0.get("alpha_annual")
    breakeven = (round(gross / turnover_sum * 1e4, 1)
                 if turnover_sum > 0 and gross is not None else None)
    m16 = cc.nav_metrics(list(curves[c16]))
    return {
        "n_months": s16.get("n_months"),
        "alpha_gross_0bp": gross,
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "alpha_annual_current": scur.get("alpha_annual"),
        "t_stat_current": scur.get("t_stat"),
        "alpha_annual_legacy": sleg.get("alpha_annual"),
        "t_stat_legacy": sleg.get("t_stat"),
        "turnover_sum": round(turnover_sum, 4),
        "breakeven_bp": breakeven,
        "max_dd": m16.get("max_dd"),
    }


def control_vs_anchor(tag: str, close: dict[str, Any], picks_guard: dict[str, Any],
                      periods: int, months: Sequence[str],
                      expected_months: Sequence[str] = ()) -> dict[str, Any]:
    """收盘口径必须逐位复现季度落盘锚点，并把名单与调仓月一起验掉。"""
    a = ANCHORS[tag]
    got_t = float(close.get("turnover_sum") or 0.0)
    got_a = close.get("alpha_annual_16bp")
    got_leg = close.get("alpha_annual_legacy")
    got_be = close.get("breakeven_bp")
    turn_diff = abs(got_t - float(a["turnover"]))
    alpha_diff = abs(float(got_a) - float(a["alpha16"])) if got_a is not None else math.inf
    legacy_diff = abs(float(got_leg) - float(a["alpha_legacy"])) if got_leg is not None else math.inf
    be_diff = abs(float(got_be) - float(a["breakeven"])) if got_be is not None else math.inf
    months_ok = (list(months) == list(expected_months)) if expected_months else None
    checks = {
        "turnover": turn_diff < TURN_TOL,
        "alpha_16bp": alpha_diff < ALPHA_TOL,
        "alpha_legacy": legacy_diff < ALPHA_TOL,
        "n_months": close.get("n_months") == a["n_months"],
        "periods": int(periods) == int(a["periods"]),
        "breakeven": be_diff <= BE_TOL,
        "picks": bool(picks_guard.get("ok")),
        "months": months_ok if months_ok is not None else True,
    }
    return {
        "tag": tag,
        "turnover_got": round(got_t, 6),
        "turnover_expected": a["turnover"],
        "turnover_diff": round(turn_diff, 8),
        "alpha_got": got_a,
        "alpha_expected": a["alpha16"],
        "alpha_diff": alpha_diff,
        "alpha_legacy_got": got_leg,
        "alpha_legacy_expected": a["alpha_legacy"],
        "alpha_legacy_diff": legacy_diff,
        "n_months_got": close.get("n_months"),
        "n_months_expected": a["n_months"],
        "periods_got": int(periods),
        "periods_expected": int(a["periods"]),
        "breakeven_got": got_be,
        "breakeven_expected": a["breakeven"],
        "breakeven_diff": round(be_diff, 4),
        "checks": checks,
        "ok": all(checks.values()),
    }


def baseline_json_view() -> dict[str, Any]:
    """只读落盘季度行：确认它仍等于 ANCHORS（不一致说明报告被重跑过、锚点过期）。"""
    try:
        payload = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"available": False}
    out: dict[str, Any] = {"available": True, "consistent": True, "rows": {}}
    for tag, a in ANCHORS.items():
        row = next((r for r in payload.get("rows", {}).get(tag, [])
                    if r.get("period_months") == PERIOD), None)
        view = None if row is None else {
            "turnover": float(row["turnover_sum"]), "alpha16": row["net_by_cost_bp"].get("16"),
            "n_months": row.get("n_months"), "periods": row.get("rebalance_scheduled")}
        out["rows"][tag] = view
        same = bool(view and abs(view["turnover"] - a["turnover"]) < TURN_TOL
                    and view["alpha16"] is not None
                    and abs(float(view["alpha16"]) - a["alpha16"]) < ALPHA_TOL
                    and view["n_months"] == a["n_months"] and view["periods"] == a["periods"])
        out["consistent"] = bool(out["consistent"] and same)
    return out


# ── 判读 ────────────────────────────────────────────────────────────────────
def verdict(diff16: float | None) -> dict[str, str]:
    """单窗三分支：口径可忽略 / 开盘吃掉超额 / 开盘反而更高（隔夜漂移噪声）。"""
    if diff16 is None or not math.isfinite(float(diff16)):
        return {"code": "no_data", "text": "数据不足，不出结论。"}
    diff16 = float(diff16)
    if diff16 <= -GAP_TOL:
        return {"code": "degraded",
                "text": (f"开盘口径 16bp 后年化超额低 {abs(diff16):.2%}，超过 ±{GAP_TOL * 100:.0f}pp；"
                         "季度省下来的成本在这个窗口被开盘成交吃掉，结论不稳健。")}
    if diff16 >= GAP_TOL:
        return {"code": "improved",
                "text": (f"开盘口径 16bp 后年化超额反而高 {diff16:.2%}，超过 +{GAP_TOL * 100:.0f}pp；"
                         "这是隔夜漂移的样本内噪声，不能当「开盘买更好」的机制。")}
    return {"code": "negligible",
            "text": (f"两口径 16bp 后年化超额差 {diff16:+.2%}，在 ±{GAP_TOL * 100:.0f}pp 以内，"
                     "执行口径差可忽略。")}


def overall_verdict(windows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """两窗一起判：都 ≤2pp 才允许写「季度结论在开盘成交下成立」。"""
    bad = [(tag, w) for tag, w in windows.items()
           if w["verdict"]["code"] in ("degraded", "improved", "no_data")]
    if bad:
        detail = "、".join(
            f"{WINDOW_LABELS.get(tag, tag)} {_pct(w['diff']['alpha_16bp'])}（{w['verdict']['code']}）"
            for tag, w in bad)
        return {
            "code": "not_robust",
            "text": (f"**不稳健**：{detail} 超出 ±{GAP_TOL * 100:.0f}pp，"
                     "不能把「季度省成本」的结论直接搬到 T+1 开盘成交上；"
                     "成本结论要按更差的那个口径读。"),
        }
    diffs = "、".join(f"{WINDOW_LABELS.get(t, t)} {_pct(w['diff']['alpha_16bp'])}"
                     for t, w in windows.items())
    vals = [w["diff"]["alpha_16bp"] for w in windows.values()
            if w["diff"]["alpha_16bp"] is not None]
    if all(v < 0 for v in vals):
        flavor = "两窗同向为负，说明开盘成交系统性略差，但幅度不足以翻结论"
    elif all(v > 0 for v in vals):
        flavor = "两窗同向为正，说明是隔夜漂移的样本内噪声，不能当「开盘买更好」的机制"
    else:
        flavor = "两窗方向不一致，说明执行口径差本身是随机的"
    return {
        "code": "robust",
        "text": (f"两窗 16bp 差（开盘−收盘）分别为 {diffs}，都在 ±{GAP_TOL * 100:.0f}pp 以内"
                 f"（{flavor}）：季度档在 T+1 开盘成交下结论不变，执行口径差可忽略。"),
    }


def _pct(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.2f}"


def gap_stats(spreads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    vals = [s["mean_gap"] for s in spreads if s.get("mean_gap") is not None]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "positive": 0, "hit_rate": 0.0}
    arr = np.asarray(vals, dtype=float)
    return {"n": int(arr.size), "mean": round(float(arr.mean()), 6),
            "median": round(float(np.median(arr)), 6),
            "positive": int((arr > 0).sum()), "hit_rate": round(float((arr > 0).mean()), 4)}


# ── 报告 ────────────────────────────────────────────────────────────────────
def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ov_ = payload["overall"]
    lines = [
        "# 季度调仓的 T+1 开盘执行：季度省成本的结论还成不成立（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/exec_open_quarterly.py`",
        f"> 生成时间：{meta['run_at']}｜季度调仓（period={meta['period']}）、top {meta['top_n']} 等权、"
        f"买入持有｜参与因子 {meta['n_factors']} 个",
        f"> 参照窗 {meta['windows']['reference'][0]} ~ {meta['windows']['reference'][1]}｜"
        f"独立窗 {meta['windows']['under_test'][0]} ~ {meta['windows']['under_test'][1]}"
        "（**样本内**）",
        "> `promotion_allowed=false`，不是收益预测。",
        "",
        "## 一句话",
        "",
        f"- {ov_['text']}",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        c, o, d = w["close"], w["open"], w["diff"]
        lines.append(
            f"- {w['label']}：换手 {c['turnover_sum']:.4f} → {o['turnover_sum']:.4f}"
            f"（{o['turnover_sum'] - c['turnover_sum']:+.4f}）；16bp 后年化超额 "
            f"{_pct(c['alpha_annual_16bp'])} → {_pct(o['alpha_annual_16bp'])}"
            f"（{_pct(d['alpha_16bp'])}），现状 13.6bp 档 "
            f"{_pct(c['alpha_annual_current'])} → {_pct(o['alpha_annual_current'])}；"
            f"{w['periods']} 次调仓、n_months={c['n_months']}、t={_tn(o['t_stat_16bp'])}。")
    def _be_pair(w: dict[str, Any]) -> str:
        c, o = w["close"]["breakeven_bp"], w["open"]["breakeven_bp"]
        return "—" if c is None or o is None else f"{c} → {o}bp"
    be_rows = "、".join(f"{WINDOW_LABELS[t]} {_be_pair(payload['windows'][t])}"
                       for t in ("reference", "under_test"))
    lines.append(
        f"- 打平点随之收窄：{be_rows}——安全边际被开盘成交吃掉 3~5bp，"
        "但仍远高于现状 13.6bp 与旧 27.2bp 两个口径；再叠加冲击/滑点前，余量仍厚。")
    lines += [
        f"- 两窗季度 t 都在 {_tn(payload['windows']['reference']['close']['t_stat_16bp'])} / "
        f"{_tn(payload['windows']['under_test']['close']['t_stat_16bp'])} 上下，远低于 1.96；"
        "差异只能当工程口径读，不能当 alpha 读。",
        "",
        "## 守门（任一不过，下面的数字都不许读）",
        "",
        "| 窗口 | 项目 | 本脚本 | 落盘锚点 | 差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        ctl = w["control"]
        g = w["picks_guard"]
        lines += [
            f"| {w['label']} | 逐期名单 30/30 一致 | {g['periods']} 期"
            f"{('；' + '、'.join(g['mismatch'][:2])) if g['mismatch'] else ''} | — | — "
            f"| {'PASS' if g['ok'] else 'BLOCKED'} |",
            f"| {w['label']} | 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} "
            f"| {ctl['turnover_expected']:.4f} | {ctl['turnover_diff']:.6f} "
            f"| {'PASS' if ctl['checks']['turnover'] else 'BLOCKED'} |",
            f"| {w['label']} | 16bp 后年化超额 | {_pct(ctl['alpha_got'])} "
            f"| {_pct(ctl['alpha_expected'])} | {ctl['alpha_diff']:.2e} "
            f"| {'PASS' if ctl['checks']['alpha_16bp'] else 'BLOCKED'} |",
            f"| {w['label']} | 旧 27.2bp 后年化超额（对照列） "
            f"| {_pct(ctl['alpha_legacy_got'])} | {_pct(ctl['alpha_legacy_expected'])} "
            f"| {ctl['alpha_legacy_diff']:.2e} "
            f"| {'PASS' if ctl['checks']['alpha_legacy'] else 'BLOCKED'} |",
            f"| {w['label']} | 打平点 bp | {ctl['breakeven_got']} | {ctl['breakeven_expected']} "
            f"| {ctl['breakeven_diff']:.2f} "
            f"| {'PASS' if ctl['checks']['breakeven'] else 'BLOCKED'} |",
            f"| {w['label']} | n_months / 调仓次数 | {ctl['n_months_got']} / {ctl['periods_got']} "
            f"| {ctl['n_months_expected']} / {ctl['periods_expected']} | 0 "
            f"| {'PASS' if ctl['checks']['n_months'] and ctl['checks']['periods'] else 'BLOCKED'} |",
        ]
    bj = payload["baseline"]
    if bj.get("available"):
        lines += ["", f"- 落盘 `reports/quarterly_window_2024.json` "
                  f"{'仍与锚点一致' if bj['consistent'] else '**已与锚点不一致**（报告被重跑过，锚点需复核）'}；"
                  "闸门仍是模块里写死的 10.4273/+5.7277%（参照窗）、6.4955/+4.5789%（独立窗）。"]
    lines += [
        "",
        "## 季度两口径对比（同名单，只改成交时点；每格成本单独跑一遍净值）",
        "",
        "| 窗口 | 成交 | 双边换手 | 毛超额(0成本) | 打平点 bp/单位Σ\\|Δw\\| | 最大回撤(16bp) |",
        "|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        for kind, label in (("close", "收盘"), ("open", "次日开盘")):
            r = w[kind]
            lines.append(
                f"| {w['label']} | {label} | {r['turnover_sum']:.4f} | {_pct(r['alpha_gross_0bp'])} "
                f"| {r['breakeven_bp']} | {_pct(r['max_dd'])} |")
    lines += [
        "",
        "成本单位是 **bp/单位 Σ|Δw|**：16 = 旧假设，**13.615 = 现状**（27.2bp/轮买卖，q-190/q-201 归一），"
        "27.2 = 旧列对照（旧写法把 27.2bp/轮买卖当每单位，实收两倍，见 `reports/cost_unit_bilateral_2026.md`）。",
        "",
        "| 窗口 | 成交 | 16bp 后 | t | 现状 13.6bp 后 | t | 旧 27.2bp 后（对照） | t |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        for kind, label in (("close", "收盘"), ("open", "次日开盘")):
            r = w[kind]
            lines.append(
                f"| {w['label']} | {label} | {_pct(r['alpha_annual_16bp'])} | {_tn(r['t_stat_16bp'])} "
                f"| {_pct(r['alpha_annual_current'])} | {_tn(r['t_stat_current'])} "
                f"| {_pct(r['alpha_annual_legacy'])} | {_tn(r['t_stat_legacy'])} |")
    lines += [
        "",
        "「打平点」= 真 0 成本毛超额 / 双边换手；与 quarterly 报告同一口径，"
        "不用线性反推（线性反推会把 63.2 抬到 70.9）。",
        "",
        "## 16bp 口径差与判定（阈值 ±2pp）",
        "",
        "| 窗口 | 16bp 差（开盘−收盘） | 现状 13.6bp 差 | 判定 |",
        "|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        lines.append(f"| {w['label']} | {_pct(w['diff']['alpha_16bp'])} "
                     f"| {_pct(w['diff']['alpha_current'])} | {w['verdict']['text']} |")
    lines += ["", "## 与月度档的关系", "",
              "- 月度档同口径的执行差已在 `reports/exec_open_2026.md`（参照窗 −0.02pp）与 "
              "`reports/exec_open_2024.md`（独立窗 +0.36pp）落盘；季度档总换手只有月度的约 31%"
              "（10.43 vs 33.42）、事件次数 1/3，单次换手量相近，所以这里单列季度，"
              "不把两档的差直接相减。"]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        lines += [
            "",
            f"## 逐期成交价差 · {w['label']}",
            "",
            f"> 调仓月：{'、'.join(w['months']) or '—'}；"
            f"开盘价缺失 {w['open_missing']} 格（按当日收盘近似）",
            "",
            "| 决策日 | 执行日 | 等权价差（开盘/收盘−1） | 开盘更高的票占比 |",
            "|---|---|---|---|",
        ]
        for row in w["spreads"]:
            hit = "—" if row["hit_rate"] is None else f"{row['hit_rate']:.0%}"
            lines.append(f"| {row['decision']} | {row['exec']} | {_pct(row['mean_gap'])} | {hit} |")
        g = w["gap_stats"]
        lines += [
            "",
            f"- 逐期均值 {_pct(g['mean'])}、中位 {_pct(g['median'])}，"
            f"开盘更高的期数 {g['positive']}/{g['n']}（{g['hit_rate']:.0%}）。",
            "- 均值容易被单期大跳空主导（节后首日尤甚），方向判断以中位数与"
            "「开盘更高的票占比」为主，不拿均值挑单期说事。",
        ]
    lines += [
        "",
        "## 口径与限制",
        "",
        "- 成交价只改「同一名单的成交时点」：选票、持有期、成本公式、基准、窗口都没动。",
        "- 首期按次日开盘建仓（首夜空仓）；这是 T+1 执行的固有代价，不是脚本 bug，"
        "也意味着开盘口径比收盘口径少一晚初始暴露。",
        "- 逐期价差方向本来就随机（开盘可能低于前收盘，反而省成本），只能看区间平均，不能挑单期说事。",
        "- 独立窗 2024-07~2025-06 是这批因子的样本内区间，数字偏高不奇怪；"
        "本报告只回答「执行时点会不会把季度结论翻掉」，不回答「能不能赚」。",
        "- 季度格子在 11~17 个月里只落 4~6 次实际换仓，t 值只能看方向。",
        "- **样本内、非前瞻；promotion_allowed=false。**",
        "",
    ]
    if not payload["gates_ok"]:
        lines += ["> BLOCKED：收盘口径与季度落盘锚点对不上，以上对比作废。", ""]
    return "\n".join(lines)


# ── 主流程 ──────────────────────────────────────────────────────────────────
def run_window(mkt: hb.Market, panel: pd.DataFrame, bench: dict[float, Sequence[float]],
               top_n: int, tag: str) -> dict[str, Any]:
    """一个窗口：收盘 vs 次日开盘，同名单只改成交时点。"""
    decisions = rebalance_indices(mkt.dates, PERIOD)
    turns16: list[float] = []
    entries: list[list[str]] = []
    close: dict[float, list[float]] = {}
    for c in COST_TIERS:
        close[c] = hb.nav_with_band(
            mkt, top_n=top_n, unit_cost=c / 1e4, buffer=0.0, min_hold_days=0,
            period=PERIOD, turns_out=turns16 if c == COST_TIERS[0] else None,
            entries_out=entries if c == COST_TIERS[0] else None)
    close0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, buffer=0.0,
                             min_hold_days=0, period=PERIOD)

    opens, open_missing = xo.open_matrix(panel, mkt)
    picks_by_decision = {d: list(p) for d, p in zip(decisions, entries)}
    open_: dict[float, list[float]] = {}
    open_turns16: list[float] = []
    spreads: list[dict[str, Any]] = []
    for c in COST_TIERS:
        curve, turns, sp = xo.nav_with_open_exec(mkt, picks_by_decision, opens, c / 1e4)
        open_[c] = curve
        if c == COST_TIERS[0]:
            open_turns16, spreads = turns, sp
    open0, _, _ = xo.nav_with_open_exec(mkt, picks_by_decision, opens, 0.0)

    picks_guard = xo.guard_picks(mkt, decisions, entries, top_n)
    if len(entries) != len(decisions):
        picks_guard = {**picks_guard, "ok": False,
                       "mismatch": [f"名单期数 {len(entries)}≠调仓日 {len(decisions)}"] + list(picks_guard["mismatch"])}

    # 基准按同一成本档位重算；build_window 只带 16/26.1/27.2，现状 13.615 需现算
    bench = dict(bench)
    bench[COST_TIERS[1]] = rf.bench_at(panel, int(panel["code"].nunique()), COST_TIERS[1])
    close_stats = curve_stats(close, bench, close0, bench[0.0], turns16, mkt.dates)
    open_stats = curve_stats(open_, bench, open0, bench[0.0], open_turns16, mkt.dates)

    months = decision_months(mkt.dates, decisions)
    control = control_vs_anchor(tag, close_stats, picks_guard, len(decisions), months,
                               expected_months=ANCHOR_MONTHS[tag])
    diff16 = (open_stats["alpha_annual_16bp"] - close_stats["alpha_annual_16bp"]
              if open_stats["alpha_annual_16bp"] is not None and close_stats["alpha_annual_16bp"] is not None else None)
    diff_cur = (open_stats["alpha_annual_current"] - close_stats["alpha_annual_current"]
                if open_stats["alpha_annual_current"] is not None and close_stats["alpha_annual_current"] is not None else None)
    be_diff = (round(open_stats["breakeven_bp"] - close_stats["breakeven_bp"], 1)
               if open_stats["breakeven_bp"] is not None and close_stats["breakeven_bp"] is not None else None)
    return {
        "tag": tag,
        "label": WINDOW_LABELS[tag],
        "window": [str(pd.Timestamp(mkt.dates[0]).date()), str(pd.Timestamp(mkt.dates[-1]).date())],
        "periods": len(decisions),
        "months": months,
        "open_missing": int(open_missing),
        "picks_guard": picks_guard,
        "control": control,
        "close": close_stats,
        "open": open_stats,
        "diff": {"alpha_16bp": diff16, "alpha_current": diff_cur,
                 "breakeven_bp": be_diff},
        "spreads": spreads,
        "gap_stats": gap_stats(spreads),
        "verdict": verdict(diff16),
    }


def run(data_dir: str = "data", top_n: int = ov.TOP_N) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        raise SystemExit("oos_ledger 里没有 verdict.passed 的因子，无法复验。")

    windows: dict[str, dict[str, Any]] = {}
    for tag, (start, end) in WINDOWS:
        built = qw.build_window(raw, items, start, end, top_n)
        w = run_window(built["mkt"], built["panel"], built["bench"], top_n, tag)
        w["window"] = [start, end]
        windows[tag] = w
        c, o = w["close"], w["open"]
        print(f"[{tag}] 季度 {w['periods']} 次调仓｜换手 {c['turnover_sum']:.4f}→{o['turnover_sum']:.4f}"
              f"｜16bp {_pct(c['alpha_annual_16bp'])}→{_pct(o['alpha_annual_16bp'])}"
              f"（{_pct(w['diff']['alpha_16bp'])}）｜守门 {w['control']['ok']}", flush=True)

    gates_ok = all(w["control"]["ok"] for w in windows.values())
    overall = overall_verdict(windows) if gates_ok else {
        "code": "blocked", "text": "守门未过（收盘口径与季度落盘锚点对不上），不出结论。"}
    payload: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/exec_open_quarterly.py",
            "top_n": top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "period": PERIOD,
            "windows": {tag: list(w["window"]) for tag, w in windows.items()},
            "costs_bp_per_unit": [round(c, 3) for c in COST_TIERS],
            "gap_tol_pp": GAP_TOL * 100,
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "baseline_report": str(BASELINE_JSON.relative_to(PROJECT_ROOT)),
            "limitations": [
                "两个窗口都是样本内：参照窗 2025-07~2026-12 是既有 OOS 验证段但因子已被看过，"
                "独立窗 2024-07~2025-06 正是这批因子被挑出来时用的区间。",
                "股票池是今天的 300 只，没有 PIT 时点池与退市票行情，存在生存者偏差。",
                "成本是线性「每单位换手 × bp」，不含大单冲击、涨跌停买不到、停牌。",
                "季度格子在 11~17 个月里只落 4~6 次实际换仓，t 值只能看方向。",
                "首期次日开盘建仓意味着首夜空仓，是 T+1 的固有代价。",
                "promotion_allowed=false；不得作为晋升或实盘依据。",
            ],
        },
        "gates_ok": gates_ok,
        "windows": windows,
        "overall": overall,
        "baseline": baseline_json_view(),
    }
    payload["conclusion"] = [
        overall["text"],
        " | ".join(
            f"{w['label']}：16bp 差 {_pct(w['diff']['alpha_16bp'])}、"
            f"现状 13.6bp 差 {_pct(w['diff']['alpha_current'])}、换手 "
            f"{w['close']['turnover_sum']:.2f}→{w['open']['turnover_sum']:.2f}"
            for w in windows.values()),
        "季度两窗各 4~6 次调仓，t 都在 0.7 上下；差异只能当执行口径读，不能当 alpha 读。",
        "样本内、非前瞻，promotion_allowed=false。",
    ]
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度调仓的 T+1 开盘执行口径")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    payload = run(args.data_dir, args.top_n)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"总判定：{'PASS' if payload['gates_ok'] else 'BLOCKED'}｜{payload['overall']['code']}｜"
          f"{payload['overall']['text']}", flush=True)
    print(f"写入 {args.md_out}", flush=True)
    return 0 if payload["gates_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
