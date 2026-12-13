"""打分尺度稳健性：300 只池上「rank 正态分位 − 原始百分位」多出的 +2.34pp 是机制还是相位噪声（q-429）。

来源：`reports/score_pool_size_2026.md`（q-364）。同一池子里只换尺度，300 只池的 16bp 后超额
从 +3.27% 跳到 +5.61%，差 +2.34pp，而名单平均只重合 85.7%（名次擦边换掉 4 只左右）。
那 +2.34pp 有两种完全不同的解释，必须分开：

1. **机制**：两种尺度对 8 个因子做了不可交换的平均（先平均再变换 vs 先变换再平均），
   排序真的不同，且这个差异在**任何日历锚点、任何时间段**都指向同一方向。
2. **相位噪声**：差异只在这一套「每月首个交易日调仓」的锚点上出现。排名寿命只有 3.6 个交易日
   （`score_stability_2026`），所以只要把调仓日整体挪几天，同一对尺度的差就可能翻号——
   那 +2.34pp 就是路径噪声，不能当「换成正态分位更好」的证据。

本文件只回答这一个问题，不引入新口径：
- 尺度定义、因子集合、池子、成本、净值算法全部沿用 `score_pool_size.py`
  （它自己沿用 `hold_band` / `rebalance_freq`），本文件只多两件事：
  **调仓相位平移**（`rebalance_offset.offset_schedule`，±交易日）与**前后半段拆解**。
- 锚点：offset=0 时 raw 必须复现 33.4192 / +3.27% / 25.8bp，norm 必须复现 33.4106 / +5.61% / 32.8bp，
  且净值与 `hold_band.nav_with_band(period=1)` 逐点相同（相对差 <1e-12）。对不上不出结论。

**预注册判据（跑数之前就写死在下面，不随结果改）**：

- 判「机制」要同时满足五条：
  (a) 7 个相位里 diff（norm−raw）为正的 ≥6 个；
  (b) 相位均值的绝对幅度 ≥ 1.0pp；
  (c) 相位极差 ≤ 2×|相位均值|（幅度不被抖动吞掉）；
  (d) 逐月配对差（18 个月）|t| ≥ 1.96；
  (e) 前半段、后半段的 diff 同号且都 ≥0.5pp。
- 判「相位噪声」满足任一条：
  (a) 相位为正的 ≤4/7；(b) |相位均值| < 0.5pp；(c) 前后半段 diff 反号。
- 其余写「不可判定（弱）」，并说明卡在哪一条。
- 名单位次只作解释，不参与判定：重合度高不等于尺度差异小，重合度低也不等于差异真。

样本内验证段工程拆解，不是收益预测；生产打分口径未改动；`promotion_allowed=false`。

用法::

    .venv\\Scripts\\python.exe research\\score_scale_robustness.py
    .venv\\Scripts\\python.exe research\\score_scale_robustness.py --offsets=-10,-5,0,5,10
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
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import cost_units as cu  # noqa: E402
from research import score_pool_size as sps  # noqa: E402
from research.rebalance_offset import month_starts, offset_schedule  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "score_scale_robustness_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "score_scale_robustness_2026.json"
DEFAULT_OFFSETS = "-10,-5,-3,0,3,5,10"
BASELINE_BP = cu.BASELINE_16BP_BP
POOL = 300
TOP_N = 30

# 锚点：offset=0 必须逐位复现 score_pool_size_2026.json 的 300 只池两行
ANCHOR = {
    "raw": {"turnover": 33.4192, "alpha_16bp": 0.032696, "breakeven_bp": 25.8},
    "norm": {"turnover": 33.4106, "alpha_16bp": 0.056112, "breakeven_bp": 32.8},
}
TURN_TOL = 5e-4
ALPHA_TOL = 1e-6
BREAKEVEN_TOL = 0.1
CURVE_TOL = 1e-12

# 预注册判据（见模块 docstring；改这里等于改判据，必须同步改 README 并在 decisions_log 说明）
MECH_SIGN_MIN = 6          # 7 个相位里 diff 为正的最少个数
MECH_MEAN_PP = 1.0         # 相位均值的绝对幅度门槛
MECH_SPREAD_RATIO = 2.0    # 相位极差 ≤ 2×|相位均值|
T_CRIT = 1.96
SEG_MIN_PP = 0.5
NOISE_MEAN_PP = 0.5
NOISE_SIGN_MAX = 4

SCALE_LABEL = {"raw": "原始百分位均值", "norm": "rank 正态分位均值"}


def nav_schedule_entries(mkt: hb.Market, schedule: Sequence[int], top_n: int = TOP_N,
                         unit_cost: float = hb.BASELINE_COST,
                         turns_out: list[float] | None = None,
                         entries_out: list[list[str]] | None = None,
                         stats_out: dict[str, int] | None = None) -> list[float]:
    """按显式调仓日清单再平衡的等权买入持有 NAV。

    与 `research/rebalance_offset.nav_with_schedule` 同一套逻辑（逐日盯市、空仓不前移、
    换手按 Σ|Δw|/总值、成本按单位换手扣），只多一个 ``entries_out`` 记每次调仓的实际持仓。
    offset=0 时净值必须与 `hold_band.nav_with_band(period=1)` 逐点相同——由 :func:`control_check` 守。
    """
    rebal = {int(i) for i in schedule}
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded"):
        counter.setdefault(k, 0)
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                p0, p1 = mkt.price[i - 1, mkt.cidx[c]], mkt.price[i, mkt.cidx[c]]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[mkt.cidx[c]] *= p1 / p0
        total = float(vals.sum()) if held else (curve[-1] if curve else 1.0)
        if i in rebal:
            counter["scheduled"] += 1
            picks = [c for c in (mkt.rankings.get(d) or [])[:top_n] if c in mkt.cidx]
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if turn > 0:
                    new_vals *= total / (target * len(picks))
                    counter["traded"] += 1
                vals, held = new_vals, picks
            if turns_out is not None:
                turns_out.append(float(turn))
            if entries_out is not None:
                entries_out.append([str(c) for c in picks])
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def run_cell(mkt: hb.Market, bench: Sequence[float], schedule: Sequence[int]) -> dict[str, Any]:
    """一个（尺度 × 相位）单元格：净值、换手、16bp 后超额、逐月超额对、每次调仓持仓。"""
    turns: list[float] = []
    entries: list[list[str]] = []
    counters: dict[str, int] = {}
    curve = nav_schedule_entries(mkt, schedule, top_n=TOP_N, unit_cost=BASELINE_BP / 1e4,
                                 turns_out=turns, entries_out=entries, stats_out=counters)
    stats, pairs = hb.alpha_of(curve, bench, mkt.dates)
    turnover = float(sum(turns))
    metrics = cc.nav_metrics(curve)
    return {
        "turnover_sum": round(turnover, 4),
        "alpha_annual_16bp": stats.get("alpha_annual"),
        "t_stat_16bp": stats.get("t_stat"),
        "n_months": stats.get("n_months"),
        "hit_rate": stats.get("hit_rate"),
        "breakeven_bp": sps.breakeven_alpha_power_bp(stats.get("alpha_annual"), turnover),
        "max_dd_16bp": metrics.get("max_dd"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "curve": curve,
        "pairs": pairs,
        "entries": entries,
    }


def overlap(a: Sequence[Sequence[str]], b: Sequence[Sequence[str]], top_n: int) -> dict[str, Any]:
    """按调仓序号对齐比较两次持仓名单（上市面同名的 `score_pool_size.overlap` 口径）。"""
    return sps.overlap(a, b, top_n)


def paired_diff(pairs_norm: Sequence[tuple[str, float]],
                pairs_raw: Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
    """逐月配对差：只有两边都有且同一月的才算，缺月不补 0。"""
    base = dict(pairs_raw)
    return [(k, v - base[k]) for k, v in pairs_norm if k in base]


def half_stats(pairs: Sequence[tuple[str, float]], part: int) -> dict[str, Any]:
    """前半/后半段：按月序号对半切（18 个月 → 9/9），年化均值与 t。"""
    half = len(pairs) // 2
    seg = pairs[:half] if part == 0 else pairs[half:]
    s = ap.alpha_stats(seg)
    return {"months": s.get("n_months"), "alpha_annual": s.get("alpha_annual"),
            "t_stat": s.get("t_stat"), "hit_rate": s.get("hit_rate")}


def control_check(raw0: dict[str, Any], norm0: dict[str, Any],
                  mkts: dict[str, hb.Market], panel: pd.DataFrame) -> dict[str, Any]:
    """offset=0 两重对账：与本尺度自己的 hold_band 逐点相同 + 与落盘锚点相同。

    两档必须各比各的：`hold_band` 只能复刻原始百分位那一档，拿它当 norm 的参照会把
    「尺度本来就不同」误报成「实现错」（第一版就踩了这个坑）。
    """
    rows: dict[str, Any] = {}
    for scale, cell in (("raw", raw0), ("norm", norm0)):
        ref = hb.nav_with_band(mkts[scale], top_n=TOP_N, unit_cost=BASELINE_BP / 1e4, period=1)
        n = min(len(ref), len(cell["curve"]))
        cdiff = float(np.max(np.abs(np.asarray(ref[:n]) - np.asarray(cell["curve"][:n]))) /
                      max(1e-12, abs(ref[0]))) if n else float("inf")
        anc = ANCHOR[scale]
        turn_diff = abs(float(cell["turnover_sum"]) - anc["turnover"])
        alpha_got = cell["alpha_annual_16bp"]
        alpha_diff = abs(float(alpha_got) - anc["alpha_16bp"]) if alpha_got is not None else float("inf")
        be_got = cell["breakeven_bp"]
        be_diff = abs(float(be_got) - anc["breakeven_bp"]) if be_got is not None else float("inf")
        rows[scale] = {
            "curve_rel_diff_vs_hold_band": cdiff,
            "turnover_got": cell["turnover_sum"], "turnover_expected": anc["turnover"],
            "turnover_diff": round(turn_diff, 6),
            "alpha_got": alpha_got, "alpha_expected": anc["alpha_16bp"],
            "alpha_diff": round(float(alpha_diff), 9),
            "breakeven_got": be_got, "breakeven_expected": anc["breakeven_bp"],
            "breakeven_diff": round(float(be_diff), 4),
            "ok": bool(cdiff < CURVE_TOL and turn_diff <= TURN_TOL
                       and alpha_diff <= ALPHA_TOL and be_diff <= BREAKEVEN_TOL),
        }
    # 两侧面板必须同日期同池，否则「同一池子只换尺度」不成立
    same_basis = bool(panel["code"].nunique() == len(mkts["raw"].codes))
    rows["_basis"] = {"n_codes": int(len(mkts["raw"].codes)), "n_dates": int(len(mkts["raw"].dates)),
                      "rebalance_scheduled": raw0["rebalance_scheduled"],
                      "window": [str(mkts["raw"].dates[0].date()), str(mkts["raw"].dates[-1].date())],
                      "same_basis": same_basis}
    rows["ok"] = bool(rows["raw"]["ok"] and rows["norm"]["ok"] and same_basis)
    return rows


def verdict(phases: Sequence[dict[str, Any]], seg: dict[str, Any],
            base_index: int = 0) -> dict[str, Any]:
    """按预注册判据下结论；每条判据单独给出通过/不通过，便于复核。

    t 判据取**基线相位**那一列：+2.34pp 这个主张本身就发生在每月首个交易日，
    拿别的相位（例如 −10 日）的 t 去判它属于错位取证（第一版就写错过）。
    """
    diffs = [float(p["alpha_diff_pp"]) for p in phases]
    n_pos = sum(1 for d in diffs if d > 0)
    mean_pp = float(np.mean(diffs))
    spread = float(max(diffs) - min(diffs))
    base = phases[base_index] if phases else {}
    t_diff = base.get("t_stat_diff")
    t_diff = float(t_diff) if t_diff is not None else float("nan")
    base_pp = float(base["alpha_diff_pp"]) if base.get("alpha_diff_pp") is not None else float("nan")
    front = seg["diff"]["front"]["alpha_annual"] or 0.0
    back = seg["diff"]["back"]["alpha_annual"] or 0.0
    checks = {
        "sign": {"passed": n_pos >= MECH_SIGN_MIN,
                 "detail": f"{n_pos}/{len(diffs)} 个相位为正（门槛 ≥{MECH_SIGN_MIN}）"},
        "mean": {"passed": abs(mean_pp) >= MECH_MEAN_PP,
                 "detail": f"相位均值 {mean_pp:+.2f}pp（门槛 |x| ≥ {MECH_MEAN_PP}pp）"},
        "spread": {"passed": abs(mean_pp) >= 1e-9 and spread <= MECH_SPREAD_RATIO * abs(mean_pp),
                   "detail": f"相位极差 {spread:.2f}pp（门槛 ≤ {MECH_SPREAD_RATIO}×|均值|）"},
        "t": {"passed": math.isfinite(t_diff) and abs(t_diff) >= T_CRIT,
              "detail": f"基线相位逐月配对差 t={t_diff:.2f}（门槛 |t| ≥ {T_CRIT}）"},
        "seg": {"passed": front * 100 >= SEG_MIN_PP and back * 100 >= SEG_MIN_PP,
                "detail": f"前半 {front * 100:+.2f}pp / 后半 {back * 100:+.2f}pp（门槛均 ≥ {SEG_MIN_PP}pp）"},
    }
    mech = all(c["passed"] for c in checks.values())
    noise = (n_pos <= NOISE_SIGN_MAX or abs(mean_pp) < NOISE_MEAN_PP
             or (front * back < 0))
    if mech:
        tag = "机制"
        why = "五条预注册判据全部通过：差值同号、幅度大于门槛、不被相位抖动吞掉、逐月可辨识、前后半段同向。"
    elif noise:
        hits = []
        if n_pos <= NOISE_SIGN_MAX:
            hits.append(f"相位为正只有 {n_pos}/{len(diffs)} 个")
        if abs(mean_pp) < NOISE_MEAN_PP:
            hits.append(f"相位均值 {mean_pp:+.2f}pp 低于 {NOISE_MEAN_PP}pp")
        if front * back < 0:
            hits.append("前后半段反号")
        tag = "相位噪声"
        why = "命中噪声判据：" + "；".join(hits) + "。"
    else:
        tag = "不可判定（弱）"
        failed = [k for k, c in checks.items() if not c["passed"]]
        why = "既没全过机制判据、也没命中噪声判据；没过的是 " + "、".join(failed) + "。"
    return {"tag": tag, "why": why, "checks": checks,
            "sign_pos": n_pos, "n_phases": len(diffs), "mean_pp": round(mean_pp, 3),
            "spread_pp": round(spread, 3), "t_diff": t_diff, "base_pp": round(base_pp, 3),
            "base_offset": base.get("offset_days")}


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v) * 100:+.{digits}f}%"
    return "—"


def _share(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v) * 100:.{digits}f}%"
    return "—"


def _n1(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):.{digits}f}"
    return "—"


def conclusions(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    ctl = payload["control"]
    if not ctl["ok"]:
        return ["**对照组未通过**：offset=0 既没和 `hold_band` 逐点对上、也没和 "
                "`score_pool_size_2026.json` 的 300 只池两行对上，本例结论作废，只留差异表。"]
    base = payload["phases"][payload["base_index"]]
    out.append(
        f"基线相位（每月首个交易日）：raw {_pct(base['raw']['alpha_annual_16bp'])} → "
        f"norm {_pct(base['norm']['alpha_annual_16bp'])}，差 {base['alpha_diff_pp']:+.2f}pp，"
        f"与落盘 +2.34pp 一致（换手 {base['raw']['turnover_sum']:.2f}/{base['norm']['turnover_sum']:.2f}，"
        f"名单平均重合 {_share(base['overlap']['mean_share'])}）。")
    v = payload["verdict"]
    out.append(f"**判读：{v['tag']}**。{v['why']}")
    parts = []
    for p in payload["phases"]:
        parts.append(f"{p['offset_days']:+d} 日 {p['alpha_diff_pp']:+.2f}pp")
    out.append("相位平移下的差值（norm−raw，16bp 后年化）：" + "、".join(parts)
               + f"；相位均值 {v['mean_pp']:+.2f}pp、极差 {v['spread_pp']:.2f}pp、"
                 f"基线相位逐月配对差 t={_n1(v['t_diff'], 2)}。")
    ts = [(abs(float(p["t_stat_diff"])), p["offset_days"]) for p in payload["phases"]
          if p.get("t_stat_diff") is not None]
    if ts:
        tmax, t_at = max(ts)
        out.append(f"七个相位里 |逐月配对 t| 最大 {tmax:.2f}（{t_at:+d} 日），"
                   + ("没有一档越过 1.96——即便只看最强的那份日历锚点，差值也不可辨识于 0。"
                      if tmax < T_CRIT else "已有相位越过 1.96，须逐条看该相位是否也在其它判据上站得住。"))
    lv_raw = [p["raw"]["alpha_annual_16bp"] for p in payload["phases"]]
    lv_norm = [p["norm"]["alpha_annual_16bp"] for p in payload["phases"]]
    out.append(
        "两档各自的绝对水位也随相位大幅摆动：" +
        f"raw {_pct(min(lv_raw))}~{_pct(max(lv_raw))}（极差 "
        f"{(max(lv_raw) - min(lv_raw)) * 100:.2f}pp）、norm {_pct(min(lv_norm))}~{_pct(max(lv_norm))}"
        f"（极差 {(max(lv_norm) - min(lv_norm)) * 100:.2f}pp）——一个相位的 +2.34pp 落在这个摆动幅度里。")
    seg = payload["segments"]
    out.append(
        f"前后半段：raw 前 {_pct(seg['raw']['front']['alpha_annual'])}/后 {_pct(seg['raw']['back']['alpha_annual'])}，"
        f"norm 前 {_pct(seg['norm']['front']['alpha_annual'])}/后 {_pct(seg['norm']['back']['alpha_annual'])}，"
        f"差值前 {seg['diff']['front']['alpha_annual'] * 100:+.2f}pp/后 "
        f"{seg['diff']['back']['alpha_annual'] * 100:+.2f}pp。")
    out.append("以上为样本内工程口径：本文件只判「这套口径下那 +2.34pp 能不能读成尺度优势」，"
               "不是收益预测，也不足以支撑把生产打分换成正态分位；生产打分口径未改动，"
               "`promotion_allowed=false`。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, ctl = payload["meta"], payload["control"]
    v = payload["verdict"]
    lines = [
        "# 打分尺度稳健性：300 池上「正态分位 − 原始百分位」的 +2.34pp 是机制还是相位噪声（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/score_scale_robustness.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜{meta['pool']} 只池、top {meta['top_n']} 等权、月度、16bp｜相位 ∈ "
        f"{{{', '.join(f'{o:+d}' for o in meta['offsets'])}}} 交易日",
        "> 样本内验证段拆解，不是收益预测；生产打分口径未改动；`promotion_allowed=false`。",
        "", "## 一句话", "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "", "## 预注册判据（跑数前写死，不随结果改）", "",
        "| 判定 | 条件 |", "|---|---|",
        f"| 机制 | 五条全过：相位为正 ≥{MECH_SIGN_MIN}/{len(meta['offsets'])}、|相位均值| ≥{MECH_MEAN_PP}pp、"
        f"极差 ≤{MECH_SPREAD_RATIO}×|均值|、|逐月配对 t| ≥{T_CRIT}、前后半段均 ≥{SEG_MIN_PP}pp 且同号 |",
        f"| 相位噪声 | 命中任一：相位为正 ≤{NOISE_SIGN_MAX}/{len(meta['offsets'])}、"
        f"|相位均值| <{NOISE_MEAN_PP}pp、前后半段反号 |",
        "| 不可判定（弱） | 两者都不满足，报告卡在哪一条 |", "",
        f"**本例判定：{v['tag']}**。逐条：", "",
        "| 判据 | 结果 | 实测 | 门槛 |", "|---|---|---|---|",
    ]
    for key, c in v["checks"].items():
        lines.append(f"| {key} | {'通过' if c['passed'] else '未通过'} | {c['detail']} | — |")
    lines += [
        "", "## 对照组（offset=0 必须与 hold_band / score_pool_size 对上）", "",
        "| 尺度 | 与 hold_band 净值相对差 | 双边换手 | 落盘 | 差 | 16bp 后超额 | 落盘 | 差 | 打平点 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for scale in ("raw", "norm"):
        r = ctl[scale]
        lines.append(
            f"| {SCALE_LABEL[scale]} | {r['curve_rel_diff_vs_hold_band']:.2e} | {r['turnover_got']:.4f} "
            f"| {r['turnover_expected']:.4f} | {r['turnover_diff']:.6f} | {_pct(r['alpha_got'])} "
            f"| {_pct(r['alpha_expected'])} | {r['alpha_diff']:.2e} | {_n1(r['breakeven_got'])}bp "
            f"| {_n1(r['breakeven_expected'])}bp | {r['breakeven_diff']:.2f} | "
            f"{'通过' if r['ok'] else '**未通过**'} |")
    b = ctl["_basis"]
    lines += [
        "",
        f"同一面板 {b['n_codes']} 只 × {b['n_dates']} 个交易日，每月首个交易日调仓 "
        f"{b['rebalance_scheduled']} 次；容差：净值 {CURVE_TOL:.0e}、换手 {TURN_TOL}、"
        f"超额 {ALPHA_TOL:.0e}、打平点 {BREAKEVEN_TOL}bp。"
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "", "## 调仓相位平移（每档 ±交易日，两档共用同一份调仓日历）", "",
        "| 相位 | 调仓次数 | raw 16bp 后 | t | raw 换手 | norm 16bp 后 | t | norm 换手 "
        "| 差 norm−raw | 逐月配对 t | 名单重合(平均/最低) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in payload["phases"]:
        star = " ★基线" if p["offset_days"] == 0 else ""
        lines.append(
            f"| {p['offset_days']:+d} 日{star} | {p['rebalance_scheduled']} "
            f"| {_pct(p['raw']['alpha_annual_16bp'])} | {_n1(p['raw']['t_stat_16bp'], 2)} "
            f"| {p['raw']['turnover_sum']:.2f} | {_pct(p['norm']['alpha_annual_16bp'])} "
            f"| {_n1(p['norm']['t_stat_16bp'], 2)} | {p['norm']['turnover_sum']:.2f} "
            f"| {p['alpha_diff_pp']:+.2f}pp | {_n1(p['t_stat_diff'], 2)} "
            f"| {_share(p['overlap']['mean_share'])} / {_share(p['overlap']['min_share'])} |")
    lines += [
        "",
        f"相位汇总：均值 {v['mean_pp']:+.2f}pp、极差 {v['spread_pp']:.2f}pp、"
        f"为正 {v['sign_pos']}/{v['n_phases']}。",
        "", "## 前半/后半段（基线相位；18 个月对半切）", "",
        "| 对象 | 前半 16bp 后 | 前半 t | 前半月数 | 后半 16bp 后 | 后半 t | 后半月数 | 后半减前半 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key in ("raw", "norm", "diff"):
        s = payload["segments"][key]
        label = {"raw": "原始百分位", "norm": "正态分位", "diff": "差值（norm−raw）"}[key]
        delta = None
        if s["front"]["alpha_annual"] is not None and s["back"]["alpha_annual"] is not None:
            delta = (s["back"]["alpha_annual"] - s["front"]["alpha_annual"]) * 100
        lines.append(
            f"| {label} | {_pct(s['front']['alpha_annual'])} | {_n1(s['front']['t_stat'], 2)} "
            f"| {s['front']['months']} | {_pct(s['back']['alpha_annual'])} | {_n1(s['back']['t_stat'], 2)} "
            f"| {s['back']['months']} | {f'{delta:+.2f}pp' if delta is not None else '—'} |")
    lines += [
        "", "## 名单重合的两个方向（只作解释，不参与判定）", "",
        "| 比较 | 平均重合 | 最低重合 | 比较次数 |", "|---|---|---|---|",
    ]
    for row in payload["overlap_table"]:
        lines.append(f"| {row['label']} | {_share(row['mean_share'])} | {_share(row['min_share'])} "
                     f"| {row['n_compared']} |")
    lines += ["", "## 口径与局限", ""]
    lines += [f"- {item}" for item in meta["limitations"]]
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打分尺度稳健性（相位平移 + 前后半段）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--pool", type=int, default=POOL)
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--offsets", default=DEFAULT_OFFSETS)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    offsets = sorted({int(x) for x in args.offsets.split(",") if x.strip()})
    if 0 not in offsets:
        offsets.append(0)
        offsets.sort()

    items = op.passing_items(json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json")
                                        .read_text(encoding="utf-8"))["results"])
    codes = ov.load_universe(args.pool, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    print(f"面板 {len(raw)} 行｜池 {len(codes)} 只｜因子 {len(items)} 个", flush=True)

    series_items = sps.factor_series(raw, items)
    panels = {scale: sps.scaled_composite(raw, series_items, codes, scale)
              for scale in ("raw", "norm")}
    mkts = {scale: hb.Market.from_panel(panels[scale]) for scale in ("raw", "norm")}
    if mkts["raw"].dates != mkts["norm"].dates:
        raise SystemExit("两档尺度面板的交易日不同，无法逐期对齐")
    print(f"两档面板同日：{len(mkts['raw'].dates)} 个交易日", flush=True)

    bench = rf.bench_at(panels["raw"], len(mkts["raw"].codes), BASELINE_BP)

    phases: list[dict[str, Any]] = []
    base_index = 0
    for offset in offsets:
        sched = offset_schedule(mkts["raw"].dates, offset)
        row: dict[str, Any] = {"offset_days": int(offset), "rebalance_scheduled": len(sched),
                               "window": [str(mkts["raw"].dates[sched[0]].date()),
                                          str(mkts["raw"].dates[sched[-1]].date())] if sched else [None, None]}
        cells = {scale: run_cell(mkts[scale], bench, sched) for scale in ("raw", "norm")}
        dpairs = paired_diff(cells["norm"]["pairs"], cells["raw"]["pairs"])
        dstat = ap.alpha_stats(dpairs)
        row.update({
            "raw": {k: cells["raw"][k] for k in ("turnover_sum", "alpha_annual_16bp", "t_stat_16bp",
                                                 "breakeven_bp", "rebalance_traded")},
            "norm": {k: cells["norm"][k] for k in ("turnover_sum", "alpha_annual_16bp", "t_stat_16bp",
                                                  "breakeven_bp", "rebalance_traded")},
            "alpha_diff_pp": round((float(cells["norm"]["alpha_annual_16bp"]) -
                                    float(cells["raw"]["alpha_annual_16bp"])) * 100.0, 3)
            if cells["raw"]["alpha_annual_16bp"] is not None
            and cells["norm"]["alpha_annual_16bp"] is not None else None,
            "t_stat_diff": dstat.get("t_stat"),
            "diff_mean_annual": dstat.get("alpha_annual"),
            "diff_hit_rate": dstat.get("hit_rate"),
            "n_months": dstat.get("n_months"),
            "overlap": overlap(cells["raw"]["entries"], cells["norm"]["entries"], args.top_n),
        })
        if offset == 0:
            base_index = len(phases)
            base_cells = cells
        phases.append(row)
        print(f"相位 {offset:+3d} 日：raw {_pct(row['raw']['alpha_annual_16bp'])}｜"
              f"norm {_pct(row['norm']['alpha_annual_16bp'])}｜差 {row['alpha_diff_pp']:+.2f}pp｜"
              f"配对 t={_n1(row['t_stat_diff'], 2)}｜重合 {_share(row['overlap']['mean_share'])}",
              flush=True)

    ctl = control_check(base_cells["raw"], base_cells["norm"], mkts, panels["raw"])
    if not ctl["ok"]:
        print("对照组未通过，结论作废：", json.dumps(ctl, ensure_ascii=False), flush=True)

    segments = {}
    for scale in ("raw", "norm"):
        segments[scale] = {"front": half_stats(base_cells[scale]["pairs"], 0),
                           "back": half_stats(base_cells[scale]["pairs"], 1)}
    dpairs = paired_diff(base_cells["norm"]["pairs"], base_cells["raw"]["pairs"])
    segments["diff"] = {"front": half_stats(dpairs, 0), "back": half_stats(dpairs, 1)}

    # 名单重合的第二个方向：同尺度下「相位 k vs 基线相位」
    overlap_table: list[dict[str, Any]] = []
    base_row = phases[base_index]
    for p in phases:
        if p["offset_days"] == 0:
            continue
        # 用预算好的 entries 重新比不划算，这里只比基线相位下的 raw vs norm 已经进了 phases；
        # 同尺度跨相位需要 entries，用轻量重跑（成本低）取一次
        sched_k = offset_schedule(mkts["raw"].dates, p["offset_days"])
        e_raw_k = run_cell(mkts["raw"], bench, sched_k)["entries"]
        e_raw_0 = base_cells["raw"]["entries"]
        ovl = overlap(e_raw_0, e_raw_k, args.top_n)
        overlap_table.append({"label": f"原始百分位：基线 vs {p['offset_days']:+d} 日",
                              **ovl})
    for p in phases:
        overlap_table.append({"label": f"同相位 {p['offset_days']:+d} 日：raw vs norm",
                              **p["overlap"]})

    v = verdict(phases, segments, base_index)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/score_scale_robustness.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "pool": args.pool,
            "top_n": args.top_n,
            "offsets": [p["offset_days"] for p in phases],
            "n_items": len(items),
            "cost_bp": BASELINE_BP,
            "criteria": {
                "mech_sign_min": MECH_SIGN_MIN, "mech_mean_pp": MECH_MEAN_PP,
                "mech_spread_ratio": MECH_SPREAD_RATIO, "t_crit": T_CRIT,
                "seg_min_pp": SEG_MIN_PP, "noise_mean_pp": NOISE_MEAN_PP,
                "noise_sign_max": NOISE_SIGN_MAX,
            },
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
                "窗口约 17 个月、每相位 18 次调仓、逐月配对只有 18 个点：t 值只能读量级，不能当显著性判决。",
                "相位只挪 ±3/±5/±10 个交易日（同一份调仓日历、同成本、同选票），不覆盖月中任意调仓；"
                "结论不外推成「任意时点都无差异」。",
                "两种尺度共用同一批因子与同一方向，差只来自「先平均再变换 vs 先变换再平均」的不可交换性；"
                "名次重合只解释差异从哪里来，不构成证据。",
                "不得作为晋升或实盘依据；生产打分口径未改动；promotion_allowed=false。",
            ],
        },
        "control": ctl,
        "base_index": base_index,
        "phases": phases,
        "verdict": v,
        "segments": segments,
        "overlap_table": overlap_table,
    }
    payload["conclusion"] = conclusions(payload)
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
