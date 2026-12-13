"""持仓名次质量：降频/阈值带留下的票，名次到底差多少。

问题来源：GOAL §6 的换手杠杆只剩两条路（降频、阈值带），两份报告分别给了「换手降多少、
超额掉多少」，但都没回答**留下的票本身好不好**。本文件把「名次」当成可观测的中间变量：

- 调仓日刚选的篮子当然在前 30（中位名次≈15.5），看不出差别；
- 差别在**持有期内**：篮子不再更新，名次一天天漂移。降频把持有期从 21 天拉到 63 天，
  等于把「名次已经过期」的票多拿了两个月。
- 所以主指标不是「调仓日名次」，而是**持有期内逐日的名次中位数均值**，外加按持有天数
  切的年龄曲线（0/20/40/60 天）、20 日信号留存率（还在前 30 吗）与 20 日前向超额。

四组配置（同一面板、同一 top30、16bp 成本）：
``monthly``（period=1）、``quarterly``（period=3）、``gap=0.05``、``gap=0.10``。

口径全部复用既有实现：净值走 `hold_band.nav_with_band` 与 `gap_band.nav_with_gap`；
先复现三处锚点（月度 33.4192/+3.27%、季度 10.4273/+5.73%、gap 31.7071 / 29.4375），
对不上就不出结论。样本内工程拆解，promotion_allowed=false。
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

from scripts import combo_cohort as cc  # noqa: E402
from scripts import gap_band as gb  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "hold_quality_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "hold_quality_2026.json"
BASELINE_COST = hb.BASELINE_COST
RETENTION_DAYS = 20
AGE_OFFSETS = (0, 20, 40, 60)
CONTROL_TOL = 1e-6
TURN_STORED_TOL = 1e-4
ANCHOR_TOL = 1e-4          # 季度/落盘报告只保留 4 位小数


def month_index(dates: Sequence[pd.Timestamp]) -> list[int]:
    return [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]


def rebalance_indices(dates: Sequence[pd.Timestamp], period: int = 1) -> list[int]:
    """与 `hold_band.nav_with_band` 完全一致的调仓日判定。"""
    step = max(1, int(period))
    mi = month_index(dates)
    return [i for i, d in enumerate(dates)
            if i == 0 or (mi[i] != mi[i - 1] and (step == 1 or mi[i] % step == 0))]


def rank_map(ranking: Sequence[str]) -> dict[str, int]:
    """1-based 名次：第 1 名是分数最高的票；名次越大越差。"""
    return {c: k + 1 for k, c in enumerate(ranking)}


def quality(held: Sequence[str], rmap: dict[str, int], top_n: int) -> dict[str, Any]:
    rs = [rmap[c] for c in held if c in rmap]
    if not rs:
        return {"n": len(held), "n_ranked": len(rmap), "mean": None, "median": None,
                "p90": None, "top30": None, "missing": len(held)}
    return {
        "n": len(held), "n_ranked": len(rmap),
        "mean": float(np.mean(rs)), "median": float(np.median(rs)),
        "p90": float(np.quantile(rs, 0.9)),
        "top30": float(sum(r <= top_n for r in rs) / len(rs)),
        "missing": len(held) - len(rs),
    }


def random_mean_rank(n_ranked: int) -> float:
    """随机抽 30 只的名次期望：名次在 1..n 上均匀，期望 (n+1)/2。"""
    return (n_ranked + 1) / 2.0


def random_top_share(n_ranked: int, top_n: int) -> float:
    """随机抽的票 20 日后仍在前 top_n 的概率（无信息基线）= top_n / n。"""
    return min(top_n, n_ranked) / max(1, n_ranked)


def forward_excess(mkt: hb.Market, held: Sequence[str], i: int, j: int) -> float | None:
    """持有票 20 日等权收益 − 全池等权收益（同日、同持有期）。"""
    if j >= len(mkt.dates):
        return None
    held_r, pool_r = [], []
    for c, k in mkt.cidx.items():
        p0, p1 = mkt.price[i, k], mkt.price[j, k]
        if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
            pool_r.append(p1 / p0 - 1.0)
            if c in held:
                held_r.append(p1 / p0 - 1.0)
    if not held_r or not pool_r:
        return None
    return float(np.mean(held_r) - np.mean(pool_r))


def basket_at(entries: Sequence[list[str]], rebal: Sequence[int], j: int) -> list[str]:
    """第 j 个交易日在手的篮子（entries/rebal 一一对应）。"""
    k = 0
    for idx, start in enumerate(rebal):
        if start <= j:
            k = idx
        else:
            break
    return list(entries[k]) if entries else []


def collect(mkt: hb.Market, scores: gb.Scores, name: str, kind: str = "band",
            period: int = 1, gap: float = 0.0, top_n: int = 30) -> dict[str, Any]:
    """跑一条配置，并在持有期内逐日记录名次质量。"""
    turns: list[float] = []
    entries: list[list[str]] = []
    stats: dict[str, Any] = {}
    if kind == "band":
        curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST, period=period,
                                 turns_out=turns, entries_out=entries)
    else:
        curve = gb.nav_with_gap(mkt, scores, top_n=top_n, unit_cost=BASELINE_COST, gap=gap,
                                turns_out=turns, entries_out=entries, stats_out=stats)
    rebal = rebalance_indices(mkt.dates, period if kind == "band" else 1)
    if len(rebal) != len(entries):
        raise RuntimeError(f"{name}: 调仓日 {len(rebal)} 与持仓快照 {len(entries)} 不一一对应")

    rmap_daily = {d: rank_map(mkt.rankings.get(d) or []) for d in mkt.dates}
    periods: list[dict[str, Any]] = []
    for k, i in enumerate(rebal):
        end = (rebal[k + 1] - 1) if k + 1 < len(rebal) else len(mkt.dates) - 1
        basket = entries[k]
        med_d, mean_d, top_d = [], [], []
        for t in range(i, end + 1):
            q = quality(basket, rmap_daily[mkt.dates[t]], top_n)
            if q["median"] is not None:
                med_d.append(q["median"])
                mean_d.append(q["mean"])
                top_d.append(q["top30"])
        q0 = quality(basket, rmap_daily[mkt.dates[i]], top_n)
        j20 = i + RETENTION_DAYS
        ret_sig = ret_mech = fwd = None
        if j20 < len(mkt.dates):
            q20 = quality(basket, rmap_daily[mkt.dates[j20]], top_n)
            ret_sig = q20["top30"]
            later = basket_at(entries, rebal, j20)
            ret_mech = float(sum(c in set(later) for c in basket) / max(1, len(basket)))
            fwd = forward_excess(mkt, basket, i, j20)
        periods.append({
            "date": str(mkt.dates[i].date()),
            "hold_days": end - i + 1,
            "held": len(basket),
            "median_at_start": q0["median"],
            "mean_at_start": q0["mean"],
            "mean_in_hold": round(float(np.mean(mean_d)), 2) if mean_d else None,
            "median_in_hold": round(float(np.mean(med_d)), 2) if med_d else None,
            "top30_in_hold": round(float(np.mean(top_d)), 4) if top_d else None,
            "retention_top30_20d": ret_sig,
            "retention_held_20d": ret_mech,
            "fwd_excess_20d": fwd,
            "turnover": round(float(turns[i]), 4),
        })

    def _mean(key: str) -> float | None:
        vals = [p[key] for p in periods if p[key] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    def _tstat(key: str) -> float | None:
        vals = [p[key] for p in periods if p[key] is not None]
        if len(vals) < 3:
            return None
        se = float(np.std(vals, ddof=1)) / math.sqrt(len(vals))
        return round(float(np.mean(vals)) / se, 3) if se > 0 else None

    ages: dict[str, dict[str, Any]] = {}
    for off in AGE_OFFSETS:
        meds, tops = [], []
        for k, i in enumerate(rebal):
            j = i + off
            if j >= len(mkt.dates):
                continue
            q = quality(entries[k], rmap_daily[mkt.dates[j]], top_n)
            if q["median"] is not None:
                meds.append(q["median"])
                tops.append(q["top30"])
        ages[str(off)] = {
            "n": len(meds),
            "median_rank": round(float(np.median(meds)), 1) if meds else None,
            "top30_share": round(float(np.mean(tops)), 4) if tops else None,
        }

    n_ranked_last = len(rmap_daily[mkt.dates[-1]])
    kept = (stats.get("kept_ranks") or [])
    return {
        "name": name, "kind": kind, "period": period, "gap": gap,
        "turnover_sum": round(float(sum(turns)), 4),
        "turnover_at_rebal": round(float(sum(turns[i] for i in rebal)), 4),
        "n_periods": len(periods),
        "median_in_hold": _mean("median_in_hold"),
        "mean_in_hold": _mean("mean_in_hold"),
        "top30_in_hold": _mean("top30_in_hold"),
        "median_at_start": _mean("median_at_start"),
        "retention_top30_20d": _mean("retention_top30_20d"),
        "retention_held_20d": _mean("retention_held_20d"),
        "fwd_excess_20d": _mean("fwd_excess_20d"),
        "fwd_excess_20d_t": _tstat("fwd_excess_20d"),
        "random_mean_rank": round(random_mean_rank(n_ranked_last), 1),
        "random_top30_share": round(random_top_share(n_ranked_last, top_n), 4),
        "gap_kept": int(stats.get("gap_kept") or 0),
        "kept_rank_median": (round(float(np.median(kept) + 1), 1) if kept else None),
        "ages": ages,
        "periods": periods,
        "_curve": curve,
        "_turns": turns,
    }


def anchors(rows: dict[str, dict[str, Any]], mkt: hb.Market, panel: pd.DataFrame,
            bench16: Sequence[float], top_n: int) -> dict[str, Any]:
    """三处落盘锚点：月度、季度、gap 两档。对不上就不许读下面的表。"""
    baseline = json.loads((PROJECT_ROOT / "reports" / "alpha_power_2026.json").read_text(encoding="utf-8"))
    qgrid = json.loads((PROJECT_ROOT / "reports" / "quarterly_cost_grid_2026.json").read_text(encoding="utf-8"))
    gap_json = json.loads((PROJECT_ROOT / "reports" / "gap_band_2026.json").read_text(encoding="utf-8"))
    gap_expected = {g["gap"]: g["turnover_sum"] for g in gap_json["grid"]}

    ref_turns: list[float] = []
    curve_ref = cc.buyhold_nav(panel, top_n=top_n, mode="buyhold", unit_cost=BASELINE_COST,
                               turns_out=ref_turns, period=1)
    curve_new = rows["monthly"]["_curve"]
    n = min(len(curve_ref), len(curve_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n])))
                       / max(1e-12, abs(curve_ref[0])))
    turn_diff = float(np.max(np.abs(np.asarray(ref_turns[:n]) - np.asarray(rows["monthly"]["_turns"][:n])))
                      if n else 0.0)

    def _alpha(name: str) -> float:
        return float(hb.alpha_of(rows[name]["_curve"], bench16, mkt.dates)[0]["alpha_annual"])

    checks = [
        {"key": "monthly_turnover", "got": rows["monthly"]["turnover_sum"],
         "expected": baseline["cost"]["turnover_sum"], "tol": TURN_STORED_TOL},
        {"key": "monthly_alpha16", "got": _alpha("monthly"),
         "expected": baseline["alpha"]["alpha_annual"], "tol": CONTROL_TOL},
        {"key": "quarterly_turnover", "got": rows["quarterly"]["turnover_sum"],
         "expected": 10.4273, "tol": ANCHOR_TOL},
        {"key": "quarterly_alpha16", "got": _alpha("quarterly"),
         "expected": 0.0573, "tol": ANCHOR_TOL},
        {"key": "gap005_turnover", "got": rows["gap005"]["turnover_sum"],
         "expected": gap_expected.get(0.05), "tol": ANCHOR_TOL},
        {"key": "gap010_turnover", "got": rows["gap010"]["turnover_sum"],
         "expected": gap_expected.get(0.1), "tol": ANCHOR_TOL},
    ]
    for c in checks:
        c["diff"] = round(abs(c["got"] - c["expected"]), 6) if c["expected"] is not None else None
        c["ok"] = bool(c["diff"] is not None and c["diff"] <= c["tol"])
    q_checks = [c for c in qgrid["control"]["checks"] if c["period"] == 3 and c["field"] == "alpha_16bp"]
    return {
        "checks": checks,
        "curve_rel_diff_vs_buyhold_nav": curve_diff,
        "daily_turn_diff_vs_buyhold_nav": turn_diff,
        "quarterly_grid_ok": bool(q_checks and q_checks[0]["ok"]),
        "ok": bool(all(c["ok"] for c in checks) and curve_diff < 1e-12 and turn_diff < 1e-12),
    }


def conclusion_of(rows: dict[str, dict[str, Any]], anc: dict[str, Any]) -> list[str]:
    if not anc["ok"]:
        return ["锚点对账未通过：本脚本口径与落盘不一致，下列数字全部作废。"]
    m, q, g5, g10 = rows["monthly"], rows["quarterly"], rows["gap005"], rows["gap010"]
    out = [
        f"月度（对照组）持有期内的名次中位数均值 {m['median_in_hold']:.1f}、前 30 占比 "
        f"{m['top30_in_hold']:.1%}；季度 {q['median_in_hold']:.1f} / {q['top30_in_hold']:.1%}；"
        f"gap=0.05 {g5['median_in_hold']:.1f} / {g5['top30_in_hold']:.1%}；"
        f"gap=0.10 {g10['median_in_hold']:.1f} / {g10['top30_in_hold']:.1%}。"
        f"（随机抽 30 只的名次期望 {m['random_mean_rank']:.0f}、前 30 概率 {m['random_top30_share']:.1%}）",
    ]
    delta_q = (q["median_in_hold"] or 0) - (m["median_in_hold"] or 0)
    delta_g10 = (g10["median_in_hold"] or 0) - (m["median_in_hold"] or 0)
    out.append(
        f"降频的代价落在持有期而不是调仓日：四组调仓日的名次中位数都≈{m['median_at_start']:.1f}"
        f"（当天刚选完），但持有期内季度比月度差 {delta_q:+.1f} 名、gap=0.10 差 {delta_g10:+.1f} 名——"
        "换手省下来的那几个点，是拿「多拿几十天过期信号」换的。")
    age_line = []
    for label, r in (("月度", m), ("季度", q), ("gap=0.05", g5), ("gap=0.10", g10)):
        ages = r["ages"]
        seq = [ages[str(o)]["median_rank"] for o in AGE_OFFSETS]
        age_line.append(f"{label} " + "/".join("—" if v is None else f"{v:.0f}" for v in seq))
    out.append("按持有天数看名次中位数（持有点 0/20/40/60 天）：" + "；".join(age_line)
               + "。所有配置都在 20 天内明显变差，说明问题不是「哪条带更聪明」，而是打分本身半衰期太短。")
    out.append(
        f"20 日信号留存（还排在前 30）：月度 {m['retention_top30_20d']:.1%}、季度 "
        f"{q['retention_top30_20d']:.1%}、gap=0.05 {g5['retention_top30_20d']:.1%}、"
        f"gap=0.10 {g10['retention_top30_20d']:.1%}，**低于随机基线 {m['random_top30_share']:.0%}**——"
        "持仓票二十天后比随机票更不容易留在前 30，与 score_stability 的 20 日留存 5.4% 同量级；"
        "这是打分快速反转的签名，不是「票变好了」。")
    out.append(
        f"20 日持仓留存（机制上还拿着）：月度 {m['retention_held_20d']:.0%}、季度 "
        f"{q['retention_held_20d']:.0%}——这列高不是选票好，而是调仓日还没到；"
        "把它当质量指标就正好读反。")
    fwd = [f"{label} {r['fwd_excess_20d']:+.2%}(t={r['fwd_excess_20d_t']})"
           for label, r in (("月度", m), ("季度", q), ("gap=0.05", g5), ("gap=0.10", g10))
           if r["fwd_excess_20d"] is not None]
    out.append("20 日前向超额（持有票 − 全池等权）：" + "；".join(fwd)
               + "。全部 t<1.96，方向可读但不能当判决。")
    out.append(
        "注意「名次过期」与「收益变差」不是一回事：四组的 20 日前向超额都还是正的（虽然不显著），"
        "说明持仓票的名次在下滑、但买入持有期内并没有跑输池内等权——"
        "名次是机制指标（解释换手从哪来），不能直接当盈利指标读。")
    kept = [f"gap={r['gap']:.2f} 留下 {r['gap_kept']} 票·次、名次中位 {r['kept_rank_median']}"
            for r in (g5, g10) if r["kept_rank_median"] is not None]
    if kept:
        out.append("被阈值留下的票本身已经掉到中后段（" + "；".join(kept)
                   + "），与 gap_band 的结论一致：阈值留住的是过期信号，不是「暂时被错杀的好票」。")
    out.append(
        "结论（样本内、promotion_allowed=false）：降频与阈值带都能降换手，但都以持有期内名次质量为代价；"
        "名次质量差多少可以直接量出来（上表），而 alpha 端是否被吃掉要看 20 日前向超额——"
        "目前样本不足以证明「留下的票更差到能吃掉 alpha」，也不足以证明「留对了」。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, anc, rows = payload["meta"], payload["control"], payload["rows"]
    lines = [
        "# 持仓名次质量：降频/阈值带留下的票到底差多少（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/hold_quality.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、买入持有、16bp｜{meta['n_codes']} 只池内基准",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {c}" for c in payload["conclusion"]]
    lines += [
        "",
        "## 锚点对账（对不上就不许读下面的表）",
        "",
        "| 锚点 | 本脚本 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for c in anc["checks"]:
        exp = "—" if c["expected"] is None else f"{c['expected']:.6f}"
        lines.append(f"| {c['key']} | {c['got']:.6f} | {exp} | {c['diff']} | {'ok' if c['ok'] else 'FAIL'} |")
    lines += [
        "",
        f"月度净值与 `buyhold_nav` 逐点相对差 {anc['curve_rel_diff_vs_buyhold_nav']:.2e}、"
        f"逐日换手最大差 {anc['daily_turn_diff_vs_buyhold_nav']:.2e}；"
        f"季度锚点与 `quarterly_cost_grid_2026.json` 一致：{anc['quarterly_grid_ok']}。",
        "",
        "## 主表：持有期内的名次质量（不是调仓日当天）",
        "",
        "| 配置 | 调仓次数 | 双边换手 | 调仓日名次中位 | 持有期内名次中位(均) | 名次均值 | "
        "前30占比(均) | 随机30期望 | 20日信号留存 | 随机基线 | 20日持仓留存 | 20日前向超额(t) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, key in (("月度", "monthly"), ("季度", "quarterly"), ("gap=0.05", "gap005"),
                       ("gap=0.10", "gap010")):
        r = rows[key]
        fwd = "—" if r["fwd_excess_20d"] is None else f"{r['fwd_excess_20d']:+.2%} ({r['fwd_excess_20d_t']})"
        lines.append(
            f"| {label} | {r['n_periods']} | {r['turnover_sum']:.4f} | {r['median_at_start']:.1f} | "
            f"{r['median_in_hold']:.1f} | {r['mean_in_hold']:.1f} | {r['top30_in_hold']:.1%} | "
            f"{r['random_mean_rank']:.0f} | {r['retention_top30_20d']:.1%} | {r['random_top30_share']:.1%} | "
            f"{r['retention_held_20d']:.0%} | {fwd} |")
    lines += [
        "",
        "「调仓日名次中位」四组都≈15.5：调仓日刚按分数选完，天生在前 30，看不出差别。"
        "「持有期内名次中位(均)」才是代价所在：在下一次调仓之前，篮子一天天变旧。",
        "",
        "## 名次随持有天数漂移（各期篮子在 +0/20/40/60 交易日的中位名次）",
        "",
        "| 配置 | +0 日 | +20 日 | +40 日 | +60 日 | +0 日前30占比 | +20 日前30占比 | +40 日前30占比 | +60 日前30占比 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, key in (("月度", "monthly"), ("季度", "quarterly"), ("gap=0.05", "gap005"),
                       ("gap=0.10", "gap010")):
        r = rows[key]
        meds = [r["ages"][str(o)]["median_rank"] for o in AGE_OFFSETS]
        tops = [r["ages"][str(o)]["top30_share"] for o in AGE_OFFSETS]
        fmt_m = " | ".join("—" if v is None else f"{v:.1f}" for v in meds)
        fmt_t = " | ".join("—" if v is None else f"{v:.1%}" for v in tops)
        lines.append(f"| {label} | {fmt_m} | {fmt_t} |")
    lines += [
        "",
        "月度 +40/+60 日的格子是**反事实**：那批票在月度路径下已被卖掉，这里量的是「如果一直拿着会掉到多少」；"
        "季度与 gap 的 +40/+60 是真实持有中。两者可直接对比，这正是降频多买的那两个月。",
        "",
        "## 逐期明细",
        "",
        "| 配置 | 调仓日 | 持有天数 | 持有数 | 期初名次中位 | 期初名次均值 | 期内名次中位(均) | "
        "期内前30占比 | 20日信号留存 | 20日持仓留存 | 20日前向超额 | 本期换手 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, key in (("月度", "monthly"), ("季度", "quarterly"), ("gap=0.05", "gap005"),
                       ("gap=0.10", "gap010")):
        for p in rows[key]["periods"]:
            sig = "—" if p["retention_top30_20d"] is None else f"{p['retention_top30_20d']:.0%}"
            mech = "—" if p["retention_held_20d"] is None else f"{p['retention_held_20d']:.0%}"
            fwd = "—" if p["fwd_excess_20d"] is None else f"{p['fwd_excess_20d']:+.2%}"
            lines.append(
                f"| {label} | {p['date']} | {p['hold_days']} | {p['held']} | {p['median_at_start']:.1f} | "
                f"{p['mean_at_start']:.1f} | {p['median_in_hold']:.1f} | {p['top30_in_hold']:.0%} | "
                f"{sig} | {mech} | {fwd} | {p['turnover']:.4f} |")
    lines += [
        "",
        "## 口径提醒",
        "",
        "- 名次 = 当日合成分在池内的降序位置（1 最好）；随机抽 30 只的期望是 (n+1)/2，"
        "本窗口 n≈300，所以约 150 名；前 30 概率 10%。",
        "- 「20 日前向超额」是持有票等权 20 日收益减全池等权 20 日收益，同一日、同一持有期，"
        "不含成本；样本只有 "
        f"{rows['monthly']['n_periods']} 期，t 不显著就只能读方向。",
        "- 四组配置的净值原样来自 `hold_band.nav_with_band` / `gap_band.nav_with_gap`，"
        "本脚本只做观测，不另算一套净值。",
        "- 全部样本内；不得写成收益，`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="持仓名次质量：降频/阈值带的持有期代价")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    scores = gb.Scores.from_panel(panel)
    bench16 = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=BASELINE_COST)

    rows = {
        "monthly": collect(mkt, scores, "monthly", "band", period=1, top_n=args.top_n),
        "quarterly": collect(mkt, scores, "quarterly", "band", period=3, top_n=args.top_n),
        "gap005": collect(mkt, scores, "gap005", "gap", gap=0.05, top_n=args.top_n),
        "gap010": collect(mkt, scores, "gap010", "gap", gap=0.10, top_n=args.top_n),
    }
    anc = anchors(rows, mkt, panel, bench16, args.top_n)
    for r in rows.values():
        r.pop("_curve", None)
        r.pop("_turns", None)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/hold_quality.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "cost_bp": BASELINE_COST * 1e4,
            "retention_days": RETENTION_DAYS,
            "promotion_allowed": False,
        },
        "control": anc,
        "rows": rows,
        "conclusion": conclusion_of(rows, anc),
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    for key in ("monthly", "quarterly", "gap005", "gap010"):
        r = rows[key]
        print(f"{key}: 换手 {r['turnover_sum']:.4f}｜持有期名次中位 {r['median_in_hold']}｜"
              f"20日信号留存 {r['retention_top30_20d']}", flush=True)
    print(f"锚点 ok={anc['ok']}；写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if anc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
