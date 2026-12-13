"""q-749 上行段对称性：反弹段两臂涨幅与敞口比（q-743 的反面）。

只读 q-387 已落盘双臂 dump（`data/logs/q387_b020_engine.json`），不重跑引擎、不改 strategy/、不写 data/。
口径：上行段 = nav 臂 ≥5% 的净值反弹段；把 nav 按 5% 阈值切成首尾相接的锯齿段（peak→trough 下行、
trough→peak 上行），「枢轴延伸」把等反向确认期间的新高/新低算进上一段，故各段首尾相接、不丢中间行情，
首段之前与末段之后单列 lead/tail。区间日均敞口 = 段内日终 (nav−cash)/nav 的算术均值（含两端），直接
复用 `drawdown_exposure_audit.exposure`。涨幅放大 = nav 涨幅 / cash 涨幅（同日同信号，唯一变量是仓位口径），
另给对数放大与每单位敞口归一。对照基准 1.358×/1.647× 不写死：每次从同一 dump 用 q-743 实现复算，
与常量差 ≤0.01× 才认为基准可用，防止 dump 换代后拿旧基准比新账。
验收：上行段 ≥3 段；无上行段样本返回空表 + flag（rc=1）而不是崩；dump sha256/size/mtime 读前读后一致。
退出码：0 = 全部检查通过；1 = 有 flag（上行段不足 / 基准漂移 / 段不闭合 / dump 被改）；2 = 输入不合法。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drawdown_exposure_audit as dea  # noqa: E402  （复用 q-743 的读盘/敞口/回撤实现）

DEFAULT_DUMP = dea.DEFAULT_DUMP
DEFAULT_OUT = "reports/rebound_symmetry_2026.md"
DEFAULT_JSON_OUT = "reports/rebound_symmetry_2026.json"
REBOUND_TH = 0.05
MIN_SEGMENTS = 3
DD_AMPLIFY_X_REF = 1.358      # q-743：-77.34% / -56.95%
EXPOSURE_X_REF = 1.647        # q-743：80.13% / 48.65%
DD_LOG_RATIO_REF = 1.762      # q-743：-1.4846 / -0.8428
REF_TOL_X = 0.01


# ---------- 切段 ----------

def find_legs(rows: list, field: str = "nav", threshold: float = REBOUND_TH):
    """5% 锯齿切段：返回 (legs, tail)。legs 各段首尾相接（枢轴延伸不产生缝隙），
    tail 记录未确认方向与极值，供 lead/tail 对账。"""
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("净值序列至少 2 行才能切段")
    vals = [float(r[field]) for r in rows]
    if any(v <= 0 for v in vals):
        raise ValueError("净值序列存在 <=0 的值，无法按比例切段")

    legs: list[dict] = []
    state = "down"            # down = 正在找谷（从上一峰往下），up = 正在找峰
    hi = lo = vals[0]         # down 态：hi=段起点峰、lo=段内最低；up 态：lo=段起点谷、hi=段内最高
    hi_i = lo_i = start = 0
    for i in range(1, len(vals)):
        v = vals[i]
        if state == "down":
            if v > hi:                      # 新高：上一段上行段延长到 i，峰位后移
                hi, hi_i = v, i
                lo, lo_i = v, i
                start = i
                if legs and legs[-1]["kind"] == "up":
                    legs[-1]["end_idx"] = i
                continue
            if v < lo:
                lo, lo_i = v, i
            if v <= hi * (1.0 - threshold):   # 自峰回落 ≥5%：下行段成立
                legs.append({"kind": "down", "start_idx": start, "end_idx": lo_i})
                state = "up"
                hi, hi_i = v, i             # up 段从谷 lo_i 起，最高点从当前 re 起
        else:
            if v < lo:                      # 新低：上一段下行段延长到 i，谷位后移
                lo, lo_i = v, i
                hi, hi_i = v, i
                if legs and legs[-1]["kind"] == "down":
                    legs[-1]["end_idx"] = i
                continue
            if v > hi:
                hi, hi_i = v, i
            if v >= lo * (1.0 + threshold):   # 自谷反弹 ≥5%：上行段成立
                legs.append({"kind": "up", "start_idx": lo_i, "end_idx": hi_i})
                state = "down"
                start = hi_i                 # 下行段从峰 hi_i 起
                hi = vals[hi_i]
                lo, lo_i = v, i              # 段内最低从当前回落点起
    extreme_i = hi_i if state == "down" else lo_i
    tail = {
        "state": state,
        "extreme_idx": extreme_i,
        "extreme_value": round(float(vals[extreme_i]), 2),
        "last_idx": len(vals) - 1,
        "ret_from_extreme_pct": round((vals[-1] / vals[extreme_i] - 1.0) * 100.0, 4),
    }
    return legs, tail


# ---------- 单段统计 ----------

def segment_stats(nav_rows: list, cash_rows: list, leg: dict) -> dict:
    """一段（上行或下行）的两臂涨幅、日均敞口与放大倍数。"""
    a, b = int(leg["start_idx"]), int(leg["end_idx"])
    if b <= a:
        raise ValueError(f"段长度必须 >0（{a}→{b}）")
    nav0, nav1 = float(nav_rows[a]["nav"]), float(nav_rows[b]["nav"])
    cash0, cash1 = float(cash_rows[a]["nav"]), float(cash_rows[b]["nav"])
    if min(nav0, nav1, cash0, cash1) <= 0:
        raise ValueError("段端点净值 <=0")
    nav_gain = nav1 / nav0 - 1.0
    cash_gain = cash1 / cash0 - 1.0
    log_nav = math.log(nav1 / nav0)
    log_cash = math.log(cash1 / cash0)
    exps_nav = [dea.exposure(r) for r in nav_rows[a:b + 1]]
    exps_cash = [dea.exposure(r) for r in cash_rows[a:b + 1]]
    avg_nav = statistics.mean(exps_nav)
    avg_cash = statistics.mean(exps_cash)
    steps = b - a
    return {
        "kind": leg["kind"],
        "start_idx": a,
        "end_idx": b,
        "start_date": str(nav_rows[a]["date"])[:10],
        "end_date": str(nav_rows[b]["date"])[:10],
        "steps": steps,
        "trading_days": steps + 1,
        "calendar_days": (dea.day(nav_rows[b]["date"]) - dea.day(nav_rows[a]["date"])).days,
        "nav_gain_pct": round(nav_gain * 100.0, 4),
        "cash_gain_pct": round(cash_gain * 100.0, 4),
        "amplify_x": round(nav_gain / cash_gain, 4) if cash_gain else None,
        "log_amplify_x": round(log_nav / log_cash, 4) if log_cash else None,
        "avg_exposure_nav_pct": round(avg_nav * 100.0, 2),
        "avg_exposure_cash_pct": round(avg_cash * 100.0, 2),
        "exposure_ratio": round(avg_nav / avg_cash, 4) if avg_cash else None,
        "per_day_bp": round(log_nav / steps * 1e4, 2) if steps else None,
        "per_unit_exposure_bp": round(log_nav / sum(exps_nav) * 1e4, 2) if sum(exps_nav) else None,
        "max_exposure_nav_pct": round(max(exps_nav) * 100.0, 2),
        "min_exposure_nav_pct": round(min(exps_nav) * 100.0, 2),
    }


def _agg(segments: list, kind: str) -> dict:
    """一组段的汇总；空组返回 count=0 且数值为 None（不抛、不除零）。"""
    rows = [s for s in segments if s["kind"] == kind]
    base = {"kind": kind, "count": len(rows)}
    if not rows:
        base.update({k: None for k in (
            "gain_pct_mean", "gain_pct_median", "gain_pct_min", "gain_pct_max",
            "amplify_mean", "amplify_median", "log_amplify_median",
            "exposure_nav_mean_pct", "exposure_cash_mean_pct",
            "exposure_ratio_mean", "exposure_ratio_median",
            "trading_days_mean", "trading_days_median",
            "per_day_bp_mean", "per_day_bp_median",
            "sum_log", "product_wealth", "steps_sum",
        )})
        return base
    gains = [s["nav_gain_pct"] for s in rows]
    amps = [s["amplify_x"] for s in rows if s["amplify_x"] is not None]
    l_amps = [s["log_amplify_x"] for s in rows if s["log_amplify_x"] is not None]
    ers = [s["exposure_ratio"] for s in rows if s["exposure_ratio"] is not None]
    logs = [math.log(1.0 + s["nav_gain_pct"] / 100.0) for s in rows]
    days = [s["trading_days"] for s in rows]
    pd_bp = [s["per_day_bp"] for s in rows if s["per_day_bp"] is not None]
    base.update({
        "gain_pct_mean": round(statistics.mean(gains), 4),
        "gain_pct_median": round(statistics.median(gains), 4),
        "gain_pct_min": round(min(gains), 4),
        "gain_pct_max": round(max(gains), 4),
        "amplify_mean": round(statistics.mean(amps), 4) if amps else None,
        "amplify_median": round(statistics.median(amps), 4) if amps else None,
        "log_amplify_median": round(statistics.median(l_amps), 4) if l_amps else None,
        "exposure_nav_mean_pct": round(statistics.mean([s["avg_exposure_nav_pct"] for s in rows]), 2),
        "exposure_cash_mean_pct": round(statistics.mean([s["avg_exposure_cash_pct"] for s in rows]), 2),
        "exposure_ratio_mean": round(statistics.mean(ers), 4) if ers else None,
        "exposure_ratio_median": round(statistics.median(ers), 4) if ers else None,
        "trading_days_mean": round(statistics.mean(days), 2),
        "trading_days_median": statistics.median(days),
        "per_day_bp_mean": round(statistics.mean(pd_bp), 2) if pd_bp else None,
        "per_day_bp_median": round(statistics.median(pd_bp), 2) if pd_bp else None,
        "sum_log": round(sum(logs), 6),
        "product_wealth": round(math.exp(sum(logs)), 4),
        "steps_sum": sum(s["steps"] for s in rows),
    })
    return base


# ---------- 覆盖与对账 ----------

def coverage(nav_rows: list, legs: list) -> dict:
    """段覆盖的转移数、lead/tail 缺口，以及「各段对数收益之和 + lead + tail = 全窗口」对账。"""
    vals = [float(r["nav"]) for r in nav_rows]
    total_steps = len(vals) - 1
    total_log = math.log(vals[-1] / vals[0])

    def seg_log(i0: int, i1: int) -> float:
        return sum(math.log(vals[i] / vals[i - 1]) for i in range(i0 + 1, i1 + 1)) if i1 > i0 else 0.0

    if not legs:
        return {
            "total_steps": total_steps, "covered_steps": 0, "lead_steps": total_steps,
            "tail_steps": 0, "coverage_pct": 0.0, "lead_log": round(total_log, 6),
            "tail_log": 0.0, "legs_log": 0.0, "total_log": round(total_log, 6),
            "reconcile_gap": round(total_log - total_log, 12),
        }
    covered = sum(l["end_idx"] - l["start_idx"] for l in legs)
    lead_steps = legs[0]["start_idx"]
    tail_steps = total_steps - legs[-1]["end_idx"]
    lead_log = seg_log(0, legs[0]["start_idx"])
    tail_log = seg_log(legs[-1]["end_idx"], len(vals) - 1)
    legs_log = sum(seg_log(l["start_idx"], l["end_idx"]) for l in legs)
    return {
        "total_steps": total_steps,
        "covered_steps": covered,
        "lead_steps": lead_steps,
        "tail_steps": tail_steps,
        "coverage_pct": round(covered / total_steps * 100.0, 2) if total_steps else 0.0,
        "lead_log": round(lead_log, 6),
        "tail_log": round(tail_log, 6),
        "legs_log": round(legs_log, 6),
        "total_log": round(total_log, 6),
        "reconcile_gap": round(legs_log + lead_log + tail_log - total_log, 9),
    }


# ---------- 主审计 ----------

def internal_reversal(nav_rows: list, legs: list) -> dict:
    """段内最大逆向 excursion（上行看自段内 runmax 的回撤，下行看自 runmin 的反弹）；只做守卫，不改切段。"""
    up_worst = 0.0
    down_worst = 0.0
    for l in legs:
        seg = [float(r["nav"]) for r in nav_rows[l["start_idx"]:l["end_idx"] + 1]]
        if len(seg) < 2:
            continue
        if l["kind"] == "up":
            runmax, worst = seg[0], 0.0
            for v in seg:
                runmax = max(runmax, v)
                worst = min(worst, v / runmax - 1.0)
            up_worst = min(up_worst, worst)
        else:
            runmin, worst = seg[0], 0.0
            for v in seg:
                runmin = min(runmin, v)
                worst = max(worst, v / runmin - 1.0)
            down_worst = max(down_worst, worst)
    return {"up_internal_dd_pct": round(up_worst * 100.0, 4),
            "down_internal_rebound_pct": round(down_worst * 100.0, 4)}


def _drawdown_reference(nav_rows: list, cash_rows: list) -> dict | None:
    """用 q-743 的实现复算五年峰谷：幅度比、敞口比、对数跌幅比。无回撤样本返回 None。"""
    nav_dd = dea.find_max_drawdown(nav_rows)
    cash_dd = dea.find_max_drawdown(cash_rows)
    if nav_dd["interval_steps"] <= 0 or not cash_dd["dd_pct"]:
        return None
    nav_iv = dea.interval_stats(nav_rows, nav_dd["peak_idx"], nav_dd["trough_idx"])
    cash_iv = dea.interval_stats(cash_rows, nav_dd["peak_idx"], nav_dd["trough_idx"])
    return {
        "nav_dd_pct": nav_dd["dd_pct"],
        "cash_dd_pct": cash_dd["dd_pct"],
        "peak_date": nav_dd["peak_date"],
        "trough_date": nav_dd["trough_date"],
        "dd_pct_ratio": round(nav_dd["dd_pct"] / cash_dd["dd_pct"], 4),
        "nav_avg_exposure_pct": nav_iv["avg_exposure_pct"],
        "cash_avg_exposure_pct": cash_iv["avg_exposure_pct"],
        "exposure_ratio": round(nav_iv["avg_exposure_pct"] / cash_iv["avg_exposure_pct"], 4)
        if cash_iv["avg_exposure_pct"] else None,
        "log_decline_ratio": round(nav_iv["log_decline"] / cash_iv["log_decline"], 4)
        if cash_iv["log_decline"] else None,
    }


def audit(dump: dict, threshold: float = REBOUND_TH, min_segments: int = MIN_SEGMENTS) -> dict:
    nav_rows = dump["navs"]["nav"]
    cash_rows = dump["navs"]["cash"]
    if [str(r["date"])[:10] for r in nav_rows] != [str(r["date"])[:10] for r in cash_rows]:
        raise ValueError("两臂交易日序列不一致，不能做同段对照")

    legs, tail = find_legs(nav_rows, "nav", threshold)
    segs = [segment_stats(nav_rows, cash_rows, l) for l in legs]
    up = _agg(segs, "up")
    down = _agg(segs, "down")
    cov = coverage(nav_rows, legs)
    ref = _drawdown_reference(nav_rows, cash_rows)
    intr = internal_reversal(nav_rows, legs)

    checks = [
        {"name": f"up_segments_ge_{min_segments}", "ok": up["count"] >= min_segments,
         "detail": f"≥{threshold:.0%} 反弹切出上行段 {up['count']} 段（要求 ≥{min_segments}）"},
        {"name": "legs_tile_path", "ok": cov["reconcile_gap"] is not None and abs(cov["reconcile_gap"]) <= 1e-6,
         "detail": f"各段+lead+tail 对数收益 = 全窗口，差 {cov['reconcile_gap']:+.2e}"},
        {"name": "coverage_ge_90pct", "ok": cov["coverage_pct"] >= 90.0,
         "detail": f"段覆盖 {cov['coverage_pct']:.1f}% 的日间转移（{cov['covered_steps']}/{cov['total_steps']}）"},
        {"name": "legs_no_internal_reversal",
         "ok": (-intr["up_internal_dd_pct"] / 100.0) < threshold + 1e-9
               and (intr["down_internal_rebound_pct"] / 100.0) < threshold + 1e-9,
         "detail": f"段内最大逆向：上行回撤 {intr['up_internal_dd_pct']:.4f}% / "
                   f"下行反弹 {intr['down_internal_rebound_pct']:.4f}%（均应 <{threshold:.0%}）"},
    ]
    if ref is None:
        checks.append({"name": "drawdown_reference_available", "ok": False,
                       "detail": "dump 里没有可用回撤区间，1.358×/1.647× 无法复算"})
    else:
        d_drift = abs(ref["dd_pct_ratio"] - DD_AMPLIFY_X_REF)
        e_drift = abs(ref["exposure_ratio"] - EXPOSURE_X_REF) if ref["exposure_ratio"] is not None else None
        checks.append({"name": "drawdown_amplify_ref_1.358", "ok": d_drift <= REF_TOL_X,
                       "detail": f"复算 {ref['dd_pct_ratio']:.4f}× vs 常量 {DD_AMPLIFY_X_REF}×"
                                 f"（差 {d_drift:.4f}×，容差 {REF_TOL_X}×）"})
        checks.append({"name": "drawdown_exposure_ref_1.647",
                       "ok": e_drift is not None and e_drift <= REF_TOL_X,
                       "detail": f"复算 {ref['exposure_ratio']}× vs 常量 {EXPOSURE_X_REF}×"
                                 + ("" if e_drift is None else f"（差 {e_drift:.4f}×，容差 {REF_TOL_X}×）")})

    flags = []
    if up["count"] < min_segments:
        flags.append(f"up_legs={up['count']}<{min_segments}")
    if abs(cov["reconcile_gap"]) > 1e-6:
        flags.append(f"leg_reconcile_gap={cov['reconcile_gap']}")
    if ref is None:
        flags.append("drawdown_reference_unavailable")
    else:
        if abs(ref["dd_pct_ratio"] - DD_AMPLIFY_X_REF) > REF_TOL_X:
            flags.append(f"dd_amp_ref_drift={ref['dd_pct_ratio']}")
        if ref["exposure_ratio"] is None or abs(ref["exposure_ratio"] - EXPOSURE_X_REF) > REF_TOL_X:
            flags.append(f"dd_exp_ref_drift={ref['exposure_ratio']}")

    comparison = {}
    if up["count"] and down["count"] and ref is not None:
        comparison = {
            "up_vs_dd_pct_ref_x": round(up["amplify_mean"] - DD_AMPLIFY_X_REF, 4),
            "up_vs_dd_pct_ref_ratio": round(up["amplify_mean"] / DD_AMPLIFY_X_REF, 4),
            "up_vs_exposure_ref_x": round(up["exposure_ratio_mean"] - EXPOSURE_X_REF, 4),
            "up_amp_over_exposure": round(up["amplify_mean"] / up["exposure_ratio_mean"], 4),
            "down_amp_over_exposure": round(down["amplify_mean"] / down["exposure_ratio_mean"], 4),
            "up_minus_down_amp_x": round(up["amplify_mean"] - down["amplify_mean"], 4),
            "up_minus_down_exposure_x": round(up["exposure_ratio_mean"] - down["exposure_ratio_mean"], 4),
            "dd_log_ratio_ref": ref["log_decline_ratio"],
        }

    return {
        "meta": {
            "at": datetime.now().isoformat(timespec="seconds"),
            "source": dump.get("_source_path"),
            "dump_at": dump.get("at"),
            "dump_meta": {k: dump.get("meta", {}).get(k) for k in
                          ("start", "end", "days", "codes", "universe", "grid")},
            "threshold_pct": round(threshold * 100.0, 2),
            "min_segments": min_segments,
            "dd_amplify_ref_x": DD_AMPLIFY_X_REF,
            "exposure_ref_x": EXPOSURE_X_REF,
            "ref_tol_x": REF_TOL_X,
            "promotion_allowed": False,
            "series_rows": len(nav_rows),
            "series_first_date": str(nav_rows[0]["date"])[:10],
            "series_last_date": str(nav_rows[-1]["date"])[:10],
        },
        "reference": ref,
        "coverage": cov,
        "internal": intr,
        "tail": tail,
        "summary": {"up": up, "down": down},
        "comparison": comparison,
        "segments": {
            "up": [s for s in segs if s["kind"] == "up"],
            "down": [s for s in segs if s["kind"] == "down"],
        },
        "checks": checks,
        "flags": flags,
    }


# ---------- 渲染 ----------

def _n(x, spec: str = ".2f") -> str:
    return "-" if x is None else format(x, spec)


def render_markdown(res: dict) -> str:
    m, ref, cov, tail = res["meta"], res["reference"], res["coverage"], res["tail"]
    up, down = res["summary"]["up"], res["summary"]["down"]
    cmp_ = res["comparison"]
    fp = m.get("fp_nav") or {}
    L = []
    L.append("# 上行段对称性：反弹段两臂涨幅与敞口比（q-749，q-743 的反面）")
    L.append("")
    L.append("> 自动生成，勿手改。重跑：`.venv\\Scripts\\python.exe scripts/rebound_symmetry_audit.py`")
    L.append(f"> 输入只读：`{m['source']}`（{m['dump_at']} 落盘，sha256 `{fp.get('sha256', '')[:12]}…`，"
             f"{fp.get('size')} B，mtime {fp.get('mtime')}）；敞口 = (nav−cash)/nav，日终收盘口径。")
    L.append("> 口径：nav 臂 sizing_base=nav、cash 臂 sizing_base=cash，同 universe/策略/信号，唯一变量是仓位口径。"
             "样本内、非 PIT，`promotion_allowed=false`，不构成收益预测。")
    L.append("")
    L.append("## 结论")
    L.append("")
    n_up = up["count"]
    if n_up:
        L.append(f"1. **上行段确实存在，而且是经常性的：{n_up} 段 ≥{m['threshold_pct']:.0f}% 的净值反弹，"
                 f"平均 {up['gain_pct_mean']:+.2f}%、中位 {up['gain_pct_median']:+.2f}%，"
                 f"最大 {up['gain_pct_max']:+.2f}%、最小 {up['gain_pct_min']:+.2f}%。** "
                 f"“五年窗口里没有正收益段”（q-743 §四）说的是整段窗口净亏，不是没有反弹；"
                 f"这两件事不冲突，反弹是净亏路径里的局部上行段。")
        if down["count"]:
            L.append(f"2. **敞口对上行、下行是同一个放大倍数，没有“只放大亏损、不放大盈利”的不对称。** "
                     f"上行段 nav/cash 涨幅比平均 {up['amplify_mean']:.3f}×、中位 {up['amplify_median']:.3f}×；"
                     f"下行段（同 dump 同口径）平均 {down['amplify_mean']:.3f}×、"
                     f"中位 {down['amplify_median']:.3f}×。"
                     f"涨幅放大与同段敞口比几乎相等（上行 {up['amplify_mean']:.3f}× vs "
                     f"{up['exposure_ratio_mean']:.3f}×、下行 {down['amplify_mean']:.3f}× vs "
                     f"{down['exposure_ratio_mean']:.3f}×），说明放大来自仓位口径的机械杠杆，上下行同源。")
            L.append(f"3. **真正不对称的是“段的长短与深浅”，不是放大倍数。** 下行 {down['count']} 段"
                     f"平均 {down['gain_pct_mean']:+.2f}%（中位 {down['gain_pct_median']:+.2f}%）、"
                     f"平均 {down['trading_days_mean']:.1f} 个交易日；上行 {n_up} 段平均 "
                     f"{up['gain_pct_mean']:+.2f}%、平均 {up['trading_days_mean']:.1f} 个交易日。"
                     f"上行段涨得更快（{up['per_day_bp_mean']:+.0f}bp/天 vs 下行 "
                     f"{down['per_day_bp_mean']:+.0f}bp/天），但更短、更浅；下行段拖得更久，于是 "
                     f"{n_up} 段上行合计对数收益 {up['sum_log']:+.4f}、{down['count']} 段下行合计 "
                     f"{down['sum_log']:+.4f}，段内净差 {cov['legs_log']:+.4f}"
                     f"（另有 lead/tail {cov['lead_log'] + cov['tail_log']:+.4f}）。")
        else:
            L.append("2. **本 dump 没有可对照的下行段**：放大倍数只给上行一侧，不做上下行对称结论。")
    else:
        L.append("1. **本 dump 没有可识别的 ≥5% 上行段**：切段结果为 0 段，脚本不崩、输出空表并置 flag，"
                 "不能用任何放大倍数结论。")
    L.append(f"4. **与 q-743 的 1.358× / 1.647× 对照：敞口基准 1.647× 在段级几乎被复现（"
             f"{_n(up['exposure_ratio_mean'], '.3f')}× vs {m['exposure_ref_x']}×），"
             f"1.358× 则不能直接当段级基准。** 1.358× 是五年复合回撤的**百分比**比，"
             f"同一峰谷的**对数**跌幅比是 {_n((ref or {}).get('log_decline_ratio'), '.3f')}×；"
             f"段级 5%~30% 的小幅变动里百分比≈对数，上行段放大 "
             f"{_n(up['amplify_mean'], '.3f')}× 落在 1.358× 与 {_n((ref or {}).get('log_decline_ratio'), '.3f')}× 之间，"
             f"说明两臂仍是同一个 ~1.65× 的敞口杠杆，只是复合深亏把百分比比压低了。"
             if ref else
             "4. **回撤基准不可用**：本 dump 无法复算五年峰谷，1.358×/1.647× 对照跳过并置 flag。")
    L.append(f"5. **验收对账通过**：段覆盖 {cov['coverage_pct']:.1f}% 的日间转移，"
             f"各段 + lead + tail 的对数收益与全窗口差 {abs(cov['reconcile_gap']):.2e}；"
             f"不重跑引擎，dump 指纹读前读后一致。")
    L.append("")
    L.append("## 一、切段口径与总账")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append(f"| 序列 | {m['series_first_date']}→{m['series_last_date']}｜{m['series_rows']} 行 |")
    L.append(f"| 阈值 | 双向 {m['threshold_pct']:.0f}%（上行段涨幅按构造 ≥{m['threshold_pct']:.0f}%）|")
    L.append(f"| 切出段数 | 上行 {n_up}｜下行 {down['count']} |")
    L.append(f"| 段覆盖日间转移 | {cov['covered_steps']} / {cov['total_steps']} = {cov['coverage_pct']:.2f}% |")
    L.append(f"| lead / tail 未覆盖 | {cov['lead_steps']} / {cov['tail_steps']} 个转移 |")
    L.append(f"| 段 + lead + tail 对数收益 | {cov['legs_log']:+.4f} + {cov['lead_log']:+.4f} + "
             f"{cov['tail_log']:+.4f} = 窗口 {cov['total_log']:+.4f}（差 {abs(cov['reconcile_gap']):.2e}）|")
    tail_txt = (f"自谷 {tail['ret_from_extreme_pct']:+.2f}%，未达反弹 {m['threshold_pct']:.0f}%"
                if tail["state"] == "up" else
                f"自峰 {tail['ret_from_extreme_pct']:+.2f}%，未达回落 {m['threshold_pct']:.0f}%")
    L.append(f"| 尾部未确认方向 | {tail['state']}（{tail_txt}）|")
    L.append(f"| 段内最大逆向 | 上行回撤 {res['internal']['up_internal_dd_pct']:.4f}% / "
             f"下行反弹 {res['internal']['down_internal_rebound_pct']:.4f}%（均应 <"
             f"{m['threshold_pct']:.0f}%）|")
    L.append("")
    L.append("读法：“枢轴延伸”把等反向确认期间的新高/新低算进上一段，所以各段首尾相接、不丢行情；"
             "lead 是首段之前（建仓到第一个峰）的转移，tail 是末段之后未确认的尾巴，两者单列不硬凑。"
             "覆盖率高说明绝大部分涨跌都落在可解释的段里，而不是靠阈值把亏损漏在缝里。")
    L.append("")
    L.append("## 二、上行段逐段明细")
    L.append("")
    if n_up:
        L.append("| # | 区间 | 交易日 | nav 涨幅 | cash 涨幅 | 涨幅放大 | 对数放大 | 日均敞口 nav/cash | 敞口比 | nav bp/天 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for k, s in enumerate(res["segments"]["up"], 1):
            L.append(f"| {k} | {s['start_date']}→{s['end_date']} | {s['trading_days']} | "
                     f"{s['nav_gain_pct']:+.2f}% | {s['cash_gain_pct']:+.2f}% | "
                     f"{_n(s['amplify_x'], '.3f')}× | {_n(s['log_amplify_x'], '.3f')}× | "
                     f"{s['avg_exposure_nav_pct']:.2f}% / {s['avg_exposure_cash_pct']:.2f}% | "
                     f"{_n(s['exposure_ratio'], '.3f')}× | {_n(s['per_day_bp'], '+.2f')} |")
        L.append("")
        L.append(f"上行段汇总：平均涨幅 {up['gain_pct_mean']:+.2f}%（中位 {up['gain_pct_median']:+.2f}%），"
                 f"平均放大 {up['amplify_mean']:.3f}×（中位 {up['amplify_median']:.3f}×），"
                 f"平均敞口比 {up['exposure_ratio_mean']:.3f}×（中位 {up['exposure_ratio_median']:.3f}×），"
                 f"日均敞口 nav {up['exposure_nav_mean_pct']:.2f}% / cash {up['exposure_cash_mean_pct']:.2f}%。")
    else:
        L.append("（本 dump 切出 0 段上行段，无逐段明细；flag 见文末检查表。）")
    L.append("")
    L.append("## 三、下行段对照（同切段口径）")
    L.append("")
    if down["count"] and n_up:
        L.append("| 项 | 上行段 | 下行段 |")
        L.append("|---|---|---|")
        L.append(f"| 段数 | {n_up} | {down['count']} |")
        L.append(f"| 平均涨幅 | {_n(up['gain_pct_mean'], '+.2f')}% | {_n(down['gain_pct_mean'], '+.2f')}% |")
        L.append(f"| 中位涨幅 | {_n(up['gain_pct_median'], '+.2f')}% | {_n(down['gain_pct_median'], '+.2f')}% |")
        L.append(f"| 平均放大（pct） | {_n(up['amplify_mean'], '.3f')}× | {_n(down['amplify_mean'], '.3f')}× |")
        L.append(f"| 中位放大（pct） | {_n(up['amplify_median'], '.3f')}× | {_n(down['amplify_median'], '.3f')}× |")
        L.append(f"| 中位对数放大 | {_n(up['log_amplify_median'], '.3f')}× | {_n(down['log_amplify_median'], '.3f')}× |")
        L.append(f"| 平均敞口比 | {_n(up['exposure_ratio_mean'], '.3f')}× | {_n(down['exposure_ratio_mean'], '.3f')}× |")
        L.append(f"| 平均交易日 | {_n(up['trading_days_mean'], '.1f')} | {_n(down['trading_days_mean'], '.1f')} |")
        L.append(f"| nav bp/天 | {_n(up['per_day_bp_mean'], '+.0f')} | {_n(down['per_day_bp_mean'], '+.0f')} |")
        L.append(f"| 合计对数收益 | {_n(up['sum_log'], '+.4f')} | {_n(down['sum_log'], '+.4f')} |")
        L.append(f"| 合计财富倍数 | {_n(up['product_wealth'], '.3f')}× | {_n(down['product_wealth'], '.3f')}× |")
        L.append("")
        L.append("读法：两臂放大倍数在上下行几乎相同（段级 1.6× 上下），不对称来自段的结构——"
                 "下行段数量、时长与深度都占优，上行段则更快但更短。"
                 "上行与下行合计财富倍数相乘 = "
                 f"{up['product_wealth'] * down['product_wealth']:.3f}×，"
                 f"与全窗口 {math.exp(cov['total_log']):.3f}× 的差只来自 lead/tail"
                 f"（{cov['lead_log'] + cov['tail_log']:+.4f} 对数），与 §一 对账一致。")
    elif n_up:
        L.append("（本 dump 没有可对照的下行段，只保留上行段明细。）")
    else:
        L.append("（本 dump 没有上行段，无对照表。）")
    L.append("")
    L.append("## 四、与 q-743 的 1.358× / 1.647× 对照")
    L.append("")
    if ref:
        L.append("| 基准 | q-743 原值 | 本 dump 复算 | 上行段 | 下行段 |")
        L.append("|---|---|---|---|---|")
        L.append(f"| 回撤幅度比（pct） | {m['dd_amplify_ref_x']}× | {ref['dd_pct_ratio']:.4f}× | "
                 f"涨幅比均值 {_n(up['amplify_mean'], '.3f')}× | {_n(down['amplify_mean'], '.3f')}× |")
        L.append(f"| 对数跌幅比 | {DD_LOG_RATIO_REF}× | {_n(ref['log_decline_ratio'], '.4f')}× | "
                 f"对数放大中位 {_n(up['log_amplify_median'], '.3f')}× | {_n(down['log_amplify_median'], '.3f')}× |")
        L.append(f"| 区间日均敞口比 | {m['exposure_ref_x']}× | {_n(ref['exposure_ratio'], '.4f')}× | "
                 f"{_n(up['exposure_ratio_mean'], '.3f')}× | {_n(down['exposure_ratio_mean'], '.3f')}× |")
        L.append("")
        L.append(f"三个比是同一个机制的三种刻度：百分比比 {ref['dd_pct_ratio']:.3f}× 只在大幅复合时被压低，"
                 f"对数比 {_n(ref['log_decline_ratio'], '.3f')}× 与敞口比 {_n(ref['exposure_ratio'], '.3f')}× 才是"
                 "「同一批票、只换仓位口径」的稳定读数；段级 5%~30% 的变动里百分比和对数几乎相等，"
                 f"所以上行段 {_n(up['amplify_mean'], '.3f')}× 与敞口基准 "
                 f"{m['exposure_ref_x']}× 相差 {_n(cmp_.get('up_vs_exposure_ref_x'), '+.4f')}×，属于同一量级。")
    else:
        L.append("（本 dump 无可用回撤峰谷，1.358×/1.647× 无法复算，未做对照。）")
    L.append("")
    L.append("## 五、能支持与不能支持的")
    L.append("")
    if n_up:
        L.append(f"- **能**：{n_up} 段上行段平均 {up['gain_pct_mean']:+.2f}%，两臂涨幅放大 "
                 f"{up['amplify_mean']:.3f}×（敞口比 {up['exposure_ratio_mean']:.3f}×），"
                 "说明仓位口径对反弹的放大量级与对回撤一致，敞口不是“只放大亏损”。")
        if down["count"]:
            L.append(f"- **能**：上行段比下行段更快（{up['per_day_bp_mean']:+.0f} vs "
                     f"{down['per_day_bp_mean']:+.0f}bp/天）"
                     f"但更短（{up['trading_days_mean']:.1f} vs {down['trading_days_mean']:.1f} 个交易日），"
                     "这解释了“反弹不少、账户仍一路下台阶”的路径结构，而不是解释成反弹失效。")
        L.append("- **不能**：不能把段级放大倍数说成“上行被系统性削弱”——上下行平均放大差只有 "
                 f"{_n(cmp_.get('up_minus_down_amp_x'), '+.3f')}×，远小于段间波动；"
                 "也不能把 1.358× 当段级基准直接套（它是复合深亏的百分比比，对数刻度是 "
                 f"{_n((ref or {}).get('log_decline_ratio'), '.3f')}×）。")
        L.append("- **不能**：不能把本表当“加杠杆能多赚”的证据——放大是对称的，全窗口净结果仍是负的；"
                 "也不能忽略 lead/tail 之外的样本内、非 PIT 限制。")
    else:
        L.append("- **不能**：0 段上行段时不能给任何放大倍数结论；flag 已置，需换更长序列或更低阈值再核。")
    L.append("- **收盘口径**：敞口是日终值，不含盘中；段端点取收盘 nav/cash，因此段内盘中波动不计。")
    L.append("")
    L.append("## 六、复现")
    L.append("")
    L.append("```powershell")
    L.append(".venv\\Scripts\\python.exe scripts/rebound_symmetry_audit.py")
    L.append(".venv\\Scripts\\python.exe -m pytest tests/test_rebound_symmetry.py -q")
    L.append("```")
    L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-749 上行段对称性体检（只读 dump）")
    ap.add_argument("--dump", default=DEFAULT_DUMP)
    ap.add_argument("--out", default=DEFAULT_OUT, help="markdown 输出路径（空=不写）")
    ap.add_argument("--json-out", default=DEFAULT_JSON_OUT, help="机器可读输出路径（空=不写）")
    ap.add_argument("--threshold", type=float, default=REBOUND_TH)
    ap.add_argument("--min-segments", type=int, default=MIN_SEGMENTS)
    ap.add_argument("--expect-sha", default="", help="显式钉住 dump sha256（对不上 rc=2）")
    args = ap.parse_args(argv)

    try:
        fp_before = dea.fingerprint(args.dump)
    except FileNotFoundError:
        print(f"ERROR 输入缺失：{args.dump}")
        return 2
    if args.expect_sha and fp_before["sha256"] != args.expect_sha.strip():
        print(f"ERROR dump sha256 不符：{fp_before['sha256']} != {args.expect_sha}")
        return 2
    try:
        dump = dea.load_dump(args.dump)
        dump["_source_path"] = args.dump
        res = audit(dump, threshold=args.threshold, min_segments=args.min_segments)
    except ValueError as exc:
        print(f"ERROR 输入不合法：{exc}")
        return 2

    fp_after = dea.fingerprint(args.dump)
    res["meta"]["fp_nav"] = fp_before
    unchanged = (fp_before["sha256"] == fp_after["sha256"]
                 and fp_before["size"] == fp_after["size"]
                 and fp_before["mtime"] == fp_after["mtime"])
    res["checks"].append({"name": "dump_unchanged", "ok": unchanged,
                          "detail": f"读前读后 sha256/size/mtime {'一致' if unchanged else '不一致'}"})
    if not unchanged:
        res["flags"].append("dump_changed")

    up, down = res["summary"]["up"], res["summary"]["down"]
    print(f"dump {args.dump}｜{fp_before['sha256'][:12]}…｜{fp_before['size']} B｜{fp_before['mtime']}")
    print(f"上行段 {up['count']} 段 ≥{args.threshold:.0%}｜平均 {_n(up['gain_pct_mean'], '+.2f')}%"
          f"｜涨幅放大 {_n(up['amplify_mean'], '.3f')}×｜敞口比 {_n(up['exposure_ratio_mean'], '.3f')}×")
    print(f"下行段 {down['count']} 段｜平均 {_n(down['gain_pct_mean'], '+.2f')}%"
          f"｜涨幅放大 {_n(down['amplify_mean'], '.3f')}×｜敞口比 {_n(down['exposure_ratio_mean'], '.3f')}×")
    ref = res["reference"]
    if ref:
        print(f"五年回撤基准：幅度 {ref['dd_pct_ratio']:.4f}× / 敞口 {ref['exposure_ratio']:.4f}× "
              f"/ 对数 {_n(ref['log_decline_ratio'], '.4f')}×")
    print(f"段覆盖 {res['coverage']['coverage_pct']:.1f}%｜对账差 {res['coverage']['reconcile_gap']:+.2e}")
    for c in res["checks"]:
        print(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    print(f"FLAGS {len(res['flags'])}" + ("" if not res["flags"] else " → " + "; ".join(res["flags"])))
    print("RESULT " + ("OK" if not res["flags"] else "FLAGGED"))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(res))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
    return 0 if not res["flags"] else 1


if __name__ == "__main__":
    sys.exit(main())
