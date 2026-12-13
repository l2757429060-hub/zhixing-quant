"""分档持有上限：前 10 名留 2 季、11~30 名留 1 季（q-188）。

q-168（``research/quarter_hold_cap.py``）量过「一刀切上限」：季度调仓下，只有「持满 1 季即换出」
这一档真能触发（2/4/8 季在 17/11 个月窗口里结构性空跑），且两窗同向为正但 t<1.5。
本文件换一个更省换手的切法：**名次越高留得越久**——调仓日仍在前 10 的票可以留 2 个季度，
落在 11~30 的票只留 1 个季度。问题是：比一刀切 1 季省多少换手、少多少超额。

口径全部复用既有实现，不另造净值算法：
- 窗口/面板/基准：``research.quarterly_window_2024.build_window``（与 q-168 同一套切法）；
- 净值：本文件 ``nav_with_rank_cap``，是 ``quarter_hold_cap.nav_with_hold_cap`` 的逐行副本，
  只把「统一上限」换成「按当前名次分档」；``caps=(None, None)`` 时必须与
  ``scripts.hold_band.nav_with_band(period=3)`` 的净值/逐日换手**逐位相同**（容差 0）；
- 超额：``scripts.hold_band.alpha_of``；基准 ``scripts.rebalance_freq.bench_at``；
- 对比档：q-168 落盘的 ``reports/quarter_hold_cap_2026.json``（基线 none 与一刀切 1 季）。

新增的唯一语义：**分档上限**。名次档位按「调仓当日的名次」判（不是买入时的名次）：
排在前 ``TOP_BAND`` 的票 cap=2 季，排在其后（但仍在 top_n 内）的票 cap=1 季。
强制换出的票当日不回补（与 q-168 同一规则：卖出后立刻买回同一只只多付一笔成本）。

全部是**样本内**拆解，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。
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

from research import quarter_hold_cap as qh  # noqa: E402
from research import quarterly_net_alpha as qna  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "hold_cap_tiered_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "hold_cap_tiered_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

COSTS_BP = qna.COSTS_BP            # 16 / 26.1 / 27.2(旧乘子·对照) / 13.615(现状)，随 q-298 口径
CURRENT_BP = qna.CURRENT_BP        # 13.615bp / 单位 Σ|Δw|
LEGACY_BP = qna.LEGACY_BP          # 27.2bp 旧乘子——只作对照，最大回撤仍按它落盘
NOTE_LINE = ("> 口径注记（q-226）：**已重跑**——本表新增 13.615bp/单位 Σ|Δw| 一档（现状，"
             "= 27.2bp/轮买卖）；`27.2bp 后（旧乘子·对照）` 那一列保持旧口径不动，只作对照。")
BASELINE_COST = 0.0016
PERIOD = 3                         # 季度再平衡
TOP_BAND = 10                      # 前 10 名算「高名次档」，可留 2 季
TIER_CAPS: tuple[int, int] = (2, 1)  # (前 TOP_BAND 的 cap, 其余 top_n 内的 cap)
FLAT_CAP = 1                       # q-168 的对照档（一刀切 1 季）
TURN_TOL = 1e-4
ALPHA_TOL = 1e-6


def nav_with_rank_cap(mkt: "hb.Market", top_n: int = 30, unit_cost: float = BASELINE_COST,
                      period: int = PERIOD,
                      caps: tuple[int | None, int | None] = TIER_CAPS,
                      top_band: int = TOP_BAND,
                      turns_out: list[float] | None = None,
                      entries_out: list[list[str]] | None = None,
                      stats_out: dict[str, int] | None = None) -> list[float]:
    """季度再平衡、买入持有的 NAV，持有上限按「当日名次」分两档。

    ``caps=(None, None)`` 与 ``hold_band.nav_with_band(buffer=0, min_hold_days=0, period=period)``
    逐位相同——这是守门条件，不是近似。

    计数（``stats_out``）：``scheduled`` / ``traded`` / ``forced_top``（前 top_band 触发）/
    ``forced_rest``（11~top_n 触发）。
    """
    cap_top, cap_rest = (None if c is None else int(c) for c in caps)
    for c in (cap_top, cap_rest):
        if c is not None and c <= 0:
            raise ValueError("caps 必须为正整数或 None")
    step = max(1, int(period))
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "forced_top", "forced_rest"):
        counter.setdefault(k, 0)

    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    entry_reb: dict[str, int] = {}
    reb_seq = 0
    curve: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))
        if rebalance_day:
            counter["scheduled"] += 1
            k = reb_seq
            reb_seq += 1
            ranking = mkt.rankings.get(d) or []
            rank_pos = {c: pos for pos, c in enumerate(ranking)}
            candidates = [c for c in ranking[:top_n] if c in mkt.cidx]
            keep: list[str] = []
            forced: list[str] = []
            for c in held:
                pos = rank_pos.get(c)
                if pos is None or pos >= top_n:
                    continue
                cap = cap_top if pos < top_band else cap_rest
                if cap is not None and k - entry_reb.get(c, k) >= cap:
                    forced.append(c)
                    counter["forced_top" if pos < top_band else "forced_rest"] += 1
                    continue
                keep.append(c)
            picks = list(keep)
            for c in candidates:
                if len(picks) >= top_n:
                    break
                if c in picks or c in forced:
                    continue
                picks.append(c)
            if forced and len(picks) < top_n:
                for c in ranking[top_n:]:
                    if len(picks) >= top_n:
                        break
                    if c not in mkt.cidx or c in picks or c in forced or c in held:
                        continue
                    picks.append(c)
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
                entry_reb = {c: entry_reb[c] for c in picks if c in entry_reb}
                for c in picks:
                    entry_reb.setdefault(c, k)
            if turn > 0:
                counter["traded"] += 1
            if turns_out is not None:
                turns_out.append(float(turn))
            if entries_out is not None:
                entries_out.append({"date": str(d.date()), "held": list(held),
                                    "forced": list(forced)})
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def run_tier(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
             caps: tuple[int | None, int | None], entries_out: list[dict[str, Any]] | None = None
             ) -> dict[str, Any]:
    """一档分档上限：每档成本单独跑净值，基准同成本重算。"""
    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    counters: dict[str, int] = {}
    for cost_bp in COSTS_BP:
        curves[cost_bp] = nav_with_rank_cap(
            mkt, top_n=top_n, unit_cost=cost_bp / 1e4, caps=caps,
            turns_out=turns if cost_bp == COSTS_BP[0] else None,
            entries_out=entries_out if (entries_out is not None and cost_bp == COSTS_BP[0]) else None,
            stats_out=counters if cost_bp == COSTS_BP[0] else None,
        )
    curve0 = nav_with_rank_cap(mkt, top_n=top_n, unit_cost=0.0, caps=caps)
    stats = {c: hb.alpha_of(curves[c], bench[c], mkt.dates)[0] for c in COSTS_BP}
    gross = hb.alpha_of(curve0, bench[0.0], mkt.dates)[0].get("alpha_annual")
    turnover_sum = float(sum(turns))
    metrics = cc.nav_metrics(curves[LEGACY_BP])   # 最大回撤按旧乘子口径，不随 COSTS_BP 顺序漂移
    return {
        "caps": ["none" if c is None else c for c in caps],
        "binding": bool((counters.get("forced_top") or 0) + (counters.get("forced_rest") or 0)),
        "forced_top": int(counters.get("forced_top") or 0),
        "forced_rest": int(counters.get("forced_rest") or 0),
        "turnover_sum": round(turnover_sum, 4),
        "turnover_per_year": round(turnover_sum / qh._years(mkt.dates), 3),
        "alpha_gross_0bp": gross,
        "net_by_cost_bp": {f"{c:g}": stats[c].get("alpha_annual") for c in COSTS_BP},
        "t_by_cost_bp": {f"{c:g}": stats[c].get("t_stat") for c in COSTS_BP},
        "breakeven_bp": round(gross / turnover_sum * 1e4, 1) if turnover_sum > 0 and gross is not None else None,
        "max_dd_27_2bp": metrics.get("max_dd"),
        "n_months": stats[COSTS_BP[0]].get("n_months"),
        "rebalance_traded": counters.get("traded"),
        "rebalance_scheduled": counters.get("scheduled"),
    }


def bitwise_guard(mkt: "hb.Market", top_n: int) -> dict[str, Any]:
    """caps=(None, None) 必须与 hold_band period=3 逐位相同（净值与逐日换手，容差 0）。"""
    turn_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST, period=PERIOD,
                                 turns_out=turn_ref)
    turn_new: list[float] = []
    curve_new = nav_with_rank_cap(mkt, top_n=top_n, unit_cost=BASELINE_COST, period=PERIOD,
                                  caps=(None, None), turns_out=turn_new)
    n = min(len(curve_ref), len(curve_new), len(turn_ref), len(turn_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n]))) if n else 1.0)
    turn_diff = float(np.max(np.abs(np.asarray(turn_ref[:n]) - np.asarray(turn_new[:n]))) if n else 1.0)
    return {"curve_max_abs_diff": curve_diff, "turn_max_abs_diff": turn_diff,
            "ok": bool(n > 0 and curve_diff == 0.0 and turn_diff == 0.0)}


def flat_reference() -> dict[str, dict[str, Any]]:
    """q-168 落盘的一刀切 1 季与基线两行，用来回答「比一刀切省多少」。"""
    payload = json.loads(qh.DEFAULT_JSON.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for tag, rows in payload["rows"].items():
        base = next(r for r in rows if r["max_hold_quarters"] is None)
        flat = next(r for r in rows if r["max_hold_quarters"] == FLAT_CAP)
        out[tag] = {
            "base": {"turnover_sum": base["turnover_sum"], "alpha_16bp": base["net_by_cost_bp"].get("16"),
                     "t_16bp": base["t_by_cost_bp"].get("16")},
            "flat": {"turnover_sum": flat["turnover_sum"], "alpha_16bp": flat["net_by_cost_bp"].get("16"),
                     "t_16bp": flat["t_by_cost_bp"].get("16"), "forced": flat["forced_out"],
                     "binding": flat["binding"]},
        }
    return out


def compare(tiered: dict[str, Any], flat: dict[str, Any]) -> dict[str, Any]:
    """分档 vs 一刀切 1 季：省换手多少、16bp 后超额差多少。"""
    t_turn, f_turn = tiered["turnover_sum"], flat["flat"]["turnover_sum"]
    t16, f16 = tiered["net_by_cost_bp"].get("16"), flat["flat"]["alpha_16bp"]
    return {
        "turnover_tiered": t_turn,
        "turnover_flat": f_turn,
        "turnover_saved_pct": round((f_turn - t_turn) / f_turn * 100, 2) if f_turn else None,
        "alpha16_tiered": t16,
        "alpha16_flat": f16,
        "alpha16_diff_pp": round((t16 - f16) * 100, 2) if (t16 is not None and f16 is not None) else None,
        "forced_tiered": tiered["forced_top"] + tiered["forced_rest"],
        "forced_flat": flat["flat"]["forced"],
    }


def conclude(rows: dict[str, dict[str, Any]], cmps: dict[str, dict[str, Any]],
             checks: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if not checks["bitwise"]["ok"]:
        out.append(f"**逐位守门未通过**：caps=(None,None) 与 hold_band 的净值差 "
                   f"{checks['bitwise']['curve_max_abs_diff']:.3e}、换手差 "
                   f"{checks['bitwise']['turn_max_abs_diff']:.3e}——净值不是等价副本，结论作废。")
        return out
    parts = []
    for tag in ("reference", "under_test"):
        c = cmps[tag]
        name = "参照窗" if tag == "reference" else "独立窗"
        if c["turnover_saved_pct"] is None or c["alpha16_diff_pp"] is None:
            continue
        parts.append(f"{name}省换手 {c['turnover_saved_pct']:+.2f}%、16bp 后超额差 {c['alpha16_diff_pp']:+.2f}pp")
    if not parts:
        out.append("两窗都没有可比的 16bp 档，出不了结论。")
        return out
    same = all(cmps[t]["alpha16_diff_pp"] is not None and cmps[t]["alpha16_diff_pp"] > 0
               for t in ("reference", "under_test"))
    same_turn = all(cmps[t]["turnover_saved_pct"] is not None and cmps[t]["turnover_saved_pct"] < 0
                    for t in ("reference", "under_test"))
    out.append(f"**分档（前 {TOP_BAND} 名留 {TIER_CAPS[0]} 季、其余留 {TIER_CAPS[1]} 季）vs 一刀切 "
               f"{FLAT_CAP} 季**：{'；'.join(parts)}。"
               + ("两窗同向：分档比一刀切**多付**换手还多赚，机制方向一致。" if same and same_turn else
                  "两窗方向不一致——只当路径读数，不能当机制。"))
    for tag in ("reference", "under_test"):
        r = rows[tag]
        name = "参照窗 2025-07~2026-12" if tag == "reference" else "独立窗 2024-07~2025-06"
        out.append(
            f"- {name}：分档 换手 {r['turnover_sum']:.2f}（{r['turnover_per_year']:.2f}/年）、"
            f"16bp 后 {qh._pc(r['net_by_cost_bp'].get('16'))}（t={qh._tn(r['t_by_cost_bp'].get('16'))}）、"
            f"13.615bp 后 {qh._pc(r['net_by_cost_bp'].get(str(CURRENT_BP)))}、"
            f"27.2bp 后（旧乘子·对照） {qh._pc(r['net_by_cost_bp'].get('27.2'))}、打平点 {r['breakeven_bp']}bp、"
            f"强制换出 {r['forced_top']}（前 {TOP_BAND}）+{r['forced_rest']}（其余）票·次、"
            f"实际换仓 {r['rebalance_traded']}/{r['rebalance_scheduled']}。")
    out.append(
        "- 口径提醒：名次档按**调仓当日名次**判（不是买入时的名次）；强制换出的票当日不回补。"
        "两窗都是样本内，t 值看方向，`promotion_allowed=false`。")
    return out


def _row(label: str, r: dict[str, Any], base: dict[str, Any] | None = None) -> str:
    """base 是 flat_reference 的简化字典（只有 turnover_sum / alpha_16bp），不是 run_tier 的行。"""
    net, t = r["net_by_cost_bp"], r["t_by_cost_bp"]
    d_turn = ""
    d16 = ""
    if base is not None:
        d_turn = f"{(r['turnover_sum'] / base['turnover_sum'] - 1.0) * 100:+.1f}%"
        n16, b16 = net.get("16"), base.get("alpha_16bp")
        d16 = f"{(n16 - b16) * 100:+.2f}pp" if (n16 is not None and b16 is not None) else "—"
    forced = r.get("forced_out")
    forced_txt = "—" if forced is None else str(forced)
    if "forced_top" in r:
        forced_txt = f"{r['forced_top']}+{r['forced_rest']}"
    return (f"| {label} | {r['turnover_sum']:.2f} | {d_turn} | {qh._pc(r.get('alpha_gross_0bp'))} | "
            f"{qh._pc(net.get(str(CURRENT_BP)))} | {qh._tn(t.get(str(CURRENT_BP)))} | "
            f"{qh._pc(net.get('16'))} | {d16} | {qh._tn(t.get('16'))} | {qh._pc(net.get('27.2'))} | "
            f"{qh._tn(t.get('27.2'))} | {forced_txt} |")


TABLE_HEAD = [
    "| 档位 | 双边换手 | 换手差 | 毛超额(0成本) | 13.615bp 后(现状) | t | 16bp 后 | 超额差 | t | "
    "27.2bp 后(旧乘子·对照) | t | 强制换出票·次 |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|",
]


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 分档持有上限：前 10 名留 2 季、11~30 名留 1 季（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/hold_cap_tiered.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有、季度再平衡（period=3）｜"
        f"参与因子 {meta['n_factors']} 个",
        "> 两窗都是**样本内**拆解，不是收益预测；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += payload["conclusion"]
    lines += [
        "",
        "## 守门",
        "",
        "| 检查 | 结果 | 证据 |",
        "|---|---|---|",
        f"| caps=(None,None) 与 hold_band period=3 逐位等价 | "
        f"{'通过' if payload['checks']['bitwise']['ok'] else '**未通过**'} "
        f"| 净值最大绝对差 {payload['checks']['bitwise']['curve_max_abs_diff']:.1e}、"
        f"换手最大绝对差 {payload['checks']['bitwise']['turn_max_abs_diff']:.1e}（容差 0） |",
    ]
    for tag, title in (("reference", "表 1 · 参照窗 2025-07-01 ~ 2026-12-04（既有 OOS 验证段）"),
                       ("under_test", "表 2 · 独立窗 2024-07-01 ~ 2025-06-30（样本内）")):
        base = payload["flat"][tag]["base"]
        flat = payload["flat"][tag]["flat"]
        lines += ["", f"## {title}", ""]
        lines += TABLE_HEAD
        lines.append(f"| 不设上限（基线） | {base['turnover_sum']:.2f} | — | — | "
                     f"— | — | {qh._pc(base['alpha_16bp'])} | — | {qh._tn(base['t_16bp'])} | — | — | 0 |")
        lines.append(f"| 一刀切 1 季（q-168） | {flat['turnover_sum']:.2f} | "
                     f"{(flat['turnover_sum'] / base['turnover_sum'] - 1.0) * 100:+.1f}% | — | "
                     f"— | — | {qh._pc(flat['alpha_16bp'])} | "
                     f"{((flat['alpha_16bp'] - base['alpha_16bp']) * 100):+.2f}pp | "
                     f"{qh._tn(flat['t_16bp'])} | — | — | {flat['forced']} |")
        lines.append(_row(f"分档（前 {TOP_BAND} 名 {TIER_CAPS[0]} 季 / 其余 {TIER_CAPS[1]} 季）",
                          payload["rows"][tag], base))
        lines += ["", NOTE_LINE if tag == "reference" else
                  "> 口径同上表：`13.615bp 后（现状）` 为当前单位口径，`27.2bp 后（旧乘子·对照）` 只作对照。", ""]
        c = payload["compare"][tag]
        lines += ["", f"对比一刀切：省换手 **{c['turnover_saved_pct']:+.2f}%**、"
                  f"16bp 后超额差 **{c['alpha16_diff_pp']:+.2f}pp**、"
                  f"强制换出 {c['forced_tiered']} vs {c['forced_flat']} 票·次。"]
    lines += [
        "",
        "读法：",
        "",
        "- 「不设上限」一行是 q-114 / q-120 的季度基线；分档表里的换手差/超额差都以它为分母。",
        "- 分档表「强制换出」列写成 `前10+其余`：前面那个数字来自高名次档（cap=2 季），后面来自 11~30 档（cap=1 季）。",
        "- 分档 vs 一刀切的差额只回答「省多少换手、少多少超额」，不回答「值不值」——值不值看 t 与打平点。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="分档持有上限：比一刀切省多少换手、少多少超额")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    flat = flat_reference()
    rows: dict[str, dict[str, Any]] = {}
    cmps: dict[str, dict[str, Any]] = {}
    checks: dict[str, Any] = {}
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        built = qw.build_window(raw, items, start, end, args.top_n)
        mkt, bench = built["mkt"], built["bench"]
        if tag == "reference":
            checks["bitwise"] = bitwise_guard(mkt, args.top_n)
        row = run_tier(mkt, bench, args.top_n, TIER_CAPS)
        rows[tag] = row
        cmps[tag] = compare(row, flat[tag])
        print(f"[{tag}] 分档 换手 {row['turnover_sum']:.4f}｜16bp {qh._pc(row['net_by_cost_bp'].get('16'))}｜"
              f"13.615bp {qh._pc(row['net_by_cost_bp'].get(str(CURRENT_BP)))}｜"
              f"强制 前{row['forced_top']}+其余{row['forced_rest']}｜对比一刀切 省换手 "
              f"{cmps[tag]['turnover_saved_pct']}%、超额差 {cmps[tag]['alpha16_diff_pp']}pp", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/hold_cap_tiered.py",
            "top_n": args.top_n,
            "n_factors": len(items),
            "period_months": PERIOD,
            "tier_caps": list(TIER_CAPS),
            "top_band": TOP_BAND,
            "flat_cap": FLAT_CAP,
            "costs_bp": list(COSTS_BP),
            "windows": {"reference": list(qw.WINDOW_REFERENCE),
                        "under_test": list(qw.WINDOW_UNDER_TEST)},
            "promotion_allowed": False,
            "limitations": [
                "两窗都是样本内：独立窗 2024-07~2025-06 是这批因子被挑出来时看过的区间，"
                "参照窗也已被反复使用，都不是盲测 OOS。",
                "股票池是今天的 300 只，两窗都有生存者偏差（与 quarterly 系列同口径）。",
                "季度格子只落 6 / 4 次实际换仓，t 值只能看方向；「与基线一致」的分档可能是结构空跑。",
                "名次档按调仓当日名次判，换一种口径（按买入名次）会得到另一套数字，本文件不覆盖。",
                "成本是线性「每单位换手 × bp」，不含大单冲击、涨跌停买不到、停牌，属上界外的乐观项。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "checks": checks,
        "rows": rows,
        "flat": flat,
        "compare": cmps,
        "conclusion": conclude(rows, cmps, checks),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {args.md_out} 与 {args.json_out}", flush=True)
    return 0 if checks["bitwise"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
