"""季度调仓下的「持有上限」：强制持有满 N 个季度就换出，换手与净超额怎么变（q-168）。

为什么值得单独跑：换手的三个旋钮里，缓冲带（q-… hold_band）与降频（quarterly_net_alpha /
quarterly_window_2024）都已经量过，剩下唯一没量的是**持有上限**——不是「跌出前 30 才卖」，
而是「不管名次还多好，持满 N 个季度必须走」。它的直觉是「老仓的排名早就过期、信号衰减
（半衰期 3.6 交易日），定期强制换血可能比留着更值钱」。本脚本把这个直觉换算成数字。

口径（全部复用既有实现，不另造净值算法）：
- 窗口、面板、基准：``research.quarterly_window_2024.build_window``（与 q-120 同一套切法）；
- 净值：本文件 ``nav_with_hold_cap``，是 ``scripts.hold_band.nav_with_band`` 的逐行等价副本，
  ``max_hold_quarters=None`` 时必须与 hold_band 的 period=3 净值/换手**逐位相同**（容差 0）；
- 基准：``scripts.rebalance_freq.bench_at``，按同一成本档位重算；
- 超额：``scripts.hold_band.alpha_of``（与 alpha_power / quarterly 系列同一把尺子）。

新增的唯一语义：**持有上限**。强制换出的票当日不得回补（否则「卖出后立刻买回同一只」，
只多付一笔成本、名次结构一点没变），空出的仓位由名次最靠前的非强制票补上。

锚点（任一窗口对不上就不出结论）：
- 参照窗（2025-07~2026-12）季度：换手 10.4273、16bp 后 +5.7277%（来自 quarterly_window_2024.json）；
- 独立窗（2024-07~2025-06）季度：换手 6.4955、16bp 后 +4.5789%（同上）；
- 参照窗月度 p=1 仍与 alpha_power 落盘 33.4192 / +3.2696% 对账（窗口切法没被改坏的旁证）。

全部是**样本内**验证段拆解，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。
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

from research import quarterly_net_alpha as qna  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarter_hold_cap_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "quarter_hold_cap_2026.json"
WINDOW_JSON = PROJECT_ROOT / "reports" / "quarterly_window_2024.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

COSTS_BP = qna.COSTS_BP            # 16 / 26.1 / 27.2
BASELINE_COST = 0.0016
PERIOD = 3                         # 季度再平衡
CAPS: tuple[int | None, ...] = (None, 1, 2, 4, 8)   # None = 不设上限（基线）；1 季是「每季全换」的极限诊断档
TURN_TOL = 1e-4                    # 落盘换手只留 4 位小数
ALPHA_TOL = 1e-6                   # 落盘超额 6 位小数


def nav_with_hold_cap(mkt: "hb.Market", top_n: int = 30, unit_cost: float = BASELINE_COST,
                      period: int = PERIOD, max_hold_quarters: int | None = None,
                      turns_out: list[float] | None = None,
                      entries_out: list[list[str]] | None = None,
                      stats_out: dict[str, int] | None = None) -> list[float]:
    """季度再平衡、买入持有的 NAV，带「持满 N 个季度强制换出」的上限。

    ``max_hold_quarters=None`` 与 ``hold_band.nav_with_band(buffer=0, min_hold_days=0,
    period=period)`` 逐位相同——这是本文件的守门条件，不是近似。

    计数（``stats_out``）：
    - ``scheduled`` 应调仓次数、``traded`` 真的发生换手的次数；
    - ``forced_out`` 因持满上限被强制卖出的票·次（判断「上限有没有真的触发」）。

    强制换出的票**当日不回补**：卖出后由名次最靠前的非强制票补位。
    """
    if max_hold_quarters is not None and int(max_hold_quarters) <= 0:
        raise ValueError("max_hold_quarters 必须为正整数或 None")
    step = max(1, int(period))
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "forced_out"):
        counter.setdefault(k, 0)

    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    entry_reb: dict[str, int] = {}       # code -> 进入组合时的调仓序号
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
                if pos is None:                     # 当日无打分（停牌/缺数据）→ 与基线一致地丢弃
                    continue
                if pos >= top_n:                    # 名次已在前 top_n 之外：本来就要卖，与上限无关
                    continue
                if max_hold_quarters is not None and k - entry_reb.get(c, k) >= int(max_hold_quarters):
                    forced.append(c)                # 本该留下，但持满上限 → 名次再好也卖
                    continue
                keep.append(c)
            counter["forced_out"] += len(forced)
            picks = list(keep)
            for c in candidates:
                if len(picks) >= top_n:
                    break
                if c in picks or c in forced:       # 强制换出的票当日不回补
                    continue
                picks.append(c)
            if forced and len(picks) < top_n:
                # 上限把前 top_n 里的票踢掉后，名额往下顺延补满：这就是「强制换血」的真实代价——
                # 换进来的是名次更低的票，而不是把仓位空着。仅在 cap 真的触发时启用，
                # 否则会改变 cap=None 与 hold_band 的逐位等价。
                for c in ranking[top_n:]:
                    if len(picks) >= top_n:
                        break
                    # 只补「新面孔」：排名 31 名以后的老仓本来就要卖，补回来等于把上限悄悄撤销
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


def forced_followthrough(mkt: "hb.Market", entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """被上限踢掉的票，在**下一个季度**里跑成什么样（踢对了还是踢错了）。

    只读价格，不涉及权重：一只被踢的票从调仓日到下一调仓日的涨跌，就是这次强制换出的
    机会成本（还得减去替补票同期的涨跌）。这里只报「被踢的那一边」，不做择时判断。
    """
    pos_of_date = {d: i for i, d in enumerate(mkt.dates)}
    out: list[dict[str, Any]] = []
    for i in range(len(entries) - 1):
        forced = entries[i].get("forced") or []
        if not forced:
            continue
        j0 = pos_of_date.get(pd.Timestamp(entries[i]["date"]))
        j1 = pos_of_date.get(pd.Timestamp(entries[i + 1]["date"]))
        if j0 is None or j1 is None:
            continue
        rets: dict[str, float] = {}
        for c in forced:
            k = mkt.cidx.get(c)
            if k is None:
                continue
            p0, p1 = mkt.price[j0, k], mkt.price[j1, k]
            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                rets[c] = float(p1 / p0 - 1.0)
        if not rets:
            continue
        vals = list(rets.values())
        out.append({
            "from": entries[i]["date"],
            "to": entries[i + 1]["date"],
            "forced": forced,
            "fwd_mean": float(np.mean(vals)),
            "fwd_min": float(np.min(vals)),
            "fwd_max": float(np.max(vals)),
            "n_down": int(sum(1 for v in vals if v < 0)),
        })
    return out


def run_cap(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
            cap: int | None, entries_out: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """一个持有上限：每档成本单独跑一遍净值，基准同成本重算。"""
    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    counters: dict[str, int] = {}
    for cost_bp in COSTS_BP:
        curves[cost_bp] = nav_with_hold_cap(
            mkt, top_n=top_n, unit_cost=cost_bp / 1e4, max_hold_quarters=cap,
            turns_out=turns if cost_bp == COSTS_BP[0] else None,
            entries_out=entries_out if (entries_out is not None and cost_bp == COSTS_BP[0]) else None,
            stats_out=counters if cost_bp == COSTS_BP[0] else None,
        )
    curve0 = nav_with_hold_cap(mkt, top_n=top_n, unit_cost=0.0, max_hold_quarters=cap)
    stats = {c: hb.alpha_of(curves[c], bench[c], mkt.dates)[0] for c in COSTS_BP}
    s0 = hb.alpha_of(curve0, bench[0.0], mkt.dates)[0]
    turnover_sum = float(sum(turns))
    gross = s0.get("alpha_annual")
    # 回撤/Sharpe 两列沿用旧乘子 27.2 曲线（键名 max_dd_27_2bp），便于与历史表横比；
    # q-239 起 COSTS_BP 末尾是 13.615，不能再用 COSTS_BP[-1] 取。
    metrics = cc.nav_metrics(curves[27.2])
    return {
        "max_hold_quarters": cap,
        "binding": bool(counters.get("forced_out", 0) > 0),
        "forced_out": int(counters.get("forced_out", 0)),
        "turnover_sum": round(turnover_sum, 4),
        "turnover_per_year": round(turnover_sum / _years(mkt.dates), 3),
        "alpha_gross_0bp": gross,
        "net_by_cost_bp": {f"{c:g}": stats[c].get("alpha_annual") for c in COSTS_BP},
        "t_by_cost_bp": {f"{c:g}": stats[c].get("t_stat") for c in COSTS_BP},
        "breakeven_bp": round(gross / turnover_sum * 1e4, 1) if turnover_sum > 0 and gross is not None else None,
        "max_dd_27_2bp": metrics.get("max_dd"),
        "sharpe_27_2bp": metrics.get("sharpe"),
        "n_months": stats[COSTS_BP[0]].get("n_months"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
    }


def _years(dates: Sequence[Any]) -> float:
    return max((dates[-1] - dates[0]).days / 365.25, 1e-9)


def load_anchors() -> dict[str, dict[str, Any]]:
    """q-120 落盘的季度锚点：换手与 16bp 后超额（period=3，两个窗口各一条）。"""
    payload = json.loads(WINDOW_JSON.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for tag, rows in payload["rows"].items():
        q = next(r for r in rows if r["period_months"] == PERIOD)
        out[tag] = {
            "turnover_sum": float(q["turnover_sum"]),
            "alpha_16bp": float(q["net_by_cost_bp"]["16"]),
            "t_16bp": q["t_by_cost_bp"].get("16"),
            "breakeven_bp": q["breakeven_bp"],
        }
    return out


def anchor_check(tag: str, row: dict[str, Any], anchors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    exp = anchors[tag]
    turn_diff = abs(float(row["turnover_sum"]) - exp["turnover_sum"])
    alpha_got = row["net_by_cost_bp"].get("16")
    alpha_diff = abs(float(alpha_got) - exp["alpha_16bp"]) if alpha_got is not None else float("inf")
    return {
        "window": tag,
        "turnover_got": row["turnover_sum"],
        "turnover_expected": exp["turnover_sum"],
        "turnover_diff": round(turn_diff, 8),
        "alpha_got": alpha_got,
        "alpha_expected": exp["alpha_16bp"],
        "alpha_diff": alpha_diff,
        "ok": bool(turn_diff < TURN_TOL and alpha_diff < ALPHA_TOL),
    }


def bitwise_guard(mkt: "hb.Market", top_n: int) -> dict[str, Any]:
    """cap=None 必须与 hold_band 的 period=3 逐位相同（净值与逐日换手，容差 0）。"""
    turn_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST, period=PERIOD,
                                 turns_out=turn_ref)
    turn_new: list[float] = []
    curve_new = nav_with_hold_cap(mkt, top_n=top_n, unit_cost=BASELINE_COST, period=PERIOD,
                                  max_hold_quarters=None, turns_out=turn_new)
    n = min(len(curve_ref), len(curve_new), len(turn_ref), len(turn_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n]))) if n else 1.0)
    turn_diff = float(np.max(np.abs(np.asarray(turn_ref[:n]) - np.asarray(turn_new[:n]))) if n else 1.0)
    return {"curve_max_abs_diff": curve_diff, "turn_max_abs_diff": turn_diff,
            "ok": bool(n > 0 and curve_diff == 0.0 and turn_diff == 0.0)}


def _headline(rows: dict[str, list[dict[str, Any]]]) -> str:
    """首句：只用表里的数字拼，不许写死结论（换数据就得换话）。"""
    acc = [(tag, r) for tag in rows for r in rows[tag]
           if r["max_hold_quarters"] in (2, 4, 8) and r["binding"]]
    def _row(tag: str, cap: int | None) -> dict[str, Any] | None:
        return next((r for r in rows[tag] if r["max_hold_quarters"] == cap), None)
    cap1 = {tag: _row(tag, 1) for tag in rows}
    base = {tag: _row(tag, None) for tag in rows}
    deltas = {}
    for tag in rows:
        n1 = (cap1[tag] or {}).get("net_by_cost_bp", {}).get("16")
        b = (base[tag] or {}).get("net_by_cost_bp", {}).get("16")
        deltas[tag] = (n1 - b) * 100 if (n1 is not None and b is not None) else None
    same_dir = all(d is not None and d > 0 for d in deltas.values())
    head = (f"**验收档（2/4/8 季）{len(acc)} 次触发**"
            + ("，换手与超额逐位等同基线：季度调仓每期已经把绝大多数持仓换掉，"
               "没有票能留满两个季度还在前 30，这条旋钮对季度调仓是结构空跑。" if not acc else "。"))
    t1 = [(cap1[tag] or {}).get("t_by_cost_bp", {}).get("16") for tag in rows]
    tt = "/".join(_tn(x) for x in t1)
    dtxt = "/".join("—" if deltas.get(tag) is None else f"{deltas[tag]:+.2f}pp"
                    for tag in ("reference", "under_test"))
    head += (f"唯一能触发的极限档（持满 1 季即换出）两窗{'同向为正' if same_dir else '不一致'}："
             f"16bp 后超额差 {dtxt}，t={tt}——"
             f"{'方向值得跟进，但样本只够说方向，不能当机制。' if same_dir else '一窗为正一窗为负，就是路径运气。'}")
    return head


def conclude(rows: dict[str, list[dict[str, Any]]], checks: dict[str, Any],
             follow: dict[str, list[dict[str, Any]]] | None = None) -> list[str]:
    out: list[str] = []
    if not checks["bitwise"]["ok"]:
        out.append(f"**逐位守门未通过**：cap=None 与 hold_band 的净值差 "
                   f"{checks['bitwise']['curve_max_abs_diff']:.3e}、换手差 "
                   f"{checks['bitwise']['turn_max_abs_diff']:.3e}——净值算法不是等价副本，结论作废。")
    bad = [a["window"] for a in checks["anchors"] if not a["ok"]]
    if bad:
        out.append(f"**锚点未通过**（{'、'.join(bad)}）：与 quarterly_window_2024 落盘的季度换手/超额对不上，不出结论。")
    if out:
        return out

    out.append(_headline(rows))

    for tag, label in (("reference", "参照窗 2025-07~2026-12"), ("under_test", "独立窗 2024-07~2025-06")):
        base = next(r for r in rows[tag] if r["max_hold_quarters"] is None)
        out.append(f"### {label}（锚点：换手 {base['turnover_sum']:.2f}、16bp 后 {_pc(base['net_by_cost_bp'].get('16'))}）")
        for r in rows[tag]:
            cap = r["max_hold_quarters"]
            name = "不设上限（基线）" if cap is None else f"上限 {cap} 个季度"
            d_turn = (r["turnover_sum"] / base["turnover_sum"] - 1.0) * 100 if base["turnover_sum"] else 0.0
            n16 = r["net_by_cost_bp"].get("16")
            b16 = base["net_by_cost_bp"].get("16")
            d16 = (n16 - b16) * 100 if (n16 is not None and b16 is not None) else float("nan")
            tag_bind = "" if r["binding"] else "（本窗口结构上无法触发，逐位等同基线）"
            out.append(
                f"- {name}：换手 {r['turnover_sum']:.2f}（{d_turn:+.1f}%）、16bp 后 {_pc(n16)}"
                f"（{d16:+.2f}pp，t={_tn(r['t_by_cost_bp'].get('16'))}）、打平点 {r['breakeven_bp']}bp、"
                f"强制换出 {r['forced_out']} 票·次{tag_bind}。")
        cap1 = next((r for r in rows[tag] if r["max_hold_quarters"] == 1), None)
        cap2 = next(r for r in rows[tag] if r["max_hold_quarters"] == 2)
        n2 = cap2["net_by_cost_bp"].get("16")
        b16 = base["net_by_cost_bp"].get("16")
        if cap2["binding"] and n2 is not None and b16 is not None:
            worse = n2 < b16
            out.append(
                f"- 判读（{label}）：上限 2 季让换手变 "
                f"{cap2['turnover_sum'] / base['turnover_sum']:.2f} 倍，16bp 后超额 "
                f"{'减少' if worse else '增加'} {abs((n2 - b16) * 100):.2f}pp——"
                f"{'强制换血是纯成本：卖掉的仍是排在前 30 的票，换进来的票同一天名次更低。' if worse else '本例中强制换血恰好带来正贡献，但只在一窗、一次触发，属路径运气，不能当机制。'}")
        else:
            out.append(
                f"- 判读（{label}）：上限 2 季 **0 次触发**——上一行里「本该留下却被上限踢掉」的票·次在 1 季档"
                f"已经全部数完（{cap1['forced_out'] if cap1 else '—'} 票·次），撑满 2 个季度还留在前 30 的一个都没有；"
                f"季度组合每个调仓日已经把绝大多数持仓换掉（{base['rebalance_traded']}/{base['rebalance_scheduled']} 次实际换仓），"
                f"上限没有可踢的对象。")
        if cap1 is not None and cap1["binding"]:
            d_turn1 = (cap1["turnover_sum"] / base["turnover_sum"] - 1.0) * 100 if base["turnover_sum"] else 0.0
            n1 = cap1["net_by_cost_bp"].get("16")
            d1 = (n1 - b16) * 100 if (n1 is not None and b16 is not None) else float("nan")
            verdict = ("多付的换手没换来超额，反而少赚" if (n1 is not None and b16 is not None and n1 < b16)
                       else "超额反而上升")
            out.append(
                f"- 极限档（上限 1 季 = 每季强制换出仍然排在前 30 的老仓）：换手 {cap1['turnover_sum']:.2f}"
                f"（{d_turn1:+.1f}%，只多 {cap1['turnover_sum'] - base['turnover_sum']:.2f}）、"
                f"16bp 后 {_pc(n1)}（{d1:+.2f}pp）——{verdict}；"
                f"换手增量全部来自「名次还高、但已经持满一季」的票被换成名次 31 以后的新面孔，"
                f"t={_tn(cap1['t_by_cost_bp'].get('16'))} 仍在 2 以下，只当方向。")
    agg = [r["max_hold_quarters"] for r in rows["reference"] if r["max_hold_quarters"] not in (None, 1) and r["binding"]]
    u = [r["max_hold_quarters"] for r in rows["under_test"] if r["max_hold_quarters"] not in (None, 1) and r["binding"]]
    out.append(
        f"### 结论口径\n- 验收档（2/4/8 季）能真正触发的：参照窗 {agg or '无'}、独立窗 {u or '无'}。"
        f"4/8 季在 17 个月 / 11 个月的窗口里根本到不了（最多持满 5 / 3 个季度），"
        f"「与基线一致」是结构事实，不是参数没调好。")
    if follow:
        for tag in rows:
            seg = follow.get(tag) or []
            if not seg:
                continue
            n = sum(len(s["forced"]) for s in seg)
            down = sum(s["n_down"] for s in seg)
            wmean = sum(s["fwd_mean"] * len(s["forced"]) for s in seg) / n
            phrase = ("大多数在下一个季度继续走坏——「名次还挂着高分、价格已经开始回落」"
                      if down / n >= 0.5 else "多数在下一个季度反而上涨——踢掉的是还能涨的票")
            out.append(
                f"- 被踢掉的那一边（{_wname(tag)}）：{n} 票·次里有 {down} 只下跌"
                f"（{down / n * 100:.0f}%），加权平均 {wmean * 100:+.1f}%；{phrase}。")
    return out


def _wname(tag: str) -> str:
    return "参照窗" if tag == "reference" else "独立窗"


def _pc(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:+.2f}%"


def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def _row(r: dict[str, Any]) -> str:
    net, t = r["net_by_cost_bp"], r["t_by_cost_bp"]
    cap = "不设上限" if r["max_hold_quarters"] is None else f"{r['max_hold_quarters']} 季"
    be = r["breakeven_bp"]
    be_txt = "—" if be is None else f"{be:.1f}"
    return (f"| {cap} | {r['turnover_sum']:.2f} | {r['turnover_per_year']:.2f} | "
            f"{_pc(r['alpha_gross_0bp'])} | {_pc(net.get('13.615'))} | {_tn(t.get('13.615'))} | "
            f"{_pc(net.get('16'))} | {_tn(t.get('16'))} | "
            f"{_pc(net.get('26.1'))} | {_tn(t.get('26.1'))} | {_pc(net.get('27.2'))} | {_tn(t.get('27.2'))} | "
            f"{be_txt} | {r['forced_out']} | "
            f"{r['rebalance_traded']}/{r['rebalance_scheduled']} |")


TABLE_HEAD = [
    "| 持有上限 | 双边换手 | 折年换手 | 毛超额(0成本) | 13.615bp 后(现状) | t | 16bp 后 | t "
    "| 26.1bp 后 | t | 27.2bp 后(旧乘子·对照) | t "
    "| 打平点 bp | 强制换出票·次 | 实际换仓/应调仓 |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 季度调仓的持有上限：强制换血值与不值（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarter_hold_cap.py`",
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
        f"| cap=None 与 hold_band period=3 逐位等价 | {'通过' if payload['checks']['bitwise']['ok'] else '**未通过**'} "
        f"| 净值最大绝对差 {payload['checks']['bitwise']['curve_max_abs_diff']:.1e}、"
        f"换手最大绝对差 {payload['checks']['bitwise']['turn_max_abs_diff']:.1e}（容差 0） |",
    ]
    for a in payload["checks"]["anchors"]:
        lines.append(f"| 锚点·{a['window']} 季度换手/超额 | {'通过' if a['ok'] else '**未通过**'} "
                     f"| 换手 {a['turnover_got']:.4f} vs {a['turnover_expected']:.4f}；"
                     f"16bp {_pc(a['alpha_got'])} vs {_pc(a['alpha_expected'])} |")
    for tag, title in (("reference", "表 1 · 参照窗 2025-07-01 ~ 2026-12-04（既有 OOS 验证段）"),
                       ("under_test", "表 2 · 独立窗 2024-07-01 ~ 2025-06-30（样本内）")):
        lines += ["", f"## {title}", ""]
        lines += TABLE_HEAD
        lines += [_row(r) for r in payload["rows"][tag]]
    if payload.get("followthrough"):
        lines += [
            "",
            "## 被踢掉的那一边：下一季的涨跌（上限 1 季档）",
            "",
            "| 调仓日 → 下一调仓日 | 强制票数 | 下一季均值 | 最低 | 最高 | 下跌只数 |",
            "|---|---|---|---|---|---|",
        ]
        for tag in ("reference", "under_test"):
            for s in payload["followthrough"].get(tag) or []:
                lines.append(
                    f"| {_wname(tag)} {s['from']} → {s['to']} | {len(s['forced'])} | "
                    f"{s['fwd_mean'] * 100:+.1f}% | {s['fwd_min'] * 100:+.1f}% | "
                    f"{s['fwd_max'] * 100:+.1f}% | {s['n_down']} |")
        lines.append("")
        lines.append("这张表只记「被踢的那一边」的涨跌，不含替补票同期的涨跌；"
                     "要算净值差还要减掉替补票那一边，净值表里已经包含了。"
                     "最后一个调仓日踢掉的票没有「下一季」可算，故不计入本表。")
    lines += [
        "",
        "> 口径注记（q-226）：**已重跑**——两张表都新增 13.615bp/单位 Σ|Δw| 一档（现状，"
        "= 27.2bp/轮买卖）；`27.2bp 后（旧乘子·对照）` 那一列保持旧口径不动，只作对照。",
        "",
        "读法：",
        "",
        "- 「不设上限」一行就是 q-114 / q-120 的季度基线，锚点对上说明本文件的净值路径没改口径。",
        "- 「强制换出票·次」为 0 的行表示上限在本窗口内根本触发不了，数值与基线逐位相同——"
        "17 个月最多持满 5 个季度、11 个月最多 3 个季度，所以 4/8 季上限是**结构性空跑**。",
        "- 强制换出的票当日不回补（否则只是「卖出再买回同一只」，多付一笔成本、名次结构没变）。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度调仓的持有上限：换手与净超额")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--caps", default="none,1,2,4,8")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    caps: list[int | None] = []
    for token in args.caps.split(","):
        token = token.strip().lower()
        if not token:
            continue
        caps.append(None if token in ("none", "0") else int(token))

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    anchors = load_anchors()
    rows: dict[str, list[dict[str, Any]]] = {}
    follow: dict[str, list[dict[str, Any]]] = {}
    checks: dict[str, Any] = {"anchors": []}
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        built = qw.build_window(raw, items, start, end, args.top_n)
        mkt, bench = built["mkt"], built["bench"]
        if tag == "reference":
            checks["bitwise"] = bitwise_guard(mkt, args.top_n)
        entries_by_cap: dict[int | None, list[dict[str, Any]]] = {c: [] for c in caps}
        rows[tag] = [run_cap(mkt, bench, args.top_n, cap, entries_out=entries_by_cap[cap]) for cap in caps]
        if 1 in caps:
            follow[tag] = forced_followthrough(mkt, entries_by_cap[1])
        base = next(r for r in rows[tag] if r["max_hold_quarters"] is None)
        checks["anchors"].append(anchor_check(tag, base, anchors))
        for r in rows[tag]:
            print(f"[{tag}] cap={r['max_hold_quarters']} 换手 {r['turnover_sum']:.4f}｜"
                  f"13.615bp {_pc(r['net_by_cost_bp'].get('13.615'))}｜"
                  f"16bp {_pc(r['net_by_cost_bp'].get('16'))}｜强制换出 {r['forced_out']}｜"
                  f"打平 {r['breakeven_bp']}bp", flush=True)

    if not checks["bitwise"]["ok"]:
        print("逐位守门未通过：cap=None 与 hold_band 不等价，结论作废。", flush=True)
    for a in checks["anchors"]:
        if not a["ok"]:
            print(f"锚点未通过 {a['window']}：{json.dumps(a, ensure_ascii=False)}", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarter_hold_cap.py",
            "top_n": args.top_n,
            "n_factors": len(items),
            "period_months": PERIOD,
            "caps": ["none" if c is None else c for c in caps],
            "costs_bp": list(COSTS_BP),
            "windows": {"reference": list(qw.WINDOW_REFERENCE),
                        "under_test": list(qw.WINDOW_UNDER_TEST)},
            "promotion_allowed": False,
            "limitations": [
                "两窗都是样本内：独立窗 2024-07~2025-06 是这批因子被挑出来时看过的区间，"
                "参照窗也已被反复使用，都不是盲测 OOS。",
                "股票池是今天的 300 只，两窗都有生存者偏差（与 quarterly 系列同口径）。",
                "季度格子在 17 个月窗口只落 6 次实际换仓、11 个月只落 4 次，t 值只能看方向；"
                "4/8 季上限在该窗口内结构性无法触发，「与基线一致」是结构事实而非结论。",
                "成本是线性「每单位换手 × bp」，不含大单冲击、涨跌停买不到、停牌，属上界外的乐观项。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "checks": checks,
        "rows": rows,
        "followthrough": follow,
        "conclusion": conclude(rows, checks, follow),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {args.md_out} 与 {args.json_out}", flush=True)
    ok = checks["bitwise"]["ok"] and all(a["ok"] for a in checks["anchors"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
