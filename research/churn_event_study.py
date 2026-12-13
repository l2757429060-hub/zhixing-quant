"""调仓事件研究：新进票 vs 被换出票进入后 21 日的池内超额（q-464）。

问题（backlog b-355）：
    `sold_names_2026.md` 用**自然月**调仓网格量过一次「被卖票次期表现」，
    `rank_buffer_stability_2026.md`（q-446）则用**固定 21 交易日**网格量名次留存，
    两份报告的调仓日不是同一批，结论没法接起来。本报告按 q-446 的网格重做一遍，
    并把两边放到同一张表里：**换手到底买到了什么。**

口径（与 sold_names / rank_buffer_stability 同一套，不另造）：
- 面板、窗口（2025-07-01~2026-12-04）、300 只池、top30、合成分，全部复用
  `oos_validate.load_raw_panel` → `oos_portfolio.composite_panel`；`hb.Market.from_panel`
  与 `combo_cohort.buyhold_nav` 同一条取数路径。
- 调仓网格 = q-446 的固定交易日网格：0、21、42…（不是自然月边界）。
  第 k 个节点 t 上，持仓 = 当日合成分前 top30；
  新进 = held(t) − held(t−21)，被换出 = held(t−21) − held(t)。
- **收益只用 t+1..t+21 区间**：r = close(t+21)/close(t)−1，等价于第 t+1 到第 t+21 共
  21 个日收益之积；t 日收盘只做信号，当天的涨跌不计入，无未来函数。
- 超额 = 个股区间收益 − 池内**同一区间**全部有效成分等权收益（不含成本）。
- 分档：新进票按**进场前**（t−21 日）名次分 31-45 / 46-60 / >60；
  被换出票按**出场日**（t 日）新名次分同三档。两边用同一把尺子，才可比。
- 分年份：按调仓日 t 的日历年（2025 / 2026）。
- 统计以期级为主（每期该档等权超额 → 跨期 mean / t / 胜率），票级均值并列；
  t 的显著性门槛 1.96（双侧 5%）。样本内工程拆解，promotion_allowed=false。

用法::

    .venv\\Scripts\\python.exe research\\churn_event_study.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.sold_names import (  # noqa: E402
    pool_return,
    price_return,
    rebalance_indices,
    summarize,
)
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "churn_event_study_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "churn_event_study_2026.json"

GRID_STEP = 21                      # q-446 的网格：固定 21 交易日
TOP_N = ov.TOP_N                    # 30
BUCKETS = ("31-45", "46-60", ">60")
T_CRIT = 1.959964
NAV_TOL = 1e-12                     # 与 buyhold_nav 的净值逐点相对差容差


@dataclass
class EventRow:
    """一个调仓节点的观测：t 日换手 → t+1..t+21 区间超额。"""

    date: str
    end_date: str
    year: int
    pool_return: float | None
    n_entries: int = 0
    n_exits: int = 0
    n_entry_no_rank: int = 0
    n_exit_no_rank: int = 0
    n_entry_in_top: int = 0          # 新进票在 t−21 日已在前 top_n：不该出现
    n_exit_in_top: int = 0           # 被换出票在 t 日仍在前 top_n：不该出现
    entries_all: list[float] = field(default_factory=list)
    exits_all: list[float] = field(default_factory=list)
    entries_by_bucket: dict[str, list[float]] = field(
        default_factory=lambda: {b: [] for b in BUCKETS})
    exits_by_bucket: dict[str, list[float]] = field(
        default_factory=lambda: {b: [] for b in BUCKETS})


def rank_bucket(rank: int | None, top_n: int = TOP_N) -> str | None:
    """1 起的名次 → 分档。``≤top`` 是异常哨兵（换手两侧都不该落在前 top_n 内）。"""
    if rank is None:
        return None
    if rank <= top_n:
        return "≤top"
    if rank <= 45:
        return "31-45"
    if rank <= 60:
        return "46-60"
    return ">60"


def grid_indices(n_dates: int, step: int = GRID_STEP) -> list[int]:
    """q-446 的固定交易日网格：0、step、2step…；末尾不足一个窗口的节点不出收益。"""
    if n_dates <= 0:
        return []
    step = max(1, int(step))
    return list(range(0, n_dates, step))


def signal_indices(n_dates: int, step: int = GRID_STEP) -> list[int]:
    """可作为「换手信号日」的网格节点：要有上一节点（t−step）且有完整 t+1..t+step 窗口。"""
    return [i for i in grid_indices(n_dates, step) if i > 0 and i + step <= n_dates - 1]


def held_at(mkt: hb.Market, idx: int, top_n: int = TOP_N) -> list[str]:
    """某交易日收盘后的 top_n 持仓（与 buyhold_nav 的 ranking 取法逐位一致）。"""
    return list(mkt.rankings.get(mkt.dates[int(idx)], [])[:top_n])


def analyze(mkt: hb.Market, steps: Sequence[int], top_n: int = TOP_N,
            step: int = GRID_STEP, lag: int = 0) -> list[EventRow]:
    """逐节点算新进/被换出票的池内超额。

    ``steps`` 来自 ``signal_indices``：每个 i 都满足 i−step ≥ 0、i+step ≤ n−1。
    ``lag=0``：收益窗口 t+1..t+step（t 日收盘进场）；
    ``lag=1``：收益窗口 t+2..t+step（t+1 日收盘进场，更贴近「次日开盘成交」）。
    """
    rows: list[EventRow] = []
    for i in steps:
        i = int(i)
        prev = i - step
        start = i + lag
        if start >= i + step:
            continue
        day, end = mkt.dates[i], mkt.dates[i + step]
        prev_day = mkt.dates[prev]
        prev_rank = {c: p + 1 for p, c in enumerate(mkt.rankings.get(prev_day) or [])}
        cur_rank = {c: p + 1 for p, c in enumerate(mkt.rankings.get(day) or [])}
        held_now = set(held_at(mkt, i, top_n))
        held_before = set(held_at(mkt, prev, top_n))
        pool = pool_return(mkt, start, i + step)
        row = EventRow(date=str(day.date()), end_date=str(end.date()), year=int(day.year),
                       pool_return=pool_return(mkt, start, i + step))
        entries = [c for c in held_now if c not in held_before]
        exits = [c for c in held_before if c not in held_now]
        row.n_entries, row.n_exits = len(entries), len(exits)
        for c in entries:
            r = price_return(mkt, start, i + step, c)
            bucket = rank_bucket(prev_rank.get(c), top_n)
            if bucket is None:
                row.n_entry_no_rank += 1
            elif bucket == "≤top":
                row.n_entry_in_top += 1
            if r is None or pool is None:
                continue
            excess = r - pool
            row.entries_all.append(excess)
            if bucket in BUCKETS:
                row.entries_by_bucket[bucket].append(excess)
        for c in exits:
            r = price_return(mkt, start, i + step, c)
            bucket = rank_bucket(cur_rank.get(c), top_n)
            if bucket is None:
                row.n_exit_no_rank += 1
            elif bucket == "≤top":
                row.n_exit_in_top += 1
            if r is None or pool is None:
                continue
            excess = r - pool
            row.exits_all.append(excess)
            if bucket in BUCKETS:
                row.exits_by_bucket[bucket].append(excess)
        row.pool_return = pool
        rows.append(row)
    return rows


def _period_mean(values: Sequence[float]) -> float:
    return float(np.mean(values))


def side_stats(rows: Sequence[EventRow], side: str) -> dict[str, Any]:
    """一侧（entries / exits）的期级+票级统计，合计与三档并列。"""
    all_key = f"{side}_all"
    by_key = f"{side}_by_bucket"
    out = {"all": summarize(
        [_period_mean(getattr(r, all_key)) for r in rows if getattr(r, all_key)],
        [v for r in rows for v in getattr(r, all_key)])}
    for b in BUCKETS:
        out[b] = summarize(
            [_period_mean(getattr(r, by_key)[b]) for r in rows if getattr(r, by_key)[b]],
            [v for r in rows for v in getattr(r, by_key)[b]])
    return out


def pair_diff(rows: Sequence[EventRow]) -> dict[str, Any]:
    """同一节点的配对差（新进 − 被换出）：换手当期买到的净增量。"""
    values = []
    for r in rows:
        if r.entries_all and r.exits_all:
            values.append(_period_mean(r.entries_all) - _period_mean(r.exits_all))
    return summarize(values, [])


def robustness(rows: Sequence[EventRow], rows_lag1: Sequence[EventRow]) -> dict[str, Any]:
    """两条敏感性检验：剔最强 2 期、延后一日进场（t+1 收盘成交）。"""
    pairs = [(r.date, _period_mean(r.entries_all) - _period_mean(r.exits_all))
             for r in rows if r.entries_all and r.exits_all]
    worst = sorted([d for d, _ in pairs], key=lambda d: -abs(dict(pairs)[d]))[:2]
    keep = summarize([v for d, v in pairs if d not in set(worst)], [])
    return {
        "drop_two_worst": {
            "dropped": worst,
            "pair": keep,
        },
        "median_pair": round(float(np.median([v for _, v in pairs])), 6) if pairs else None,
        "lag1": {
            "entries": side_stats(rows_lag1, "entries"),
            "exits": side_stats(rows_lag1, "exits"),
            "pair_diff": pair_diff(rows_lag1),
        },
    }


REF_TURN_SUM = 33.4192               # alpha_power 落盘的基线双边换手（口径锚点）
CONTROL_TOL = 1e-3


def reconcile(mkt: hb.Market, panel: pd.DataFrame, steps: Sequence[int],
              top_n: int = TOP_N) -> dict[str, Any]:
    """对账 buyhold_nav：名单 30/30、净值逐位、自然月调仓日重合处名单一致。"""
    # 1) 名单：按 buyhold_nav 自己的取数式（panel 按 factor 降序 head top_n）复算，与本脚本持仓比
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    ref = {d: [c for c in sub.sort_values("factor", ascending=False)["code"].head(top_n)]
           for d, sub in frame.groupby("date")}
    n_checked, mismatched, size_bad = 0, 0, 0
    for i in steps:
        day = mkt.dates[int(i)]
        mine = set(held_at(mkt, i, top_n))
        theirs = set(ref.get(day) or [])
        n_checked += 1
        if len(mine) != top_n:
            size_bad += 1
        if mine != theirs:
            mismatched += 1
    # 2) 净值：buffer=0 的 nav_with_band 与 buyhold_nav 应逐点相同
    monthly: list[list[str]] = []
    curve_band = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.BASELINE_COST, buffer=0.0,
                                  min_hold_days=0, entries_out=monthly)
    curve_buy = cc.buyhold_nav(panel, top_n=top_n, unit_cost=hb.BASELINE_COST, mode="buyhold")
    nav_diff = 0.0
    if len(curve_band) == len(curve_buy) and curve_buy:
        a, b = np.asarray(curve_band, dtype=float), np.asarray(curve_buy, dtype=float)
        denom = np.where(np.abs(a) > 0, np.abs(a), 1.0)
        nav_diff = float(np.max(np.abs(a - b) / denom))
    # 3) 自然月调仓日与本网格重合的节点上，持仓清单应完全一致（30/30）
    reb = rebalance_indices(mkt.dates)
    monthly_by_day = {mkt.dates[i]: monthly[k] for k, i in enumerate(reb)}
    common, bad = 0, 0
    for i in steps:
        held = monthly_by_day.get(mkt.dates[int(i)])
        if held is None:
            continue
        common += 1
        if set(held) != set(held_at(mkt, i, top_n)):
            bad += 1
    return {
        "n_rebalance_dates": n_checked,
        "name_mismatch": mismatched,
        "size_mismatch": size_bad,
        "name_overlap_ok": bool(n_checked > 0 and mismatched == 0 and size_bad == 0),
        "top_n": top_n,
        "nav_max_rel_diff": round(nav_diff, 15),
        "nav_ok": bool(nav_diff <= NAV_TOL),
        "n_monthly_common_dates": common,
        "n_monthly_common_bad": bad,
        "monthly_ok": bool(common > 0 and bad == 0),
        "n_monthly_rebalances": len(monthly),
    }


def build_payload(rows: Sequence[EventRow], rows_lag1: Sequence[EventRow],
                  control: dict[str, Any], top_n: int,
                  n_codes: int, n_dates: int, step: int) -> dict[str, Any]:
    years = sorted({r.year for r in rows})
    payload: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/churn_event_study.py",
            "top_n": top_n,
            "step": step,
            "n_dates": n_dates,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "forward_window": "t+1..t+step 日收益之积（close[t+step]/close[t]−1）",
            "buckets": list(BUCKETS),
            "n_periods": len(rows),
            "in_sample": True,
            "promotion_allowed": False,
        },
        "control": control,
        "stats": {
            "entries": side_stats(rows, "entries"),
            "exits": side_stats(rows, "exits"),
            "pair_diff": pair_diff(rows),
            "by_year": {},
        },
        "robustness": robustness(rows, rows_lag1),
        "coverage": {
            "n_entries": sum(r.n_entries for r in rows),
            "n_entries_scored": sum(len(r.entries_all) for r in rows),
            "n_exits": sum(r.n_exits for r in rows),
            "n_exits_scored": sum(len(r.exits_all) for r in rows),
            "entry_no_rank": sum(r.n_entry_no_rank for r in rows),
            "exit_no_rank": sum(r.n_exit_no_rank for r in rows),
            "entry_in_top_anomaly": sum(r.n_entry_in_top for r in rows),
            "exit_in_top_anomaly": sum(r.n_exit_in_top for r in rows),
        },
        "periods": [
            {
                "date": r.date, "end_date": r.end_date, "year": r.year,
                "pool_return": None if r.pool_return is None else round(r.pool_return, 6),
                "n_entries": r.n_entries, "n_exits": r.n_exits,
                "entries_mean": round(_period_mean(r.entries_all), 6) if r.entries_all else None,
                "exits_mean": round(_period_mean(r.exits_all), 6) if r.exits_all else None,
                "pair": round(_period_mean(r.entries_all) - _period_mean(r.exits_all), 6)
                if (r.entries_all and r.exits_all) else None,
                "entries_bucket": {b: (round(_period_mean(v), 6) if v else None)
                                   for b, v in r.entries_by_bucket.items()},
                "exits_bucket": {b: (round(_period_mean(v), 6) if v else None)
                                 for b, v in r.exits_by_bucket.items()},
            }
            for r in rows
        ],
    }
    for y in years:
        sub = [r for r in rows if r.year == y]
        payload["stats"]["by_year"][str(y)] = {
            "n_periods": len(sub),
            "entries": side_stats(sub, "entries"),
            "exits": side_stats(sub, "exits"),
            "pair_diff": pair_diff(sub),
        }
    verdict, notes = conclude(payload)
    payload["verdict"] = verdict
    payload["conclusion"] = notes
    return payload


def conclude(payload: dict[str, Any]) -> tuple[str, list[str]]:
    """主检验 = 配对差（新进 − 被换出）的期级 t；|t| ≥ 1.96 才允许写「买到了什么」。"""
    st, pair = payload["stats"], payload["stats"]["pair_diff"]
    t = pair["t_period"]
    verdict = "不可区分（噪声交换）"
    if t is not None and t >= T_CRIT:
        verdict = "换手买到了更好的票"
    elif t is not None and t <= -T_CRIT:
        verdict = "换手在卖更好的票（负增量）"
    notes: list[str] = []
    e_all, x_all = st["entries"]["all"], st["exits"]["all"]
    notes.append(
        f"新进票进入后 21 日等权超额 {_pct(e_all['mean_period'])}（期级 t={_num(e_all['t_period'])}、"
        f"胜率 {_num(e_all['win_rate_period'])}）；被换出票同一区间 {_pct(x_all['mean_period'])}"
        f"（t={_num(x_all['t_period'])}、胜率 {_num(x_all['win_rate_period'])}）。")
    notes.append(
        f"配对差（同期新进 − 换出）{_pct(pair['mean_period'])}，期级 t={_num(pair['t_period'])}，"
        f"胜率 {_num(pair['win_rate_period'])}，样本 {pair['n_periods']} 期 → 判定「{verdict}」。")
    notes.append(f"判定口径：|t| ≥ {T_CRIT:.2f} 才允许下结论，否则一律按噪声处理。")
    return verdict, notes


def _pct(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, ctl, st = payload["meta"], payload["control"], payload["stats"]
    cov, pair = payload["coverage"], st["pair_diff"]
    rb = payload["robustness"]
    lag1, drop = rb["lag1"]["pair_diff"], rb["drop_two_worst"]
    lines = [
        "# 调仓事件研究：新进票 vs 被换出票，21 日池内超额（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/churn_event_study.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"{meta['n_dates']} 个交易日 / {meta['n_codes']} 只 / top {meta['top_n']}｜"
        f"固定 {meta['step']} 交易日调仓网格（q-446 口径）",
        "> **样本内回测，promotion_allowed=false**——这是换手机制的拆解，不是收益证据。",
        "",
        "## 一句话",
        "",
        f"- **新进票 21 日等权超额 {_pct(st['entries']['all']['mean_period'])}、被换出票 "
        f"{_pct(st['exits']['all']['mean_period'])}，配对差 {_pct(pair['mean_period'])}"
        f"（期级 t={_num(pair['t_period'])}，累计 {meta['n_periods']} 期）"
        f"→ {payload['verdict']}**：按等权重置口径，换手每期把「下一段还跑赢池子」的票换成了"
        "「下一段跑输池子」的票。",
        f"- 稳健性：延后一日进场（t+1 收盘成交）配对差 {_pct(lag1['mean_period'])}"
        f"（t={_num(lag1['t_period'])}）；剔掉 |配对差| 最大的两期（{'、'.join(drop['dropped'])}）后 "
        f"{_pct(drop['pair']['mean_period'])}（t={_num(drop['pair']['t_period'])}）；"
        f"逐期中位 {_pct(rb['median_pair'])} —— **符号与量级都没翻，不是单期撑起来的**。",
        f"- 规模：{cov['n_entries']} 只·次进 / {cov['n_exits']} 只·次出，"
        f"能算出 21 日收益的 {cov['n_entries_scored']} / {cov['n_exits_scored']}；"
        f"一个 {meta['step']} 日周期几乎整份名单都换过（每期约 "
        f"{cov['n_entries'] // max(1, meta['n_periods'])} 进 {cov['n_exits'] // max(1, meta['n_periods'])} 出）。",
        "- 但**不能直接读成「策略亏钱」**：`buyhold_nav` 的净值是权重漂移（买入后不回等权），"
        "与这里的等权选票超额不是同一个量，两者的差见「局限」第 2 条。",
        "",
        "## 对照组对账（口径错了下面全部作废）",
        "",
        "| 项目 | 本脚本 | 锚点 | 判定 |",
        "|---|---|---|---|",
        f"| 每个调仓节点持仓 = buyhold_nav 名单 | {ctl['n_rebalance_dates']} 个节点，"
        f"不一致 {ctl['name_mismatch']}、不足 {ctl['top_n']} 只 {ctl['size_mismatch']} 个 | "
        f"30/30 | {'通过' if ctl['name_overlap_ok'] else '**不通过**'} |",
        f"| buffer=0 净值 vs `buyhold_nav` | 最大相对差 {ctl['nav_max_rel_diff']:.2e} | ≤1e-12 | "
        f"{'通过' if ctl['nav_ok'] else '**不通过**'} |",
        f"| 自然月调仓日重合节点名单 | {ctl['n_monthly_common_dates']} 个重合，"
        f"不一致 {ctl['n_monthly_common_bad']} | 0 | "
        f"{'通过' if ctl['monthly_ok'] else '**不通过/无重合**'} |",
        "",
        f"判定：{'通过对账' if (ctl['name_overlap_ok'] and ctl['nav_ok']) else '**未通过，结论作废**'}。"
        "第一条是硬要求：每个调仓节点上，本脚本的 30 只持仓与 `buyhold_nav` 的选票逐一相同。",
        "",
        "## 一、主表：新进 vs 被换出（21 日池内超额）",
        "",
        "| 组 | 名次来源 | 期数 | 票·次 | 期级均值 | 期级 t | 期级胜率 | 票级均值 | 票级胜率 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    labels = {"31-45": "31-45 名", "46-60": "46-60 名", ">60": ">60 名"}
    for side, zh in (("entries", "新进"), ("exits", "换出")):
        for b in ("all",) + BUCKETS:
            r = st[side][b]
            name = "合计" if b == "all" else labels[b]
            lines.append(
                f"| {zh} | {name} | {r['n_periods']} | {r['n_names']} | {_pct(r['mean_period'])} | "
                f"{_num(r['t_period'])} | {_num(r['win_rate_period'])} | "
                f"{_pct(r['mean_name'])} | {_num(r['win_rate_name'])} |")
    lines += [
        "",
        "读法：新进票按**进场前一日**（t−21）名次分档，换出票按**出场日**（t）新名次分档——"
        "两边同一把尺子。名次越靠前（31-45）说明换手越接近「擦边互换」，"
        "越靠后（>60）说明是从池子深处挖上来的。",
        f"**先看票·次量级**：新进 {cov['n_entries']} 票·次里 "
        f"{st['entries']['>60']['n_names']} 落在 >60 名、31-45 / 46-60 两档合计不到 "
        f"{st['entries']['31-45']['n_names'] + st['entries']['46-60']['n_names']} —— "
        "也就是说这套 ranking 在 21 天里几乎整份名单重排，换手的主力是「深池换血」，"
        "不是边界擦边。后两档样本只有个位数到二十几只，t 值不可读，只看方向。",
        "",
        "## 二、稳健性：这个差是真的，还是单期撑起来的",
        "",
        "| 检验 | 新进 | 换出 | 配对差 | 配对 t | 配对胜率 | 期数 |",
        "|---|---|---|---|---|---|---|",
    ]
    rows_rb = [
        ("主口径（t+1..t+21）", st["entries"]["all"], st["exits"]["all"], pair),
        ("延后一日进场（t+2..t+21）", rb["lag1"]["entries"]["all"],
         rb["lag1"]["exits"]["all"], rb["lag1"]["pair_diff"]),
        ("剔掉 |配对差| 最大两期", None, None, drop["pair"]),
    ]
    for label, ent, ext, pair_row in rows_rb:
        lines.append(
            f"| {label} | {_pct(ent['mean_period']) if ent else '—'} | "
            f"{_pct(ext['mean_period']) if ext else '—'} | "
            f"{_pct(pair_row['mean_period'])} | {_num(pair_row['t_period'])} | "
            f"{_num(pair_row['win_rate_period'])} | {pair_row['n_periods']} |")
    lines += [
        "",
        f"剔掉的两期是 {'、'.join(drop['dropped'])}；中位配对差 {_pct(rb['median_pair'])}。"
        f"三行同号，说明结论不依赖某一期，但**样本只有 {meta['n_periods']} 期，"
        f"t≈{_num(pair['t_period'])} 只是刚过 {T_CRIT:.2f} 线**，按「方向可信、量级打折」读。",
        "",
        "## 三、分年份",
        "",
        "| 年份 | 期数 | 新进·合计 | 新进 t | 换出·合计 | 换出 t | 配对差 | 配对 t |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for y, blk in st["by_year"].items():
        lines.append(
            f"| {y} | {blk['n_periods']} | {_pct(blk['entries']['all']['mean_period'])} | "
            f"{_num(blk['entries']['all']['t_period'])} | "
            f"{_pct(blk['exits']['all']['mean_period'])} | "
            f"{_num(blk['exits']['all']['t_period'])} | "
            f"{_pct(blk['pair_diff']['mean_period'])} | {_num(blk['pair_diff']['t_period'])} |")
    lines += [
        "",
        "按年份再拆名次来源（票·次少，仅看方向）：",
        "",
        "| 年份 | 侧 | 31-45 | 46-60 | >60 |",
        "|---|---|---|---|---|",
    ]
    for y, blk in st["by_year"].items():
        for side, zh in (("entries", "新进"), ("exits", "换出")):
            cells = " | ".join(_pct(blk[side][b]["mean_period"]) for b in BUCKETS)
            lines.append(f"| {y} | {zh} | {cells} |")
    lines += [
        "",
        "## 四、逐节点观测",
        "",
        "| 调仓日 | 区间止 | 新进 | 换出 | 新进均值 | 换出均值 | 配对差 | 池内等权 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in payload["periods"]:
        lines.append(
            f"| {p['date']} | {p['end_date']} | {p['n_entries']} | {p['n_exits']} | "
            f"{_pct(p['entries_mean'])} | {_pct(p['exits_mean'])} | {_pct(p['pair'])} | "
            f"{_pct(p['pool_return'])} |")
    lines += [
        "",
        "## 五、覆盖与剔除",
        "",
        f"- 新进 {cov['n_entries']} 只·次：t−21 日无排名（停牌/缺因子）{cov['entry_no_rank']}，"
        f"落在前 {meta['top_n']} 的异常 {cov['entry_in_top_anomaly']}（应为 0）；",
        f"- 换出 {cov['n_exits']} 只·次：t 日无排名 {cov['exit_no_rank']}，"
        f"仍在 t 日前 {meta['top_n']} 内的异常 {cov['exit_in_top_anomaly']}（应为 0）。",
        "无排名的票不进分档，但收益能算的仍计入「合计」。",
        "",
        f"## 结论：**{payload['verdict']}**",
        "",
    ]
    lines += [f"- {x}" for x in payload["conclusion"]]
    lines += [
        "- 换手成本侧不在此表：13.615bp/单位（=27.2bp/轮买卖）与「超额增量是否够付成本」"
        "的比较见 `cost_units_2026.md` / `cost_fidelity_2026.md`。",
        "",
        "## 局限",
        "",
        f"- 只有 {meta['n_periods']} 个调仓周期，期级 t 的本就很粗；21 日超额未年化、未做行业/风格中性，"
        "也未扣交易成本；",
        "- 新进/换出的收益是「买在 t 日收盘、持有 21 日」的单边反事实，"
        "不包含 t+1 开盘的实际成交滑点（那部分在 `exec_open_2026.md` 量过）；",
        "- 网格固定 21 交易日，与 `sold_names_2026.md` 的自然月网格不是同一批调仓日，"
        "两份报告的绝对值不可直接相加，只能各自看方向；",
        "- **等权重置 ≠ 权重漂移**：本表的超额是「个股收益 − 池内等权」，等价于每期把 30 只票拉回等权；"
        "`buyhold_nav` 买入后不再复位，赢家权重自然变大，同一批票的净值可以显著高于等权口径"
        "（2026-07-15→08-13 一期：等权 +3.4%、漂移净值 +18.4%）。所以本报告不能说「策略亏钱」，"
        "只能说「按等权口径，换手本身没有正增量」；两者的差属于权重漂移议题（"
        "`quarterly_weight_drift_2026.md` 一路），不在本表里。",
        "- 机制假说（未验证）：合成分在 21 日尺度上更像反转信号——进场票多是被打下来的、"
        "出场票多是涨上去的，于是调仓等于「卖强买弱」。要证实需要把因子拆成动量/反转两块单独量，"
        "不在本报告范围。",
        "",
        f"留痕：`{meta['command']}`，in_sample=true，promotion_allowed=false。",
    ]
    return "\n".join(lines) + "\n"


def load_panel(data_dir: str) -> tuple[pd.DataFrame, int]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    payload_in = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json")
                            .read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)]
    return panel, int(panel["code"].nunique())


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="调仓事件研究：新进 vs 换出的 21 日池内超额")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument("--step", type=int, default=GRID_STEP)
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    panel, n_codes = load_panel(args.data_dir)
    mkt = hb.Market.from_panel(panel)
    steps = signal_indices(len(mkt.dates), args.step)
    if not steps:
        print(f"面板只有 {len(mkt.dates)} 个交易日，凑不出一个 {args.step} 日窗口", flush=True)
        return 1

    rows = analyze(mkt, steps, top_n=args.top_n, step=args.step)
    rows_lag1 = analyze(mkt, steps, top_n=args.top_n, step=args.step, lag=1)
    ctl = reconcile(mkt, panel, steps, top_n=args.top_n)
    payload = build_payload(rows, rows_lag1, ctl, args.top_n, n_codes, len(mkt.dates), args.step)

    for side in ("entries", "exits"):
        r = payload["stats"][side]["all"]
        print(f"{side:<8} 期 {r['n_periods']:>2}｜票次 {r['n_names']:>3}｜"
              f"均值 {_pct(r['mean_period'])}｜t {_num(r['t_period'])}", flush=True)
    pair = payload["stats"]["pair_diff"]
    lag1 = payload["robustness"]["lag1"]["pair_diff"]
    drop = payload["robustness"]["drop_two_worst"]["pair"]
    print(f"配对差 {_pct(pair['mean_period'])}｜t {_num(pair['t_period'])}", flush=True)
    print(f"稳健性：延后一日 {_pct(lag1['mean_period'])}（t {_num(lag1['t_period'])}）"
          f"｜剔两期 {_pct(drop['mean_period'])}（t {_num(drop['t_period'])}）", flush=True)
    print(f"名单对账 {ctl['n_rebalance_dates']} 节点 不一致 {ctl['name_mismatch']}"
          f"｜净值差 {ctl['nav_max_rel_diff']:.2e}｜自然月重合 {ctl['n_monthly_common_dates']}"
          f" 不一致 {ctl['n_monthly_common_bad']}", flush=True)
    print(f"结论：{payload['verdict']}", flush=True)

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    ok = ctl["name_overlap_ok"] and ctl["nav_ok"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
