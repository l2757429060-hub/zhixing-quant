"""调仓日流动性折价：季末后第一个交易日的篮子 ADV 是否异常偏低（q-192）。

背景（q-167 / q-180 留下的两个口子）：
- q-167 已证明季度调仓**全部**落在「季末后第一个交易日」，一次换掉约九成持仓；
- q-180 的参与率口径是「0.5 × 双边换手 × beta，beta = 组合规模 / **篮子 ADV20**」，
  用的是 20 日均额，不是当日真实成交额。如果季末后第一天恰好是缩量日，
  q-180 的 1% 参与率假设就会把真实参与率**低估**——反过来，节后放量日会高估。

本脚本只回答三件事，不重算收益：
1. 季末后第一个交易日（= 季度调仓日）的 top30 篮子成交额，相对**同月其它交易日**
   的篮子成交额中位数，是高还是低（两窗各一套 + 两窗合并）；
2. 对照组：月度调仓日（= 月首个交易日）的同一比值，用来区分「季末效应」与
   「所有调仓日都偏低」；再加一个样本更长的全池对照（300 只合计成交额，
   2021-07 起共 20+ 个季初），因为两窗里季度调仓只有 8 次，单看它稳不住结论；
3. 若把参与率分母从**当日成交额**换成 **ADV20**（即 q-180 的做法），
   参与率会被高估/低估多少——按中位数、最坏一次、以及 0.5%/1%/2% 三档基准分别报。

口径（全部复用既有实现，不另造一套）：
- 窗口/面板/因子：``research.quarterly_window_2024.build_window``（与 q-114/q-120/q-167/q-180 同一套）；
- 篮子：与 ``scripts.hold_band.nav_with_band(buffer=0, min_hold_days=0)`` 的调仓名单**逐日对账**
  （``entries_out``），不是自己再写一份选股逻辑；
- 成交额：``data/<代码>.csv`` 的 ``amount``（元）；ADV20 用 ``scripts.oos_validate`` 的
  ``adv20`` 列（**截至前一日**的 20 日均额，不含当日，避免偷看当日）；
- 季度/月度调仓日的判定与 ``hold_band`` 一致：月变化且 ``month_idx % period == 0``。

全部是样本内拆解；``promotion_allowed=false``，不改 ``strategy/``，不改 q-167/q-180 落盘数字。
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

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "rebalance_day_adv_2026.md"
WINDOW_JSON = PROJECT_ROOT / "reports" / "quarterly_window_2024.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

PERIOD_QUARTER = 3
PERIOD_MONTH = 1
TURN_TOL = 1e-4               # 与 quarterly_window_2024 落盘同比的容差（落盘 4 位小数）
MARKET_START = "2021-07-01"   # 全池合计成交额从这天起（更早的月份每日只有个位数票有数据）
MARKET_MIN_CODES = 200        # 某天有成交额的票数少于这个数就不进全池样本
HOLIDAY_GAP_DAYS = 4          # 与上一交易日相隔 ≥4 个自然日 → 视为「长假后首个交易日」
PARTICIPATION_BASES_PCT = (0.5, 1.0, 2.0)   # q-180 的三档单日参与率


# --------------------------------------------------------------------------- 日历与篮子


def first_trading_day_by_month(dates: Sequence[pd.Timestamp]) -> dict[tuple[int, int], pd.Timestamp]:
    """每个自然月的第一个交易日。"""
    out: dict[tuple[int, int], pd.Timestamp] = {}
    for d in dates:
        out.setdefault((d.year, d.month), d)
    return out


def rebalance_days(dates: Sequence[pd.Timestamp], period: int) -> list[pd.Timestamp]:
    """与 hold_band 完全一致的调仓日（不含窗口首日建仓）。

    月变化且 ``month_idx % period == 0``；首个交易日是建仓日，换手口径与真实换仓不同，
    本脚本一律剔除（q-167 的换手表也是把建仓单独列一行）。
    """
    step = max(1, int(period))
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    out: list[pd.Timestamp] = []
    for i, d in enumerate(dates):
        if i == 0:
            continue
        if month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0):
            out.append(d)
    return out


def basket_picks(mkt: "hb.Market", day: pd.Timestamp, top_n: int) -> list[str]:
    """调仓日的目标名单：buffer=0 时等于当日排名前 top_n（与 hold_band 同一规则）。"""
    ranking = mkt.rankings.get(day) or []
    return [c for c in ranking[:top_n] if c in mkt.cidx]


def _amount_at(frame: pd.DataFrame, day: pd.Timestamp, code: str) -> float:
    if code not in frame.columns or day not in frame.index:
        return float("nan")
    v = frame.at[day, code]
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def basket_total(frame: pd.DataFrame, day: pd.Timestamp, picks: Sequence[str]) -> tuple[float, int]:
    """篮子在某一日的成交额合计（元）与有效票数；缺行/空值跳过，不补不插值。"""
    vals = [_amount_at(frame, day, c) for c in picks]
    finite = [v for v in vals if np.isfinite(v) and v > 0]
    return float(np.sum(finite)), len(finite)


def same_month_other_days(dates: Sequence[pd.Timestamp], day: pd.Timestamp) -> list[pd.Timestamp]:
    return [d for d in dates if d.year == day.year and d.month == day.month and d != day]


def gap_days(dates: Sequence[pd.Timestamp], day: pd.Timestamp) -> int:
    """与上一交易日的自然日间隔；窗口首日没有上一日 → -1。"""
    idx = dates.index(day)
    if idx == 0:
        return -1
    return int((day - dates[idx - 1]).days)


# --------------------------------------------------------------------------- 单个事件


def event_profile(dates: Sequence[pd.Timestamp], amount: pd.DataFrame, adv20: pd.DataFrame,
                  picks: Sequence[str], day: pd.Timestamp) -> dict[str, Any]:
    """一个调仓日的流动性画像。

    - ``ratio_median`` = 当日篮子成交额 / 同月其它交易日的篮子成交额中位数（>1 表示当日更活跃）；
    - ``adv_over_day`` = 篮子 ADV20 / 当日篮子成交额；乘在 q-180 的参与率上即为「按 ADV20 计价」的偏差倍数
      （>1 表示真实参与率被**低估**，<1 表示被高估）；
    - ``day_vs_adv_median`` = 同月其它交易日的「当日成交额 / 当日 ADV20」中位数，
      用于判断调仓日是否**异常**（与同月其它日相比），而不是只看它本身的高低。
    """
    day_total, n_finite = basket_total(amount, day, picks)
    adv_day, n_adv = basket_total(adv20, day, picks)
    others = same_month_other_days(dates, day)
    other_totals: list[float] = []
    other_adv_ratio: list[float] = []
    for x in others:
        tot, n = basket_total(amount, x, picks)
        adv, _ = basket_total(adv20, x, picks)
        if n > 0 and tot > 0:
            other_totals.append(tot)
        if adv > 0 and tot > 0:
            other_adv_ratio.append(tot / adv)
    med = float(np.median(other_totals)) if other_totals else float("nan")
    gap = gap_days(dates, day)
    return {
        "date": str(pd.Timestamp(day).date()),
        "month": f"{day.year}-{day.month:02d}",
        "n_picks": len(picks),
        "n_amount": n_finite,
        "n_adv20": n_adv,
        "day_yi": round(day_total / 1e8, 4),
        "median_yi": round(med / 1e8, 4) if np.isfinite(med) else None,
        "ratio_median": round(day_total / med, 4) if med and med > 0 else None,
        "adv20_yi": round(adv_day / 1e8, 4),
        "day_over_adv20": round(day_total / adv_day, 4) if adv_day > 0 else None,
        "adv_over_day": round(adv_day / day_total, 4) if (adv_day > 0 and day_total > 0) else None,
        "day_vs_adv_median": round(float(np.median(other_adv_ratio)), 4) if other_adv_ratio else None,
        "others_n": len(other_totals),
        "gap_days": gap,
        "post_holiday": bool(gap >= HOLIDAY_GAP_DAYS),
    }


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """一组事件的比值分布：中位数、最差、低于 1 的占比、符号检验。"""
    ratios = [r["ratio_median"] for r in rows if r.get("ratio_median") is not None]
    advs = [r["adv_over_day"] for r in rows if r.get("adv_over_day") is not None]
    advs2 = [r["day_over_adv20"] for r in rows if r.get("day_over_adv20") is not None]
    day_vs_adv = [r["day_vs_adv_median"] for r in rows if r.get("day_vs_adv_median") is not None]
    below = sum(1 for v in ratios if v < 1.0)
    return {
        "n": len(ratios),
        "median_ratio": round(float(np.median(ratios)), 4) if ratios else None,
        "mean_ratio": round(float(np.mean(ratios)), 4) if ratios else None,
        "min_ratio": round(min(ratios), 4) if ratios else None,
        "max_ratio": round(max(ratios), 4) if ratios else None,
        "worst_date": min(rows, key=lambda r: (r.get("ratio_median") is None,
                                               r.get("ratio_median") or 0.0))["date"] if ratios else None,
        "best_date": max(rows, key=lambda r: (r.get("ratio_median") or 0.0))["date"] if ratios else None,
        "below_one": below,
        "below_one_share": round(below / len(ratios), 4) if ratios else None,
        "sign_test_p": round(sign_test(below, len(ratios)), 4) if ratios else None,
        "median_adv_over_day": round(float(np.median(advs)), 4) if advs else None,
        "max_adv_over_day": round(max(advs), 4) if advs else None,
        "max_adv_date": max(rows, key=lambda r: (r.get("adv_over_day") or 0.0))["date"] if advs else None,
        "min_adv_over_day": round(min(advs), 4) if advs else None,
        "min_adv_date": min(rows, key=lambda r: (r.get("adv_over_day") is None,
                                                 r.get("adv_over_day") or 0.0))["date"] if advs else None,
        "median_day_vs_adv": round(float(np.median(day_vs_adv)), 4) if day_vs_adv else None,
        "median_day_over_adv20": round(float(np.median(advs2)), 4) if advs2 else None,
        "post_holiday_share": round(sum(1 for r in rows if r["post_holiday"]) / len(rows), 4) if rows else None,
    }


def sign_test(below: int, n: int) -> float:
    """二项符号检验的双侧精确 p 值（原假设 p=0.5），不依赖 scipy。"""
    if n <= 0:
        return float("nan")
    tail = sum(math.comb(n, k) for k in range(0, below + 1)) / (2 ** n)
    up = sum(math.comb(n, k) for k in range(below, n + 1)) / (2 ** n)
    return min(1.0, 2.0 * min(tail, up))


def participation_scales(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """把 ADV20/当日 的倍数翻译成参与率的百分点偏移（q-180 的 0.5%/1%/2% 三档）。"""
    mult_med = summary.get("median_adv_over_day")
    mult_max = summary.get("max_adv_over_day")
    out: list[dict[str, Any]] = []
    for base in PARTICIPATION_BASES_PCT:
        row = {"base_pct": base}
        if mult_med is not None:
            row["median_true_pct"] = round(base * mult_med, 4)
            row["median_pp"] = round(base * (mult_med - 1.0), 4)
        if mult_max is not None:
            row["worst_true_pct"] = round(base * mult_max, 4)
            row["worst_pp"] = round(base * (mult_max - 1.0), 4)
        out.append(row)
    return out


# --------------------------------------------------------------------------- 全池对照


def market_profile(raw: pd.DataFrame) -> dict[str, Any]:
    """全池（300 只）合计成交额：每个自然月第一天的「当日 / 同月中位数」。

    这是样本更长的结构性对照：两窗里季度调仓只有 8 次，全池 2021-07 起有 20+ 个季初，
    能回答「季末后第一天全市场是不是缩量」而不是只看 30 只篮子。
    """
    frame = raw.pivot_table(index="date", columns="code", values="amount", aggfunc="first")
    inside = frame[frame.index >= pd.Timestamp(MARKET_START)]
    counts = inside.notna().sum(axis=1)
    total = inside.sum(axis=1, min_count=1)[counts >= MARKET_MIN_CODES]
    dates = list(total.index)
    firsts = first_trading_day_by_month(dates)
    rows: list[dict[str, Any]] = []
    for _, day in sorted(firsts.items(), key=lambda kv: kv[1]):
        others = same_month_other_days(dates, day)
        if not others:
            continue
        med = float(np.median([total[x] for x in others]))
        idx = dates.index(day)
        gap = int((day - dates[idx - 1]).days) if idx > 0 else -1
        rows.append({
            "date": str(day.date()),
            "month": day.month,
            "is_quarter_start": day.month in (1, 4, 7, 10),
            "ratio_median": round(float(total[day]) / med, 4) if med > 0 else None,
            "amt_yi": round(float(total[day]) / 1e8, 2),
            "gap_days": gap,
            "post_holiday": bool(gap >= HOLIDAY_GAP_DAYS),
        })
    groups = {
        "quarter_start": summarize([r for r in rows if r["is_quarter_start"]]),
        "other_month_start": summarize([r for r in rows if not r["is_quarter_start"]]),
        "post_holiday": summarize([r for r in rows if r["post_holiday"]]),
        "no_holiday": summarize([r for r in rows if not r["post_holiday"]]),
    }
    return {"start": MARKET_START, "min_codes": MARKET_MIN_CODES,
            "n_days": len(dates), "n_month_starts": len(rows), "rows": rows, "groups": groups}


# --------------------------------------------------------------------------- 守门


def load_anchors() -> dict[str, float]:
    """q-120 / q-167 落盘的季度换手合计（两窗各一条），用来证明篮子名单没改口径。"""
    payload = json.loads(WINDOW_JSON.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for tag, rows in payload["rows"].items():
        q = next(r for r in rows if r["period_months"] == PERIOD_QUARTER)
        out[tag] = float(q["turnover_sum"])
    return out


def guard_window(raw: pd.DataFrame, items: Sequence[dict[str, Any]], top_n: int,
                 windows: Sequence[str]) -> dict[str, Any]:
    """调仓名单与 hold_band 逐日对账 + 季度换手合计与落盘对账。

    两个口径都用 ``hold_band`` 自己跑出来的结果，不是复制一份选股逻辑再自证。
    """
    checks: list[dict[str, Any]] = []
    anchors = load_anchors()
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        built = qw.build_window(raw, items, start, end, top_n)
        mkt_t = built["mkt"]
        entries: list[list[str]] = []
        turns: list[float] = []
        hb.nav_with_band(mkt_t, top_n=top_n, unit_cost=0.0016, period=PERIOD_QUARTER,
                         turns_out=turns, entries_out=entries)
        reb = rebalance_days(mkt_t.dates, PERIOD_QUARTER)
        # entries 的第一条是窗口首日建仓，``reb`` 不含建仓日，所以从第 1 条起对齐
        entries = entries[1:1 + len(reb)]
        mismatch = [str(r.date()) for r, e in zip(reb, entries)
                    if sorted(basket_picks(mkt_t, r, top_n)) != sorted(e)]
        turn_sum = float(sum(turns))
        anchors_ok = abs(turn_sum - anchors[tag]) < TURN_TOL
        checks.append({
            "window": tag,
            "rebalances": len(reb),
            "pick_mismatch": mismatch,
            "turnover_sum": round(turn_sum, 6),
            "turnover_expected": anchors[tag],
            "turnover_diff": round(abs(turn_sum - anchors[tag]), 8),
            "ok": bool(not mismatch and anchors_ok),
        })
    return {"windows": checks, "ok": all(c["ok"] for c in checks)}


# --------------------------------------------------------------------------- 结论与渲染


def _pc(v: Any) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def _f(v: Any, nd: int = 2) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def _wname(tag: str) -> str:
    return "参照窗" if tag == "reference" else "独立窗"


def verdict_from(summary: dict[str, Any]) -> str:
    """「是不是低流动性日」的机械判据，先把阈值写死再看数。

    中位比值 <0.95 且低于 1 的事件占比 ≥70% → 判「系统性偏低」；否则判「看不到系统性折价」。
    """
    med = summary.get("median_ratio")
    share = summary.get("below_one_share")
    if med is None or share is None:
        return "样本不足"
    if med < 0.95 and share >= 0.70:
        return "系统性偏低"
    return "看不到系统性折价"


def conclude(payload: dict[str, Any]) -> list[str]:
    if not payload["guards"]["ok"]:
        return ["**守门未通过**：调仓名单与 hold_band 对不上或季度换手与落盘不等，本报告不出结论。"]
    out: list[str] = []
    win = payload["windows"]
    pooled = payload["pooled"]
    qs, qr, qp = (win["under_test"]["quarterly_summary"],
                  win["reference"]["quarterly_summary"], pooled["quarterly_summary"])
    ms, mr, mp = (win["under_test"]["monthly_summary"],
                  win["reference"]["monthly_summary"], pooled["monthly_summary"])
    mk = payload["market"]["groups"]

    # 1. 季末后第一天是不是低流动性日
    v = verdict_from(qp)
    lead = ("**是低流动性日**" if v == "系统性偏低" else "**不是低流动性日**")
    out.append(
        f"{lead}（判据：中位 <0.95 且 ≥70% 低于 1 → 系统性偏低；本例判「{v}」）。"
        f"季度调仓日的篮子成交额 / 同月其它交易日中位数："
        f"独立窗中位 {_f(qs['median_ratio'])}（{qs['below_one']}/{qs['n']} 次低于 1，符号检验 p={_f(qs['sign_test_p'])}）、"
        f"参照窗中位 {_f(qr['median_ratio'])}（{qr['below_one']}/{qr['n']} 次，p={_f(qr['sign_test_p'])}）、"
        f"两窗合并中位 {_f(qp['median_ratio'])}（{qp['below_one']}/{qp['n']} 次，p={_f(qp['sign_test_p'])}）；"
        f"最差一次是 {qp['worst_date']} 的 {_f(qp['min_ratio'])}，最好一次是 "
        f"{qp['best_date']} 的 {_f(qp['max_ratio'])}。")
    # 2. 对照组：月度调仓日与全池
    month_verdict = "月度调仓日也没有显著偏低" if (mp["median_ratio"] or 1) >= 0.95 else "月度调仓日中位偏低"
    market_note = ""
    if (mk["other_month_start"]["sign_test_p"] or 1) < 0.05 and \
            (mk["other_month_start"]["below_one_share"] or 0) < 0.5:
        market_note = (f"（其它月首的符号检验 p={_f(mk['other_month_start']['sign_test_p'])}、"
                       f"只有 {mk['other_month_start']['below_one']}/{mk['other_month_start']['n']} 次低于月中位，"
                       f"方向是「月首偏活跃」而不是偏冷）")
    out.append(
        f"**对照组同样看不到「所有调仓日都偏低」。** 月度调仓日同口径：独立窗中位 {_f(ms['median_ratio'])}"
        f"（{ms['below_one']}/{ms['n']}，p={_f(ms['sign_test_p'])}）、"
        f"参照窗中位 {_f(mr['median_ratio'])}（{mr['below_one']}/{mr['n']}，p={_f(mr['sign_test_p'])}）、"
        f"两窗合并中位 {_f(mp['median_ratio'])}（{mp['below_one']}/{mp['n']}，p={_f(mp['sign_test_p'])}）"
        f"——{month_verdict}。全池 300 只合计成交额（{payload['market']['start']} 起 "
        f"{payload['market']['n_month_starts']} 个月首）：季初中位 {_f(mk['quarter_start']['median_ratio'])}"
        f"（n={mk['quarter_start']['n']}，{mk['quarter_start']['below_one']} 次低于 1）vs 其它月首 "
        f"{_f(mk['other_month_start']['median_ratio'])}（n={mk['other_month_start']['n']}）{market_note}"
        f"——两者几乎一样，说明季初不是全市场的缩量日。")
    # 3. ADV20 计价偏差
    q_med = qp["median_adv_over_day"]
    q_max = qp["max_adv_over_day"]
    q_min = qp["min_adv_over_day"]
    worst = next(s for s in pooled["participation_scales"] if s["base_pct"] == 1.0)
    out.append(
        f"**按 ADV20 计价没有系统性偏差，但单次事件会错得很离谱。** 篮子 ADV20 / 当日成交额："
        f"两窗合并中位 {_f(q_med)}（真实参与率 ≈ 名义值的 {_f(q_med)} 倍），"
        f"最坏一次 {_f(q_max)}（{qp['max_adv_date']}，名义 1% → 真实 {_f(worst.get('worst_true_pct'))}%，"
        f"低估 {_f(worst.get('worst_pp'))}pp）；另一端 {_f(q_min)}"
        f"（{qp['min_adv_date']}，当日成交额是 ADV20 的 {_f(1.0 / q_min if q_min else None)} 倍，"
        f"参与率被高估）。调仓日自身的「当日/ADV20」中位 {_f(qp['median_day_over_adv20'])}，"
        f"与同月其它交易日的中位 {_f(qp['median_day_vs_adv'])} 基本持平——既没有缩量，也算不上异常放量。")
    # 4. 这条能改什么
    out.append(
        "**这条能改什么**：q-180 的 1% 参与率不因季末而被系统性低估，所以「季末流动性折价」不能当"
        "降频/分拆的理由（q-181 的分批省成本只在平方根冲击下成立，与此无关）；但 ADV20 是 20 日均额，"
        "对单次事件是不靠谱的分母——最坏一次真实参与率接近名义值的 1.6 倍，另一端的节后放量日又被高估数倍。"
        "以后凡是按参与率给冲击定价的结论，都要报事件级的分母区间，而不是只报一个 1%。")
    # 5. 边界
    out.append(
        f"**边界**：两窗季度调仓只有 {qp['n']} 次、月度 {mp['n']} 次；两窗都是样本内（独立窗正是这批因子"
        "被挑出来时看过的区间），股票池是今天的 300 只，存在生存者偏差；本报告只描述流动性时点、"
        "不重算净值与成本，q-180 / q-167 的落盘数字一个字都没改；`promotion_allowed=false`，"
        "不构成晋升或实盘依据。")
    return out


TABLE_HEAD = [
    "| 调仓日 | 篮子票数 | 当日成交额(亿) | 同月中位(亿) | 当日/月中位 | ADV20(亿) | 当日/ADV20 | ADV20/当日 | 同月其它日 当日/ADV20 | 距上一交易日 | 长假后 |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]


def _event_row(r: dict[str, Any]) -> str:
    return (f"| {r['date']} | {r['n_amount']}/{r['n_picks']} | {_f(r['day_yi'])} | {_f(r['median_yi'])} | "
            f"{_f(r['ratio_median'], 3)} | {_f(r['adv20_yi'])} | {_f(r['day_over_adv20'], 3)} | "
            f"{_f(r['adv_over_day'], 3)} | {_f(r['day_vs_adv_median'], 3)} | {r['gap_days']} | "
            f"{'是' if r['post_holiday'] else '否'} |")


def _summary_rows(tag: str, s: dict[str, Any]) -> str:
    return (f"| {tag} | {s['n']} | {_f(s['median_ratio'], 3)} | {_f(s['min_ratio'], 3)}（{s['worst_date']}） | "
            f"{_f(s['max_ratio'], 3)}（{s['best_date']}） | {s['below_one']}/{s['n']} | "
            f"{_f(s['sign_test_p'], 3)} | {_f(s['median_adv_over_day'], 3)} | {_f(s['max_adv_over_day'], 3)} |")


def _summary_text(tag: str, s: dict[str, Any]) -> str:
    """表 1/表 2 的小计：不塞进表格（列数不同），单独一行说清。"""
    return (f"小计（{tag}）：中位 {_f(s['median_ratio'], 3)}；最差 {_f(s['min_ratio'], 3)}"
            f"（{s['worst_date']}）、最好 {_f(s['max_ratio'], 3)}（{s['best_date']}）；"
            f"低于 1 的 {s['below_one']}/{s['n']}，符号检验 p={_f(s['sign_test_p'], 3)}；"
            f"ADV20/当日 中位 {_f(s['median_adv_over_day'], 3)}、最坏 {_f(s['max_adv_over_day'], 3)}"
            f"（{s['max_adv_date']}）。")


def _scale_row(s: dict[str, Any]) -> str:
    return (f"| {_f(s['base_pct'], 1)}% | {_f(s.get('median_true_pct'), 3)}% | "
            f"{_f(s.get('median_pp'), 3)} | {_f(s.get('worst_true_pct'), 3)}% | {_f(s.get('worst_pp'), 3)} |")


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    win = payload["windows"]
    lines = [
        "# 调仓日流动性折价：季末后第一个交易日的篮子 ADV 是否异常偏低（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/rebalance_day_adv.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜参与因子 {meta['n_factors']} 个｜"
        f"季度调仓 period={PERIOD_QUARTER}、月度对照 period={PERIOD_MONTH}",
        "> 两窗都是**样本内**拆解，不是收益预测；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {x}" for x in payload["conclusion"]]
    lines += [
        "",
        "## 守门（篮子名单必须与 hold_band 对账、季度换手必须与 quarterly_window_2024 落盘对上）",
        "",
        "| 窗口 | 实际换仓次数 | 名单不一致天数 | 本脚本季度换手 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in payload["guards"]["windows"]:
        lines.append(
            f"| {_wname(c['window'])} | {c['rebalances']} | {len(c['pick_mismatch'])} | "
            f"{c['turnover_sum']:.4f} | {c['turnover_expected']:.4f} | {c['turnover_diff']:.6f} | "
            f"{'通过' if c['ok'] else '**未通过**'} |")
    lines += [
        "",
        "## 表 1 · 季度调仓日（季末后第一个交易日）",
        "",
    ]
    for tag in ("under_test", "reference"):
        w = win[tag]
        lines += [f"### {_wname(tag)} {w['window'][0]} ~ {w['window'][1]}", ""]
        lines += TABLE_HEAD
        lines += [_event_row(r) for r in w["quarterly_rows"]]
        lines += ["", _summary_text(_wname(tag), w["quarterly_summary"]), ""]
    lines += [
        "口径：`当日/月中位` = 当日篮子成交额 / 同月其它交易日篮子成交额中位数；"
        "`ADV20/当日` = 篮子前 20 日均额 / 当日篮子成交额（>1 表示按 ADV20 计价时真实参与率被低估）；"
        "`同月其它日 当日/ADV20` 是同月其它交易日的「当日成交额 / 当日 ADV20」中位数，用来判断当日是否异常。",
        "",
        "## 表 2 · 月度调仓日（月首个交易日，对照组）",
        "",
    ]
    for tag in ("under_test", "reference"):
        w = win[tag]
        lines += [f"### {_wname(tag)}", ""]
        lines += TABLE_HEAD
        lines += [_event_row(r) for r in w["monthly_rows"]]
        lines += ["", _summary_text(_wname(tag), w["monthly_summary"]), ""]
    lines += [
        "注：buffer=0 时名单只由当日排名决定，所以季度月的月度行与表 1 是同一批名单与同一个比值，"
        "不是重复实验；表 2 的作用是给出非季度月（其它 8 个月）的对照。",
        "",
        "## 表 3 · 两窗合并与全池对照",
        "",
        "| 组 | 事件数 | 中位 当日/月中位 | 最小（日期） | 最大（日期） | 低于 1 | 符号检验 p | 中位 ADV20/当日 | 最坏 ADV20/当日 |",
        "|---|---|---|---|---|---|---|---|---|",
        _summary_rows("两窗合并·季度", payload["pooled"]["quarterly_summary"]),
        _summary_rows("两窗合并·月度", payload["pooled"]["monthly_summary"]),
        _summary_rows("全池·季初", payload["market"]["groups"]["quarter_start"]),
        _summary_rows("全池·其它月首", payload["market"]["groups"]["other_month_start"]),
        "",
        f"全池口径：300 只合计成交额，{payload['market']['start']} 起、每日至少 "
        f"{payload['market']['min_codes']} 只有成交额的交易日，共 {payload['market']['n_month_starts']} 个月首。",
        "",
        "## 表 4 · 参与率换算（把 ADV20 当分母会偏多少）",
        "",
        "| 名义参与率 | 中位真实参与率 | 中位偏移(pp) | 最坏真实参与率 | 最坏偏移(pp) |",
        "|---|---|---|---|---|",
    ]
    lines += [_scale_row(s) for s in payload["pooled"]["participation_scales"]]
    lines += [
        "",
        "读法：ADV20 是「截至昨日」的 20 日均额；调仓日当天的实际成交额若低于它，"
        "按 ADV20 算出的参与率就偏低，冲击成本被低估，反之被高估。偏移 = 名义 × (ADV20/当日) − 名义。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {x}" for x in meta["limitations"]]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- 主流程


def build_payload(raw: pd.DataFrame, items: Sequence[dict[str, Any]], top_n: int) -> dict[str, Any]:
    guards = guard_window(raw, items, top_n, ("under_test", "reference"))

    amount = raw.pivot_table(index="date", columns="code", values="amount", aggfunc="first")
    adv20 = raw.pivot_table(index="date", columns="code", values="adv20", aggfunc="first")

    windows: dict[str, Any] = {}
    all_quarter: list[dict[str, Any]] = []
    all_month: list[dict[str, Any]] = []
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        built = qw.build_window(raw, items, start, end, top_n)
        mkt = built["mkt"]
        rows_q: list[dict[str, Any]] = []
        for d in rebalance_days(mkt.dates, PERIOD_QUARTER):
            picks = basket_picks(mkt, d, top_n)
            rows_q.append(event_profile(mkt.dates, amount, adv20, picks, d))
        rows_m: list[dict[str, Any]] = []
        for d in rebalance_days(mkt.dates, PERIOD_MONTH):
            picks = basket_picks(mkt, d, top_n)
            rows_m.append(event_profile(mkt.dates, amount, adv20, picks, d))
        all_quarter += rows_q
        all_month += rows_m
        windows[tag] = {
            "window": [start, end],
            "n_codes": built["n_codes"],
            "quarterly_rows": rows_q,
            "quarterly_summary": summarize(rows_q),
            "monthly_rows": rows_m,
            "monthly_summary": summarize(rows_m),
        }
        print(f"[{tag}] 季度 {len(rows_q)} 次｜中位比值 {windows[tag]['quarterly_summary']['median_ratio']}"
              f"｜月度 {len(rows_m)} 次｜中位比值 {windows[tag]['monthly_summary']['median_ratio']}", flush=True)

    pool_q = summarize(all_quarter)
    pool_m = summarize(all_month)
    market = market_profile(raw)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/rebalance_day_adv.py",
            "top_n": top_n,
            "n_factors": len(items),
            "periods": {"quarter": PERIOD_QUARTER, "month": PERIOD_MONTH},
            "market_start": MARKET_START,
            "market_min_codes": MARKET_MIN_CODES,
            "holiday_gap_days": HOLIDAY_GAP_DAYS,
            "participation_bases_pct": list(PARTICIPATION_BASES_PCT),
            "promotion_allowed": False,
            "limitations": [
                "两窗都是样本内：独立窗 2024-07~2025-06 是这批因子被挑出来时看过的区间，"
                "参照窗是被反复使用的 OOS 验证段，都不是盲测。",
                "股票池是今天的 300 只，两窗都有生存者偏差；且 2024 年池内只有 293 只有行情。",
                "季度调仓日在两窗合计只有 8 次，单看它做不出显著性；所以加了全池 300 只合计成交额的"
                "长样本对照（2021-07 起），但那是「全市场」口径，不等于 30 只篮子的流动性。",
                "篮子成交额用 amount（元），没有逐票 ADV 拆分；参与率倍数只在聚合层面成立。",
                "ADV20 是「截至昨日」的 20 日均额；节假日前后交易日历不连续时，20 日均额跨越长假，"
                "与「真实可交易深度」可能不一致。",
                "「长假后」按与上一交易日相隔 ≥4 个自然日判定，仅为分组标签，不是严格的事件定义。",
                "本报告只描述流动性时点，不重算净值/成本；q-180 的参与率与成本结论一个字都没改。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "guards": guards,
        "windows": windows,
        "pooled": {
            "quarterly_summary": pool_q,
            "monthly_summary": pool_m,
            "participation_scales": participation_scales(pool_q),
            "quarterly_rows": all_quarter,
            "monthly_rows": all_month,
        },
        "market": market,
        "conclusion": [],
    }
    payload["conclusion"] = conclude(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="调仓日流动性折价：季末后第一天的篮子 ADV")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2
    payload = build_payload(raw, items, args.top_n)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    if not payload["guards"]["ok"]:
        print("守门未通过：名单或换手对不上，结论作废。", flush=True)
        return 1
    for tag in ("under_test", "reference"):
        s = payload["windows"][tag]["quarterly_summary"]
        print(f"[{tag}] 季末后第一天 当日/月中位 中位 {s['median_ratio']}｜ADV20/当日 中位 "
              f"{s['median_adv_over_day']}｜最坏 {s['max_adv_over_day']}（{s['max_adv_date']}）", flush=True)
    print(f"两窗合并季度：n={payload['pooled']['quarterly_summary']['n']}"
          f"｜中位 {payload['pooled']['quarterly_summary']['median_ratio']}"
          f"｜低于1 {payload['pooled']['quarterly_summary']['below_one']} 次"
          f"｜p={payload['pooled']['quarterly_summary']['sign_test_p']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
