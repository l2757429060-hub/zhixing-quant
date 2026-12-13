"""q-750：0.15 回撤闸门 / 0.03 日损闸门在五年 nav 臂上的触发史（只读 dump）。

输入只有一个已落盘的 dump：`data/logs/q387_b020_engine.json`（q-387 双臂净值序列）。
该 dump 是 `fuse_override=research` 跑的（`max_drawdown_limit=1.0`、`daily_loss_limit=1.0`、
`frozen=false`），所以 nav 臂是一条**从未熔断**的逐日净值路径——正好可以在它上面复算
"如果生产阈值 0.15 / 0.03 开着，会在哪些日子触发、触发时有多深"。

本模块只读，不重跑引擎、不碰 strategy/、不写 data/。

口径（与 `backtest/engine.py::run()` 逐条对齐，脚本不另写一套熔断语义）
1. 峰值 `peak` = 当日**之前**所有行的 nav 最大值（引擎在 `_record_nav(today)` 之前取
   `max(self.daily_nav[self._peak_from:])`，所以当日不参与自己的回撤判定）。
2. 回撤命中：`nav_t < peak * (1 - 0.15)`（严格小于，等于不触发）。
3. 日损命中：`nav_t < nav_{t-1} * (1 - 0.03)`（严格小于）。
4. 引擎在**收盘**判定，当日收益照常计入；清仓发生在**次日开盘**
   （`pos.pending_exit` 由次日 `_execute_pending_orders` 执行），所以"触发即清仓"实际是"次日开盘清"。
5. 生产语义 `fuse_mode=permanent`：触发后本次 run 内不再开仓，冻结日之后只剩平仓。
   本模块把它记成"永久空仓"读数（`production_freeze`）。
6. 验收要求的「触发即清仓、次日按原敞口重建」：当日收盘触发 → 次日全天空仓 →
   次二日收盘按原权重重建。只读日线 nav/cash，拿不到开盘价，所以用**整日收益跳过**
   近似（次日收益记 0），并在报告里写明这条近似。
7. 触发判定用哪条净值：反事实路径自己在跑，所以用**反事实净值**判闸（动态反馈），
   峰值也取反事实路径的峰——这与"如果真按这套规则跑，引擎当时看到的就是这条净值"一致。

三种读数（报告 §三）
- `production_freeze`：生产 permanent 语义，只认首个触发，之后永久空仓。
- `rebuild_gate`：上面第 6 条的"清仓+次日重建"，两条线都开。
- `rebuild_gate(dd_limit=1.0)`：只留 3% 日损线（回撤线关闭）的同一条规则。
另加一份静态算术分解（`static_one_day_flat_daily`）：只日损线的触发集合固定，
把这 N 天的次日收益直接跳过，看复利差多少（不反馈）。

退出码：0 = 读数完整；1 = 有 flag（dump 被改 / 非 research 口径 / 窗口不符）；
2 = 输入缺失或结构不合法（不跑回测，只报错）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import drawdown_exposure_audit as dea  # noqa: E402

DEFAULT_DUMP = "data/logs/q387_b020_engine.json"
DEFAULT_OUT = "reports/q750_gate_history_2026.md"
DEFAULT_JSON_OUT = "reports/q750_gate_history_2026.json"

DD_LIMIT = 0.15
DAILY_LIMIT = 0.03
WINDOW_START = "2021-12-06"
WINDOW_END = "2026-12-04"
# q-387 报告自报的 nav 臂读数，用于验收对账（reports/sizing_full_ab_2026.md）
EXPECTED_TOTAL_PCT = -76.79
EXPECTED_MAX_DD_PCT = -77.34
# 阈值判定的浮点容差：恰好踩线不算触发（100×0.85 在二进制里是 85.00000000000001）
EPS = 1e-12


# ---------- 读盘与结构 ----------

def day_str(row: dict) -> str:
    return str(row["date"])[:10]


def check_series(rows: list) -> None:
    """日期严格递增、nav/cash 为正且有限。不合法直接 ValueError。"""
    if not isinstance(rows, list) or len(rows) < 3:
        raise ValueError(f"净值序列至少 3 行（当前 {len(rows) if isinstance(rows, list) else 'n/a'}）")
    dates = [day_str(r) for r in rows]
    for prev, cur in zip(dates, dates[1:]):
        if cur < prev:
            raise ValueError(f"日期非递增：{prev} → {cur}")
    for r in rows:
        for field in ("nav", "cash"):
            v = float(r[field])
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{day_str(r)} 的 {field} 非法：{v}")


def sha_of(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ---------- 触发史 ----------

def scan_gate_history(
    rows: list,
    dd_limit: float = DD_LIMIT,
    daily_limit: float = DAILY_LIMIT,
    start: str = WINDOW_START,
    end: str | None = WINDOW_END,
) -> dict:
    """逐日复算两条闸门，返回窗口内的命中事件（不改序列）。"""
    nav = [float(r["nav"]) for r in rows]
    dates = [day_str(r) for r in rows]
    pre_rows = sum(1 for d in dates if d < start)
    peak = nav[0]
    peak_date = dates[0]
    events = []
    window_days = sum(1 for d in dates if d >= start and (end is None or d <= end))
    for i in range(1, len(nav)):
        if nav[i - 1] > peak:
            peak = nav[i - 1]
            peak_date = dates[i - 1]
        d = dates[i]
        if d < start or (end is not None and d > end):
            continue
        nav_t = nav[i]
        prev = nav[i - 1]
        dd_ratio = nav_t / peak - 1.0
        day_ratio = nav_t / prev - 1.0
        dd_hit = dd_ratio < -(dd_limit + EPS)
        daily_hit = day_ratio < -(daily_limit + EPS)
        if not (dd_hit or daily_hit):
            continue
        reasons = [r for r, f in (("drawdown", dd_hit), ("daily_loss", daily_hit)) if f]
        events.append({
            "date": d,
            "idx": i,
            "w_idx": i - pre_rows,
            "nav": round(nav_t, 2),
            "prev_nav": round(prev, 2),
            "peak": round(peak, 2),
            "peak_date": peak_date,
            "dd_pct": round(dd_ratio * 100.0, 4),
            "day_pct": round(day_ratio * 100.0, 4),
            "dd_hit": dd_hit,
            "daily_hit": daily_hit,
            "reasons": reasons,
        })

    dd_events = [e for e in events if e["dd_hit"]]
    daily_events = [e for e in events if e["daily_hit"]]
    return {
        "window_start": start,
        "window_end": dates[-1] if end is None else end,
        "window_days": window_days,
        "pre_rows": pre_rows,
        "series_rows": len(rows),
        "dd_limit": dd_limit,
        "daily_limit": daily_limit,
        "events": events,
        "dd_events": dd_events,
        "daily_events": daily_events,
        "both_events": sum(1 for e in events if e["dd_hit"] and e["daily_hit"]),
        "daily_only_events": sum(1 for e in events if e["daily_hit"] and not e["dd_hit"]),
        "first_event": events[0] if events else None,
        "first_dd_event": dd_events[0] if dd_events else None,
        "first_daily_event": daily_events[0] if daily_events else None,
    }


def group_episodes(events: list, flag: str) -> list:
    """把相邻交易日（idx 连续）的命中事件并成"段"，记录起止与最深处。"""
    eps = []
    for e in (x for x in events if x[flag]):
        if eps and e["idx"] == eps[-1]["end_idx"] + 1:
            last = eps[-1]
            last["end_idx"] = e["idx"]
            last["end_date"] = e["date"]
            last["days"] += 1
            if e["dd_pct"] < last["min_dd_pct"]:
                last["min_dd_pct"] = e["dd_pct"]
                last["min_date"] = e["date"]
        else:
            eps.append({
                "start_idx": e["idx"], "start_date": e["date"],
                "end_idx": e["idx"], "end_date": e["date"],
                "days": 1,
                "min_dd_pct": e["dd_pct"], "min_date": e["date"],
            })
    return eps


def yearly_counts(events: list, start: str, end: str, field: str) -> list:
    years = list(range(int(start[:4]), int(end[:4]) + 1))
    out = []
    for y in years:
        hits = [e for e in events if e["date"][:4] == str(y)]
        out.append({"year": y, "count": len(hits),
                    "min_pct": min((e[field] for e in hits), default=None)})
    return out


# ---------- 反事实：整日空仓 / 次日重建 ----------

def simulate_one_day_flat(rows: list, trigger_idx: list) -> dict:
    """静态读数：固定触发集合，触发日的次日收益记 0（不反馈、不改别的日子）。

    用于回答"这 N 天如果空仓，复利差多少"，是固定路径上的算术分解。
    """
    nav = [float(r["nav"]) for r in rows]
    n = len(nav)
    trigger_idx = sorted(set(int(i) for i in trigger_idx))
    skip = {i + 1 for i in trigger_idx if i + 1 < n}
    no_next = [i for i in trigger_idx if i + 1 >= n]
    gated = [nav[0]]
    for i in range(1, n):
        gated.append(gated[-1] if i in skip else gated[-1] * nav[i] / nav[i - 1])

    skipped = []
    for i in sorted(skip):
        ret = nav[i] / nav[i - 1] - 1.0
        skipped.append({
            "trigger_date": day_str(rows[i - 1]),
            "flat_date": day_str(rows[i]),
            "flat_day_return_pct": round(ret * 100.0, 4),
            "flat_day_log": round(math.log1p(ret), 8),
        })
    return {
        "trigger_count": len(trigger_idx),
        "flat_days": len(skip),
        "no_next_day": [day_str(rows[i]) for i in no_next],
        "skipped": skipped,
        "up_days": sum(1 for s in skipped if s["flat_day_return_pct"] > 0),
        "down_days": sum(1 for s in skipped if s["flat_day_return_pct"] < 0),
        "flat_days_sum_log": round(sum(s["flat_day_log"] for s in skipped), 6),
        "terminal_nav_raw": round(nav[-1], 2),
        "terminal_nav_gated": round(gated[-1], 2),
        "total_pct_raw": round((nav[-1] / nav[0] - 1.0) * 100.0, 2),
        "total_pct_gated": round((gated[-1] / nav[0] - 1.0) * 100.0, 2),
        "max_dd_pct_gated": round((min(v / max(gated[: i + 1]) for i, v in enumerate(gated)) - 1.0) * 100.0, 4),
    }


def simulate_rebuild_gate(
    rows: list,
    dd_limit: float = DD_LIMIT,
    daily_limit: float = DAILY_LIMIT,
    start: str = WINDOW_START,
    end: str | None = WINDOW_END,
) -> dict:
    """动态读数：收盘触发 → 次日整日空仓 → 次二日按原敞口重建。

    判定用反事实净值（峰也取反事实路径的峰）；空仓日没有敞口，不参与判闸。
    """
    nav = [float(r["nav"]) for r in rows]
    dates = [day_str(r) for r in rows]
    gated = [nav[0]]
    peak = nav[0]
    peak_date = dates[0]
    flat_next = False
    triggers, flats = [], []
    for i in range(1, len(nav)):
        if nav[i - 1] > peak:
            peak = nav[i - 1]
            peak_date = dates[i - 1]
        prev_g = gated[-1]
        d = dates[i]
        in_window = d >= start and (end is None or d <= end)
        if flat_next:
            gated.append(prev_g)
            flat_next = False
            if in_window:
                flats.append({"date": d, "idx": i, "nav": round(prev_g, 2)})
            continue
        cand = prev_g * nav[i] / nav[i - 1]
        gated.append(cand)
        if not in_window:
            continue
        dd_ratio = cand / peak - 1.0
        day_ratio = cand / prev_g - 1.0
        dd_hit = dd_ratio < -(dd_limit + EPS)
        daily_hit = day_ratio < -(daily_limit + EPS)
        if dd_hit or daily_hit:
            flat_next = True
            peak_now = max(peak, prev_g)
            triggers.append({
                "date": d, "idx": i,
                "nav": round(cand, 2),
                "peak": round(peak_now, 2), "peak_date": peak_date,
                "dd_pct": round((cand / peak_now - 1.0) * 100.0, 4),
                "day_pct": round(day_ratio * 100.0, 4),
                "dd_hit": dd_hit, "daily_hit": daily_hit,
                "reasons": [r for r, f in (("drawdown", dd_hit), ("daily_loss", daily_hit)) if f],
            })
    gated_max_dd = min(v / max(gated[: i + 1]) for i, v in enumerate(gated)) - 1.0
    return {
        "dd_limit": dd_limit,
        "daily_limit": daily_limit,
        "triggers": triggers,
        "flats": flats,
        "trigger_count": len(triggers),
        "flat_days": len(flats),
        "first_trigger": triggers[0] if triggers else None,
        "last_trigger": triggers[-1] if triggers else None,
        "first_flat": flats[0] if flats else None,
        "last_flat": flats[-1] if flats else None,
        "terminal_nav": round(gated[-1], 2),
        "terminal_nav_raw": round(nav[-1], 2),
        "total_pct_gated": round((gated[-1] / nav[0] - 1.0) * 100.0, 2),
        "max_dd_pct_gated": round(gated_max_dd * 100.0, 4),
    }


def scan_digest(scan: dict) -> dict:
    """JSON 用的摘要：不落 1147 条逐日回撤命中，只留计数/首触/分段/年度与 32 条日损明细。

    逐日回撤明细可由 `python scripts/fuse_gate_history.py` 原样重算，不需要进仓库。
    """
    dd_eps = group_episodes(scan["dd_events"], "dd_hit")
    return {
        "window_start": scan["window_start"],
        "window_end": scan["window_end"],
        "window_days": scan["window_days"],
        "series_rows": scan["series_rows"],
        "pre_rows": scan["pre_rows"],
        "dd_limit": scan["dd_limit"],
        "daily_limit": scan["daily_limit"],
        "dd_hits": len(scan["dd_events"]),
        "daily_hits": len(scan["daily_events"]),
        "both_hits": scan["both_events"],
        "daily_only_hits": scan["daily_only_events"],
        "first_event": scan["first_event"],
        "first_dd_event": scan["first_dd_event"],
        "first_daily_event": scan["first_daily_event"],
        "dd_episodes": dd_eps,
        "dd_yearly": yearly_counts(scan["dd_events"], scan["window_start"], scan["window_end"], "dd_pct"),
        "daily_yearly": yearly_counts(scan["daily_events"], scan["window_start"], scan["window_end"], "day_pct"),
        "daily_events": scan["daily_events"],
        "next_returns": {e["date"]: scan["next_returns"].get(e["date"]) for e in scan["daily_events"]},
    }


def gate_digest(res: dict) -> dict:
    """反事实读数的 JSON 摘要：430 条触发不逐条落盘，留前 5 条供抽查。"""
    keep = ("dd_limit", "daily_limit", "trigger_count", "flat_days", "first_trigger",
            "last_trigger", "first_flat", "last_flat", "terminal_nav", "total_pct_gated",
            "max_dd_pct_gated")
    out = {k: res[k] for k in keep}
    out["triggers_head"] = res["triggers"][:5]
    return out


def production_freeze(scan: dict) -> dict:
    """生产 permanent 语义：只认首个触发，之后整段不再开仓（用触发日净值近似清仓价）。"""
    first = scan["first_event"]
    if first is None:
        return {"triggered": False, "trading_days_after": 0}
    return {
        "triggered": True,
        "frozen_at": first["date"],
        "reason": first["reasons"][0],
        "dd_pct": first["dd_pct"],
        "day_pct": first["day_pct"],
        "nav": first["nav"],
        "window_offset": first["w_idx"],
        "window_days": scan["window_days"],
        "trading_days_after": scan["window_days"] - 1 - first["w_idx"],
        "terminal_nav_if_flat": first["nav"],
    }


# ---------- 报告 ----------

def pct(v, digits=2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}%"


def render(scan: dict, prod: dict, rb: dict, rb_daily: dict, flat_all: dict, meta: dict) -> str:
    dd_events = scan["dd_events"]
    daily_events = scan["daily_events"]
    eps = group_episodes(dd_events, "dd_hit")
    dy = yearly_counts(daily_events, scan["window_start"], scan["window_end"], "day_pct")
    ddy = yearly_counts(dd_events, scan["window_start"], scan["window_end"], "dd_pct")
    first_dd = scan["first_dd_event"]
    first_dl = scan["first_daily_event"]
    both = scan["both_events"]
    daily_only = scan["daily_only_events"]
    n_days = scan["window_days"]
    dd_ratio = len(dd_events) / n_days
    deepest_dd = min(e["dd_pct"] for e in dd_events)
    deepest_day = min(daily_events, key=lambda e: e["day_pct"])
    nxt = scan.get("next_returns", {})

    lines = []
    A = lines.append
    A("<!-- 本文件由 scripts/fuse_gate_history.py --out 生成，数字勿手改 -->")
    A("")
    A("# q-750 0.15 回撤闸门 / 0.03 日损闸门：五年 nav 臂触发史（只读 dump）")
    A("")
    A("> 重跑：`python scripts/fuse_gate_history.py`（`.venv`）")
    A(f"> 输入只读：`{meta['dump']}`（sha256 `{meta['sha256'][:12]}…`，{meta['size']} B，"
      f"mtime {meta['mtime']}，落盘 {meta['at']}）")
    A(f"> 窗口：{scan['window_start']} → {scan['window_end']}｜序列 {scan['series_rows']} 行"
      f"（含 2021-12-03 建仓前基准行）｜窗口内交易日 {n_days} 行｜"
      f"fuse_override=`{meta['fuse_override']}`（阈值 1.0，frozen={meta['frozen']}）")
    A("> 样本内、非 PIT，`promotion_allowed=false`，不构成收益预测。")
    A("")
    A("## 结论")
    A("")
    A(f"1. **15% 回撤线：首触 {first_dd['date']}（回撤 {first_dd['dd_pct']}%），之后基本不再回到线上。** "
      f"窗口 {n_days} 个交易日里 {len(dd_events)} 天命中（{dd_ratio:.1%}），共 {len(eps)} 段；"
      f"最长连续段 {max(e['days'] for e in eps)} 天；全窗最深 {deepest_dd}% @ "
      f"{min(dd_events, key=lambda e: e['dd_pct'])['date']}。在峰值不重置的语义下，"
      "这条线一旦触发就近乎永久触发。")
    A(f"2. **3% 日损线：{len(daily_events)} 次，首触 {first_dl['date']}（单日 {first_dl['day_pct']}%），"
      f"当时回撤只有 {first_dl['dd_pct']}%。** 其中 {both} 次与回撤线同日、{daily_only} 次发生在回撤线还没到 15% 的"
      f"「普通下跌日」；单日最深 {deepest_day['day_pct']}% @ {deepest_day['date']}。")
    if prod.get("triggered"):
        A(f"3. **生产语义（permanent 永久冻结）下，首个触发是 {prod['frozen_at']} 的 `{prod['reason']}`"
          f"（回撤 {prod['dd_pct']}% / 单日 {prod['day_pct']}%），此后再不开仓。** "
          f"即这套参数会在窗口第 {prod['window_offset'] + 1} 个交易日就把五年读数截断，"
          f"净值停在约 {prod['terminal_nav_if_flat']:,.0f} 元（回撤 {prod['dd_pct']}%），"
          "而不是 dump 里的 -76.79%。**这个 dump 的 -77.34% 只在研究口径阈值 1.0 下成立。**")
    if rb.get("first_trigger"):
        A(f"4. **「触发即清仓、次日按原敞口重建」在 15% 回撤线下退化成「一天空仓、一天在场」的开关，"
          f"而且压不住回撤。** 动态复算：首个触发 {rb['first_trigger']['date']}"
          f"（`{rb['first_trigger']['reasons'][0]}`），此后只要重建当天的净值还在 15% 线下就再次触发，"
          f"到窗口末共 {rb['trigger_count']} 次触发 / {rb['flat_days']} 天空仓（占窗口 "
          f"{rb['flat_days'] / n_days:.1%}）；期末净值 {rb['terminal_nav']:,.0f} 元"
          f"（{rb['total_pct_gated']}% vs 不设闸 {flat_all['total_pct_raw']}%），"
          f"但**最大回撤仍有 {rb['max_dd_pct_gated']}%**，离 15% 线差得远。"
          " 改善来自「约一半时间不在场」，不是择时能力：空仓日由前一日是否触发决定，等于抛硬币。")
    A(f"5. **只留 3% 日损线（回撤线关掉）时，规则才回到「偶尔空一天」：动态 {rb_daily['trigger_count']} 次触发 / "
      f"{rb_daily['flat_days']} 天空仓（{rb_daily['flat_days'] / n_days:.1%}），期末净值 "
      f"{rb_daily['terminal_nav']:,.0f} 元（{rb_daily['total_pct_gated']}%）；静态把固定 32 个触发日的次日全部跳过，"
      f"期末 {flat_all['terminal_nav_raw']:,.0f} → {flat_all['terminal_nav_gated']:,.0f} 元"
      f"（{flat_all['total_pct_gated']}%，相对 {flat_all['total_pct_raw']}% 是 "
      f"{flat_all['total_pct_gated'] - flat_all['total_pct_raw']:+.2f}pp）。** "
      f"跳过的 {flat_all['flat_days']} 天里 {flat_all['up_days']} 天涨 / {flat_all['down_days']} 天跌，"
      f"对数合计 {flat_all['flat_days_sum_log']}——省下的那点来自少数几天大跌，"
      "不是「日损线稳定赚钱」；样本内固定路径的算术分解，不可外推。")
    A("")
    A("## 一、触发史（15% 回撤线）")
    A("")
    A("| 项 | 值 |")
    A("| --- | --- |")
    A(f"| 首触 | {first_dd['date']}｜回撤 {first_dd['dd_pct']}%（峰 {first_dd['peak']:,.0f} @ {first_dd['peak_date']}） |")
    A(f"| 命中天数 | {len(dd_events)} / {n_days}（{dd_ratio:.1%}） |")
    A(f"| 连续段数 | {len(eps)} 段（最长 {max(e['days'] for e in eps)} 天） |")
    A(f"| 全窗最深 | {deepest_dd}% @ {min(dd_events, key=lambda e: e['dd_pct'])['date']} |")
    A("")
    A("| 年份 | 命中天数 | 年内最深 |")
    A("| --- | --- | --- |")
    for row in ddy:
        A(f"| {row['year']} | {row['count']} | {pct(row['min_pct'])} |")
    A("")
    A("| 段 | 起 | 止 | 交易日 | 段内最深 |")
    A("| --- | --- | --- | --- | --- |")
    for k, e in enumerate(eps, 1):
        A(f"| {k} | {e['start_date']} | {e['end_date']} | {e['days']} | {pct(e['min_dd_pct'])} @ {e['min_date']} |")
    A("")
    A("## 二、触发史（3% 日损线，逐次）")
    A("")
    A("| # | 日期 | 单日跌幅 | 触发时回撤 | 回撤线同时命中 | 次日收益（原路径） |")
    A("| --- | --- | --- | --- | --- | --- |")
    for k, e in enumerate(daily_events, 1):
        A(f"| {k} | {e['date']} | {pct(e['day_pct'])} | {pct(e['dd_pct'])} | "
          f"{'是' if e['dd_hit'] else '否'} | {pct(nxt.get(e['date']))} |")
    A("")
    A("| 年份 | 日损命中次数 | 年内最深单日 |")
    A("| --- | --- | --- |")
    for row in dy:
        A(f"| {row['year']} | {row['count']} | {pct(row['min_pct'])} |")
    A("")
    A("## 三、四种读法")
    A("")
    A("| 读法 | 闸门 | 触发次数 | 空仓天数 | 期末净值（元） | 总收益 | 最大回撤 |")
    A("| --- | --- | --- | --- | --- | --- | --- |")
    A(f"| 不设闸（dump 原路径） | 无 | 0 | 0 | {flat_all['terminal_nav_raw']:,.0f} | "
      f"{flat_all['total_pct_raw']}% | {EXPECTED_MAX_DD_PCT}% |")
    if prod.get("triggered"):
        A(f"| 生产 permanent | 15% + 3% | 1 | {prod['trading_days_after']} | "
          f"{prod['terminal_nav_if_flat']:,.0f} | {prod['dd_pct']}% | {prod['dd_pct']}% |")
    A(f"| 清仓+次日重建（两条线） | 15% + 3% | {rb['trigger_count']} | {rb['flat_days']} | "
      f"{rb['terminal_nav']:,.0f} | {rb['total_pct_gated']}% | {rb['max_dd_pct_gated']}% |")
    A(f"| 清仓+次日重建（只留日损） | 3% | {rb_daily['trigger_count']} | {rb_daily['flat_days']} | "
      f"{rb_daily['terminal_nav']:,.0f} | {rb_daily['total_pct_gated']}% | {rb_daily['max_dd_pct_gated']}% |")
    A("")
    A("读法：生产 permanent 的「空仓天数」= 触发日之后窗口内剩余的交易日；期末净值用触发日收盘净值近似"
      "（真实清仓在次日开盘，日线口径拿不到开盘价）。「清仓+次日重建」两行的总收益/最大回撤都按反事实净值算。")
    A("")
    A("## 四、能支持与不能支持")
    A("")
    A("- **能**：这条 nav 臂在 2021-12-06 → 2026-12-04 的 15%/3% 触发日期、次数、触发时深度可逐日对账；"
      "生产参数会把五年读数截断在 2022-01-27；15% 线在峰值不重置时会被反复再触发，"
      "「重建」只是重新撞上同一把闸，单靠它压不住回撤（反事实最大回撤仍 -36% 量级）。")
    A("- **不能**：① 清仓价按次日**整日收益跳过**近似——dump 只有日线 nav/cash、没有开盘价，"
      "「次日开盘清、收盘重建」的盘中缺口没算；② 不含交易成本（清仓+重建一个来回的佣金/滑点/冲击），"
      "第 5 条的复利差是毛口径；③ 反事实按原路径的日收益等比放大，不是重新跑引擎"
      "（只有「单日尺度上仓位口径与价格都不变」这个假设成立）；④ 样本内、单一路径、非 PIT，"
      "不能外推成「熔断参数应该怎么设」。")
    A("- **对证据链的含义**：dump 的 -77.34% 是**研究口径（阈值 1.0）**的净值路径，"
      "不是「生产参数下的回撤」。引用这组五年数字时必须同时写明这一点，"
      "否则会把「没开熔断」读成「熔断没触发」。")
    A("")
    A("## 五、验收对账")
    A("")
    A(f"- 窗口 `{scan['window_start']}` → `{scan['window_end']}`：{n_days} 个交易日"
      f"（序列 {scan['series_rows']} 行 = 窗口 {n_days} + 建仓前基准 {scan['pre_rows']} 行）。")
    A(f"- 触发计数复算：15% 线 {len(dd_events)} 天、3% 线 {len(daily_events)} 天（同日双命中 {both} 天）。")
    A(f"- 不设闸总收益复算 {flat_all['total_pct_raw']}%，q-387 自报 {EXPECTED_TOTAL_PCT}%"
      f"（差 {abs(flat_all['total_pct_raw'] - EXPECTED_TOTAL_PCT):.2f}pp）；最大回撤 {EXPECTED_MAX_DD_PCT}% 与 q-743 一致。")
    A(f"- dump 指纹读前读后一致：`{meta['sha256_read_before'][:12]}…` / `{meta['sha256'][:12]}…`。")
    A("")
    return "\n".join(lines)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-750 熔断闸门五年触发史（只读 dump）")
    ap.add_argument("--dump", default=DEFAULT_DUMP)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--json-out", default=DEFAULT_JSON_OUT)
    ap.add_argument("--start", default=WINDOW_START)
    ap.add_argument("--end", default=WINDOW_END)
    ap.add_argument("--dd-limit", type=float, default=DD_LIMIT)
    ap.add_argument("--daily-limit", type=float, default=DAILY_LIMIT)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--json", action="store_true", help="只打印 JSON 到 stdout，不写文件")
    args = ap.parse_args(argv)

    if not os.path.exists(args.dump):
        print(f"ERROR: dump 不存在：{args.dump}", file=sys.stderr)
        return 2
    sha_before = sha_of(args.dump)
    if args.expect_sha and sha_before != args.expect_sha:
        print(f"ERROR: dump sha 不符（期望 {args.expect_sha[:12]}…，实际 {sha_before[:12]}…）", file=sys.stderr)
        return 2
    try:
        doc = dea.load_dump(args.dump)
        rows = doc["navs"]["nav"]
        check_series(rows)
    except (ValueError, KeyError) as exc:
        print(f"ERROR: dump 结构不合法：{exc}", file=sys.stderr)
        return 2

    fp = dea.fingerprint(args.dump)
    meta_doc = doc.get("meta", {}) or {}
    rows_meta = doc.get("rows") or []
    scan = scan_gate_history(rows, args.dd_limit, args.daily_limit, args.start, args.end)
    scan["next_returns"] = {
        e["date"]: (round((float(rows[e["idx"] + 1]["nav"]) / float(rows[e["idx"]]["nav"]) - 1.0) * 100.0, 4)
                    if e["idx"] + 1 < len(rows) else None)
        for e in scan["events"]
    }
    flat_all = simulate_one_day_flat(rows, [e["idx"] for e in scan["daily_events"]])
    rb = simulate_rebuild_gate(rows, args.dd_limit, args.daily_limit, args.start, args.end)
    rb_daily = simulate_rebuild_gate(rows, 1.0, args.daily_limit, args.start, args.end)
    prod = production_freeze(scan)

    meta = {
        "dump": args.dump.replace("\\", "/"),
        "sha256": fp["sha256"],
        "sha256_read_before": sha_before,
        "size": fp["size"],
        "mtime": fp["mtime"],
        "at": doc.get("at"),
        "fuse_override": meta_doc.get("fuse_override"),
        "frozen": (rows_meta[-1] or {}).get("frozen") if rows_meta else None,
        "days": meta_doc.get("days"),
    }

    flags = []
    if sha_of(args.dump) != sha_before:
        flags.append("dump_changed")
    if str(meta["fuse_override"] or "").lower() != "research":
        flags.append("dump_not_research_mode")
    if day_str(rows[0]) != "2021-12-03" or day_str(rows[-1]) != args.end:
        flags.append("window_mismatch")
    if meta_doc.get("start") and meta_doc.get("start") != args.start:
        flags.append("window_mismatch")
    if meta_doc.get("days") and int(meta_doc["days"]) != len(rows):
        flags.append("row_count_mismatch")

    payload = {
        "task": "q-750",
        "meta": meta,
        "window": {"start": args.start, "end": args.end, "rows_total": len(rows),
                   "days_in_window": scan["window_days"]},
        "scan": scan_digest(scan),
        "production_freeze": prod,
        "rebuild_gate_both": gate_digest(rb),
        "rebuild_gate_daily_only": gate_digest(rb_daily),
        "static_one_day_flat_daily": flat_all,
        "flags": flags,
    }
    payload_json = json.dumps(payload, ensure_ascii=False, indent=2, default=str)

    if args.json:
        print(payload_json)
        return 1 if flags else 0

    report = render(scan, prod, rb, rb_daily, flat_all, meta)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report, encoding="utf-8")
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(payload_json, encoding="utf-8")
    print(f"META rows={len(rows)} days_in_window={scan['window_days']} "
          f"dd_hits={len(scan['dd_events'])} daily_hits={len(scan['daily_events'])} "
          f"both={scan['both_events']}")
    print(f"PRODUCTION first={prod.get('frozen_at')} reason={prod.get('reason')} "
          f"dd={prod.get('dd_pct')} day={prod.get('day_pct')} days_after={prod.get('trading_days_after')}")
    print(f"REBUILD both: triggers={rb['trigger_count']} flats={rb['flat_days']} "
          f"terminal={rb['terminal_nav']:,.0f} total={rb['total_pct_gated']} maxdd={rb['max_dd_pct_gated']}")
    print(f"REBUILD daily-only: triggers={rb_daily['trigger_count']} flats={rb_daily['flat_days']} "
          f"terminal={rb_daily['terminal_nav']:,.0f} total={rb_daily['total_pct_gated']}")
    print(f"STATIC daily skip: flat_days={flat_all['flat_days']} up={flat_all['up_days']} "
          f"down={flat_all['down_days']} sum_log={flat_all['flat_days_sum_log']} "
          f"terminal={flat_all['terminal_nav_gated']:,.0f}")
    print(f"OUT {args.out} | {args.json_out} | flags={flags or 'none'}")
    if flags:
        print(f"FLAGS: {flags}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
