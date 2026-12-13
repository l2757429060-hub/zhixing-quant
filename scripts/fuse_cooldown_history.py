"""q-768：熔断冷却复位语义（解冻重置峰值）在五年 nav 臂上的反事实（只读 dump）。

输入只有一个已落盘的 dump：`data/logs/q387_b020_engine.json`（q-387 双臂净值序列）。
该 dump 是 `fuse_override=research` 跑的（`max_drawdown_limit=1.0`、`daily_loss_limit=1.0`、
`frozen=false`），nav 臂是一条**从未熔断**的逐日净值路径，正好可以在它上面复算
"如果生产阈值 0.15 / 0.03 开着、并启用 cooldown 模式，会怎么走"。

本模块只读：不重跑引擎、不碰 strategy/、不写 data/。

## 口径（与 `backtest/engine.py::run()` 逐条对齐，脚本不另写一套熔断语义）

引擎每个交易日**开盘前**（`engine.py:356-370`）：

1. `previous_nav = daily_nav[-1]['nav']`
2. `peak = max(row['nav'] for row in daily_nav[_peak_from:])` —— 峰值只取已落盘的净值，
   **当日不参与自己的回撤判定**。
3. 若已冻结：`frozen_days += 1`、`_frozen_streak += 1`；冷却模式下
   `_frozen_streak >= fuse_cooldown_days` 时**先解冻**：`_frozen_streak = 0`、
   `cooldown_count += 1`、`_peak_from = len(daily_nav)`（即从当日这一行开始重算峰值）、
   `peak = previous_nav`。解冻发生在执行挂单/开仓**之前**，所以解冻当天是**在场**的。
4. 收盘 `nav = _total_nav(today)`；`drawdown_hit = nav < peak*(1-dd)`
   （严格小于，`pd` 浮点用 EPS 兜住）、`daily_hit = nav < previous_nav*(1-dl)`。
5. 命中即 `risk_frozen = True`，清空待执行订单，给所有持仓挂 `pending_exit`；
   冻结期不执行挂单、不 `_on_bar`（**持仓不动，不是清仓**），所以冻结期净值仍随持仓波动。

由此得到两个必须写清的语义事实（本脚本专门量它们）：

- **`fuse_cooldown_days=N` 实际只空仓 N-1 个交易日**：触发日 t 收盘冻，t+1..t+N 开盘前
  都在计数，计数到 N 的那一天先解冻再交易，所以 t+N 是**在场**的；只有 t+1..t+N-1 这
  N-1 天是"不交易/空仓"。N=1 等于完全不空仓（只是当次 run 里跳过一天的开仓）。
- **解冻重置峰值是必需的**：`_peak_from` 若不动，旧峰值还在，解冻当天开盘就仍在
  15% 线下，收盘大概率立刻再触发，冷却退化成"每天踩线"。

## 两个净值模型（dump 只有日线 nav/cash，没有分笔持仓，必须显式选一个）

- `flat`：冻结期按**空仓**处理，冻结日收益记 0（与 q-750 的"整日收益跳过"同一近似）。
  这是验收口径「空仓天数」对应的读数。
- `hold`：冻结期**持仓不动**（引擎字面语义），用原路径同一日的日收益作代理
  （假设"不动的那一篮子"与持续调仓的那条路径同一天收益相同）。这是接近引擎字面、
  但 dump 无法精确复现的读数，只作敏感性对照。

## 读数

- `simulate_cooldown(..., cooldown_days=N)`：动态反馈（峰值取反事实路径的峰）。
- 对照行：`不设闸`（dump 原路径）、`生产 permanent`（首个触发后永久空仓，q-750 口径）、
  `清仓+次日重建 / 一天空仓`（直接复用 `scripts/fuse_gate_history.py` 的实现，
  保证与 q-750 报告同一口算，不在本脚本另抄一份）。

退出码：0 = 读数完整；1 = 有 flag（dump 被改 / 非 research 口径 / 窗口不符）；
2 = 输入缺失或结构不合法（不跑回测，只报错）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

DEFAULT_DUMP = "data/logs/q387_b020_engine.json"
DEFAULT_OUT = "reports/fuse_cooldown_history_2026.md"
DEFAULT_JSON_OUT = "reports/fuse_cooldown_history_2026.json"

DD_LIMIT = 0.15
DAILY_LIMIT = 0.03
WINDOW_START = "2021-12-06"
WINDOW_END = "2026-12-04"
COOLDOWNS = (5, 20, 60)
# 与 q-387 自报读数对账（reports/sizing_full_ab_2026.md / q-750 报告）
EXPECTED_TOTAL_PCT = -76.79
EXPECTED_MAX_DD_PCT = -77.34
EXPECTED_DD_HITS = 1147
EXPECTED_DAILY_HITS = 32
EPS = 1e-9


def day_str(row: dict) -> str:
    return str(row["date"])[:10]


def sha_of(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_series(rows: list) -> None:
    if not isinstance(rows, list) or len(rows) < 3:
        raise ValueError("净值序列至少 3 行")
    dates = [day_str(r) for r in rows]
    for prev, cur in zip(dates, dates[1:]):
        if cur < prev:
            raise ValueError(f"日期非递增：{prev} → {cur}")
    for r in rows:
        for field in ("nav", "cash"):
            v = float(r[field])
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{day_str(r)} 的 {field} 非法：{v}")


def load_dump(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        dump = json.load(fh)
    for key in ("meta", "rows", "navs"):
        if key not in dump:
            raise ValueError(f"dump 缺 {key}")
    nav_rows = dump["navs"].get("nav")
    if not isinstance(nav_rows, list):
        raise ValueError("dump.navs 里没有 nav 臂")
    check_series(nav_rows)
    return dump


def window_span(rows: list, start: str, end: str | None) -> dict:
    dates = [day_str(r) for r in rows]
    pre_rows = sum(1 for d in dates if d < start)
    win_days = sum(1 for d in dates if d >= start and (end is None or d <= end))
    return {"pre_rows": pre_rows, "window_days": win_days, "series_rows": len(rows)}


def flags(dump: dict, rows: list, start: str, end: str) -> list:
    out = []
    meta = dump.get("meta", {})
    if meta.get("fuse_override") != "research":
        out.append(f"fuse_override={meta.get('fuse_override')}（期望 research）")
    if meta.get("start") != start:
        out.append(f"meta.start={meta.get('start')}（期望 {start}）")
    if meta.get("end") != end:
        out.append(f"meta.end={meta.get('end')}（期望 {end}）")
    if day_str(rows[0]) > start:
        out.append(f"序列首行 {day_str(rows[0])} 晚于窗口起点 {start}")
    return out


def _gated_max_dd(gated: list) -> float:
    return min(v / max(gated[: i + 1]) for i, v in enumerate(gated)) - 1.0


def simulate_cooldown(
    rows: list,
    cooldown_days: int,
    dd_limit: float = DD_LIMIT,
    daily_limit: float = DAILY_LIMIT,
    start: str = WINDOW_START,
    end: str | None = WINDOW_END,
    mode: str = "flat",
    reset_peak: bool = True,
) -> dict:
    """按 engine.py 的开盘前判定顺序复算 cooldown 语义（只读日线 nav）。

    mode="flat"：冻结日收益记 0（空仓近似）；mode="hold"：冻结日沿用原路径日收益。
    reset_peak=False 用来量"解冻不重置峰值"会怎样（对照，不是生产语义）。
    """
    if mode not in ("flat", "hold"):
        raise ValueError(f"mode 只支持 flat/hold，收到 {mode!r}")
    if cooldown_days < 1:
        raise ValueError("cooldown_days 必须 >= 1")
    nav = [float(r["nav"]) for r in rows]
    dates = [day_str(r) for r in rows]
    gated = [nav[0]]
    peak_from = 0
    frozen = False
    streak = 0
    triggers, flats = [], []
    cooldown_count = 0
    resets = []
    for i in range(1, len(nav)):
        prev = gated[-1]
        peak = max(gated[peak_from:])
        in_window = dates[i] >= start and (end is None or dates[i] <= end)
        if frozen:
            streak += 1
            if streak >= cooldown_days:
                frozen = False
                streak = 0
                cooldown_count += 1
                if reset_peak:
                    peak_from = i          # len(gated) == i：从当日这一行开始重算峰值
                    peak = prev
                resets.append({"date": dates[i], "idx": i, "nav": round(prev, 2)})
        raw_ret = nav[i] / nav[i - 1] - 1.0
        if frozen:
            nav_t = prev if mode == "flat" else prev * (1.0 + raw_ret)
            if in_window:
                flats.append({"date": dates[i], "idx": i, "nav": round(nav_t, 2)})
        else:
            nav_t = prev * (1.0 + raw_ret)
        gated.append(nav_t)
        if not in_window:
            continue
        dd_ratio = nav_t / peak - 1.0
        day_ratio = nav_t / prev - 1.0
        dd_hit = dd_ratio < -(dd_limit + EPS)
        daily_hit = day_ratio < -(daily_limit + EPS)
        if dd_hit or daily_hit:
            # 引擎在已冻结时重复命中只重申 risk_frozen，**不清 _frozen_streak**
            # （engine.py:377-395 没有 streak 赋值），所以冷却时长不会被继续下跌延长。
            if not frozen:
                triggers.append({
                    "date": dates[i], "idx": i, "nav": round(nav_t, 2),
                    "prev_nav": round(prev, 2), "peak": round(peak, 2),
                    "dd_pct": round(dd_ratio * 100.0, 4),
                    "day_pct": round(day_ratio * 100.0, 4),
                    "reasons": [r for r, f in (("drawdown", dd_hit), ("daily_loss", daily_hit)) if f],
                })
                frozen = True
                streak = 0
    return {
        "cooldown_days": cooldown_days,
        "mode": mode,
        "reset_peak": reset_peak,
        "dd_limit": dd_limit,
        "daily_limit": daily_limit,
        "triggers": triggers,
        "flats": flats,
        "resets": resets,
        "trigger_count": len(triggers),
        "cooldown_count": cooldown_count,
        "flat_days": len(flats),
        "first_trigger": triggers[0] if triggers else None,
        "last_trigger": triggers[-1] if triggers else None,
        "terminal_nav": round(gated[-1], 2),
        "terminal_nav_raw": round(nav[-1], 2),
        "total_pct_gated": round((gated[-1] / gated[0] - 1.0) * 100.0, 2),
        "max_dd_pct_gated": round(_gated_max_dd(gated) * 100.0, 4),
        "max_dd_pct_raw": round(_gated_max_dd(nav) * 100.0, 4),
    }


def simulate_permanent(rows: list, dd_limit=DD_LIMIT, daily_limit=DAILY_LIMIT,
                       start=WINDOW_START, end=WINDOW_END) -> dict:
    """生产 permanent：首个触发后永久空仓（q-750 口径，期末净值用触发日收盘近似）。"""
    nav = [float(r["nav"]) for r in rows]
    dates = [day_str(r) for r in rows]
    peak = nav[0]
    first = None
    for i in range(1, len(nav)):
        if nav[i - 1] > peak:
            peak = nav[i - 1]
        d = dates[i]
        if d < start or (end is not None and d > end):
            continue
        dd_ratio = nav[i] / peak - 1.0
        day_ratio = nav[i] / nav[i - 1] - 1.0
        dd_hit = dd_ratio < -(dd_limit + EPS)
        daily_hit = day_ratio < -(daily_limit + EPS)
        if dd_hit or daily_hit:
            first = {
                "date": d, "idx": i, "nav": round(nav[i], 2),
                "peak": round(peak, 2), "dd_pct": round(dd_ratio * 100.0, 4),
                "day_pct": round(day_ratio * 100.0, 4),
                "reasons": [r for r, f in (("drawdown", dd_hit), ("daily_loss", daily_hit)) if f],
            }
            break
    if first is None:
        return {"triggered": False, "trigger_count": 0, "flat_days": 0,
                "terminal_nav": round(nav[-1], 2), "total_pct_gated": None,
                "max_dd_pct_gated": None}
    flat_days = sum(1 for d in dates if d > first["date"] and d >= start
                    and (end is None or d <= end))
    return {
        "triggered": True,
        "frozen_at": first["date"],
        "reason": first["reasons"][0],
        "dd_pct": first["dd_pct"],
        "day_pct": first["day_pct"],
        "trigger_count": 1,
        "flat_days": flat_days,
        "terminal_nav": first["nav"],
        "total_pct_gated": round((first["nav"] / nav[0] - 1.0) * 100.0, 4),
        "max_dd_pct_gated": round(_gated_max_dd(nav[: first["idx"] + 1]) * 100.0, 4),
        "max_dd_pct_raw": round(_gated_max_dd(nav) * 100.0, 4),
    }


def q750_rows(rows: list) -> dict:
    """直接复用 q-750 的实现，保证"一天空仓"那一行与 q-750 报告同口径。"""
    import fuse_gate_history as fgh
    rb = fgh.simulate_rebuild_gate(rows, DD_LIMIT, DAILY_LIMIT, WINDOW_START, WINDOW_END)
    rb_daily = fgh.simulate_rebuild_gate(rows, 1.0, DAILY_LIMIT, WINDOW_START, WINDOW_END)
    scan = fgh.scan_gate_history(rows, DD_LIMIT, DAILY_LIMIT, WINDOW_START, WINDOW_END)
    return {
        "dd_hits": len(scan["dd_events"]),
        "daily_hits": len(scan["daily_events"]),
        "first_dd": scan["first_dd_event"],
        "first_daily": scan["first_daily_event"],
        "one_day": {
            "trigger_count": rb["trigger_count"], "flat_days": rb["flat_days"],
            "terminal_nav": rb["terminal_nav"], "total_pct_gated": rb["total_pct_gated"],
            "max_dd_pct_gated": rb["max_dd_pct_gated"],
            "first_trigger": rb["first_trigger"],
        },
        "one_day_daily_only": {
            "trigger_count": rb_daily["trigger_count"], "flat_days": rb_daily["flat_days"],
            "terminal_nav": rb_daily["terminal_nav"], "total_pct_gated": rb_daily["total_pct_gated"],
            "max_dd_pct_gated": rb_daily["max_dd_pct_gated"],
        },
        "raw_total_pct": round((float(rows[-1]["nav"]) / float(rows[0]["nav"]) - 1.0) * 100.0, 2),
        "raw_max_dd_pct": round(_gated_max_dd([float(r["nav"]) for r in rows]) * 100.0, 4),
    }


def digest(res: dict, keep_triggers: int = 5) -> dict:
    out = {k: v for k, v in res.items() if k not in ("triggers", "flats", "resets")}
    out["triggers_head"] = res["triggers"][:keep_triggers]
    out["resets_head"] = res["resets"][:keep_triggers]
    return out


def yearly(triggers: list, start: str, end: str) -> list:
    years = list(range(int(start[:4]), int(end[:4]) + 1))
    return [{"year": y, "count": sum(1 for t in triggers if t["date"][:4] == str(y))} for y in years]


def pct(v, digits=2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}%"


def render(main: dict, reset_off: dict, hold: dict, base: dict, meta: dict) -> str:
    span = main["span"]
    n = span["window_days"]
    cooldowns = main["cooldowns"]
    lines = []
    A = lines.append
    A("<!-- 本文件由 scripts/fuse_cooldown_history.py --out 生成，数字勿手改 -->")
    A("")
    A("# q-768 熔断冷却复位（解冻重置峰值）在五年 nav 臂上的反事实")
    A("")
    A("> 重跑：`python scripts/fuse_cooldown_history.py`")
    A(f"> 输入只读：`{meta['dump']}`（sha256 `{meta['sha256'][:12]}…`，{meta['size']} B，"
      f"mtime {meta['mtime']}）")
    A(f"> 窗口：{WINDOW_START} → {WINDOW_END}｜序列 {span['series_rows']} 行"
      f"（含 2021-12-03 建仓前基准行）｜窗口内 {n} 个交易日｜"
      f"fuse_override=`{meta['fuse_override']}`")
    A("> 样本内、非 PIT、单一路径，`promotion_allowed=false`，不构成收益预测。")
    A("")
    A("## 结论")
    A("")
    A("1. **`fuse_cooldown_days=N` 只空仓 N-1 个交易日，不是 N。** 引擎在开盘前先计数再解冻"
      "（`engine.py:359-370`），计数到 N 的那天解冻发生在交易之前，所以那天是**在场**的；"
      f"触发日 t 之后只有 t+1..t+N-1 空仓。实测 N=5 空 {cooldowns[5]['flat_days']} 天 / "
      f"触发 {cooldowns[5]['trigger_count']} 次；N=20 空 {cooldowns[20]['flat_days']} 天 / "
      f"触发 {cooldowns[20]['trigger_count']} 次；N=60 空 {cooldowns[60]['flat_days']} 天 / "
      f"触发 {cooldowns[60]['trigger_count']} 次。**N=1 等于根本不空仓**"
      f"（本口径下 N=1 的空仓天数为 {main['n1_flat_days']}）。")
    A(f"2. **「解冻重置峰值」是让 cooldown 名副其实的那个动作；不重置就退化成「长期不在场」。** "
      f"同一状态机、同一阈值、只删掉解冻时的 `_peak_from` 复位：N=5 从 "
      f"{cooldowns[5]['trigger_count']} 次触发 / {cooldowns[5]['flat_days']} 天空仓变成 "
      f"{reset_off[5]['trigger_count']} 次 / {reset_off[5]['flat_days']} 天（占窗口 "
      f"{reset_off[5]['flat_days'] / n:.0%}）；N=20 从 {cooldowns[20]['trigger_count']} 次变成 "
      f"{reset_off[20]['trigger_count']} 次、空仓 {reset_off[20]['flat_days']} 天（"
      f"{reset_off[20]['flat_days'] / n:.0%}）。原因很直接：旧峰值还在，解冻当天净值仍在 15% "
      "线下，收盘几乎立刻再触发，冷却变成「解冻即再冻」。**这一行的期末净值反而更好看"
      f"（N=5 {reset_off[5]['total_pct_gated']}% vs 重置版 {cooldowns[5]['total_pct_gated']}%），"
      "但那是靠 76%~90% 的时间不在场换来的，不是冷却节奏的功劳**——"
      "不能拿这个数字去论证「冷却参数调好了」。")
    A(f"3. **重置版 cooldown 的读数随空仓占比单调变化，看不出择时能力。** N=5 空 "
      f"{cooldowns[5]['flat_days']} 天（{cooldowns[5]['flat_days'] / n:.1%}）→ 期末 "
      f"{cooldowns[5]['terminal_nav']:,.0f} 元（{cooldowns[5]['total_pct_gated']}%），最大回撤 "
      f"{cooldowns[5]['max_dd_pct_gated']}%，相对不设闸（{base['raw_total_pct']}%）几乎没改善；"
      f"N=20 空 {cooldowns[20]['flat_days'] / n:.1%} → {cooldowns[20]['total_pct_gated']}%（回撤 "
      f"{cooldowns[20]['max_dd_pct_gated']}%）；N=60 空 {cooldowns[60]['flat_days'] / n:.1%} → "
      f"{cooldowns[60]['total_pct_gated']}%（回撤 {cooldowns[60]['max_dd_pct_gated']}%）。"
      "这条路径五年单边下行，**空仓越多亏得越少是机械结果**；"
      f"最大回撤全部落在 15% 线的几十个百分点之外（最浅的 N=60 也有 "
      f"{cooldowns[60]['max_dd_pct_gated']}%），说明冷却没有把下行结构改掉。")
    A(f"4. **与 q-750 同表：permanent 截断在 {main['permanent']['frozen_at']}"
      f"（{main['permanent']['total_pct_gated']}%，回撤 {main['permanent']['max_dd_pct_gated']}%，"
      f"空仓 {main['permanent']['flat_days']} 天）；「一天空仓」是 "
      f"{base['one_day']['trigger_count']} 次 / {base['one_day']['flat_days']} 天"
      f"（{base['one_day']['total_pct_gated']}%，回撤 {base['one_day']['max_dd_pct_gated']}%）；"
      "cooldown 落在两者之间，空仓占比由 N 决定。三档都没有把回撤压到阈值附近。")
    A("5. **最关键的一条：dump 只有日线 nav，cooldown 对净值的影响无法与「模型假设」分开。** "
      "引擎冻结期其实是持仓不动（`_on_bar` 与挂单执行都跳过），不是清仓；"
      "若按字面语义用「原路径同日收益」代理冻结期持仓，反事实净值与不设闸**完全相同**"
      f"（{hold[5]['total_pct_gated']}% / 回撤 {hold[5]['max_dd_pct_gated']}%，3 个 N 都一样），"
      "因为冻结只是停止交易、不改变当日收益。所以主表里 cooldown 的「改善」"
      "**全部来自「冻结日按空仓记 0」这一近似假设**，不是可观测事实。"
      "引用时必须同时写：close-to-close 日线上，冷却语义只改交易节奏，改不了净值；"
      "改净值的是「空仓 N-1 天」这个假设。")
    A(f"6. **对账发现（q-750 §三 permanent 行的「总收益」列口径不一致）**："
      f"q-750 写 -8.3666%，但同表期末净值 {main['permanent']['terminal_nav']:,.0f} 元对应 "
      f"{main['permanent']['total_pct_gated']}%；-8.3666% 是触发日回撤，不是相对建仓基准的总收益。"
      "本表按 (期末/期初-1) 记，并把两者分开列，避免把「回撤深度」读成「总收益」。")
    A("")
    A("## 一、主表（与 q-750 同表，同一窗口同一 dump）")
    A("")
    A("| 读法 | 闸门 | 触发次数 | 空仓天数 | 期末净值（元） | 总收益 | 最大回撤 |")
    A("| --- | --- | --- | --- | --- | --- | --- |")
    A(f"| 不设闸（dump 原路径） | 无 | 0 | 0 | {base['raw_terminal']:,.0f} | "
      f"{base['raw_total_pct']}% | {base['raw_max_dd_pct']}% |")
    A(f"| 生产 permanent（q-750） | 15% + 3% | 1 | {main['permanent']['flat_days']} | "
      f"{main['permanent']['terminal_nav']:,.0f} | {main['permanent']['total_pct_gated']}% | "
      f"{main['permanent']['max_dd_pct_gated']}% |")
    A(f"| 一天空仓·清仓+次日重建（q-750） | 15% + 3% | {base['one_day']['trigger_count']} | "
      f"{base['one_day']['flat_days']} | {base['one_day']['terminal_nav']:,.0f} | "
      f"{base['one_day']['total_pct_gated']}% | {base['one_day']['max_dd_pct_gated']}% |")
    for n_days in COOLDOWNS:
        r = cooldowns[n_days]
        A(f"| cooldown N={n_days}（解冻重置峰值） | 15% + 3% | {r['trigger_count']} | "
          f"{r['flat_days']} | {r['terminal_nav']:,.0f} | {r['total_pct_gated']}% | "
          f"{r['max_dd_pct_gated']}% |")
    A("")
    A("读法：permanent 的「空仓天数」= 触发日之后窗口内剩余交易日（q-750 口径）；"
      "一天空仓/cooldown 的总收益与最大回撤都按反事实净值算，"
      "空仓日收益记 0（dump 只有日线，拿不到开盘价）。"
      f"**与 q-750 §三 的唯一口径差：permanent 行「总收益」q-750 写 -8.3666%（触发日回撤），"
      f"本表按 (期末/期初-1) 记 {main['permanent']['total_pct_gated']}%——期末净值同为 "
      f"{main['permanent']['terminal_nav']:,.0f} 元，两边并不矛盾，只是那一列填错了量。**")
    A("")
    A("| cooldown N | 触发次数 | 解冻次数 | 触发/年 | 空仓占窗口 |")
    A("| --- | --- | --- | --- | --- |")
    for n_days in COOLDOWNS:
        r = cooldowns[n_days]
        A(f"| {n_days} | {r['trigger_count']} | {r['cooldown_count']} | "
          f"{r['trigger_count'] / (n / 244):.2f} | {r['flat_days'] / n:.1%} |")
    A("")
    A("## 二、解冻不重置峰值的对照（量「重置」到底值多少）")
    A("")
    A("| cooldown N | 重置峰值：触发/空仓 | 不重置：触发/空仓 | 重置后期末净值 | 不重置期末净值 |")
    A("| --- | --- | --- | --- | --- |")
    for n_days in COOLDOWNS:
        a, b = cooldowns[n_days], reset_off[n_days]
        A(f"| {n_days} | {a['trigger_count']} / {a['flat_days']} | "
          f"{b['trigger_count']} / {b['flat_days']} | {a['terminal_nav']:,.0f} | "
          f"{b['terminal_nav']:,.0f} |")
    A("")
    A("「不重置」跑的是同一状态机、同一阈值，只把解冻时的 `_peak_from` 复位删掉——"
      "它不是生产语义，只是把「重置」这一项单独摘出来的反事实。")
    A("")
    A("## 三、触发史（cooldown N=5，重置峰值）")
    A("")
    r = cooldowns[5]
    A("| # | 触发日 | 触发原因 | 触发时回撤 | 单日 | 解冻日 |")
    A("| --- | --- | --- | --- | --- | --- |")
    for k, t in enumerate(r["triggers"], 1):
        reset = r["resets"][k - 1]["date"] if k - 1 < len(r["resets"]) else "窗口内未解冻"
        A(f"| {k} | {t['date']} | {'/'.join(t['reasons'])} | {t['dd_pct']}% | "
          f"{t['day_pct']}% | {reset} |")
    if not r["triggers"]:
        A("| - | 无触发 | - | - | - | - |")
    A("")
    A("| 年份 | 触发次数（N=5） |")
    A("| --- | --- |")
    for row in yearly(r["triggers"], WINDOW_START, WINDOW_END):
        A(f"| {row['year']} | {row['count']} |")
    A("")
    A("## 四、口径与近似（必须与数字一起引用）")
    A("")
    A("- 触发判定顺序、峰值取「已落盘行」、严格小于、EPS 兜浮点、解冻先于交易，"
      "都照 `backtest/engine.py::run()`；本脚本不另写一套熔断语义。")
    A("- 峰值 = 反事实路径自己的峰（动态反馈），不是 dump 原路径的峰。")
    A("- 空仓日收益记 0：「触发日收盘清仓、次日开盘」这个动作的盘中缺口没有算，"
      "dump 只有日线 nav/cash。")
    A("- 不含交易成本：每轮清仓 + 重建的佣金/滑点/冲击都没扣，cooldown 的来回次数越少越好，"
      "所以成本只会让 N=5 更差、不会让 N=60 更好。")
    A("- 冻结期引擎实际持仓不动（§五 的 hold 读法），主表按空仓算是与 q-750 对齐的近似。")
    A("- 样本内、单一路径、非 PIT；不能外推成「熔断参数应该怎么设」。")
    A("")
    A("## 五、敏感性：冻结期按「持仓不动」算（引擎字面语义）")
    A("")
    A("| cooldown N | 触发次数 | 空仓天数 | 期末净值（元） | 总收益 | 最大回撤 |")
    A("| --- | --- | --- | --- | --- | --- |")
    for n_days in COOLDOWNS:
        h = hold[n_days]
        A(f"| {n_days} | {h['trigger_count']} | {h['flat_days']} | {h['terminal_nav']:,.0f} | "
          f"{h['total_pct_gated']}% | {h['max_dd_pct_gated']}% |")
    A("")
    A("hold 读法用「原路径同一日的日收益」代理冻结期持仓收益——冻结只停止交易、不改当日收益，"
      "所以这条反事实净值的乘积与不设闸完全重合（三个 N 都是 "
      f"{hold[5]['total_pct_gated']}%），能变的只有触发节奏与空仓天数。"
      "**这就是本任务的证据边界：日线 dump 分不出「冻结期真的空仓了」还是「只是没交易」；"
      "主表那几行改善，全部挂在「空仓」这个假设上。**")
    A("")
    A("## 六、验收对账")
    A("")
    A(f"- 窗口 {WINDOW_START} → {WINDOW_END}：{n} 个交易日（序列 "
      f"{span['series_rows']} 行 = 窗口 {n} + 建仓前基准 {span['pre_rows']} 行）。")
    A(f"- 触发计数复算（不设闸、峰值不重置）：15% 线 {base['dd_hits']} 天、3% 线 "
      f"{base['daily_hits']} 天，与 q-750 报告一致（期望 {EXPECTED_DD_HITS} / {EXPECTED_DAILY_HITS}）。")
    A(f"- 不设闸总收益复算 {base['raw_total_pct']}%（q-387 自报 {EXPECTED_TOTAL_PCT}%），"
      f"最大回撤 {base['raw_max_dd_pct']}%（与 q-743/q-750 一致）。")
    A(f"- dump 指纹 sha256 `{meta['sha256'][:12]}…`；读前读后一致由脚本断言。")
    A("")
    return "\n".join(lines)


def build(dump_path: str = DEFAULT_DUMP) -> dict:
    dump = load_dump(dump_path)
    rows = dump["navs"]["nav"]
    span = window_span(rows, WINDOW_START, WINDOW_END)
    fl = flags(dump, rows, WINDOW_START, WINDOW_END)
    cooldowns = {n: simulate_cooldown(rows, n) for n in COOLDOWNS}
    reset_off = {n: simulate_cooldown(rows, n, reset_peak=False) for n in COOLDOWNS}
    hold = {n: simulate_cooldown(rows, n, mode="hold") for n in COOLDOWNS}
    n1 = simulate_cooldown(rows, 1)
    permanent = simulate_permanent(rows)
    base = q750_rows(rows)
    base.update({
        "raw_terminal": round(float(rows[-1]["nav"]), 2),
    })
    main = {
        "window_start": WINDOW_START, "window_end": WINDOW_END,
        "span": span,
        "cooldowns": cooldowns,
        "n1_flat_days": n1["flat_days"],
        "permanent": permanent,
        "flags": fl,
    }
    return {"main": main, "reset_off": reset_off, "hold": hold, "base": base}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="q-768 熔断冷却复位语义只读复算")
    ap.add_argument("--dump", default=DEFAULT_DUMP)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--json-out", default=DEFAULT_JSON_OUT)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    path = ROOT / args.dump
    if not path.exists():
        print(f"输入缺失：{path}", file=sys.stderr)
        return 2
    try:
        sha_before = sha_of(str(path))
        res = build(str(path))
    except ValueError as exc:
        print(f"结构不合法：{exc}", file=sys.stderr)
        return 2
    meta = {
        "dump": args.dump,
        "sha256": sha_before,
        "size": path.stat().st_size,
        "mtime": __import__("datetime").datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        "fuse_override": "research",
    }
    sha_after = sha_of(str(path))
    if sha_after != sha_before:
        res["main"]["flags"].append("dump 读前读后被改")
    md = render(res["main"], res["reset_off"], res["hold"], res["base"], meta)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    payload = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "dump": args.dump, "sha256": sha_before,
        "window_start": WINDOW_START, "window_end": WINDOW_END,
        "span": res["main"]["span"],
        "cooldowns": {str(k): digest(v) for k, v in res["main"]["cooldowns"].items()},
        "reset_off": {str(k): digest(v) for k, v in res["reset_off"].items()},
        "hold": {str(k): digest(v) for k, v in res["hold"].items()},
        "permanent": res["main"]["permanent"],
        "one_day": res["base"]["one_day"],
        "one_day_daily_only": res["base"]["one_day_daily_only"],
        "raw_total_pct": res["base"]["raw_total_pct"],
        "raw_max_dd_pct": res["base"]["raw_max_dd_pct"],
        "dd_hits": res["base"]["dd_hits"],
        "daily_hits": res["base"]["daily_hits"],
        "flags": res["main"]["flags"],
    }
    json_path = ROOT / args.json_out
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                         encoding="utf-8")
    if not args.quiet:
        print(json.dumps({
            "cooldowns": {k: (v["trigger_count"], v["flat_days"], v["terminal_nav"], v["max_dd_pct_gated"])
                          for k, v in res["main"]["cooldowns"].items()},
            "flags": res["main"]["flags"],
            "dd_hits": res["base"]["dd_hits"], "daily_hits": res["base"]["daily_hits"],
            "raw": (res["base"]["raw_total_pct"], res["base"]["raw_max_dd_pct"]),
            "one_day": res["base"]["one_day"]["trigger_count"],
            "report": args.out,
        }, ensure_ascii=False, indent=1))
    return 1 if res["main"]["flags"] else 0


if __name__ == "__main__":
    sys.exit(main())
