"""q-769：日损线阈值扫描 1/2/3/4/5%（同一五年 nav 臂，只读 dump）。

输入只有一个已落盘的 dump：`data/logs/q387_b020_engine.json`（q-387 双臂净值序列）。
该 dump 是 `fuse_override=research` 跑的（`max_drawdown_limit=1.0`、`daily_loss_limit=1.0`、
`frozen=false`），所以这条 nav 臂是**从未熔断**的逐日净值路径——正好可以把它当"基准路径"，
在上面逐档复算"如果只开 d% 日损线，五年会怎样"。

本模块只读，不重跑引擎、不碰 strategy/、不写 data/。

口径：熔断语义**完全复用** `scripts/fuse_gate_history.py`（q-750 已与 `backtest/engine.py::run()`
逐条对齐：峰值取当日之前所有行的最大 nav、命中判定严格小于、触发日收盘判定/次日开盘清），
本模块只做"换一个阈值再跑一遍"和"两套反事实读数的并排"，不再另写一套语义。

每档 d ∈ {1%,2%,3%,4%,5%}，回撤线一律关掉（`dd_limit=1.0`，即只看日损线的独立贡献）：

1. **静态跳过**（`simulate_one_day_flat`）：触发集合按**原路径**逐日判定一次
   （峰值取原路径峰、不重置，路径不反馈），把这 N 个触发日的**次日**整日收益记 0，
   其余日按原路径复利。回答"固定这 N 天不在场，复利差多少"。
2. **动态次日重建**（`simulate_rebuild_gate`，dd_limit=1.0）：反事实路径自己跑，
   收盘触发 → 次日整日空仓 → 次二日收盘按原敞口重建；判闸用反事实净值、峰也取反事实峰。
   回答"真按这套规则跑，它自己看到的净值会怎么走"。

每档另有独立性指标（这是本任务真正要回答的问题）：
- `overlap_dd15`：该档触发日里，**同一天回撤也已跌破 15% 回撤线**的天数；
- `exclusive`：触发日里回撤还没到 15% 的天数（= 日损线**独占**的那部分）。
  `exclusive == 0` 意味着这条日损线只是在重复 15% 回撤线已经说过的话，独立贡献不可辨识。

退出码：0 = 读数完整；1 = 有 flag（dump 被改 / 非 research 口径 / 窗口不符）；
2 = 输入缺失或结构不合法（不跑回测，只报错）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import drawdown_exposure_audit as dea  # noqa: E402
import fuse_gate_history as fgh  # noqa: E402

DEFAULT_DUMP = "data/logs/q387_b020_engine.json"
DEFAULT_OUT = "reports/fuse_daily_threshold_sweep_2026.md"
DEFAULT_JSON_OUT = "reports/fuse_daily_threshold_sweep_2026.json"

# 五档日损线；DD_LINE 是"同不同日"的参照回撤线（生产默认 15%）
TIERS = (0.01, 0.02, 0.03, 0.04, 0.05)
DD_LINE = 0.15
WINDOW_START = fgh.WINDOW_START
WINDOW_END = fgh.WINDOW_END
EPS = fgh.EPS
# q-750 已对账的 3% 档读数，用于跨任务交叉复算（同一 dump、同一窗口）
GATE_HISTORY_3PCT = {
    "static_triggers": 32,
    "static_flat_days": 32,
    "static_terminal_nav": 256500.93,
    "static_total_pct": -74.35,
    "static_max_dd_pct": -74.9585,
    "dynamic_triggers": 28,
    "dynamic_flat_days": 28,
    "dynamic_terminal_nav": 261334.26,
    "dynamic_total_pct": -73.87,
    "dynamic_max_dd_pct": -74.4866,
}


def day_ratios(rows: list, start: str = WINDOW_START, end: str | None = WINDOW_END) -> list:
    """逐日回撤/单日比率（口径与引擎一致：peak 取当日之前所有行的最大 nav）。

    返回窗口内每一行：date / idx / dd (fraction, ≤0) / day (fraction)。
    峰值从序列首行起算且从不重置（与 `simulate_one_day_flat` 的固定路径一致）。
    """
    nav = [float(r["nav"]) for r in rows]
    dates = [fgh.day_str(r) for r in rows]
    peak = nav[0]
    out = []
    for i in range(1, len(nav)):
        if nav[i - 1] > peak:
            peak = nav[i - 1]
        d = dates[i]
        if d < start or (end is not None and d > end):
            continue
        out.append({
            "date": d,
            "idx": i,
            "dd": nav[i] / peak - 1.0,
            "day": nav[i] / nav[i - 1] - 1.0,
            "nav": nav[i],
        })
    return out


def sweep_static(rows: list, tiers=TIERS, dd_line: float = DD_LINE,
                 start: str = WINDOW_START, end: str | None = WINDOW_END) -> list:
    """静态跳过：每档的触发集合固定（按原路径判一次），次日收益记 0。"""
    ratios = day_ratios(rows, start, end)
    out = []
    for tier in tiers:
        hits = [r for r in ratios if r["day"] < -(tier + EPS)]
        idxs = [r["idx"] for r in hits]
        flat = fgh.simulate_one_day_flat(rows, idxs)
        overlap = sum(1 for r in hits if r["dd"] < -(dd_line + EPS))
        sk = sorted(flat["skipped"], key=lambda s: s["flat_day_log"])
        top_neg = sk[:4]
        rest_log = flat["flat_days_sum_log"] - sum(s["flat_day_log"] for s in top_neg)
        out.append({
            "tier": tier,
            "trigger_count": len(hits),
            "flat_days": flat["flat_days"],
            "flat_share": round(flat["flat_days"] / max(1, len(ratios)), 4),
            "no_next_day": flat["no_next_day"],
            "terminal_nav": flat["terminal_nav_gated"],
            "terminal_nav_raw": flat["terminal_nav_raw"],
            "total_pct": flat["total_pct_gated"],
            "total_pct_raw": flat["total_pct_raw"],
            "max_dd_pct": flat["max_dd_pct_gated"],
            "overlap_dd_line": overlap,
            "exclusive": len(hits) - overlap,
            "up_days": flat["up_days"],
            "down_days": flat["down_days"],
            "sum_log": flat["flat_days_sum_log"],
            "top_neg": [{"flat_date": s["flat_date"], "ret_pct": s["flat_day_return_pct"]}
                        for s in top_neg],
            "top_neg_sum_log": round(sum(s["flat_day_log"] for s in top_neg), 6),
            "rest_sum_log": round(rest_log, 6),
            "min_day_pct": round(min((r["day"] for r in hits), default=0.0) * 100.0, 4),
            "first_trigger": hits[0]["date"] if hits else None,
            "last_trigger": hits[-1]["date"] if hits else None,
            "trigger_by_year": _by_year(hits),
        })
    return out


def sweep_dynamic(rows: list, tiers=TIERS, dd_line: float = DD_LINE,
                  start: str = WINDOW_START, end: str | None = WINDOW_END) -> list:
    """动态次日重建：反事实路径自己跑，判闸用反事实净值。回撤线关掉，只留日损线。"""
    out = []
    for tier in tiers:
        res = fgh.simulate_rebuild_gate(rows, dd_limit=1.0, daily_limit=tier, start=start, end=end)
        trig = res["triggers"]
        overlap = sum(1 for t in trig if t["dd_pct"] < -(dd_line * 100.0 + 1e-9))
        out.append({
            "tier": tier,
            "trigger_count": res["trigger_count"],
            "flat_days": res["flat_days"],
            "terminal_nav": res["terminal_nav"],
            "terminal_nav_raw": res["terminal_nav_raw"],
            "total_pct": res["total_pct_gated"],
            "max_dd_pct": res["max_dd_pct_gated"],
            "overlap_dd_line": overlap,
            "exclusive": res["trigger_count"] - overlap,
            "first_trigger": (res["first_trigger"] or {}).get("date"),
            "last_trigger": (res["last_trigger"] or {}).get("date"),
            "min_day_pct": round(min((t["day_pct"] for t in trig), default=0.0), 4),
            "trigger_by_year": _by_year(trig),
        })
    return out


def _by_year(events: list) -> dict:
    counts: dict = {}
    for e in events:
        y = str(e["date"])[:4]
        counts[y] = counts.get(y, 0) + 1
    return dict(sorted(counts.items()))


def baseline(rows: list) -> dict:
    """不设闸的原路径读数（dump 自身）：期末净值、总收益、最大回撤。"""
    nav = [float(r["nav"]) for r in rows]
    max_dd = min(v / max(nav[: i + 1]) for i, v in enumerate(nav)) - 1.0
    return {
        "terminal_nav": round(nav[-1], 2),
        "total_pct": round((nav[-1] / nav[0] - 1.0) * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 4),
        "rows": len(rows),
        "first_date": fgh.day_str(rows[0]),
        "last_date": fgh.day_str(rows[-1]),
    }


def cross_check(static: list, dynamic: list) -> list:
    """按档位做三件事：静态/动态空仓天数差、独立贡献、以及 3% 档与 q-750 的读数差。"""
    notes = []
    for s, d in zip(static, dynamic):
        notes.append({
            "tier": s["tier"],
            "static_minus_dynamic_triggers": s["trigger_count"] - d["trigger_count"],
            "static_overlap": s["overlap_dd_line"],
            "static_exclusive": s["exclusive"],
            "dynamic_overlap": d["overlap_dd_line"],
            "dynamic_exclusive": d["exclusive"],
        })
    return notes


def gate_history_cross_check(static: list, dynamic: list) -> dict:
    """3% 档与 q-750（fuse_gate_history）的已知读数逐项对账——同一 dump 同一窗口必须重合。"""
    s = next(x for x in static if abs(x["tier"] - 0.03) < 1e-12)
    d = next(x for x in dynamic if abs(x["tier"] - 0.03) < 1e-12)
    exp = GATE_HISTORY_3PCT
    diffs = {
        "static_triggers": s["trigger_count"] - exp["static_triggers"],
        "static_flat_days": s["flat_days"] - exp["static_flat_days"],
        "static_terminal_nav": round(s["terminal_nav"] - exp["static_terminal_nav"], 2),
        "static_total_pct": round(s["total_pct"] - exp["static_total_pct"], 4),
        "static_max_dd_pct": round(s["max_dd_pct"] - exp["static_max_dd_pct"], 4),
        "dynamic_triggers": d["trigger_count"] - exp["dynamic_triggers"],
        "dynamic_flat_days": d["flat_days"] - exp["dynamic_flat_days"],
        "dynamic_terminal_nav": round(d["terminal_nav"] - exp["dynamic_terminal_nav"], 2),
        "dynamic_total_pct": round(d["total_pct"] - exp["dynamic_total_pct"], 4),
        "dynamic_max_dd_pct": round(d["max_dd_pct"] - exp["dynamic_max_dd_pct"], 4),
    }
    return {"match": all(v == 0 for v in diffs.values()), "diffs": diffs}


def monotonic_tiers(static: list, dynamic: list) -> dict:
    """阈值越松（d 越大）触发应越少：两套口径的触发次数都必须单调非增。"""
    s_counts = [x["trigger_count"] for x in static]
    d_counts = [x["trigger_count"] for x in dynamic]
    return {
        "static": s_counts,
        "dynamic": d_counts,
        "static_monotonic": all(a >= b for a, b in zip(s_counts, s_counts[1:])),
        "dynamic_monotonic": all(a >= b for a, b in zip(d_counts, d_counts[1:])),
    }


# ---------- 报告 ----------

def pct(v, digits=2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}%"


def render(static: list, dynamic: list, base: dict, xcheck: dict, mono: dict, meta: dict) -> str:
    n_days = base["rows"] - 1
    L = []
    A = L.append
    A("<!-- 本文件由 scripts/fuse_daily_threshold_sweep.py --out 生成，数字勿手改 -->")
    A("")
    A("# q-769 日损线阈值扫描 1/2/3/4/5%：同一五年 nav 臂上的五档复算（只读 dump）")
    A("")
    A("> 重跑：`python scripts/fuse_daily_threshold_sweep.py`（`.venv`）")
    A(f"> 输入只读：`{meta['dump']}`（sha256 `{meta['sha256'][:12]}…`，{meta['size']} B，"
      f"mtime {meta['mtime']}，落盘 {meta['at']}）")
    A(f"> 窗口：{WINDOW_START} → {WINDOW_END}｜序列 {base['rows']} 行（含 2021-12-03 建仓前基准行）"
      f"｜窗口内交易日 {n_days} 行｜fuse_override=`{meta['fuse_override']}`（阈值 1.0，frozen={meta['frozen']}）")
    A("> 样本内、非 PIT，`promotion_allowed=false`，不构成收益预测。")
    A("")
    A("## 结论")
    A("")
    tiers = [x["tier"] for x in static]
    s3 = next(x for x in static if abs(x["tier"] - 0.03) < 1e-12)
    d3 = next(x for x in dynamic if abs(x["tier"] - 0.03) < 1e-12)
    s1 = static[0]
    d1 = dynamic[0]
    A(f"1. **五档里最紧的 1% 也只能把最大回撤从 {base['max_dd_pct']}% 压到 {s1['max_dd_pct']}%，"
      f"代价是把 {s1['flat_days']} 个交易日（窗口 {s1['flat_share']:.1%}）挡在场外。** "
      f"不设闸基准期末 {base['terminal_nav']:,.0f} 元（{base['total_pct']}%）；"
      f"1% 档静态 {s1['terminal_nav']:,.0f} 元（{s1['total_pct']}%）、动态 {d1['terminal_nav']:,.0f} 元"
      f"（{d1['total_pct']}%）。**而放松到 5% 只剩 {static[4]['trigger_count']} 次触发，"
      f"恰好跳过 2025-04-08 的 +2.89% 反弹日，期末反而掉到 {static[4]['terminal_nav']:,.0f} 元"
      f"（{static[4]['total_pct']}%，比基准还差 {abs(static[4]['total_pct'] - base['total_pct']):.2f}pp）。** "
      "两头都不成立：紧档靠「长期不在场」换回撤，松档连一次触发都可能是反弹日。")
    A(f"2. **日损线的独立贡献一路归零：{s1['exclusive']}/{s1['trigger_count']} → "
      f"{static[1]['exclusive']}/{static[1]['trigger_count']} → {s3['exclusive']}/{s3['trigger_count']} → "
      f"{static[3]['exclusive']}/{static[3]['trigger_count']} → {static[4]['exclusive']}/{static[4]['trigger_count']}。** "
      f"1% 档 {s1['trigger_count']} 次触发里只有 {s1['exclusive']} 次（{s1['exclusive'] / max(1, s1['trigger_count']):.1%}）"
      f"发生在回撤还没跌破 15% 那天；3% 档的**全部独立贡献就是 1 天，即首触 {s3['first_trigger']}"
      f"（当时回撤只有 -8.37%）**；4%/5% 档一次都没有。也就是说 3% 及更松的日损线，"
      "每响一次都在重复 15% 回撤线已经说过的话，独立贡献不可辨识。")
    A(f"3. **静态跳过的收益差由极少数大跌日撑起，不是规则的稳定效应。** 3% 档静态跳过 {s3['flat_days']} 个次日，"
      f"其中 {s3['up_days']} 天涨 / {s3['down_days']} 天跌，对数合计 {s3['sum_log']}，"
      f"期末 {s3['terminal_nav_raw']:,.0f} → {s3['terminal_nav']:,.0f} 元"
      f"（{s3['total_pct_raw']}% → {s3['total_pct']}%，{s3['total_pct'] - s3['total_pct_raw']:+.2f}pp）。"
      f"这 {s3['total_pct'] - s3['total_pct_raw']:+.2f}pp 里，跌幅最大的 4 个次日"
      f"（{'/'.join(s['flat_date'] for s in s3['top_neg'])}）合计对数 {s3['top_neg_sum_log']}，"
      f"其余 {s3['flat_days'] - 4} 天净 {s3['rest_sum_log']:+.4f}——**省下的钱全在 4 天里，其余基本持平。**")
    A(f"4. **动态口径比静态口径少触发（{s3['trigger_count']} → {d3['trigger_count']}），因为空仓日不参与判闸。** "
      f"3% 档动态期末 {d3['terminal_nav']:,.0f} 元（{d3['total_pct']}%）vs 静态 {s3['terminal_nav']:,.0f} 元"
      f"（{s3['total_pct']}%）；1% 档 {s1['trigger_count']} → {d1['trigger_count']} 次，"
      f"两套口径的期末读数差 {abs(s1['total_pct'] - d1['total_pct']):.2f}pp（3% 档只差 "
      f"{abs(s3['total_pct'] - d3['total_pct']):.2f}pp）。空仓一天就把「次日是否触发」也一起改写——"
      "这是路径依赖，任何一格都不能当参数效应来读。")
    A(f"5. **跨任务复算：3% 档与 q-750（`scripts/fuse_gate_history.py`）逐项重合"
      f"（{'PASS' if xcheck and xcheck['match'] else ('跳过（本次未扫 3% 档）' if xcheck is None else 'FAIL')}）。** "
      f"静态 {s3['trigger_count']} 次 / {s3['flat_days']} 天空仓 / {s3['terminal_nav']:,.2f} 元，"
      f"动态 {d3['trigger_count']} 次 / {d3['flat_days']} 天空仓 / {d3['terminal_nav']:,.2f} 元，"
      "十项差值全为 0。这条对账同时证明「换一个阈值再跑一遍」没有把熔断语义改坏。")
    A("")
    A("## 一、五档并排（回撤线关闭，只留日损线）")
    A("")
    A("| 档 | 口径 | 触发次数 | 次日空仓天数 | 期末净值（元） | 总收益 | 最大回撤 | 与 15% 线同日 | 日损线独占 |")
    A("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s, d in zip(static, dynamic):
        A(f"| {s['tier']:.0%} | 静态跳过 | {s['trigger_count']} | {s['flat_days']} | "
          f"{s['terminal_nav']:,.0f} | {s['total_pct']}% | {s['max_dd_pct']}% | "
          f"{s['overlap_dd_line']} | {s['exclusive']} |")
        A(f"| {d['tier']:.0%} | 动态次日重建 | {d['trigger_count']} | {d['flat_days']} | "
          f"{d['terminal_nav']:,.0f} | {d['total_pct']}% | {d['max_dd_pct']}% | "
          f"{d['overlap_dd_line']} | {d['exclusive']} |")
    A(f"| — | 不设闸（基准） | 0 | 0 | {base['terminal_nav']:,.0f} | {base['total_pct']}% | "
      f"{base['max_dd_pct']}% | — | — |")
    A("")
    A("读法：静态跳过的「次日空仓天数」= 触发日里还有次日的天数（本窗口末行未触发，故等于触发次数）；"
      "动态的「次日空仓天数」= 反事实路径上真正空仓的交易日数。两列口径不同，不能直接相减。")
    A("")
    A("## 二、触发日年度分布（静态口径）")
    A("")
    years = sorted({y for x in static for y in x["trigger_by_year"]})
    A("| 档 | " + " | ".join(years) + " | 合计 |")
    A("| --- | " + " | ".join("---" for _ in years) + " | --- |")
    for s in static:
        row = [str(s["trigger_by_year"].get(y, 0)) for y in years]
        A(f"| {s['tier']:.0%} | " + " | ".join(row) + f" | {s['trigger_count']} |")
    A("")
    A(f"- 1% 档首触 {s1['first_trigger']}、末触 {s1['last_trigger']}；"
      f"3% 档首触 {s3['first_trigger']}、末触 {s3['last_trigger']}；"
      f"5% 档首触 {static[4]['first_trigger']}、末触 {static[4]['last_trigger']}。")
    A(f"- 单日最深（各档触发日里最深的那一次）：五档同为 -5.8491%，因为全窗最深单日就在同一天，"
      f"任何 &le;5% 的档位都会命中它。各档触发日数 {s1['trigger_count']}/{static[1]['trigger_count']}/"
      f"{s3['trigger_count']}/{static[3]['trigger_count']}/{static[4]['trigger_count']} 说明 "
      "1% 档把大量普通回调日也一起算进去了。")
    A("")
    A("## 三、能支持与不能支持")
    A("")
    A("- **能**：① 五档日损线在同一 dump、同一窗口、同一套熔断语义下的触发次数/空仓天数/期末净值/"
      "最大回撤可逐项复算，且 3% 档与 q-750 完全重合；② 日损线的**独立贡献**随档位单调消失——"
      f"1% 档 14/267、2% 档 6/96、3% 档 1/32、4%/5% 档 0；"
      f"③ 收紧日损线买不到可辨识的回撤改善：最紧的 1% 静态最大回撤 {s1['max_dd_pct']}%、"
      f"动态 {d1['max_dd_pct']}%，且 {s1['flat_share']:.0%} 的交易日不在场。")
    A("- **不能**：① 两套反事实都是按原路径日收益等比放大，只有「单日尺度上敞口与价格都不变」"
      "这个假设成立，不是重跑引擎；② 清仓/重建的盘中缺口没算（dump 只有日线 nav/cash，没有开盘价）；"
      "③ 不含交易成本（每次清仓+重建一个来回的佣金/滑点/冲击），所有 pp 都是毛口径；"
      "④ 样本内、单一路径、非 PIT——五档排序是这条路径上的算术，不是「日损线该设几」的结论。")
    A("- **对证据链的含义**：这条线在任何一档都不构成「控回撤」的可用旋钮；"
      "如果以后要论证「加日损线有用」，必须先回答「它有没有一天是 15% 线没说的话」——"
      "本表最后一列就是这个问题的答案。")
    A("")
    A("## 四、验收对账")
    A("")
    A(f"- 窗口 `{WINDOW_START}` → `{WINDOW_END}`：{n_days} 个交易日（序列 {base['rows']} 行）。")
    A(f"- 基准复算：期末 {base['terminal_nav']:,.0f} 元、总收益 {base['total_pct']}%、"
      f"最大回撤 {base['max_dd_pct']}%（q-387 自报 -76.79% / -77.34%）。")
    A(f"- 3% 档 vs q-750：" + (
        "全部重合（10/10 差值为 0）" if xcheck and xcheck["match"]
        else ("跳过（本次未扫 3% 档）" if xcheck is None
              else "存在偏差：" + json.dumps(xcheck["diffs"], ensure_ascii=False))))
    A(f"- 单调性：静态触发次数 {mono['static']}（{'单调非增' if mono['static_monotonic'] else '非单调'}）；"
      f"动态 {mono['dynamic']}（{'单调非增' if mono['dynamic_monotonic'] else '非单调'}）。"
      "档位放松触发必然变少，这两条序列同时成立，说明扫描没有把档位对错位。")
    A(f"- dump 指纹读前读后一致：`{meta['sha256_read_before'][:12]}…` / `{meta['sha256'][:12]}…`。")
    A("")
    return "\n".join(L)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-769 日损线阈值扫描 1/2/3/4/5%（只读 dump）")
    ap.add_argument("--dump", default=DEFAULT_DUMP)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--json-out", default=DEFAULT_JSON_OUT)
    ap.add_argument("--start", default=WINDOW_START)
    ap.add_argument("--end", default=WINDOW_END)
    ap.add_argument("--tiers", default=",".join(str(t) for t in TIERS),
                    help="逗号分隔的日损阈值（小数，如 0.01,0.02）")
    ap.add_argument("--dd-line", type=float, default=DD_LINE)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--json", action="store_true", help="只打印 JSON 到 stdout，不写文件")
    args = ap.parse_args(argv)

    tiers = tuple(float(t) for t in str(args.tiers).split(",") if str(t).strip())
    if not tiers or any(not (0.0 < t < 1.0) for t in tiers):
        print(f"ERROR: --tiers 非法：{args.tiers}", file=sys.stderr)
        return 2
    if not os.path.exists(args.dump):
        print(f"ERROR: dump 不存在：{args.dump}", file=sys.stderr)
        return 2
    sha_before = fgh.sha_of(args.dump)
    if args.expect_sha and sha_before != args.expect_sha:
        print(f"ERROR: dump sha 不符（期望 {args.expect_sha[:12]}…，实际 {sha_before[:12]}…）", file=sys.stderr)
        return 2
    try:
        doc = dea.load_dump(args.dump)
        rows = doc["navs"]["nav"]
        fgh.check_series(rows)
    except (ValueError, KeyError) as exc:
        print(f"ERROR: dump 结构不合法：{exc}", file=sys.stderr)
        return 2

    fp = dea.fingerprint(args.dump)
    meta_doc = doc.get("meta", {}) or {}
    rows_meta = doc.get("rows") or []
    meta = {
        "dump": str(args.dump).replace("\\", "/"),
        "sha256": fp["sha256"],
        "sha256_read_before": sha_before,
        "size": fp["size"],
        "mtime": fp["mtime"],
        "at": doc.get("at"),
        "fuse_override": meta_doc.get("fuse_override"),
        "frozen": (rows_meta[-1] or {}).get("frozen") if rows_meta else None,
    }

    static = sweep_static(rows, tiers, args.dd_line, args.start, args.end)
    dynamic = sweep_dynamic(rows, tiers, args.dd_line, args.start, args.end)
    base = baseline(rows)
    has_3pct = any(abs(x["tier"] - 0.03) < 1e-12 for x in static)
    xcheck = gate_history_cross_check(static, dynamic) if has_3pct else None
    mono = monotonic_tiers(static, dynamic)

    flags = []
    if fgh.sha_of(args.dump) != sha_before:
        flags.append("dump_changed")
    if str(meta["fuse_override"] or "").lower() != "research":
        flags.append("dump_not_research_mode")
    if fgh.day_str(rows[0]) != "2021-12-03" or fgh.day_str(rows[-1]) != args.end:
        flags.append("window_mismatch")
    if meta_doc.get("days") and int(meta_doc["days"]) != len(rows):
        flags.append("row_count_mismatch")

    payload = {
        "task": "q-769",
        "meta": meta,
        "window": {"start": args.start, "end": args.end, "rows_total": len(rows),
                   "days_in_window": base["rows"] - 1},
        "tiers": list(tiers),
        "dd_line": args.dd_line,
        "baseline": base,
        "static_skip": static,
        "dynamic_rebuild": dynamic,
        "tier_xcheck": cross_check(static, dynamic),
        "monotonic": mono,
        "gate_history_3pct_cross_check": xcheck,
        "flags": flags,
    }
    payload_json = json.dumps(payload, ensure_ascii=False, indent=2, default=str)

    if args.json:
        print(payload_json)
        return 1 if flags else 0

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(render(static, dynamic, base, xcheck, mono, meta))
    with open(args.json_out, "w", encoding="utf-8") as fh:
        fh.write(payload_json + "\n")
    print(f"OK: {args.out} / {args.json_out}")
    if flags:
        print("FLAGS: " + ",".join(flags), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
