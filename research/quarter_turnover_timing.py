"""季度调仓的 10.42 双边换手到底在什么时候发生（q-167）。

为什么需要这一份：GOAL §6 与 `topn_cost_grid_2026.md` 已证明「换手在源头压不动」、
季度降频只省 7% 左右的总量，但那几张表都只算**总量**，没回答一个更实际的问题：
这 10.42 是摊在很多天里，还是全部压在季末/季初的少数几天？
如果全压在一两天，线性成本口径（每单位换手 × bp）会把它当成和月度一样便宜，
而真实执行里单日 70%~110% 持仓的换手会直接撞冲击成本与容量上限——那「季度降频」
就不是成本安全边际，只是把同一笔钱换到更差的时点去付。

口径（全部复用既有实现，不另造一套）：
- 净值与换手：``scripts.hold_band.nav_with_band(period=1|3, turns_out=..., entries_out=...)``，
  top 30 等权、买入持有；``turns`` 是**逐日**序列（非调仓日为 0），所以可以按日定位；
- 窗口与面板：``research.quarterly_window_2024.build_window``（参照窗 2025-07~2026-12、
  独立窗 2024-07~2025-06），两窗同跑；
- 对账：参照窗 period=3 的 Σ|Δw| 必须等于 ``reports/quarterly_window_2024.json`` 的
  10.4273、period=1 等于 33.4192；独立窗 6.4955 / 21.1192（容差 1e-4，按落盘 4 位小数）；
- 「距上季末」按**交易日**数算：调仓日是季初第一个交易日时该值为 1；
  首根日线建仓没有「上一季」，单独标「建仓」，不算进季末口径。

样本内拆解，不是收益预测，不碰 ``strategy/``；``promotion_allowed=false``。

用法::

    .venv\\Scripts\\python.exe research/quarter_turnover_timing.py
    .venv\\Scripts\\python.exe research/quarter_turnover_timing.py --md-out reports/tmp.md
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

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarter_turnover_timing_2026.md"

# 与 quarterly_window_2024.json 落盘逐位对账（该 json 只保留 4 位小数）
EXPECTED = {
    "reference": {"period_1": 33.4192, "period_3": 10.4273},
    "under_test": {"period_1": 21.1192, "period_3": 6.4955},
}
TURN_TOL = 1e-4
CONCENTRATION_FLAG = 0.40   # 单日占全窗超过这条线就要在报告里明说
NEAR_QUARTER_END = 5        # 「季末几日」按 ±5 个交易日内发生来判


def quarter_label(d: pd.Timestamp) -> str:
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def quarter_of(d: pd.Timestamp) -> tuple[int, int]:
    return d.year, (d.month - 1) // 3 + 1


def scheduled_indices(dates: Sequence[pd.Timestamp], period: int) -> list[int]:
    """与 ``nav_with_band`` 完全同一套调仓日判定（含首根日线建仓）。"""
    step = max(1, int(period))
    first = dates[0]
    month_idx = [(d.year - first.year) * 12 + (d.month - first.month) for d in dates]
    out: list[int] = []
    for i, _ in enumerate(dates):
        if i == 0:
            out.append(i)
            continue
        if month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0):
            out.append(i)
    return out


def prev_quarter_last_index(dates: Sequence[pd.Timestamp], i: int) -> int | None:
    """调仓日之前、上一个自然季度里最后一个交易日的位置（找不到就是 None）。"""
    y, q = quarter_of(dates[i])
    q -= 1
    if q == 0:
        y, q = y - 1, 4
    for j in range(i - 1, -1, -1):
        if quarter_of(dates[j]) == (y, q):
            return j
    return None


def decompose(dates: Sequence[pd.Timestamp], turns: Sequence[float], period: int,
              top_n: int, entries: Sequence[list[str]] | None = None) -> list[dict[str, Any]]:
    """逐调仓日拆开：换手、占全窗比、距上季末几个交易日、留任票数。

    ``entries`` 是 ``nav_with_band`` 的 ``entries_out``：**每个调仓日**一条持仓快照，
    与 ``scheduled_indices`` 一一对应。
    """
    idxs = scheduled_indices(dates, period)
    if entries is not None and len(entries) != len(idxs):
        raise ValueError(f"entries {len(entries)} 条与调仓日 {len(idxs)} 个对不上")
    total = float(sum(turns))
    rows: list[dict[str, Any]] = []
    prev_hold: list[str] = []
    for k, i in enumerate(idxs):
        hold = list(entries[k]) if entries is not None else []
        kept = len(set(prev_hold) & set(hold)) if prev_hold and hold else 0
        turn = float(turns[i])
        gap = None if i == 0 else prev_quarter_last_index(dates, i)
        rows.append({
            "trading_index": i,
            "date": str(dates[i].date()),
            "quarter": quarter_label(dates[i]),
            "first_trading_day_of_month": dates[i].day <= 7,
            "days_since_quarter_end": (None if i == 0 or gap is None else i - gap),
            "build": i == 0,
            "turnover": round(turn, 6),
            "share": (turn / total) if total > 0 else 0.0,
            "held": len(hold),
            "kept": kept,
            "replaced_implied": (turn * top_n / 2.0) if top_n else 0.0,
        })
        prev_hold = hold or prev_hold
    cum = 0.0
    for r in rows:
        cum += r["share"]
        r["cum_share"] = cum
    return rows


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """峰值集中度：最大单日占比、攒到 50%/80%/90% 各用几个调仓日、季末 ±5 日内占比。"""
    if not rows:
        return {"n_days": 0, "total": 0.0}
    total = float(sum(r["turnover"] for r in rows))
    top = max(rows, key=lambda r: r["turnover"])
    # 攒到阈值用的是「按换手从大到小」的天数：回答「最少几天就能解释掉大半换手」
    ordered = sorted(rows, key=lambda r: r["turnover"], reverse=True)
    reach: dict[str, int | None] = {}
    for level in (0.5, 0.8, 0.9):
        acc, need = 0.0, None
        for k, r in enumerate(ordered, start=1):
            acc += r["share"]
            if acc >= level:
                need = k
                break
        reach[f"{int(level * 100)}"] = need
    near = [r for r in rows if not r["build"] and r["days_since_quarter_end"] is not None
            and r["days_since_quarter_end"] <= NEAR_QUARTER_END]
    build = [r for r in rows if r["build"]]
    traded = [r for r in rows if r["turnover"] > 0]
    rebalances = [r for r in traded if not r["build"]]
    return {
        "n_days": len(rows),
        "n_traded": len(traded),
        "total": round(total, 6),
        "mean_traded_turnover": (total / len(traded)) if traded else 0.0,
        # 建仓日那 1.0 是「从空仓到满仓」，不能混进「每次调仓换掉多少」的口径
        "mean_rebalance_turnover": (float(np.mean([r["turnover"] for r in rebalances]))
                                    if rebalances else 0.0),
        "rebalance_range": ([round(min(r["turnover"] for r in rebalances), 4),
                             round(max(r["turnover"] for r in rebalances), 4)]
                            if rebalances else [0.0, 0.0]),
        "max_date": top["date"],
        "max_turnover": round(top["turnover"], 6),
        "max_share": top["share"],
        "max_over_flag": bool(top["share"] > CONCENTRATION_FLAG),
        "max_one_way_nav_pct": top["turnover"] / 2.0 * 100.0,
        "days_to_cover": reach,
        "near_quarter_end_share": float(sum(r["share"] for r in near)),
        "near_quarter_end_days": len(near),
        "build_share": float(sum(r["share"] for r in build)),
        "median_turnover": float(np.median([r["turnover"] for r in rows])) if rows else 0.0,
    }


def run_amplitude(mkt: "hb.Market", top_n: int, period: int) -> dict[str, Any]:
    """一遍 0 成本净值：换手与成本无关，所以只跑一档，拿逐日 turns + 调仓日持仓。"""
    turns: list[float] = []
    entries: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period,
                     turns_out=turns, entries_out=entries)
    rows = decompose(mkt.dates, turns, period, top_n, entries)
    return {"rows": rows, "summary": summarize(rows)}


def reconcile(window: str, period: int, got: float) -> dict[str, Any]:
    exp = EXPECTED[window][f"period_{period}"]
    diff = abs(got - exp)
    return {"window": window, "period": period, "got": round(got, 6),
            "expected": exp, "diff": round(diff, 8), "ok": bool(diff < TURN_TOL)}


def _pct(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.{digits}f}%"


def conclude(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    bad = [c for c in payload["control"] if not c["ok"]]
    if bad:
        names = "、".join(f"{c['window']} p={c['period']}" for c in bad)
        out.append(f"**对照组未通过（{names}）**：换手与 quarterly_window_2024 落盘对不上，"
                   "本表的时点结论作废，先回查 hold_band 口径。")
        return out
    for tag, name in (("reference", "参照窗 2025-07~2026-12"), ("under_test", "独立窗 2024-07~2025-06")):
        q = payload["windows"][tag]["period_3"]["summary"]
        m = payload["windows"][tag]["period_1"]["summary"]
        flag = (f"**最大单日占比 {_pct(q['max_share'])} > 40% 阈值**" if q["max_over_flag"]
                else f"最大单日占比 {_pct(q['max_share'])}（未越 40% 线）")
        out.append(
            f"{name}：季度 {q['n_days']} 个调仓日、合计双边换手 {q['total']:.2f}，"
            f"每次调仓 {q['mean_rebalance_turnover']:.2f}"
            f"（区间 {q['rebalance_range'][0]:.2f}~{q['rebalance_range'][1]:.2f}，"
            f"单边≈{q['mean_rebalance_turnover'] / 2 * 100:.0f}% 持仓）；{flag}，"
            f"最大单日落在 {q['max_date']}（双边 {q['max_turnover']:.2f}，"
            f"单边≈{q['max_one_way_nav_pct']:.0f}% 持仓）。"
            f"非建仓换手的 {_pct(q['near_quarter_end_share'])} 落在季末后 "
            f"{NEAR_QUARTER_END} 个交易日内（首日建仓另占 {_pct(q['build_share'])}），"
            f"按大到小 {q['days_to_cover']['50']} 个调仓日就解释掉 50%。")
        out.append(
            f"月度对照：{m['n_days']} 次调仓、合计 {m['total']:.2f}，每次 "
            f"{m['mean_rebalance_turnover']:.2f}（与季度同一量级），"
            f"最大单日占比只有 {_pct(m['max_share'])}——差别只在**次数**，不在单次规模。")
    ref_q = payload["windows"]["reference"]["period_3"]["summary"]
    und_q = payload["windows"]["under_test"]["period_3"]["summary"]
    both = ref_q.get("max_over_flag") and und_q.get("max_over_flag")
    one = bool(ref_q.get("max_over_flag")) != bool(und_q.get("max_over_flag"))
    if both:
        head = ("两窗都越过 40% 的集中线，所以「10.42 是摊开的」不成立，它是**堆在少数几天**。"
                "降频省的是**总量**，不是**峰值**：线性成本口径对此不敏感，但单次九成持仓的换手"
                "在冲击成本与容量口径下会显著更贵，季度降频不能算成本安全边际。")
    elif one:
        head = (f"只有一个窗口越过 40% 集中线（参照 {_pct(ref_q['max_share'])} / "
                f"独立 {_pct(und_q['max_share'])}），两窗不一致，只能当单窗现象、不许外推；"
                "但两窗的「换手全部落在季末后第一个交易日」是同一机制，这一点可以先记录下来。")
    else:
        head = (
            "单日占全窗的比例没有越 40% 线，但那不是「不集中」——分母里季度末有 "
            f"{ref_q['n_days']} 个（独立窗 {und_q['n_days']} 个），任何季度方案的单日占比都会被这个分母摊薄。"
            "换手在**时间**上是 100% 集中的：每个调仓日都是季末后的第一个交易日，"
            f"一次换掉约九成持仓（每次调仓双边 {und_q['mean_rebalance_turnover']:.2f}~"
            f"{ref_q['mean_rebalance_turnover']:.2f}，即单边 "
            f"{min(und_q['mean_rebalance_turnover'], ref_q['mean_rebalance_turnover']) / 2 * 100:.0f}%~"
            f"{max(und_q['mean_rebalance_turnover'], ref_q['mean_rebalance_turnover']) / 2 * 100:.0f}% 持仓；"
            f"最大单日 {max(und_q['max_turnover'], ref_q['max_turnover']):.2f} 即单边 "
            f"{max(und_q['max_one_way_nav_pct'], ref_q['max_one_way_nav_pct']):.0f}%）。"
            "所以「季度降频」省的是**次数**（月度 "
            f"{payload['windows']['reference']['period_1']['summary']['n_days']} 次 → 季度 "
            f"{ref_q['n_days']} 次），**单次规模一点没降**；线性成本口径（每单位换手 × bp）对此不敏感，"
            "但冲击/容量口径按事件规模算，季度反而把同样的一次冲击堆到流动性最紧的季初。")
    out.append(f"**判读**：{head}")
    out.append(
        "**这条能改什么**：以后评估任何降频/缓冲带/权重方案，除了 Σ|Δw| 总量，"
        "还必须报**每次调仓的双边换手**（= 单边占持仓比）与**最大单日占比**——"
        "只看总量会把「次数变少、单次一样大」误读成「更省成本」；"
        "容量与冲击敏感性也只能按事件规模算，不能按年化总量摊。"
        "样本内拆解，`promotion_allowed=false`，不是收益预测。")
    return out


def _day_row(r: dict[str, Any]) -> str:
    gap = "建仓" if r["build"] else ("—" if r["days_since_quarter_end"] is None
                                     else str(r["days_since_quarter_end"]))
    return (f"| {r['date']} | {r['quarter']} | {gap} | {r['turnover']:.4f} | "
            f"{_pct(r['share'], 2)} | {_pct(r['cum_share'], 2)} | "
            f"{r['turnover'] / 2 * 100:.1f}% | {r['held']} | {r['kept']} |")


TABLE_HEAD = [
    "| 调仓日 | 季度 | 距上季末(交易日) | 双边换手 Σ\\|Δw\\| | 占全窗 | 累计 | 单边≈持仓% | 持仓数 | 留任 |",
    "|---|---|---|---|---|---|---|---|---|",
]


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    w = payload["windows"]
    lines = [
        "# 季度调仓的换手时点分解（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarter_turnover_timing.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"参与因子 {meta['n_factors']} 个（oos_ledger verdict.passed 的 promoted 因子）",
        "> 样本内拆解；`promotion_allowed=false`，不是收益预测，不碰 `strategy/`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 对账（必须与 `quarterly_window_2024.json` 落盘逐位对上）",
        "",
        "| 窗口 | 频率 | 本脚本 Σ\\|Δw\\| | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for c in payload["control"]:
        lines.append(f"| {c['window']} | {c['period']} 个月 | {c['got']:.4f} | "
                     f"{c['expected']:.4f} | {c['diff']:.8f} | "
                     f"{'通过' if c['ok'] else '**未通过**'} |")
    lines += [
        "",
        f"容差 {TURN_TOL}（落盘只有 4 位小数）。任一格不通过，下面的时点结论作废。",
        "",
    ]
    for tag, title in (("reference", "参照窗 2025-07-01 ~ 2026-12-04（既有 OOS 验证段）"),
                       ("under_test", "独立窗 2024-07-01 ~ 2025-06-30（样本内）")):
        blk = w[tag]
        s3 = blk["period_3"]["summary"]
        lines += [
            f"## {title}",
            "",
            f"> {blk['n_codes']} 只票参与净值；季度调仓月："
            f"{'、'.join(blk['rebalance_months']) or '—'}",
            "",
            "### 季度（period=3）逐调仓日",
            "",
        ]
        lines += TABLE_HEAD
        lines += [_day_row(r) for r in blk["period_3"]["rows"]]
        lines += [
            "",
            f"合计 {s3['total']:.4f}｜调仓日 {s3['n_days']} 个（其中发生换手 {s3['n_traded']} 个）｜"
            f"最大单日 {s3['max_turnover']:.4f}（{_pct(s3['max_share'])}）｜"
            f"中位单日 {s3['median_turnover']:.4f}｜季末 ±{NEAR_QUARTER_END} 交易日内占 "
            f"{_pct(s3['near_quarter_end_share'])}｜首日建仓占 {_pct(s3['build_share'])}",
            "",
            "### 月度（period=1）峰值对照",
            "",
        ]
        lines += TABLE_HEAD
        lines += [_day_row(r) for r in blk["period_1"]["rows"]]
        s1 = blk["period_1"]["summary"]
        lines += [
            "",
            f"合计 {s1['total']:.4f}｜调仓日 {s1['n_days']} 个｜最大单日 {s1['max_turnover']:.4f}"
            f"（{_pct(s1['max_share'])}）｜季末 ±{NEAR_QUARTER_END} 交易日内占 "
            f"{_pct(s1['near_quarter_end_share'])}",
            "",
        ]
    lines += [
        "## 峰值集中度（「时点」要回答的就是这张表）",
        "",
        "| 窗口 | 频率 | 调仓日 | 合计双边换手 | 最大单日 | 最大单日占比 | 越 40% 线 | "
        "覆盖 50% 需几日 | 覆盖 80% 需几日 | 季末±5 日内占比 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        for period in (1, 3):
            s = w[tag][f"period_{period}"]["summary"]
            lines.append(
                f"| {name} | {period} 个月 | {s['n_days']} | {s['total']:.4f} | "
                f"{s['max_turnover']:.4f} | {_pct(s['max_share'])} | "
                f"{'**是**' if s['max_over_flag'] else '否'} | "
                f"{s['days_to_cover']['50']} | {s['days_to_cover']['80']} | "
                f"{_pct(s['near_quarter_end_share'])} |")
    lines += [
        "",
        f"「季末 ±{NEAR_QUARTER_END} 交易日内」只统计非建仓的调仓日；建仓那天的换手单独算，"
        "不然会把「开局建仓」混进「季末集中」。",
        "「覆盖 50% 需几日」按换手从大到小排序，回答「最少几个调仓日就解释掉一半换手」——"
        "这是集中度的直接度量，比日历分布更少受窗口长度影响。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度调仓换手的时点分解（两窗同跑）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(qw.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    windows: dict[str, Any] = {}
    control: list[dict[str, Any]] = []
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        built = qw.build_window(raw, items, start, end, args.top_n)
        mkt = built["mkt"]
        blk: dict[str, Any] = {
            "window": [start, end],
            "n_codes": built["n_codes"],
            "rebalance_months": qw.rebalance_months(mkt.dates, 3),
        }
        for period in (1, 3):
            blk[f"period_{period}"] = run_amplitude(mkt, args.top_n, period)
            c = reconcile(tag, period, blk[f"period_{period}"]["summary"]["total"])
            control.append(c)
            if not c["ok"]:
                print(f"对账未通过 {tag} p={period}: {c}", flush=True)
            s = blk[f"period_{period}"]["summary"]
            print(f"[{tag}] period={period} 合计 {s['total']:.4f}｜{s['n_days']} 日｜"
                  f"最大单日 {s['max_turnover']:.4f}（{_pct(s['max_share'])}）", flush=True)
        windows[tag] = blk

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarter_turnover_timing.py",
            "top_n": args.top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "concentration_flag": CONCENTRATION_FLAG,
            "sample_label": "in_sample",
            "promotion_allowed": False,
            "limitations": [
                "两窗都是样本内：独立窗 2024-07~2025-06 正是这批因子被挑出来时看过的区间；"
                "参照窗是既有 OOS 验证段，但因子与规则此前已被看过。不是盲测。",
                "股票池是今天的 300 只，没有 PIT 时点池与退市票行情，存在生存者偏差。",
                "换手是日频收盘口径：调仓在当日收盘一笔完成，没有盘中分批，也没有多日执行——"
                "真实执行里「堆在一天」的代价只会更大，不会更小。",
                "成本仍是线性「每单位换手 × bp」，不含冲击、涨跌停买不到、停牌；"
                "本表只量化时点集中度，不重算收益。",
                "季度格子在 17 个月窗口里只有 6 个调仓日、独立窗 4 个，占比分布的稳定性有限。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "control": control,
        "windows": windows,
        "conclusion": [],
    }
    payload["conclusion"] = conclude(payload)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if all(c["ok"] for c in control) else 1


if __name__ == "__main__":
    raise SystemExit(main())
