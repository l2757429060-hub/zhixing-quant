"""换手归因：年换手 33.4 里，打分漂移、池子进出、权重漂移复位各占多少。

为什么需要：GOAL 的唯一确定杠杆是"降换手"（成本安全边际只剩几个 bp），
但"降换手"必须知道换手从哪来。如果大头是"打分漂移"（同一批票里排名换了），
那是因子信号在抖动，降频或加持有期约束才对症；
如果大头是"权重漂移复位"（价格涨跌把等权拉歪，月末调回来），那跟 alpha 无关，
把再平衡做成带宽触发就能省掉；
如果是"池子进出"（新股/停牌/数据缺失把票挤进挤出），那要修的是数据与股票池口径。

口径与 `scripts/alpha_power.py` 完全对齐：同一面板、top30 等权、月度再平衡、
买入持有（权重随价格漂移）、单位成本 0.0016。本脚本只把每次调仓的
`Σ|Δw|` 拆成四类，总和对账到 `alpha_power.turnover_sum`（tests/test_turnover_attr.py 守）。

用法::

    .venv\\Scripts\\python.exe scripts\\turnover_attr.py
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

from scripts import combo_cohort as cc  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

BUCKETS = ("initial", "score", "universe", "drift")
BUCKET_LABELS = {
    "initial": "首次建仓",
    "score": "打分漂移（同池内排名进出前 30）",
    "universe": "池子进出（当日不在候选集：新股/停牌/缺数据）",
    "drift": "权重漂移复位（价格涨跌把等权拉歪后调回）",
}
DEFAULT_MD = PROJECT_ROOT / "reports" / "turnover_attr_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "turnover_attr_2026.json"
UNIT_COST = 0.0016


def _pivot(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[pd.Timestamp, list[tuple[str, float]]]]:
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0).sort_index()
    ranking = {d: list(zip(sub["code"], sub["factor"]))
               for d, sub in frame.groupby("date")}
    return close, ranking


def decompose(panel: pd.DataFrame, top_n: int = ov.TOP_N,
              unit_cost: float = UNIT_COST) -> list[dict[str, Any]]:
    """逐次调仓记账：每次只记四个桶的 ``Σ|Δw|`` 与调仓日。

    权重机制与 ``combo_cohort.buyhold_nav`` 一致（漂移 + 月度调回等权 + 先扣成本再算权重），
    所以各桶之和应等于 ``buyhold_nav(turns_out=...)`` 的换手序列之和。
    """
    close, ranking = _pivot(panel)
    dates = list(close.index)
    cols = list(close.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    price = close.to_numpy(dtype=float)
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]

    vals = np.zeros(len(cols))
    held: list[str] = []
    prev_cands: set[str] = set()
    records: list[dict[str, Any]] = []

    for i, d in enumerate(dates):
        if i > 0 and held:
            for c in held:
                j = cidx[c]
                p0, p1 = price[i - 1, j], price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        cands = {c for c, _ in (ranking.get(d) or [])
                 if c in cidx and np.isfinite(price[i, cidx[c]])}
        rebalance_day = (i == 0) or (month_idx[i] != month_idx[i - 1])
        if not rebalance_day:
            continue
        picks = [c for c, _ in sorted(ranking.get(d) or [], key=lambda t: -t[1])[:top_n] if c in cands]
        if not picks and not held:
            prev_cands = cands
            continue
        buckets = {k: 0.0 for k in BUCKETS}
        turn = 0.0
        turn_frac = 0.0
        if picks and total > 0:
            target = total / len(picks)
            new_vals = np.zeros(len(cols))
            for c in picks:
                new_vals[cidx[c]] = target
            for c in set(held) | set(picks):
                delta = abs(new_vals[cidx[c]] - vals[cidx[c]])
                if delta <= 0:
                    continue
                turn += delta
                if not held:
                    buckets["initial"] += delta
                elif c in held and c in picks:
                    buckets["drift"] += delta
                elif c not in held and c in picks:
                    buckets["universe" if c not in prev_cands else "score"] += delta
                else:  # 持有但掉出前 30
                    buckets["universe" if c not in cands else "score"] += delta
            # 统一折算成「占组合市值的比例」，与 buyhold_nav 的 turns_out 同口径
            turn_frac = turn / total
            buckets = {k: v / total for k, v in buckets.items()}
            if turn_frac > 0:
                total *= (1.0 - unit_cost * turn_frac)
                new_vals *= total / target
            vals = new_vals
            held = picks
        records.append({"date": d.date().isoformat(), "turn": round(turn_frac, 6),
                        "buckets": {k: round(v, 6) for k, v in buckets.items()}})
        prev_cands = cands
    return records


def summarize(records: Sequence[dict[str, Any]], years: float | None = None) -> dict[str, Any]:
    """按桶汇总：累计、折年（分母优先用面板窗口长度，否则退回调仓日跨度）。"""
    totals = {k: float(sum(r["buckets"][k] for r in records)) for k in BUCKETS}
    turn_sum = float(sum(r["turn"] for r in records))
    n = len(records)
    if years is None and n >= 2:
        d0 = pd.Timestamp(records[0]["date"])
        d1 = pd.Timestamp(records[-1]["date"])
        years = max((d1 - d0).days / 365.25, 1e-9)
    per_year = {k: (round(v / years, 4) if years else None) for k, v in totals.items()}
    by_year: dict[str, dict[str, float]] = {}
    for r in records:
        y = r["date"][:4]
        row = by_year.setdefault(y, {k: 0.0 for k in BUCKETS})
        for k in BUCKETS:
            row[k] += r["buckets"][k]
    return {
        "n_rebalances": n,
        "years": round(years, 3) if years else None,
        "turn_sum": round(turn_sum, 4),
        "totals": {k: round(v, 4) for k, v in totals.items()},
        "per_year": per_year,
        "share": {k: (round(v / turn_sum, 4) if turn_sum > 0 else None) for k, v in totals.items()},
        "by_year": {y: {k: round(v, 3) for k, v in row.items()} for y, row in sorted(by_year.items())},
        "check_buckets_sum_to_turn": abs(sum(totals.values()) - turn_sum) < 1e-6,
    }


def _pct(value: Any, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _num(value: Any, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def render(payload: dict[str, Any]) -> str:
    meta, s = payload["meta"], payload["summary"]
    shares = s["share"]
    lines = [
        "# 换手归因：这些换手都是谁在动（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/turnover_attr.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜{s['n_rebalances']} 次调仓｜top {meta['top_n']} 等权、月度再平衡、买入持有",
        "",
        "## 一句话",
        "",
    ]
    biggest = max(BUCKETS, key=lambda k: s["totals"][k])
    lines += [
        f"- 验证段（{_num(s['years'])} 年、{s['n_rebalances']} 次调仓）双边换手合计 **{_num(s['turn_sum'])}**，"
        f"折合约 **{_num(s['per_year'][biggest])}**/年；占比最大的是「{BUCKET_LABELS[biggest]}」。",
        f"- 占比：打分漂移 {_pct(shares.get('score'))}｜池子进出 {_pct(shares.get('universe'))}"
        f"｜权重漂移复位 {_pct(shares.get('drift'))}｜首次建仓 {_pct(shares.get('initial'))}。",
        "",
        "## 分桶明细",
        "",
        "| 来源 | 累计 Σ\\|Δw\\| | 占比 | 折年 |",
        "|---|---|---|---|",
    ]
    for k in BUCKETS:
        lines.append(f"| {BUCKET_LABELS[k]} | {_num(s['totals'][k])} | {_pct(shares.get(k))} "
                     f"| {_num(s['per_year'][k])} |")
    lines.append(f"| **合计** | **{_num(s['turn_sum'])}** | 100.0% | — |")
    lines += [
        "",
        "## 逐年",
        "",
        "| 年份 | 打分漂移 | 池子进出 | 权重漂移复位 | 合计 |",
        "|---|---|---|---|---|",
    ]
    for y, row in s["by_year"].items():
        total = sum(row.values())
        lines.append(f"| {y} | {_num(row['score'])} | {_num(row['universe'])} "
                     f"| {_num(row['drift'])} | {_num(total)} |")
    lines += [
        "",
        "## 结论与下一步",
        "",
    ]
    if shares.get("drift", 0) and shares["drift"] >= 0.3:
        lines.append("- 权重漂移复位占比不低：这部分换手与 alpha 无关，是「等权必须每月拉回」的代价；"
                     "改成带宽触发（偏离超过阈值才调）能直接砍掉一大块，不需要动因子。")
    if shares.get("score", 0) and shares["score"] >= 0.3:
        lines.append("- 打分漂移占比不低：这是信号本身在抖，降频或加「持有期下限／排名缓冲带」才对症；"
                     "单纯提高换手阈值只会把同样的抖动推到下个月。")
    if shares.get("universe", 0) and shares["universe"] >= 0.2:
        lines.append("- 池子进出占比不低：先查数据完整性与停牌/新股口径，"
                     "这部分换手往往不是策略决策，而是数据把票挤进挤出。")
    lines += [
        "- 所有桶都只是「换手从哪来」，不含涨跌方向；是否值得降换手，仍要看 `alpha_power` 的"
        "打平点与 `cost_grid` 的归零边界。",
        "- 口径提醒：本表是样本内/验证段的工程拆解，不是实盘成交记录。",
        "",
        "## 对账",
        "",
        f"- 四桶之和 {_num(sum(s['totals'].values()))} vs 调仓记录之和 {_num(s['turn_sum'])}："
        f"{'一致' if s['check_buckets_sum_to_turn'] else '**不一致，需排查**'}。",
    ]
    if meta.get("alpha_power_check"):
        ap = meta["alpha_power_check"]
        lines.append(f"- 与 `alpha_power` 的 turnover_sum {ap.get('turnover_sum')} 对比："
                     f"差 {_num((s['turn_sum'] - float(ap['turnover_sum'])) if ap.get('turnover_sum') else None)}。")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="换手归因")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload_in = json.loads(Path(args.results).read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    if not items:
        print("没有通过 OOS 的因子", flush=True)
        return 1
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    print(f"面板 {len(panel)} 行 / {panel['code'].nunique()} 只 / {len(items)} 个因子", flush=True)

    records = decompose(panel, top_n=args.top_n)
    # 折年分母用面板整段窗口（最后一次调仓到数据末端还有一个月，不能漏掉）
    span = (panel["date"].max() - panel["date"].min()).days
    summary = summarize(records, years=max(span / 365.25, 1e-9))

    # 与 buyhold_nav 的换手序列对账（同一权重机制，只是不分类）
    turns: list[float] = []
    cc.buyhold_nav(panel, top_n=args.top_n, unit_cost=UNIT_COST, mode="buyhold", turns_out=turns)
    diff = round(summary["turn_sum"] - float(sum(turns)), 6)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/turnover_attr.py",
            "window": [ov.OOS_START, ov.OOS_END],
            "top_n": args.top_n,
            "n_factors": len(items),
            "unit_cost": UNIT_COST,
            "buyhold_nav_turn_sum": round(float(sum(turns)), 4),
            "turn_sum_diff": diff,
        },
        "summary": summary,
        "records": records,
    }
    try:
        alpha = json.loads((PROJECT_ROOT / "reports" / "alpha_power_2026.json").read_text(encoding="utf-8"))
        payload["meta"]["alpha_power_check"] = {"turnover_sum": (alpha.get("cost") or {}).get("turnover_sum")}
    except (OSError, ValueError):
        payload["meta"]["alpha_power_check"] = {"turnover_sum": None}

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"换手合计 {summary['turn_sum']}（buyhold_nav {payload['meta']['buyhold_nav_turn_sum']}，"
          f"差 {diff}）｜占比 {summary['share']}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
