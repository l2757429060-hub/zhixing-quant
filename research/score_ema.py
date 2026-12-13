"""打分 EMA 平滑：把 3.6 日半衰期的排名抖动抹平后，换手与净超额各变多少（q-163）。

为什么做这个：`score_stability` 证明排名自相关 1 日 0.83、5 日 0.34、10 日 -0.03，
半衰期约 3.6 个交易日；月度调仓跨过约 5.8 个半衰期，所以换手在源头压不动。
缓冲带 / 持有期下限 / 降频 / 分散度都已被实测堵死，剩下唯一没量过的旋钮是
**先对每日合成分做时间序列平滑，再排序选票**——不改排名规则，只改输入的打分。

口径（全部复用既有实现，不另造一套）：
- 合成分：`oos_ledger_2026_results.json` 里 verdict.passed 的因子，窗口内横截面百分位排名后按方向等权；
- 窗口：参照窗 2025-07-01~2026-12-04，独立窗 2024-07-01~2025-06-30（`research.quarterly_window_2024.build_window`）；
- 净值：`scripts.hold_band.nav_with_band`，top 30 等权、月度再平衡、买入持有；
- 基准：`scripts.rebalance_freq.bench_at`，池内等权，按同一成本档位重算；
- 超额：`scripts.hold_band.alpha_of` → `alpha_power.alpha_stats`。

两层守门：
1. span=1 必须与既有落盘逐位一致——参照窗 33.4192 / +3.2696%（`alpha_power_2026.json`），
   独立窗 21.1192 / +23.2549%（`quarterly_window_2024.json`）；容差 1e-6；
2. 两个窗口都要跑；任一窗口锚点对不上就只打印对账失败、不出结论（退出码 1）。

样本内、`promotion_allowed=false`、不碰 `strategy/`。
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
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "score_ema_2026.md"
ALPHA_POWER_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
QUARTERLY_2024_JSON = PROJECT_ROOT / "reports" / "quarterly_window_2024.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

SPANS = (1, 3, 5, 10, 20)
COST = 0.0016
CONTROL_TOL = 1e-6


def smooth_factor(panel: pd.DataFrame, span: int, adjust: bool = False) -> pd.DataFrame:
    """按 code 的时间序列做 EMA（只用当日及以前，无未来函数）。

    span=1 直接返回副本，保证与基线逐位相同（EMA 的 alpha=1 理论上也等于原值，
    但显式短路能排除 pandas 版本差异带来的末位抖动）。
    """
    if span < 1:
        raise ValueError("span 必须 >= 1")
    out = panel.copy()
    if span == 1:
        return out
    out = out.sort_values(["code", "date"], kind="stable")
    out["factor"] = (out.groupby("code", sort=False)["factor"]
                     .transform(lambda s: s.ewm(span=span, adjust=adjust, min_periods=1).mean()))
    return out.sort_index(kind="stable")


def _years(dates: Sequence[pd.Timestamp]) -> float:
    return max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)


def run_spans(win: dict[str, Any], spans: Sequence[int], top_n: int,
              cost: float = COST) -> list[dict[str, Any]]:
    """一个窗口内逐 span 跑净值，返回每档的换手 / 净超额 / t / 打平点。"""
    panel = win["panel"]
    bench16 = rf.bench_at(panel, win["n_codes"], cost * 1e4)
    bench0 = rf.bench_at(panel, win["n_codes"], 0.0)
    rows: list[dict[str, Any]] = []
    for span in spans:
        pan = smooth_factor(panel, span)
        mkt = hb.Market.from_panel(pan)
        turns: list[float] = []
        curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost, turns_out=turns)
        curve0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0)
        s16, _ = hb.alpha_of(curve, bench16, mkt.dates)
        s0, _ = hb.alpha_of(curve0, bench0, mkt.dates)
        turn_sum = float(sum(turns))
        gross = ((s16.get("alpha_annual") or 0.0) + turn_sum * cost)
        metrics = cc.nav_metrics(curve)
        rows.append({
            "span": int(span),
            "turnover_sum": round(turn_sum, 4),
            "turnover_per_year": round(turn_sum / _years(mkt.dates), 3),
            "alpha_gross_0bp": s0.get("alpha_annual"),
            "alpha_annual_16bp": s16.get("alpha_annual"),
            "t_stat_16bp": s16.get("t_stat"),
            "p_two_sided_16bp": s16.get("p_two_sided"),
            "breakeven_bp": (round(gross / turn_sum * 1e4, 1) if turn_sum > 0 else None),
            "max_dd_16bp": metrics.get("max_dd"),
            "n_months": s16.get("n_months"),
            "n_days": len(mkt.dates),
        })
        print(f"span={span:>2} 换手 {row_text(rows[-1])}", flush=True)
    return rows


def row_text(r: dict[str, Any]) -> str:
    return (f"{r['turnover_sum']:.4f}｜16bp {_pct(r['alpha_annual_16bp'])}"
            f"｜t={r['t_stat_16bp']}｜打平 {r['breakeven_bp']}bp")


def _pct(v: Any, digits: int = 2) -> str:
    return f"{v:+.{digits}%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def control(ref: list[dict[str, Any]], under: list[dict[str, Any]]) -> dict[str, Any]:
    """两层对账：参照窗对 alpha_power，独立窗对 quarterly_window_2024。"""
    ap = json.loads(ALPHA_POWER_JSON.read_text(encoding="utf-8"))
    q24 = json.loads(QUARTERLY_2024_JSON.read_text(encoding="utf-8"))
    ref_row = next(r for r in q24["rows"]["reference"] if r["period_months"] == 1)
    under_row = next(r for r in q24["rows"]["under_test"] if r["period_months"] == 1)
    checks = {
        "reference": {
            "turnover_got": ref[0]["turnover_sum"],
            "turnover_expected": ap["cost"]["turnover_sum"],
            "alpha_got": ref[0]["alpha_annual_16bp"],
            "alpha_expected": ap["alpha"]["alpha_annual"],
        },
        "independent": {
            "turnover_got": under[0]["turnover_sum"],
            "turnover_expected": under_row["turnover_sum"],
            "alpha_got": under[0]["alpha_annual_16bp"],
            "alpha_expected": under_row["net_by_cost_bp"]["16"],
        },
    }
    for c in checks.values():
        c["turnover_diff"] = round(abs(float(c["turnover_got"]) - float(c["turnover_expected"])), 8)
        c["alpha_diff"] = round(abs(float(c["alpha_got"]) - float(c["alpha_expected"])), 9)
        c["ok"] = bool(c["turnover_diff"] < CONTROL_TOL and c["alpha_diff"] < CONTROL_TOL)
    return {"checks": checks, "ok": all(c["ok"] for c in checks.values())}


def compare(base: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    return {
        "span": row["span"],
        "d_turnover": round(row["turnover_sum"] - base["turnover_sum"], 4),
        "d_alpha": (round(row["alpha_annual_16bp"] - base["alpha_annual_16bp"], 9)
                    if row["alpha_annual_16bp"] is not None and base["alpha_annual_16bp"] is not None else None),
        "turn_pct": (round((1 - row["turnover_sum"] / base["turnover_sum"]) * 100, 2)
                     if base["turnover_sum"] else None),
    }


def conclusions(ref: list[dict[str, Any]], under: list[dict[str, Any]]) -> list[str]:
    """只用两窗同向的证据下结论；单窗改善只写成观察，不写成结论。"""
    base_ref, base_under = ref[0], under[0]
    out: list[str] = []
    pairs = []
    for r, u in zip(ref[1:], under[1:]):
        cr, cu = compare(base_ref, r), compare(base_under, u)
        pairs.append((r["span"], cr, cu))
    down_both_turn = [p for p in pairs if p[1]["d_turnover"] < 0 and p[2]["d_turnover"] < 0]
    up_both_turn = [p for p in pairs if p[1]["d_turnover"] > 0 and p[2]["d_turnover"] > 0]
    down_both_alpha = [p for p in pairs
                       if p[1]["d_alpha"] is not None and p[2]["d_alpha"] is not None
                       and p[1]["d_alpha"] < 0 and p[2]["d_alpha"] < 0]
    up_both_alpha = [p for p in pairs
                     if p[1]["d_alpha"] is not None and p[2]["d_alpha"] is not None
                     and p[1]["d_alpha"] > 0 and p[2]["d_alpha"] > 0]

    if not down_both_turn:
        out.append(
            "没有任何 span 在两个窗口同时把换手降下来——**平滑不能解决换手**，"
            "月度换手来自月度之间的因子整体漂移，不是日度抖动累积。")
    else:
        out.append(
            "两窗同时降换手的档位："
            + "、".join(f"span={p[0]} 分别降 {p[1]['turn_pct']:.1f}%/{p[2]['turn_pct']:.1f}%"
                        for p in down_both_turn) + "。")
    if up_both_turn:
        out.append(
            f"{len(up_both_turn)}/{len(pairs)} 个档位两窗换手同时**上升**："
            + "、".join(f"span={p[0]}（{p[1]['d_turnover']:+.2f} / {p[2]['d_turnover']:+.2f}）"
                        for p in up_both_turn)
            + "——把排名变化摊成持续偏移，反而让月度调仓换得更多。")
    if down_both_alpha:
        out.append(
            "两窗同向："
            + "、".join(f"span={p[0]} 的 16bp 后超额同时下降"
                        f"（参照窗 {_pct(p[1]['d_alpha'])}、独立窗 {_pct(p[2]['d_alpha'])}）"
                        for p in down_both_alpha)
            + "——**换手没降但 alpha 掉了**，平滑不是免费的解。")
    if up_both_alpha:
        out.append(
            "两窗同向改善的档位："
            + "、".join(f"span={p[0]}（换手变化 {p[1]['d_turnover']:+.2f}/{p[2]['d_turnover']:+.2f}，"
                        f"超额变化 {_pct(p[1]['d_alpha'])}/{_pct(p[2]['d_alpha'])}）"
                        for p in up_both_alpha) + "。")
    mixed = [p for p in pairs if p[1]["d_alpha"] is not None and p[2]["d_alpha"] is not None
             and (p[1]["d_alpha"] > 0) != (p[2]["d_alpha"] > 0)]
    if mixed:
        out.append(
            "两窗不同向的档位："
            + "、".join(f"span={p[0]}（超额变化 {_pct(p[1]['d_alpha'])}/{_pct(p[2]['d_alpha'])}）"
                        for p in mixed)
            + "——这些只能记「单窗成立」，不能当结论。")
    if not down_both_alpha and not up_both_alpha and not mixed:
        out.append("各 span 的两窗超额变化符号不一致或为零，平滑没有可判定的收益。")
    out.append("样本内工程拆解；两窗同向也只说明方向，不构成「可盈利」证据，`promotion_allowed=false`。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, ctl = payload["meta"], payload["control"]
    lines = [
        "# 打分 EMA 平滑：把 3.6 日半衰期抹平后，换手与净超额各变多少（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/score_ema.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、月度再平衡、买入持有｜"
        f"成本 16bp｜span ∈ {meta['spans']}",
        "",
        "## 一句话",
        "",
    ]
    for item in payload["conclusion"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## 守门对账（口径错了就不许读下面的表）",
        "",
        "| 窗口 | span=1 双边换手 | 落盘值 | 差 | span=1 16bp 后 | 落盘值 | 差 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in ctl["checks"].items():
        lines.append(
            f"| {name} | {c['turnover_got']:.4f} | {c['turnover_expected']:.4f} | {c['turnover_diff']:.6f} | "
            f"{_pct(c['alpha_got'])} | {_pct(c['alpha_expected'])} | {c['alpha_diff']:.2e} |")
    lines += [
        "",
        f"判定：{'通过' if ctl['ok'] else '**未通过，结论作废**'}（容差 {CONTROL_TOL}）。",
        "",
        "## 参照窗 2025-07-01 ~ 2026-12-04",
        "",
        "| span | 双边换手 | 折年换手 | 毛超额(0成本) | 16bp 后净超额 | t | p | 打平点 bp | 最大回撤 | 月数 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["reference"]:
        lines.append(_row(r))
    lines += [
        "",
        "## 独立窗 2024-07-01 ~ 2025-06-30（样本内，不是 OOS）",
        "",
        "| span | 双边换手 | 折年换手 | 毛超额(0成本) | 16bp 后净超额 | t | p | 打平点 bp | 最大回撤 | 月数 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["under_test"]:
        lines.append(_row(r))
    lines += [
        "",
        "## 与 span=1 的差（同窗口内相减）",
        "",
        "| 窗口 | span | 换手变化 | 换手降幅（负=上升） | 16bp 后超额变化 |",
        "|---|---|---|---|---|",
    ]
    for name, rows in (("参照窗", payload["reference"]), ("独立窗", payload["under_test"])):
        for c in payload["deltas"][name]:
            lines.append(
                f"| {name} | {c['span']} | {c['d_turnover']:+.4f} | "
                f"{c['turn_pct']:.1f}% | {_pct(c['d_alpha'])} |")
    lines += [
        "",
        "## 口径提醒",
        "",
        "- EMA 按 `code` 的时间序列递推（`adjust=False`，`min_periods=1`），只用当日及以前，无未来函数。",
        "- span=1 是对照组：显式短路为原值，与 `alpha_power` / `quarterly_window_2024` 落盘逐位对账。",
        "- 独立窗是因子被挑出来时看过的区间，**样本内**，只能回答「机制在这一段有没有塌」，不能当 OOS。",
        "- 换手是回测调仓记录，超额是相对池内等权的样本内口径，不是实盘成交，也不是收益预测。",
        "- 打平点 = (16bp 后超额 + 换手×16bp) / 换手 × 1 万；与 `hold_band` 同口径。",
        "",
    ]
    return "\n".join(lines)


def _row(r: dict[str, Any]) -> str:
    return (f"| {r['span']} | {r['turnover_sum']:.4f} | {r['turnover_per_year']:.2f} | "
            f"{_pct(r['alpha_gross_0bp'])} | {_pct(r['alpha_annual_16bp'])} | {r['t_stat_16bp']} | "
            f"{r['p_two_sided_16bp']} | {r['breakeven_bp'] if r['breakeven_bp'] is not None else '—'} | "
            f"{_pct(r['max_dd_16bp'])} | {r['n_months']} |")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打分 EMA 平滑的换手-超额权衡")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--spans", default="1,3,5,10,20")
    parser.add_argument("--ref-window", default="2025-07-01,2026-12-04")
    parser.add_argument("--under-window", default="2024-07-01,2025-06-30")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    spans = [int(x) for x in args.spans.split(",") if x.strip()]
    ref_win = tuple(args.ref_window.split(","))
    under_win = tuple(args.under_window.split(","))

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(
        json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    print("构建参照窗……", flush=True)
    ref_data = qw.build_window(raw, items, ref_win[0], ref_win[1], args.top_n)
    ref = run_spans(ref_data, spans, args.top_n)

    print("构建独立窗……", flush=True)
    under_data = qw.build_window(raw, items, under_win[0], under_win[1], args.top_n)
    under = run_spans(under_data, spans, args.top_n)

    ctl = control(ref, under)
    if not ctl["ok"]:
        print("锚点对账未通过，不出结论：",
              json.dumps(ctl, ensure_ascii=False), flush=True)

    deltas = {
        "参照窗": [compare(ref[0], r) for r in ref[1:]],
        "独立窗": [compare(under[0], u) for u in under[1:]],
    }
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/score_ema.py",
            "top_n": args.top_n,
            "spans": spans,
            "windows": {"reference": list(ref_win), "under_test": list(under_win)},
            "n_codes": {"reference": ref_data["n_codes"], "under_test": under_data["n_codes"]},
            "cost_bp": COST * 1e4,
            "promotion_allowed": False,
        },
        "control": ctl,
        "reference": ref,
        "under_test": under,
        "deltas": deltas,
        "conclusion": conclusions(ref, under) if ctl["ok"] else ["锚点对账未通过，本报告数字全部作废。"],
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
