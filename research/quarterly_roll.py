"""季度降频的滚动窗口稳健性：17 个月全窗口的正超额是不是路径运气（q-115）。

背景：``research/quarterly_net_alpha.py`` / ``rebalance_quarterly_2026.md`` 给出季度
净超额 +5.18% @26.1bp，但全窗口只有 17 个月、6 次实际换仓、t=0.60。单点正数证明不了
「降频更优」，所以这里把同一套季度净值按 **6 个月滚动子窗口**（逐月锚点、≥10 段）切开，
逐段看净超额符号与窗口内换手：如果符号翻转出现在 ≥1/3 的段，就直接写「降频未获证，
只是换手省下来了」，不许再把全窗口单点当结论。

口径：完全复用 ``hold_band.nav_with_band(period=3)`` 与同成本基准（16 / 26.1 / 27.2bp），
净超额 = 区间内策略累计收益 − 同成本基准累计收益（不是年化，避免短窗口放大噪声）。
样本内、promotion_allowed=false，不碰 ``strategy/``。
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
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarterly_roll_2026.md"
# q-239：现状单位 = 双边 13.615bp / 单位 Σ|Δw|（= 27.2bp/轮买卖）；27.2 留作旧乘子对照。
CURRENT_COST_BP = 13.615
COSTS_BP = (16.0, 26.1, 27.2, CURRENT_COST_BP)
PERIOD = 3
WINDOW_MONTHS = 6
MIN_WINDOWS = 10
MIN_WIN_DAYS = 60


def window_slices(dates: Sequence[pd.Timestamp], months: int = WINDOW_MONTHS) -> list[tuple[int, int]]:
    """逐月锚点切 6 个月滚动窗口，返回 [(start_idx, end_idx)]，窗口必须完整落在数据内。"""
    d = pd.DatetimeIndex(dates)
    if len(d) == 0:
        return []
    anchors = [d[i] for i in range(len(d))
               if i == 0 or (d[i].year, d[i].month) != (d[i - 1].year, d[i - 1].month)]
    out: list[tuple[int, int]] = []
    pos = {ts: i for i, ts in enumerate(d)}
    for start in anchors:
        end_limit = start + pd.DateOffset(months=months) - pd.Timedelta(days=1)
        idx = int(d.searchsorted(end_limit, side="right")) - 1
        if idx < 0 or d[idx] < end_limit - pd.Timedelta(days=15):
            continue
        i0, i1 = pos[start], idx
        if i1 - i0 + 1 >= MIN_WIN_DAYS:
            out.append((i0, i1))
    return out


def flip_stats(signs: Sequence[int]) -> dict[str, Any]:
    """符号翻转段数与少数派占比：两个都报，避免只看一种定义。"""
    if not signs:
        return {"segments": 0, "changes": 0, "flip_share": 0.0, "minority_share": 0.0}
    changes = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
    pos = sum(1 for s in signs if s > 0)
    neg = sum(1 for s in signs if s < 0)
    n = len(signs)
    return {
        "segments": n,
        "changes": changes,
        "flip_share": round(changes / n, 3),
        "minority_share": round(min(pos, neg) / n, 3),
        "positive": pos,
        "negative": neg,
    }


def segment_rows(curves: dict[Any, list[float]], turns: Sequence[float],
                 dates: Sequence[pd.Timestamp]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i0, i1 in window_slices(dates):
        base_cost = COSTS_BP[0]
        strat_ret = float(curves[base_cost][i1]) / float(curves[base_cost][i0]) - 1.0
        bench_ret = (float(curves[("bench", base_cost)][i1])
                     / float(curves[("bench", base_cost)][i0]) - 1.0)
        seg: dict[str, Any] = {
            "start": str(pd.Timestamp(dates[i0]).date()),
            "end": str(pd.Timestamp(dates[i1]).date()),
            "days": i1 - i0 + 1,
            "turnover": round(float(sum(turns[i0 + 1:i1 + 1])), 3),
            "strat_ret": strat_ret,
            "bench_ret": bench_ret,
            "net_by_cost_bp": {},
        }
        for cost in COSTS_BP:
            key = f"{cost:g}"
            strat = float(curves[cost][i1]) / float(curves[cost][i0]) - 1.0
            bench = (float(curves[("bench", cost)][i1])
                     / float(curves[("bench", cost)][i0]) - 1.0)
            seg["net_by_cost_bp"][key] = strat - bench
        rows.append(seg)
    return rows


def build_curves(mkt: "hb.Market", panel: pd.DataFrame, top_n: int) -> tuple[dict[Any, list[float]], list[float]]:
    curves: dict[Any, list[float]] = {}
    turns: list[float] = []
    for cost in COSTS_BP:
        curves[cost] = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost / 1e4,
                                        period=PERIOD, turns_out=turns if cost == COSTS_BP[0] else None)
        curves[("bench", cost)] = rf.bench_at(panel, top_n, cost)
    return curves, turns


def conclude(rows: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    if len(rows) < MIN_WINDOWS:
        out.append(f"窗口只有 {len(rows)} 段（<{MIN_WINDOWS}），样本不足以判稳健性，结论作废。")
        return out
    out.append(f"6 个月滚动窗口 {len(rows)} 段（{rows[0]['start']} ~ {rows[-1]['end']}），逐段净超额见下表。")
    unstable = False
    for cost in COSTS_BP:
        key = f"{cost:g}"
        signs = [1 if r["net_by_cost_bp"][key] > 0 else (-1 if r["net_by_cost_bp"][key] < 0 else 0)
                 for r in rows]
        st = flip_stats(signs)
        bad = st["flip_share"] >= 1.0 / 3.0 or st["minority_share"] >= 1.0 / 3.0
        unstable = unstable or bad
        out.append(
            f"{key}bp：正/负 {st['positive']}/{st['negative']} 段，符号翻转 {st['changes']} 段"
            f"（{st['flip_share'] * 100:.0f}%），少数派占比 {st['minority_share'] * 100:.0f}%"
            f"→ {'符号不稳' if bad else '符号较稳'}。")
    turns = [r["turnover"] for r in rows]
    out.append(f"窗口内双边换手 {min(turns):.2f} ~ {max(turns):.2f}（中位 {float(np.median(turns)):.2f}）。")
    signs16 = [1 if r["net_by_cost_bp"]["16"] > 0 else (-1 if r["net_by_cost_bp"]["16"] < 0 else 0)
               for r in rows]
    tail_neg = 0
    for s in reversed(signs16):
        if s < 0:
            tail_neg += 1
        else:
            break
    if tail_neg:
        out.append(f"末尾连续 {tail_neg} 段为负（{rows[-tail_neg]['start']} 起）——正超额并非均匀分布，"
                   "全窗口单点主要靠前半段，不能当稳定证据。")
    if unstable:
        out.append("**判据命中**：符号翻转/少数派 ≥1/3 段——降频未获证，只是换手省下来了；"
                   "全窗口 +5.18% 不能当结论。")
    else:
        out.append("符号在 ≥2/3 段保持一致，但窗口仍只有 17 个月、季度实际换仓 6 次，"
                   "只能当「成本后没被吃光」的旁证，不能当降频更优的证明。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    rows = payload["rows"]
    lines = [
        "# 季度降频的滚动窗口稳健性（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarterly_roll.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"{WINDOW_MONTHS} 个月滚动、逐月锚点｜top {meta['top_n']} 等权、季度再平衡",
        "> 样本内验证段拆解，不是收益预测；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 逐段净超额（区间累计，非年化；基准按同一成本重算）",
        "",
        "| 窗口 | 交易日 | 季度区间收益 | 基准区间收益 | 13.615bp 净超额(现状) | 16bp 净超额 | "
        "26.1bp | 27.2bp(旧乘子·对照) | 窗口内换手 | 13.615bp 符号 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        net = r["net_by_cost_bp"]
        s16 = 1 if net["13.615"] > 0 else (-1 if net["13.615"] < 0 else 0)
        lines.append(
            f"| {r['start']} ~ {r['end']} | {r['days']} | {_pc(r['strat_ret'])} | "
            f"{_pc(r['bench_ret'])} | {_pc(net['13.615'])} | {_pc(net['16'])} | "
            f"{_pc(net['26.1'])} | {_pc(net['27.2'])} | {r['turnover']:.2f} | "
            f"{'+' if s16 > 0 else ('-' if s16 < 0 else '0')} |")
    lines += [
        "",
        "> 口径注记（q-226）：**已重跑**——本表新增 13.615bp/单位 Σ|Δw| 一列（现状，"
        "= 27.2bp/轮买卖），「符号」列也随之按现状口径判；`27.2bp（旧乘子·对照）` 保持旧口径不动。",
        "",
        "判据（q-115）：6 个月滚动窗口 ≥10 段；若净超额符号翻转（或少数派）≥1/3 段，"
        "明确写「降频未获证，只是换手省下来了」，不得用全窗口单点数字当结论。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def _pc(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:+.2f}%"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度降频的 6 个月滚动窗口稳健性")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    curves, turns = build_curves(mkt, panel, args.top_n)
    rows = segment_rows(curves, turns, mkt.dates)

    for r in rows:
        print(f"{r['start']}~{r['end']} 换手 {r['turnover']:.2f}｜"
              f"13.615bp {_pc(r['net_by_cost_bp']['13.615'])}｜"
              f"16bp {_pc(r['net_by_cost_bp']['16'])}｜26.1bp {_pc(r['net_by_cost_bp']['26.1'])}｜"
              f"27.2bp(旧乘子·对照) {_pc(r['net_by_cost_bp']['27.2'])}", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarterly_roll.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "window_months": WINDOW_MONTHS,
            "costs_bp": list(COSTS_BP),
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band / rebalance_quarterly 同口径）。",
                "滚动窗口互相重叠，段与段不独立；这里的符号稳定性只是噪声诊断，不是统计检验。",
                "区间净超额是累计口径（非年化），6 个月窗口的绝对幅度不可跨段比较。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "rows": rows,
        "conclusion": conclude(rows),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
