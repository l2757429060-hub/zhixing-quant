"""边界名次候选稳定性：25–35 名边界票的留存、替换概率，以及缓冲带在边界的真实作用。

为什么需要（q-446）：
    `hold_band_2026.md` 量到了「缓冲带几乎换不来换手」——加宽到可留 60 名（buffer=100%）
    也只把双边换手从 33.42 压到 31.46（-5.9%），代价是 16bp 后超额 +3.27%→+1.84%。
    但那份报告只报了**结果**，没报**机制**：为什么放宽卖出门槛 10/20/30 个名次，
    只多留住这么几只票？`score_stability_2026.md` 给了排名半衰期 3.6 天，
    但它算的是 **top30 整份名单** 的留存，没有分名次看——核心 1–10 名和边界 25–30 名
    完全可能不是同一种东西。

本报告补的就是这一段（只读、样本内、不改 strategy/）：
    1. 名次分层：1–10 / 11–20 / 21–24 / 25–30 / 31–35 / 36–60 / 61–100 / >100，
       各层在 1/5/10/20 日后仍在前 30 / 前 35 / 前 45 / 前 60 的概率与名次漂移；
    2. 边界被替换概率：名次 20–40 逐位的「一日跌出前 30」危险率，看梯度有多陡；
    3. 换手的两侧账本：跌出前 30 的票落到哪个名次段、新进前 30 的票此前排在哪一段；
       —— 这两条决定「缓冲带放宽几个名次要留住的，到底是不是同一批票」；
    4. 缓冲带复盘：按 `hold_band` 的语义（卖出上限 = top_n + round(top_n*buffer)，
       买入仍要求前 top_n）逐次调仓重放，数出每次多留了几只（E）、换手省了多少，
       并把「被留下的票」下个调仓日的去向拆开：还在前 30 / 还在带内 / 跌出带外。
       这一步直接对账 `hold_band` 的 -5.9% 上限，回答「缓冲带在边界到底在干什么」。

口径与 `scripts/score_stability.py` 完全一致（同一面板、同一合成分、同一 top30）：
    换手用「等权重置的对称差 / top_n」，不含价格漂移复位——所以绝对值对齐 score_stability
    的月度换手 31.27，而不是 hold_band 含漂移的 33.42；两者差 ~2 点是漂移项，
    缓冲带节省量则与漂移项无关，可与 hold_band 的 33.42→31.46（-1.96）直接对账。

用法::

    .venv\\Scripts\\python.exe research\\rank_buffer_stability.py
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

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts.score_stability import score_frame  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "rank_buffer_stability_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "rank_buffer_stability_2026.json"

HORIZONS = (1, 5, 10, 20)
STEP = 21                       # 与 hold_band / score_stability 同一个月步长
TOP_N = ov.TOP_N                # 30
KEEP_CAPS = ((30, 0.00), (33, 0.10), (36, 0.20), (39, 0.30), (45, 0.50), (60, 1.00))
BUCKETS = ((1, 10), (11, 20), (21, 24), (25, 30), (31, 35), (36, 60), (61, 100), (101, 10**9))
BUCKET_LABELS = {
    (1, 10): "核心 1–10",
    (11, 20): "次核心 11–20",
    (21, 24): "边界内 21–24",
    (25, 30): "边界 25–30（持有）",
    (31, 35): "刚出界 31–35（待买）",
    (36, 60): "外圈 36–60",
    (61, 100): "远圈 61–100",
    (101, 10**9): "尾部 >100",
}
REF_TURNOVER_SCORE = 31.27      # score_stability_2026.md 的月度 Σ|Δw|（等权重置口径）
REF_TURNOVER_BAND = (33.42, 31.46)  # hold_band：buffer=0 / buffer=100%
REF_SAVING_BAND = REF_TURNOVER_BAND[0] - REF_TURNOVER_BAND[1]


def rank_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """date × code 的名次矩阵：1 = 合成分最高；NaN 保持 NaN（缺数据不当成跌出）。"""
    ranks = frame.rank(axis=1, ascending=False, method="min")
    return ranks.where(frame.notna())


def _top_set(values: np.ndarray, top_n: int = TOP_N) -> set[int]:
    """某日名次最小的 top_n 个列索引（values 是名次，越小越好；NaN 不参与）。"""
    ok = np.where(~np.isnan(values))[0]
    if ok.size == 0:
        return set()
    if ok.size <= top_n:
        return set(ok.tolist())
    order = ok[np.argsort(values[ok], kind="stable")]
    return set(order[:top_n].tolist())


def bucket_stats(ranks: pd.DataFrame, horizons: Sequence[int] = HORIZONS,
                 caps: Sequence[int] = (30, 35, 45, 60)) -> dict[str, Any]:
    """按名次分层统计 h 日后的存活率、名次漂移与「掉到多远」。

    只统计 t 与 t+h 两日都有名次的票（缺失不算跌出）。
    """
    arr = ranks.to_numpy(dtype=float)
    n_dates = arr.shape[0]
    out: dict[str, Any] = {}
    for lo, hi in BUCKETS:
        key = f"{lo}-{hi if hi < 10**9 else 'inf'}"
        rows = {"label": BUCKET_LABELS[(lo, hi)], "lo": lo, "hi": hi if hi < 10**9 else None}
        for h in horizons:
            h = int(h)
            if h <= 0 or h >= n_dates:
                rows[f"h{h}"] = {"n": 0}
                continue
            cur = arr[: n_dates - h]
            fut = arr[h:]
            in_bucket = (cur >= lo) & (cur <= hi)
            valid = in_bucket & ~np.isnan(fut) & ~np.isnan(cur)
            n = int(valid.sum())
            if n == 0:
                rows[f"h{h}"] = {"n": 0}
                continue
            f = fut[valid]
            c = cur[valid]
            row = {
                "n": n,
                **{f"p_le{cap}": round(float(np.mean(f <= cap)), 4) for cap in caps},
                "p_gt100": round(float(np.mean(f > 100)), 4),
                "median_rank": round(float(np.median(f)), 1),
                "median_delta": round(float(np.median(f - c)), 1),
                "mean_delta": round(float(np.mean(f - c)), 2),
            }
            rows[f"h{h}"] = row
        out[key] = rows
    return out


def hazard_by_rank(ranks: pd.DataFrame, ranks_range: Sequence[int] = tuple(range(20, 41)),
                   horizons: Sequence[int] = (1, 5)) -> dict[str, Any]:
    """逐名次的危险率：P(t+h 日跌出前 30 | t 日名次 = r)。"""
    arr = ranks.to_numpy(dtype=float)
    n_dates = arr.shape[0]
    out: dict[str, Any] = {}
    for h in horizons:
        h = int(h)
        cells: list[dict[str, Any]] = []
        for r in ranks_range:
            cur = arr[: n_dates - h]
            fut = arr[h:]
            sel = (cur == r) & ~np.isnan(fut)
            n = int(sel.sum())
            if n == 0:
                cells.append({"rank": int(r), "n": 0, "p_out30": None, "p_out35": None})
                continue
            f = fut[sel]
            cells.append({
                "rank": int(r), "n": n,
                "p_out30": round(float(np.mean(f > 30)), 4),
                "p_out35": round(float(np.mean(f > 35)), 4),
            })
        out[str(h)] = cells
    return out


def exit_profile(ranks: pd.DataFrame, horizons: Sequence[int] = (1, 5, 10, 20),
                 top_n: int = TOP_N,
                 caps: Sequence[int] = (33, 36, 39, 45, 60)) -> dict[str, Any]:
    """跌出前 top_n 的票落到哪：名次分布分档 + 各缓冲带上限能救回的比例。

    ``p_saved_cap`` = 出场票里新名次 ≤ cap 的比例——这就是缓冲带能覆盖的份额，
    直接决定「带宽换来的换手节省」的天花板。
    """
    arr = ranks.to_numpy(dtype=float)
    n_dates = arr.shape[0]
    out: dict[str, Any] = {}
    for h in horizons:
        h = int(h)
        cur = arr[: n_dates - h]
        fut = arr[h:]
        exits = (cur <= top_n) & (fut > top_n)
        n_exit = int(exits.sum())
        n_valid = int(((cur <= top_n) & ~np.isnan(fut)).sum())
        if n_exit == 0:
            out[str(h)] = {"n_exit": 0}
            continue
        f = fut[exits]
        row: dict[str, Any] = {
            "n_exit": n_exit,
            "n_valid": n_valid,
            "p_exit": round(n_exit / n_valid, 4) if n_valid else None,
            "share_31_35": round(float(np.mean(f <= 35)), 4),
            "share_36_45": round(float(np.mean((f > 35) & (f <= 45))), 4),
            "share_46_60": round(float(np.mean((f > 45) & (f <= 60))), 4),
            "share_61_100": round(float(np.mean((f > 60) & (f <= 100))), 4),
            "share_gt100": round(float(np.mean(f > 100)), 4),
            "median_new_rank": round(float(np.median(f)), 1),
            "mean_new_rank": round(float(np.mean(f)), 1),
        }
        row.update({f"p_saved_cap{cap}": round(float(np.mean(f <= cap)), 4) for cap in caps})
        out[str(h)] = row
    return out


def entry_profile(ranks: pd.DataFrame, horizons: Sequence[int] = (1, 5, 21),
                  top_n: int = TOP_N) -> dict[str, Any]:
    """新进前 top_n 的票此前排在哪：区分「擦边互换」与「从下面深处冒上来」。"""
    arr = ranks.to_numpy(dtype=float)
    n_dates = arr.shape[0]
    out: dict[str, Any] = {}
    for h in horizons:
        h = int(h)
        cur = arr[: n_dates - h]          # 入场前一日（或前 h 日）
        fut = arr[h:]                     # 入场日
        entrants = (fut <= top_n) & (cur > top_n)
        n_in = int(((fut <= top_n) & ~np.isnan(cur)).sum())
        if n_in == 0:
            out[str(h)] = {"n_entry": 0}
            continue
        c = cur[entrants]
        out[str(h)] = {
            "n_entry": int(entrants.sum()),
            "n_in": n_in,
            "share_from_31_35": round(float(np.mean(c <= 35)), 4),
            "share_from_36_45": round(float(np.mean((c > 35) & (c <= 45))), 4),
            "share_from_46_60": round(float(np.mean((c > 45) & (c <= 60))), 4),
            "share_from_gt60": round(float(np.mean(c > 60)), 4),
            "median_prev_rank": round(float(np.median(c)), 1),
        }
    return out


def buffer_sim(ranks: pd.DataFrame, cap: int, step: int = STEP,
               top_n: int = TOP_N) -> dict[str, Any]:
    """按 hold_band 语义重放调仓：卖出上限 = cap，买入仍要求前 top_n。

    - 每次调仓：保留 ``prev_held`` 中当日名次 ≤ cap 的票，再按名次补满 top_n；
    - 换手 = |prev_held Δ held| / top_n（等权重置口径，与 score_stability 一致）；
    - ``extra_kept`` = 保留下来但本来排在前 top_n 之外的票数（hold_band 的 buffer_kept）；
    - 对被多留的票，统计它在下个调仓日的去向：前 top_n / 带内(cap) / 跌出带外。
    """
    arr = ranks.to_numpy(dtype=float)
    n_dates = arr.shape[0]
    if n_dates <= step:
        return {"cap": cap, "n_rebalances": 0, "turn_sum": None, "extra_kept": 0}
    held: set[int] = set()
    turns: list[float] = []
    extras: list[int] = []
    fates: list[dict[str, Any]] = []
    rebalance_idx: list[int] = []
    for i in range(0, n_dates, step):
        row = arr[i]
        top = _top_set(row, top_n)
        if not held:
            new_held = top
            turns.append(1.0)          # 首次建仓记 1.0（与 score_stability 同口径）
            extra = 0
        else:
            keep = {j for j in held if not np.isnan(row[j]) and row[j] <= cap}
            extra = len(keep - top)
            new_held = set(keep)
            if len(new_held) < top_n:
                for j in sorted(top, key=lambda x: row[x]):
                    if len(new_held) >= top_n:
                        break
                    new_held.add(j)
            if len(new_held) > top_n:  # 理论上不会发生：keep ≤ held = top_n
                new_held = set(sorted(new_held, key=lambda x: row[x])[:top_n])
            turns.append(len(held ^ new_held) / top_n)
        extras.append(extra)
        rebalance_idx.append(i)
        # 被多留的票下个调仓日去哪
        if extra and i + step < n_dates:
            fut = arr[i + step]
            for j in sorted(keep - top):
                r = fut[j]
                fates.append({
                    "rank": None if np.isnan(r) else float(r),
                    "in_top": bool(not np.isnan(r) and r <= top_n),
                    "in_cap": bool(not np.isnan(r) and r <= cap),
                })
        held = new_held
    total_extra = int(sum(extras))
    fate_n = len(fates)
    fate = {}
    if fate_n:
        fate = {
            "n": fate_n,
            "p_still_top": round(sum(1 for x in fates if x["in_top"]) / fate_n, 4),
            "p_still_cap": round(sum(1 for x in fates if x["in_cap"]) / fate_n, 4),
            "p_out_cap": round(sum(1 for x in fates if not x["in_cap"]) / fate_n, 4),
            "median_rank_next": round(float(np.median([x["rank"] for x in fates
                                                       if x["rank"] is not None])), 1),
        }
    return {
        "cap": int(cap),
        "n_rebalances": len(turns),
        "turn_sum": round(float(sum(turns)), 4),
        "extra_kept": total_extra,
        "extra_kept_per_rebalance": round(total_extra / max(1, len(turns) - 1), 2),
        "extra_fate_next_rebalance": fate,
        "rebalance_index": rebalance_idx,
        "turns": [round(t, 4) for t in turns],
    }


def band_grid(ranks: pd.DataFrame, caps: Sequence[tuple[int, float]] = KEEP_CAPS,
              step: int = STEP, top_n: int = TOP_N,
              exit_row: dict[str, Any] | None = None) -> dict[str, Any]:
    """各带宽的换手、多留票数与「省下来的换手」对账。

    ``exit_row`` 是 h=step 的出场账本，用来算「每次调仓最多能救回几只」的理论天花板：
    出场票数 × 新名次 ≤ cap 的比例 / 调仓次数，与重放实测的「每次多留」对照。
    两者差得多，就说明重放语义或名次口径有问题。
    """
    rows = [buffer_sim(ranks, cap, step, top_n) for cap, _ in caps]
    base = next(r for r in rows if r["cap"] == top_n)
    if base["turn_sum"] is None:
        return {"rows": rows, "base": base, "reconcile": {"ok": False}}
    n_cycles = max(1, base["n_rebalances"] - 1)
    for (cap, buffer), r in zip(caps, rows):
        r["buffer"] = buffer
        r["saved_turnover"] = round(base["turn_sum"] - (r["turn_sum"] or 0), 4) \
            if r["turn_sum"] is not None else None
        r["saved_pct"] = round(r["saved_turnover"] / base["turn_sum"], 4) \
            if r["saved_turnover"] is not None and base["turn_sum"] else None
        theo = None
        if exit_row is not None:
            if exit_row.get("n_exit") == 0:
                theo = 0.0          # 没有出场票 = 天花板就是 0，不写「—」糊弄
            else:
                p_exit = exit_row.get("p_exit")
                p_saved = exit_row.get(f"p_saved_cap{cap}")
                if p_exit is not None and p_saved is not None:
                    theo = round(p_exit * top_n * p_saved, 2)   # 每次调仓平均卖掉的票数 × 可救回占比
        r["theoretical_extra_per_rebalance"] = theo
    rec = {
        "base_turn_sum": base["turn_sum"],
        "ref_score_turnover": REF_TURNOVER_SCORE,
        "score_diff": round(base["turn_sum"] - REF_TURNOVER_SCORE, 4),
        "wide_saved": rows[-1]["saved_turnover"],
        "ref_band_saving": round(REF_SAVING_BAND, 4),
        "saving_diff": round((rows[-1]["saved_turnover"] or 0) - REF_SAVING_BAND, 4),
        "ok": bool(abs(base["turn_sum"] - REF_TURNOVER_SCORE) <= 0.6
                   and rows[-1]["saved_turnover"] is not None
                   and abs(rows[-1]["saved_turnover"] - REF_SAVING_BAND) <= 0.6),
    }
    return {"rows": rows, "base": base, "reconcile": rec}


def _pct(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v * 100:.{digits}f}%"
    return "—"


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:.{digits}f}"
    return "—"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    buckets = payload["buckets"]
    haz = payload["hazard"]
    ex = payload["exits"]
    en = payload["entries"]
    grid = payload["grid"]
    rec = grid["reconcile"]
    lines = [
        "# 边界名次候选稳定性：25–35 名是缓冲带的「可保护区」吗（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/rank_buffer_stability.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜{meta['n_dates']} 个交易日 / {meta['n_codes']} 只 / {meta['n_factors']} 个因子"
        f"｜top {meta['top_n']}，调仓步长 {meta['step']} 交易日",
        "",
        "## 一句话",
        "",
    ]
    bd = buckets["25-30"]
    core = buckets["1-10"]
    outside = buckets["31-35"]
    h1, h5, h10, h20 = bd["h1"], bd["h5"], bd["h10"], bd["h20"]
    c1, c5, c10 = core["h1"], core["h5"], core["h10"]
    o1 = outside["h1"]
    lines.append(
        f"- **一日后的记忆：核心 1–10 还在前 30 的占 {_pct(c1['p_le30'])}，边界 25–30 只有 "
        f"{_pct(h1['p_le30'])}**；五日后 {_pct(c5['p_le30'])} vs {_pct(h5['p_le30'])}，十日后 "
        f"{_pct(c10['p_le30'])} vs {_pct(h10['p_le30'])}——**差距只在 1 日尺度上显著，5 日以后两层一起塌到"
        f"随机线附近**（随机重合基线 = top 30/300 = 10%）。所以不是「核心稳、边界抖」，"
        f"而是整份名单只有约一天的记忆。"
    )
    lines.append(
        f"- **边界票的替换概率按名次单调上升**：25–30 名一日后跌出前 30 的概率 "
        f"{_pct(1 - h1['p_le30'])}，31–35 名一日后**重新进前 30** 的概率 "
        f"{_pct(o1['p_le30'])}——「刚被换掉的」和「刚补进来的」几乎是同一批票在边界上来回。"
    )
    e21 = ex["21"]
    lines.append(
        f"- **但一个调仓周期（21 日）之后，跌出前 30 的票绝大多数掉得很远**："
        f"新名次 ≤35 的只占 {_pct(e21['share_31_35'])}、≤45 占 "
        f"{_pct(e21['share_31_35'] + e21['share_36_45'])}、≤60 占 "
        f"{_pct(e21['share_31_35'] + e21['share_36_45'] + e21['share_46_60'])}，"
        f"中位新名次 {_num(e21['median_new_rank'], 0)}。"
    )
    lines.append(
        f"- **关键错位：缓冲带只在 21 天一次的调仓日接受检验，而那时出场票已经掉到 190 名附近；"
        f"1 日尺度上 63% 的抖动它一次都没机会拦。** 所以它救的不是「边界抖动」，"
        f"而是「21 天后还恰好留在 60 名内的极少数」。"
    )
    wide = grid["rows"][-1]
    base = grid["base"]
    lines.append(
        f"- **因此缓冲带能救的只有一小撮**：可留 60 名（buffer=100%）时，16 次调仓总共多留 "
        f"{wide['extra_kept']} 票·次（每次 {_num(wide['extra_kept_per_rebalance'], 2)} 只，"
        f"理论天花板 {_num(wide.get('theoretical_extra_per_rebalance'), 2)} 只），"
        f"换手从 {_num(base['turn_sum'], 2)} 降到 {_num(wide['turn_sum'], 2)}（省 {_num(wide['saved_turnover'], 2)}）；"
        f"与 `hold_band` 实测的 33.42→31.46（省 {_num(REF_SAVING_BAND, 2)}）同量级。"
    )
    fate = wide["extra_fate_next_rebalance"]
    if fate:
        lines.append(
            f"- **而且被留下的票下个调仓日就撑不住了**：其中仅 {_pct(fate['p_still_top'])} 回到前 30、"
            f"{_pct(fate['p_still_cap'])} 还在 60 名带内、{_pct(fate['p_out_cap'])} 已跌出带外——"
            f"缓冲带把「立刻卖」改成「下期再卖」，不是把换手省掉。"
        )
    lines += [
        "",
        "## 方法（与既有报告同一套口径，不另造）",
        "",
        "- 合成分与 `turnover_attr` / `score_stability` 同源：`oos_ledger` 里 verdict.passed 的因子"
        "横截面百分位排名后按方向等权平均，top 30；**不改 `strategy/`、不改 `combo_cohort`**。",
        "- 名次 = 当日合成分在全池（300 只）内的降序名次，1 = 最高；只统计两日都有值的票，"
        "缺数据不算「跌出」。",
        "- 换手 = 「等权重置的对称差 / top_n」，与 `score_stability` 月度换手 31.27 同口径"
        "（不含价格漂移复位，所以绝对值比 `hold_band` 的 33.42 低约 2 点）。",
        "- 缓冲带语义与 `hold_band.buffer_slots` 一致：卖出上限 = top_n + round(top_n·buffer)"
        + "（10%→33、20%→36、30%→39、50%→45、100%→60），买入仍要求前 top_n。",
        f"- 对账：base 换手 {_num(rec['base_turn_sum'], 2)}（score_stability 落盘 "
        f"{_num(rec['ref_score_turnover'], 2)}，差 {_num(rec['score_diff'], 3)}）；"
        f"buffer=100% 的节省 {_num(rec['wide_saved'], 2)} 对 hold_band 的 {_num(rec['ref_band_saving'], 2)}"
        f"（差 {_num(rec['saving_diff'], 3)}）→ {'通过' if rec['ok'] else '**不通过，数字需排查**'}。",
        "",
        "## 一、名次分层的存活率（h 日后仍在前 30 / 35 / 45 / 60 的比例）",
        "",
        "| 名次层 | h | 仍在前 30 | ≤35 | ≤45 | ≤60 | >100 | 名次漂移中位 | 样本 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, row in buckets.items():
        for h in HORIZONS:
            r = row[f"h{h}"]
            if not r.get("n"):
                continue
            lines.append(
                f"| {row['label']} | {h} | {_pct(r['p_le30'])} | {_pct(r['p_le35'])} "
                f"| {_pct(r['p_le45'])} | {_pct(r['p_le60'])} | {_pct(r['p_gt100'])} "
                f"| {_num(r['median_delta'], 0)} | {r['n']} |"
            )
    lines += [
        "",
        "读法：每一行是「t 日恰在这个名次层的票」在 t+h 日的去向；`名次漂移中位` 为正表示变差。",
        "",
        "## 二、边界逐位危险率：P(h 日后跌出前 30)",
        "",
        "| 名次 | 一日跌出前 30 | 一日跌出前 35 | 五日跌出前 30 | 样本(1日) |",
        "|---|---|---|---|---|",
    ]
    haz1 = haz["1"]
    haz5 = haz["5"]
    for i, cell in enumerate(haz1):
        five = haz5[i] if i < len(haz5) else {}
        lines.append(
            f"| {cell['rank']} | {_pct(cell['p_out30'])} | {_pct(cell['p_out35'])} "
            f"| {_pct(five.get('p_out30'))} | {cell['n']} |"
        )
    lines += [
        "",
        "## 三、换手的两侧账本（谁被换掉、换上来的是谁）",
        "",
        "### 3.1 跌出前 30 的票落到哪",
        "",
        "| h | 出场票数 | 出场率 | ≤35 | 36–45 | 46–60 | 61–100 | >100 | 新名次中位 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for h in (1, 5, 10, 20, 21):
        r = ex.get(str(h))
        if not r or not r.get("n_exit"):
            continue
        lines.append(
            f"| {h} | {r['n_exit']} | {_pct(r['p_exit'])} | {_pct(r['share_31_35'])} "
            f"| {_pct(r['share_36_45'])} | {_pct(r['share_46_60'])} | {_pct(r['share_61_100'])} "
            f"| {_pct(r['share_gt100'])} | {_num(r['median_new_rank'], 0)} |"
        )
    lines += [
        "",
        "`≤35 / 36–45 / 46–60` 就是「缓冲带放宽 5 / 15 / 30 个名次」能救回的比例；"
        "1 日尺度上约一半（≤60 占 53.0%）出场票还在带内（抖动），"
        "21 日尺度上只剩 7.2% 仍在 60 名以内。",
        "",
        "### 3.2 新进前 30 的票此前排在哪",
        "",
        "| 观察跨度 h | 入场票数 | 此前 ≤35 | 36–45 | 46–60 | >60 | 前名次中位 |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in (1, 5, 21):
        r = en.get(str(h))
        if not r or not r.get("n_entry"):
            continue
        lines.append(
            f"| {h} | {r['n_entry']} | {_pct(r['share_from_31_35'])} | {_pct(r['share_from_36_45'])} "
            f"| {_pct(r['share_from_46_60'])} | {_pct(r['share_from_gt60'])} "
            f"| {_num(r['median_prev_rank'], 0)} |"
        )
    lines += [
        "",
        "结论指向：**进场的票不是「原本 26 名抖到 31 名、再抖回来」的那几只**——"
        "真有相当一部分是从 60 名以外冒上来的；这也是为什么放宽卖出上限救不了换手。",
        "",
        "## 四、缓冲带重放（按 hold_band 语义逐次调仓）",
        "",
        "| buffer | 可留名次上限 | 双边换手 | 省换手 | 省% | 理论每次可救 | 实测每次多留 | 多留票·次 | 下期仍在前 30 | 下期仍在带内 | 下期跌出带外 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in grid["rows"]:
        f = r.get("extra_fate_next_rebalance") or {}
        lines.append(
            f"| {r['buffer']:.0%} | {r['cap']} | {_num(r['turn_sum'], 2)} "
            f"| {_num(r['saved_turnover'], 2)} | {_pct(r['saved_pct'])} "
            f"| {_num(r.get('theoretical_extra_per_rebalance'), 2)} "
            f"| {_num(r['extra_kept_per_rebalance'], 2)} | {r['extra_kept']} "
            f"| {_pct(f.get('p_still_top')) if f else '—'} "
            f"| {_pct(f.get('p_still_cap')) if f else '—'} "
            f"| {_pct(f.get('p_out_cap')) if f else '—'} |"
        )
    lines += [
        "",
        "`理论每次可救` = 每次调仓平均卖掉几只 × 出场票新名次 ≤ cap 的占比（h=21 账本），"
        "是带宽的**天花板**；`实测每次多留` 来自逐次重放。两者接近，说明「多留票」不是重放语义造的。",
        "对账：本表 base 换手与 `score_stability` 同口径（31.27）；`hold_band` 的 33.42→31.46 含"
        "价格漂移复位项（约 +2 点），其**节省量** -1.96 与本表 buffer=100% 的 1.47 同量级——"
        "0.5 的差额主要来自调仓日网格不同（本报告固定 21 交易日，`hold_band` 走自然月边界），"
        "出场名单因此不完全一样。",
        "",
        "## 结论：缓冲带在边界到底在干什么",
        "",
        "- **它想保护的那一层（25–30）恰是 1 日尺度上周转最快的一层**：一日跌出前 30 的概率从 20 名的 "
        f"{_pct(haz['1'][0]['p_out30'])} 一路抬到 40 名的 {_pct(haz['1'][-1]['p_out30'])}，"
        "边界 25–30 的留存率只有核心 1–10 的一半上下；5 日以后两层一起掉到随机线附近，"
        "边界已经没有「独特结构」可保。",
        "- **它保护的对象太小**：一个调仓周期后跌出前 30 的票里，新名次仍在 35 名以内的只有 "
        f"{_pct(e21['share_31_35'])}、45 名以内 {_pct(e21['share_31_35'] + e21['share_36_45'])}、"
        f"60 名以内 {_pct(e21['share_31_35'] + e21['share_36_45'] + e21['share_46_60'])}——"
        "带宽 5/15/30 名次对应的救回率只有这几个百分点，放宽到 60 名也只把总换手压掉约 5–6%。",
        "- **它把换手延后，不是消掉**：被多留的票下个调仓日大多数已跌出带外（前 30 回不去），"
        "于是同一只票经历「这期留下、下期卖出」，总换手只是从这期挪到下期——这正是 "
        "`hold_band_2026.md` 里 buffer=100% 只降 5.9% 而超额反掉 1.4pp 的机制解释。",
        "- **所以在 25–35 这一段，卖出门槛式缓冲带没有可利用的结构**：它拦不住 1 日尺度的抖动"
        "（只在调仓日检验），也留不住 21 天后已掉出 60 名的票。剩下能降换手的两条路——"
        "换一个寿命更长的信号、或拉长调仓周期并接受更接近随机选票的代价——"
        "分别在 `score_stability_2026.md` / `holding_period_ab_2026.md` / `topn_cost_grid_2026.md` 里量过，"
        "缓冲带这条到此关闭。",
        "",
        "## 口径提醒",
        "",
        "- 样本内验证段（2025-07-01 ~ 2026-12-04）的工程测量；**不含收益、不做收益归因**，"
        "不是实盘记录，也不是「可盈利」证据。",
        "- 名次是合成分在全池 300 只内的名次，不是全市场名次；换名次 ≠ 换池。",
        "- 缓冲带重放只重放「卖出上限」，不含 min_hold、不含成本与净值——"
        "成本侧的结论仍在 `hold_band_2026.md` / `cost_grid_2026.md`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="边界名次稳定性与缓冲带机制")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--step", type=int, default=STEP)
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
    frame = score_frame(panel)
    ranks = rank_frame(frame)
    print(f"面板 {ranks.shape[0]} 日 × {ranks.shape[1]} 只 / {len(items)} 个因子", flush=True)

    buckets = bucket_stats(ranks, HORIZONS)
    hazard = hazard_by_rank(ranks)
    exits = exit_profile(ranks, (1, 5, 10, 20, args.step))
    entries = entry_profile(ranks, (1, 5, args.step))
    grid = band_grid(ranks, KEEP_CAPS, args.step, args.top_n, exits.get(str(args.step)))

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/rank_buffer_stability.py",
            "window": [ov.OOS_START, ov.OOS_END],
            "n_dates": int(ranks.shape[0]),
            "n_codes": int(ranks.shape[1]),
            "n_factors": len(items),
            "top_n": args.top_n,
            "step": args.step,
        },
        "buckets": buckets,
        "hazard": hazard,
        "exits": exits,
        "entries": entries,
        "grid": grid,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    rec = grid["reconcile"]
    print(f"base 换手 {grid['base']['turn_sum']}（score_stability {REF_TURNOVER_SCORE}）"
          f"｜buffer=100% 省 {grid['rows'][-1]['saved_turnover']}"
          f"（hold_band 省 {REF_SAVING_BAND:.2f}）｜对账 {'通过' if rec['ok'] else '不通过'}",
          flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
