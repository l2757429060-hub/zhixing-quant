"""换手到底买到了什么：新进票与被换掉票的后续超额（q-215）。

`freq_ladder_2026` 的实测：参照窗周度双边换手 108.79、月度 33.42（3.26 倍），毛超额却低
0.82pp；独立窗 77.55 vs 21.12（3.67 倍），低 0.93pp。但**单次**换手周度只有 1.55、月度 1.86
——周度每次换掉的仓位比例反而更小（1.55/2.0 = 77.5%，月度 93%），多出的 3.3 倍全来自次数
（70 次 vs 18 次）。所以「每次只换掉 78%」不是病因。真正要问的是：**一次换手净赚了多少，
够不够付它自己的成本。**

本脚本把每次换手拆成「新进票」与「被换掉票」两半，按调仓后 1/5/10/20 个交易日量两者的
后续超额（相对池内全部可比票的等权收益）；差（「新旧差」）就是这次换手的方向性收益。
单位成本 13.615bp/**单位 Σ|Δw|** 下，一次换手要打平，新旧差必须 ≥ **2 × 13.615 = 27.23bp**
（两侧权重各约 Σ|Δw|/2，成本是 Σ|Δw| × 13.615bp，系数正好是 2）——门槛与换手大小无关，
只与「5 天里能不能拉开 27bp」有关：月度有 21 天去拉，周度只有 5 天。

对齐：换手序列与 `freq_ladder` 同一机制（等权重置 + 价格漂移），月度档与
`hold_band.nav_with_band` 逐位对账；ρ 与留存率在本窗自算，与 `score_stability_2026` 对账；
两窗 = 参照窗 2025-07-01~2026-12-04（300 只）+ 独立窗 2024-07-01~2025-06-30（293 只）。

口径：名单 = 当日合成分前 30、无缓冲带（与 `hold_band` 基线同源）；首日建仓不算换手；
个股收益 = 调仓日收盘 → +h 日收盘，缺价/停牌剔除并计数；一期一个观测，t 偏乐观（相邻期
票重叠），另给非重叠子样本的 t；样本内、非 PIT、当前池，不改 `strategy/`，
`promotion_allowed=false`，不是收益预测。

重跑：``python research/rotation_signal.py``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RESEARCH_DIR = PROJECT_ROOT / "research"
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "rotation_signal_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "rotation_signal_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

TOP_N = ov.TOP_N
HORIZONS = (1, 5, 10, 20)
WEEKLY_STEP = 5
BASELINE_COST = 0.0016      # 16bp / 单位 Σ|Δw|（alpha_power 假设口径）
CURRENT_COST = 0.0013615    # 13.615bp / 单位 Σ|Δw| = 27.2bp/轮买卖（q-190 现状口径）

# 对账锚点：换手来自 freq_ladder md（2 位小数）；ρ 与留存来自 score_stability md
TURN_ANCHOR = {
    "reference": {"weekly": 108.79, "monthly": 33.4192},
    "under_test": {"weekly": 77.55, "monthly": 21.1192},
}
TURN_ANCHOR_TOL = {"weekly": 0.02, "monthly": 1e-4}
RHO_STORED = {1: 0.83, 5: 0.34, 10: -0.03, 20: -0.18}
KEEP_STORED = {1: 55.3, 5: 22.7, 10: 8.3, 20: 5.4}
RHO_TOL = 0.02
KEEP_TOL = 1.0               # 百分点

BREAKEVEN_TURN_UNIT_BP = CURRENT_COST * 1e4          # 13.615
BREAKEVEN_SPREAD_BP = 2.0 * BREAKEVEN_TURN_UNIT_BP   # 27.23
T_CRIT = 1.96


# ── 数据窗口 ────────────────────────────────────────────────────────────────
@dataclass
class Window:
    """一次加载、多次复用：价格矩阵 + 合成分矩阵 + 每个交易日的全池排名。"""

    label: str
    dates: list[pd.Timestamp]
    codes: list[str]
    price: np.ndarray
    factor: np.ndarray
    rankings: dict[Any, list[str]]
    cidx: dict[str, int]

    @classmethod
    def from_panel(cls, panel: pd.DataFrame, label: str) -> "Window":
        # 与 `hold_band.Market.from_panel` 完全相同的取数路径（同池、同日、同名次）
        frame = panel.dropna(subset=["factor", "close"]).copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
        close = close.where(close > 0).sort_index()
        factor = frame.pivot_table(index="date", columns="code", values="factor", aggfunc="last")
        factor = factor.reindex(index=close.index, columns=close.columns)
        rankings = {d: list(sub.sort_values("factor", ascending=False)["code"])
                    for d, sub in frame.groupby("date")}
        return cls(label=label, dates=list(close.index), codes=list(close.columns),
                   price=close.to_numpy(dtype=float),
                   factor=factor.to_numpy(dtype=float),
                   rankings=rankings,
                   cidx={c: i for i, c in enumerate(close.columns)})


def month_index(dates: Sequence[pd.Timestamp]) -> list[int]:
    return [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]


def event_indices(n_days: int, step: int) -> list[int]:
    """每隔 ``step`` 个交易日取一个调仓日（首日建仓也算一次）。"""
    if step < 1:
        raise ValueError("step 必须 ≥1")
    return list(range(0, max(int(n_days), 1), int(step)))


def monthly_event_indices(dates: Sequence[pd.Timestamp]) -> list[int]:
    """自然月边界：与 `hold_band.nav_with_band(period=1)` 的调仓日判定一致。"""
    idx = month_index(dates)
    out = [0]
    for i in range(1, len(dates)):
        if idx[i] != idx[i - 1]:
            out.append(i)
    return out


def picks_at(w: Window, i: int, top_n: int = TOP_N) -> list[str]:
    ranking = w.rankings.get(w.dates[i]) or []
    return [c for c in ranking[:top_n] if c in w.cidx]


def rotation_sets(prev: Sequence[str], cur: Sequence[str]) -> tuple[list[str], list[str]]:
    """(新进, 被换掉)：顺序保留名单顺序，便于复现。"""
    prev_set, cur_set = set(prev), set(cur)
    return [c for c in cur if c not in prev_set], [c for c in prev if c not in cur_set]


# ── 逐次换手（与 freq_ladder 同一机制） ─────────────────────────────────────
def turnover_series(w: Window, events: Sequence[int],
                    top_n: int = TOP_N) -> list[float]:
    """等权 top_n 按给定调仓日重置的逐日 Σ|Δw|（价格漂移照算，成本按 0 计）。

    非调仓日填 0.0，下标与 ``w.dates`` 对齐；月度档必须与
    `hold_band.nav_with_band(turns_out=...)` 逐位相同。
    """
    vals = np.zeros(len(w.codes))
    held: list[str] = []
    turns: list[float] = []
    event_set = set(int(i) for i in events)
    for i in range(len(w.dates)):
        if i > 0 and held:
            for c in held:
                j = w.cidx[c]
                p0, p1 = w.price[i - 1, j], w.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        turn = 0.0
        if i in event_set:
            picks = picks_at(w, i, top_n)
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(w.codes))
                for c in picks:
                    new_vals[w.cidx[c]] = target
                turn = float(sum(abs(new_vals[w.cidx[c]] - vals[w.cidx[c]])
                                 for c in set(held) | set(picks)) / total)
                vals = new_vals
                held = picks
        turns.append(turn)
    return turns


# ── 后续超额 ────────────────────────────────────────────────────────────────
def forward_excess(w: Window, i: int, h: int, codes: Sequence[str],
                   with_coverage: bool = False) -> Any:
    """``codes`` 从第 i 日收盘到第 i+h 日收盘的超额（减池内全部可比票等权收益）。

    窗口末端不足 h 天返回空；缺价/停牌的票剔除，``with_coverage`` 时同时给出计数。
    """
    j = int(i) + int(h)
    if h <= 0 or j >= len(w.dates):
        return ([], {"asked": len(codes), "measured": 0}) if with_coverage else []
    p0, p1 = w.price[i], w.price[j]
    valid = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
    out: list[float] = []
    if not bool(valid.any()):
        return (out, {"asked": len(codes), "measured": 0}) if with_coverage else out
    pool_ret = float(np.mean(p1[valid] / p0[valid] - 1.0))
    for c in codes:
        k = w.cidx[c]
        if not valid[k]:
            continue
        out.append(float(p1[k] / p0[k] - 1.0) - pool_ret)
    if with_coverage:
        return out, {"asked": len(codes), "measured": len(out)}
    return out


def agg(values: Sequence[float]) -> dict[str, Any]:
    """一列「每期一个观测」的均值/波动/t/胜率；样本 <2 时 t=None。"""
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean": None, "t": None, "hit": None, "median": None}
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if arr.size > 1 else None
    t = float(mean / (sd / math.sqrt(arr.size))) if (sd is not None and sd > 0) else None
    return {"n": int(arr.size), "mean": mean, "t": t,
            "hit": float((arr > 0).mean()), "median": float(np.median(arr))}


def nonoverlap_stride(gap_days: float, h: int) -> int:
    """窗口长度 h 与期距 gap 重叠多少期：取每 stride 期一个，保证窗口不重叠。"""
    if gap_days <= 0:
        return 1
    return max(1, int(math.ceil(h / gap_days)))


def median_gap(events: Sequence[int]) -> float:
    if len(events) < 2:
        return 0.0
    return float(np.median(np.diff(np.asarray(events, dtype=float)) ))


# ── 事件表 ──────────────────────────────────────────────────────────────────
def event_table(w: Window, events: Sequence[int], turns: Sequence[float],
                top_n: int = TOP_N) -> dict[str, Any]:
    """逐次换手的明细：新进/被换掉的个数、换手、以及各时距的单边均值超额。"""
    rows: list[dict[str, Any]] = []
    prev: list[str] = []
    truncated = {h: 0 for h in HORIZONS}
    coverage = {h: {"asked": 0, "measured": 0} for h in HORIZONS}
    for i in events:
        cur = picks_at(w, i, top_n)
        if prev:
            entered, dropped = rotation_sets(prev, cur)
            row: dict[str, Any] = {"i": int(i), "date": str(w.dates[i].date()),
                                   "n_entered": len(entered), "n_dropped": len(dropped),
                                   "turn": float(turns[i]) if i < len(turns) else 0.0,
                                   "by_h": {}}
            for h in HORIZONS:
                e, c_e = forward_excess(w, i, h, entered, with_coverage=True)
                d, c_d = forward_excess(w, i, h, dropped, with_coverage=True)
                coverage[h]["asked"] += c_e["asked"] + c_d["asked"]
                coverage[h]["measured"] += c_e["measured"] + c_d["measured"]
                if not e and not d:
                    truncated[h] += 1
                row["by_h"][str(h)] = {"e": float(np.mean(e)) if e else None,
                                       "d": float(np.mean(d)) if d else None,
                                       "n_e": len(e), "n_d": len(d)}
            rows.append(row)
        prev = cur
    return {"rows": rows, "truncated": {str(h): truncated[h] for h in HORIZONS},
            "coverage": {str(h): coverage[h] for h in HORIZONS}}


def horizon_stats(rows: Sequence[dict[str, Any]], h: int,
                  stride: int = 1) -> dict[str, Any]:
    """一个频率 × 一个时距：单边两列 + 配对「新旧差」；另给非重叠子样本的 t。"""
    def col(key: str) -> list[float]:
        return [float(r["by_h"][str(h)][key]) for r in rows
                if r["by_h"][str(h)][key] is not None]

    def paired() -> list[float]:
        return [float(r["by_h"][str(h)]["e"]) - float(r["by_h"][str(h)]["d"]) for r in rows
                if r["by_h"][str(h)]["e"] is not None and r["by_h"][str(h)]["d"] is not None]

    e_series, d_series, s_series = col("e"), col("d"), paired()
    sub = s_series[::max(1, int(stride))] if s_series else []
    out: dict[str, Any] = {"entered": agg(e_series), "dropped": agg(d_series),
                           "spread": agg(s_series), "spread_indep": agg(sub),
                           "stride": max(1, int(stride)), "spread_ratio": None}
    if out["spread"]["mean"] is not None and BREAKEVEN_SPREAD_BP > 0:
        out["spread_ratio"] = out["spread"]["mean"] * 1e4 / BREAKEVEN_SPREAD_BP
    # 每次换手的成本与毛增益（权重近似 n / top_n，等权口径）
    turn_sum, cost_bp, gain_bp = 0.0, 0.0, 0.0
    measured = 0
    for r in rows:
        cell = r["by_h"][str(h)]
        if cell["e"] is None or cell["d"] is None:
            continue
        measured += 1
        turn_sum += r["turn"]
        cost_bp += r["turn"] * BREAKEVEN_TURN_UNIT_BP
        gain_bp += (r["n_entered"] / TOP_N) * cell["e"] * 1e4 \
            - (r["n_dropped"] / TOP_N) * cell["d"] * 1e4
    out["trade"] = {"n": measured, "turn_sum": round(turn_sum, 4),
                    "cost_bp": round(cost_bp, 2), "gain_bp": round(gain_bp, 2),
                    "net_bp": round(gain_bp - cost_bp, 2),
                    "turn_avg": round(turn_sum / max(1, len(rows)), 3)}
    return out


def window_block(w: Window, top_n: int = TOP_N) -> dict[str, Any]:
    dates = w.dates
    schedules = {"weekly": event_indices(len(dates), WEEKLY_STEP),
                 "monthly": monthly_event_indices(dates)}
    block: dict[str, Any] = {"label": w.label,
                             "window": [str(dates[0].date()), str(dates[-1].date())],
                             "n_days": len(dates), "n_codes": len(w.codes), "freq": {}}
    for freq, events in schedules.items():
        turns = turnover_series(w, events, top_n)
        table = event_table(w, events, turns, top_n)
        gap = median_gap(events)
        by_h = {h: horizon_stats(table["rows"], h, nonoverlap_stride(gap, h))
                for h in HORIZONS}
        block["freq"][freq] = {
            "n_events": len(events), "n_trades": len(table["rows"]),
            "turnover_sum": round(float(sum(turns)), 4),
            "turnover_avg_per_trade": round(
                float(np.mean([r["turn"] for r in table["rows"]])) if table["rows"] else 0.0, 3),
            "median_gap_days": round(gap, 2),
            "avg_entered": round(float(np.mean([r["n_entered"] for r in table["rows"]])), 2)
            if table["rows"] else 0.0,
            "avg_dropped": round(float(np.mean([r["n_dropped"] for r in table["rows"]])), 2)
            if table["rows"] else 0.0,
            "rotation_share": round(
                float(np.mean([r["n_entered"] for r in table["rows"]]) / top_n), 3)
            if table["rows"] else 0.0,
            "by_h": {str(h): by_h[h] for h in HORIZONS},
            "coverage": table["coverage"], "truncated": table["truncated"],
        }
    block["stability"] = stability(w)
    return block


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 10:
        return None
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def stability(w: Window, top_n: int = TOP_N) -> dict[str, Any]:
    """排名自相关与 top_n 留存率：按 score_stability 的定义在全部相邻日配对重算。"""
    out: dict[str, Any] = {}
    n = len(w.dates)
    for h in HORIZONS:
        rhos: list[float] = []
        keeps: list[float] = []
        for i in range(n - h):
            a, b = w.factor[i], w.factor[i + h]
            mask = np.isfinite(a) & np.isfinite(b)
            rho = _spearman(a[mask], b[mask])
            if rho is not None:
                rhos.append(rho)
            t_i = w.rankings.get(w.dates[i]) or []
            t_j = w.rankings.get(w.dates[i + h]) or []
            if t_i and t_j:
                keeps.append(len(set(t_i[:top_n]) & set(t_j[:top_n])) / top_n)
        out[str(h)] = {"rho": float(np.mean(rhos)) if rhos else None,
                       "n_pairs": len(rhos),
                       "keep": float(np.mean(keeps)) * 100 if keeps else None}
    return out


# ── 守门 ────────────────────────────────────────────────────────────────────
def bench_parity(w: Window, events: Sequence[int], turns: Sequence[float],
                 top_n: int = TOP_N) -> dict[str, Any]:
    """月度档：本脚本的逐日换手必须与 `hold_band.nav_with_band` 逐位相同。"""
    mkt = hb.Market(dates=w.dates, codes=w.codes, price=w.price, rankings=dict(w.rankings),
                    cidx=w.cidx)
    ref_turns: list[float] = []
    hb.nav_with_band(mkt, top_n=top_n, turns_out=ref_turns, stats_out={})
    n = min(len(ref_turns), len(turns))
    d = np.abs(np.asarray(ref_turns[:n], dtype=float) - np.asarray(turns[:n], dtype=float))
    return {"max_abs_diff": float(d.max()) if n else 0.0, "n": int(n)}


def gates(blocks: dict[str, dict[str, Any]],
          parity: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for tag, b in blocks.items():
        for freq in ("weekly", "monthly"):
            got = b["freq"][freq]["turnover_sum"]
            exp = TURN_ANCHOR[tag][freq]
            tol = TURN_ANCHOR_TOL[freq]
            checks.append({"name": f"{b['label']}·{freq} 双边换手", "got": got,
                           "expected": exp, "diff": round(abs(got - exp), 6), "tol": tol,
                           "ok": bool(abs(got - exp) <= tol)})
        if tag != "reference":
            continue  # ρ / 留存锚点只有参照窗的落盘值（score_stability_2026）
        st = b["stability"]
        for h in HORIZONS:
            got = st[str(h)]["rho"]
            exp = RHO_STORED[h]
            checks.append({"name": f"{b['label']}·ρ({h}日)",
                           "got": None if got is None else round(got, 4), "expected": exp,
                           "diff": None if got is None else round(abs(got - exp), 4),
                           "tol": RHO_TOL,
                           "ok": bool(got is not None and abs(got - exp) <= RHO_TOL)})
            got_k = st[str(h)]["keep"]
            exp_k = KEEP_STORED[h]
            checks.append({"name": f"{b['label']}·留存({h}日)",
                           "got": None if got_k is None else round(got_k, 1), "expected": exp_k,
                           "diff": None if got_k is None else round(abs(got_k - exp_k), 2),
                           "tol": KEEP_TOL,
                           "ok": bool(got_k is not None and abs(got_k - exp_k) <= KEEP_TOL)})
    for tag, c in parity.items():
        checks.append({"name": f"{tag} 月度换手与 nav_with_band 逐日一致",
                       "got": c["max_abs_diff"], "expected": 0.0, "diff": c["max_abs_diff"],
                       "tol": 1e-12, "ok": bool(c["max_abs_diff"] < 1e-12)})
    return checks


# ── 判读 ────────────────────────────────────────────────────────────────────
def group_tests(blocks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """两窗 × 两频率 × 四时距 = 16 组；判据是「新旧差」的 t。"""
    out: list[dict[str, Any]] = []
    for tag, b in blocks.items():
        for freq in ("weekly", "monthly"):
            for h in HORIZONS:
                cell = b["freq"][freq]["by_h"][str(h)]
                sp = cell["spread"]
                out.append({"tag": tag, "label": b["label"],
                            "freq": freq, "h": h, "n": sp["n"],
                            "mean_bp": None if sp["mean"] is None else sp["mean"] * 1e4,
                            "t": sp["t"], "t_indep": cell["spread_indep"]["t"],
                            "n_indep": cell["spread_indep"]["n"],
                            "ratio": cell["spread_ratio"],
                            "pass": bool(sp["t"] is not None and abs(sp["t"]) >= T_CRIT)})
    return out


def conclusions(blocks: dict[str, dict[str, Any]],
                tests: list[dict[str, Any]], gates_ok: bool) -> list[str]:
    out: list[str] = []
    if not gates_ok:
        out.append("守门未过（换手序列或排名自相关对不上落盘锚点），本报告数字全部作废。")
        return out
    ref, ind = blocks["reference"], blocks["under_test"]
    rw, rm = ref["freq"]["weekly"], ref["freq"]["monthly"]
    iw, im = ind["freq"]["weekly"], ind["freq"]["monthly"]

    out.append(
        f"周度多付的换手**不是「每次换得更多」**：参照窗周度单次换进 {rw['avg_entered']}/30"
        f"（{rw['rotation_share']:.0%}，单次 Σ|Δw| {rw['turnover_avg_per_trade']:.2f} = 满仓对倒的 "
        f"{rw['turnover_avg_per_trade'] / 2:.0%}），月度换进 {rm['avg_entered']}/30"
        f"（{rm['rotation_share']:.0%}，Σ|Δw| {rm['turnover_avg_per_trade']:.2f}）；"
        f"{rw['turnover_sum']:.2f} vs {rm['turnover_sum']:.2f} 的 "
        f"{rw['turnover_sum'] / rm['turnover_sum']:.2f} 倍全部来自次数"
        f"（{rw['n_trades']} 次 vs {rm['n_trades']} 次）。独立窗同形：{iw['n_trades']} 次"
        f"Σ|Δw| {iw['turnover_avg_per_trade']:.2f} vs {im['n_trades']} 次"
        f" {im['turnover_avg_per_trade']:.2f}。")

    # 成本与点估计：周度按自然持有期 5 日结算，月度按 20 日（≈21）
    for tag, b, wh, mh in (("参照窗", ref, 5, 20), ("独立窗", ind, 5, 20)):
        w_tr = b["freq"]["weekly"]["by_h"][str(wh)]["trade"]
        m_tr = b["freq"]["monthly"]["by_h"][str(mh)]["trade"]
        w_sp = b["freq"]["weekly"]["by_h"][str(wh)]["spread"]["mean"]
        m_sp = b["freq"]["monthly"]["by_h"][str(mh)]["spread"]["mean"]
        w_ratio = b["freq"]["weekly"]["by_h"][str(wh)]["spread_ratio"]
        m_ratio = b["freq"]["monthly"]["by_h"][str(mh)]["spread_ratio"]
        out.append(
            f"{tag}（各自自然持有期：周度 {wh} 日、月度 {mh} 日）：周度 {w_tr['n']} 次 × 成本 "
            f"{w_tr['cost_bp'] / max(1, w_tr['n']):.1f}bp = 累计 {w_tr['cost_bp']:.0f}bp，"
            f"新旧差 {_bp(w_sp)}（门槛的 {_ratio(w_ratio)}）；月度 {m_tr['n']} 次 × "
            f"{m_tr['cost_bp'] / max(1, m_tr['n']):.1f}bp = 累计 {m_tr['cost_bp']:.0f}bp，"
            f"新旧差 {_bp(m_sp)}（门槛的 {_ratio(m_ratio)}）。")

    n_pass = sum(1 for t in tests if t["pass"])
    t_max = max((abs(t["t"]) for t in tests if t["t"] is not None), default=0.0)
    t_max_ind = max((abs(t["t_indep"]) for t in tests if t["t_indep"] is not None), default=0.0)
    out.append(f"16 组「新旧差」里 {n_pass} 组 |t| ≥ {T_CRIT}，最大 |t| = {t_max:.2f}；"
               f"非重叠子样本最大 |t| = {t_max_ind:.2f}。")
    if n_pass == 0:
        pos = sum(1 for t in tests if t["mean_bp"] is not None and t["mean_bp"] > 0)
        neg = sum(1 for t in tests if t["mean_bp"] is not None and t["mean_bp"] <= 0)
        out.append(
            f"**判据：无区分度。** 16 组无一达到 {T_CRIT}——新进票与被换掉票的后续超额在统计上"
            f"不可区分。16 组里点估计为正 {pos} 组、为负 {neg} 组，符号本身就不稳定；"
            "也就是说周度多付的那 3.3 倍换手，在样本内**既不能被证明买到了收益，"
            "也不能被证明只买了噪音**，只能按「无区分度」处理。")
    else:
        strong = [f"{t['label'][:3]}·{'周' if t['freq'] == 'weekly' else '月'}·{t['h']}日"
                  for t in tests if t["pass"]]
        out.append(f"**判据：整体仍记「无区分度」**——达到 {T_CRIT} 的只有 "
                   + "、".join(strong) + f"；其余 {16 - n_pass} 组仍在 {T_CRIT} 以下，"
                   f"非重叠子样本的 t 更小（最大 {t_max_ind:.2f}），不能据此说周度买到了 alpha。")

    out.append(
        f"门槛与换手大小无关：一次换手要打平，新旧差必须 ≥ 2×13.615 = "
        f"{BREAKEVEN_SPREAD_BP:.2f}bp（换进/换掉两侧权重各约 Σ|Δw|/2，成本是 Σ|Δw|×13.615bp）。"
        "周度每 5 天就要交一次这个门槛，月度有 21 天去拉同一个数——**频率越高，门槛越难达到**；"
        "「每次只换掉 78%」改变不了这一点，因为门槛与 Σ|Δw| 成正比、并不随换手大小变。")

    out.append(
        f"时距只能在各自自然持有期上读：周度在 20 日窗口里已经又换了 4 次仓，"
        f"月度在 1/5/10 日的窗口还没走完一个持有期。周度 5 日、月度 20 日的读数才是可比的一对，"
        f"其余格子只用来看衰减形状。")


    w5 = rw["by_h"]["5"]
    out.append(
        "与排名自相关并排：ρ(1/5/10/20) = "
        + "/".join(f"{ref['stability'][str(h)]['rho']:.2f}" for h in HORIZONS)
        + f"（自算并与 `score_stability_2026` 对账通过）；第 5 日只剩 "
        f"{ref['stability']['5']['rho']:.2f} 的排序信息，周度却要在这 5 天里挣出 "
        f"{BREAKEVEN_SPREAD_BP:.2f}bp 才能打平。点估计的新旧差 "
        f"{_bp(w5['spread']['mean'])}（门槛的 {_ratio(w5['spread_ratio'])}），"
        + ("幅度上看着够，" if (w5["spread_ratio"] or 0) >= 1.0 else "幅度也不够，")
        + f"但 t = {_t(w5['spread']['t'])}——统计上撑不住。"
        "所以「排名漂移」和「漂出来的票能赚钱」是两件事，前者不能推出后者。")
    return out


def _bp(v: float | None, digits: int = 1) -> str:
    return "—" if v is None else f"{v * 1e4:+.{digits}f}bp"


def _bp_plain(v: float | None, digits: int = 1) -> str:
    return "—" if v is None else f"{v:.{digits}f}bp"


def _ratio(v: float | None) -> str:
    return "—" if v is None else f"{v:.0%}"


def _t(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:+.2f}" + ("" if abs(v) >= T_CRIT else "†")


def _pct(v: float | None, digits: int = 0) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _num(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


# ── 主流程 ──────────────────────────────────────────────────────────────────
def run(data_dir: str = "data", top_n: int = TOP_N) -> dict[str, Any]:
    panel_ref, n_codes_ref = hb.load_panel(data_dir, top_n)
    ref = Window.from_panel(panel_ref, f"参照窗 {ov.OOS_START}~{ov.OOS_END}")

    raw = ov.load_raw_panel(ov.load_universe(ov.UNIVERSE_N, data_dir), data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        raise SystemExit("oos_ledger 里没有 verdict.passed 的因子，无法复验。")
    built = qw.build_window(raw, items, *qw.WINDOW_UNDER_TEST, top_n)
    ind = Window.from_panel(built["panel"],
                            f"独立窗 {qw.WINDOW_UNDER_TEST[0]}~{qw.WINDOW_UNDER_TEST[1]}")

    blocks = {"reference": window_block(ref, top_n),
              "under_test": window_block(ind, top_n)}
    blocks["reference"]["n_codes"] = n_codes_ref
    blocks["under_test"]["n_codes"] = built["n_codes"]

    parity: dict[str, dict[str, Any]] = {}
    for tag, w in (("reference", ref), ("under_test", ind)):
        events = monthly_event_indices(w.dates)
        parity[tag] = bench_parity(w, events, turnover_series(w, events, top_n), top_n)

    checks = gates(blocks, parity)
    gates_ok = all(c["ok"] for c in checks)
    payload: dict[str, Any] = {
        "meta": {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "command": "research/rotation_signal.py",
                 "top_n": top_n, "universe_n": ov.UNIVERSE_N, "n_factors": len(items),
                 "horizons": list(HORIZONS), "weekly_step": WEEKLY_STEP,
                 "breakeven_turn_unit_bp": BREAKEVEN_TURN_UNIT_BP,
                 "breakeven_spread_bp": BREAKEVEN_SPREAD_BP,
                 "t_crit": T_CRIT, "promotion_allowed": False},
        "windows": blocks, "gates": checks, "gates_ok": gates_ok, "tests": group_tests(blocks),
    }
    payload["conclusion"] = conclusions(blocks, payload["tests"], gates_ok)
    return payload


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ref, ind = payload["windows"]["reference"], payload["windows"]["under_test"]
    lines: list[str] = []
    lines.append("# 换手买到了什么：新进票 vs 被换掉票的后续超额（2026，q-215）\n")
    lines.append(f"> 自动生成，勿手改。重跑：`python research/rotation_signal.py`\n"
                 f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 无缓冲带｜"
                 f"时距 {', '.join(str(h) for h in HORIZONS)} 个交易日｜"
                 f"周度 = 每 {WEEKLY_STEP} 个交易日\n")
    lines.append("> 样本内、非 PIT、当前池；不改 `strategy/`；`promotion_allowed=false`，"
                 "不是收益预测。† = |t| < 1.96。\n")

    lines.append("\n## 结论（读这段就够）\n")
    for item in payload["conclusion"]:
        lines.append(f"- {item}\n")

    lines.append("\n## 一、守门：先证明我量的就是 `freq_ladder` 那条换手序列\n")
    lines.append("| 对账项 | 本脚本 | 落盘 | 差 | 容差 | 判定 |\n|---|---|---|---|---|---|\n")
    for c in payload["gates"]:
        lines.append(f"| {c['name']} | {_num(c['got'])} | {_num(c['expected'])} | "
                     f"{_num(c['diff'])} | {c['tol']} | {'通过' if c['ok'] else '**未过**'} |\n")
    lines.append(f"\n判定：{'全部通过' if payload['gates_ok'] else '**未过 → 下列数字作废**'}。"
                 "锚点：换手 = `freq_ladder_2026.md` / `alpha_power_2026.json` / "
                 "`quarterly_window_2024.json`；ρ 与留存 = `score_stability_2026.md`"
                 "（同一窗、同池、top 30）。\n")

    lines.append("\n## 二、两窗 × 两频率：新进 / 被换掉票的后续超额\n")
    for w in (ref, ind):
        lines.append(f"\n### {w['label']}（{w['n_days']} 个交易日、{w['n_codes']} 只）\n\n")
        lines.append("| 频率 | 时距(日) | 期数 | 新进票超额（均值/ t / 胜率） | "
                     "被换掉票超额（均值/ t / 胜率） | 新旧差 | 差 t | 非重叠 t (n) | 差/门槛 |\n")
        lines.append("|---|---|---|---|---|---|---|---|---|\n")
        for freq, name in (("weekly", "周度"), ("monthly", "月度")):
            block = w["freq"][freq]
            for h in HORIZONS:
                c = block["by_h"][str(h)]
                e, d, s = c["entered"], c["dropped"], c["spread"]
                lines.append(
                    f"| {name} | {h} | {s['n']} | {_bp(e['mean'])} / {_t(e['t'])} / "
                    f"{_pct(e['hit'])} | {_bp(d['mean'])} / {_t(d['t'])} / {_pct(d['hit'])} | "
                    f"{_bp(s['mean'])} | {_t(s['t'])} | {_t(c['spread_indep']['t'])} "
                    f"({c['spread_indep']['n']}) | {_ratio(c['spread_ratio'])} |\n")
        wf, mf = w["freq"]["weekly"], w["freq"]["monthly"]
        lines.append(f"\n单次换进/换掉：周度 {wf['avg_entered']}/30（{wf['rotation_share']:.0%}）"
                     f"Σ|Δw| {wf['turnover_avg_per_trade']:.2f}、{wf['n_trades']} 次、累计 "
                     f"{wf['turnover_sum']:.2f}；月度 {mf['avg_entered']}/30"
                     f"（{mf['rotation_share']:.0%}）Σ|Δw| "
                     f"{mf['turnover_avg_per_trade']:.2f}、{mf['n_trades']} 次、累计 "
                     f"{mf['turnover_sum']:.2f}。\n")

    lines.append("\n## 三、每次换手的成本 vs 新旧差（各自自然持有期）\n")
    lines.append("单位 13.615bp/**单位 Σ|Δw|**（= 27.2bp/轮买卖）。每次换手成本 = 本次 Σ|Δw| × "
                 "13.615bp；新旧差是「换进票 − 被换掉票」的后续超额差（每期一个观测、"
                 f"对票取均值）。两侧权重各约 Σ|Δw|/2，所以打平需要新旧差 ≥ "
                 f"**{BREAKEVEN_SPREAD_BP:.2f}bp**——这个门槛不随换手大小变。\n\n")
    lines.append("| 窗口 | 频率 | 时距(日) | 次数 | 平均 Σ|Δw| | 成本 bp/次 | 累计成本 bp | "
                 "新旧差 bp | 门槛倍数 |\n")
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for w in (ref, ind):
        for freq, name, h in (("weekly", "周度", 5), ("monthly", "月度", 20)):
            c = w["freq"][freq]["by_h"][str(h)]
            tr = c["trade"]
            lines.append(f"| {w['label'][:3]} | {name} | {h} | {tr['n']} | {tr['turn_avg']:.2f} | "
                         f"{tr['cost_bp'] / max(1, tr['n']):.1f} | {tr['cost_bp']:.0f} | "
                         f"{_bp(c['spread']['mean'])} | {_ratio(c['spread_ratio'])} |\n")
    lines.append("\n时距只在自己的自然持有期上有意义：周度在 20 日窗口里已经又换了 4 次仓，"
                 "月度在 5 日窗口里还没走完一个持有期。\n")

    lines.append("\n## 四、与排名自相关并排（参照窗，周度）\n")
    st = ref["stability"]
    lines.append("| 时距(日) | ρ（自算） | 留存率（自算） | 周度新进超额 | 被换掉超额 | "
                 "新旧差 | 差 t |\n")
    lines.append("|---|---|---|---|---|---|---|\n")
    for h in HORIZONS:
        c = ref["freq"]["weekly"]["by_h"][str(h)]
        lines.append(f"| {h} | {st[str(h)]['rho']:.2f} | {st[str(h)]['keep']:.1f}% | "
                     f"{_bp(c['entered']['mean'])} | {_bp(c['dropped']['mean'])} | "
                     f"{_bp(c['spread']['mean'])} | {_t(c['spread']['t'])} |\n")
    lines.append("\nρ 与留存率在本窗按 `score_stability` 的定义重算（全部相邻日配对），"
                 "并已与落盘值对账（见 §一）。\n")

    lines.append("\n## 五、这 16 组里哪些站住\n")
    lines.append("| 窗口 | 频率 | 时距(日) | 期数 | 新旧差(bp) | t | 非重叠 t | 判定 |\n")
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for t in payload["tests"]:
        lines.append(f"| {t['label'][:3]} | {'周度' if t['freq'] == 'weekly' else '月度'} | "
                     f"{t['h']} | {t['n']} | {_bp_plain(t['mean_bp'])} | {_t(t['t'])} | "
                     f"{_t(t['t_indep'])} | {'≥1.96' if t['pass'] else '无区分度'} |\n")

    lines.append("\n## 六、口径与局限\n")
    lines.append("- **t 是上限**：一期一个观测，相邻期票高度重叠（周度 5 日窗口重叠 4 天）；"
                 "表里另给非重叠子样本 t（每 stride 期取一期），那一列才是保守读数。\n")
    lines.append("- **超额基准是池内等权**（全部可比票），不是因子中性组合；个股超额含行业/风格"
                 "暴露，未解构。\n")
    lines.append("- **停牌/缺价直接剔除**：每个时距记了 ask/measured（JSON `coverage`），"
                 "卖端可执行性另见 q-211。\n")
    lines.append("- **换手机制**：等权重置 + 价格漂移，与 `freq_ladder` 同源；不含冲击成本、"
                 "涨跌停、部分成交。\n")
    lines.append("- 两窗都是样本内（独立窗正是这批因子被挑出来的区间）；"
                 "`promotion_allowed=false`，不得作为晋升或实盘依据。\n")
    return "".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="换手买到了什么（q-215）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)
    payload = run(args.data_dir)
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    for c in payload["gates"]:
        print(f"[gate] {c['name']}: got={c['got']} exp={c['expected']} ok={c['ok']}", flush=True)
    print(f"gates_ok={payload['gates_ok']}｜写入 {args.md_out}", flush=True)
    return 0 if payload["gates_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
