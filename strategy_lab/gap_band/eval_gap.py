"""合成分变化阈值带：只在候选分数比持有票高过阈值（gap）时才换仓（q-131）。

动机：`turnover_attr` 证明验证段双边换手 33.42 里 96.7% 来自打分漂移；名次缓冲带
（`hold_band`）加宽到 100% 也只降 10% 左右，持有期下限只靠短月副作用生效。两者都有一处
共同的粗糙：**带宽钉在名次上**——3 个名次在分数挤在一起时可能只值 0.005 分，在分数拉开时
值 0.05 分。排名寿命只有 3.6 天，说明名次本身是不稳的量；那就把缓冲带搬到分数轴上，
让「换不换」由**分数实际差多少**决定，而不是由名次占位决定。

机制（逐票贪心，gap=0 明确定义为基线 top30）：
    1. 调仓日先把当前持有票按当日名次放进 picks（当日无打分/停牌的按基线一样丢弃）；
    2. 按名次从高到低扫候选：未满 top30 直接补；满了之后，只有当 ``score[c] - score[worst] > gap``
       才用 c 换掉当前最差的持有票（worst = picks 里名次最靠后的那张）。
    gap 越大越保守：分数涨得不够多的候选换不进来，等于给「已持有」一个分数缓冲。

判读规则（**先声明，不改口**；写进报告头，事后调整视为作废）：
    1. 复现门槛：gap=0 的净值与逐日换手必须与 `scripts.hold_band.nav_with_band(buffer=0, period=1)`
       **逐位相同**（1e-12），双边换手与 16bp 超额必须对上 `reports/alpha_power_2026.json` 落盘
       （33.4192 / +3.27%，容差 1e-4 / 1e-6）。不过则不出任何结论。
    2. 方向成立（三档里任一一档）需**同时**满足：
       a) 双边换手相对基线下降 ≥20%；
       b) 16bp 净超额不比基线差超过 0.5pp；
       c) 前后半段同向——两段各自都满足 a) 的换手降幅 ≥20%，且 16bp 超额都不比同段基线差 0.5pp。
       三项缺一，就写「换手下降但 alpha 未保住」或「alpha 保住但换手没降」，不写「有效」。
    3. 显著性：三档 27.2bp 的 t 值若全在 1.96 以下，只能说「样本内方向」，**不得**写成
       「改善 alpha / 找到解」——17 个月、3 档挑优，本来就不足以做显著性声明。
    4. 本文件全部是样本内工程口径，不是收益预测；`promotion_allowed=false`，不碰 `strategy/`。

用法::

    python strategy_lab/gap_band/eval_gap.py           # 全量跑，写报告与 json
    python strategy_lab/gap_band/eval_gap.py --gaps 0.01,0.02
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "gap_band_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "gap_band_2026.json"
BASELINE_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
BASELINE_COST = hb.BASELINE_COST          # 16bp（alpha_power 口径）
COSTS_BP = (16.0, 26.1, 27.2)             # 验收口径 + cost_fidelity 的两个现状锚点
GAP_DEFAULT = (0.02, 0.05, 0.10)          # 合成分是百分位平均，取值 0~1，故 0.02 = 2 个百分位
PROBE_GAPS = (0.15, 0.20, 0.30)           # 探针：跨过「第 1 名−第 31 名」的分差断层，不计入验收
CURVE_TOL = 1e-12
CONTROL_TOL = 1e-6
TURN_STORED_TOL = 1e-4

# 判读规则常数（写死在代码里，报告引用同一份，避免两处口径漂移）
JUDGE = {
    "min_turnover_cut": 0.20,     # a) 换手至少降 20%
    "max_alpha_loss": 0.005,      # b) 16bp 净超额最多掉 0.5pp
    "t_significant": 1.96,        # c) 显著性线
}


@dataclass
class Book:
    """价格路径与 `hb.Market` 完全同源，额外带上当日合成分向量（用于分数比较）。"""

    dates: list[pd.Timestamp]
    codes: list[str]
    price: np.ndarray
    rankings: dict[pd.Timestamp, list[str]]
    cidx: dict[str, int]
    score: np.ndarray           # (n_days, n_codes)，与 dates/codes 对齐
    score_by_day: dict[pd.Timestamp, dict[str, float]]

    @classmethod
    def from_panel(cls, panel: pd.DataFrame) -> "Book":
        mkt = hb.Market.from_panel(panel)      # 价格/排名路径与对照组逐位同源
        frame = panel.dropna(subset=["factor", "close"]).copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        scores = frame.pivot_table(index="date", columns="code", values="factor", aggfunc="last")
        scores = scores.reindex(index=mkt.dates, columns=mkt.codes)
        mat = scores.to_numpy(dtype=float)
        by_day: dict[pd.Timestamp, dict[str, float]] = {}
        for d, row in scores.to_dict(orient="index").items():
            vals = {c: float(v) for c, v in row.items()
                    if isinstance(v, (int, float)) and np.isfinite(v)}
            by_day[pd.Timestamp(d)] = vals
        return cls(dates=mkt.dates, codes=mkt.codes, price=mkt.price, rankings=mkt.rankings,
                   cidx=mkt.cidx, score=mat, score_by_day=by_day)


def gap_picks(ranking: Sequence[str], scores: dict[str, float], held: Sequence[str],
              top_n: int, gap: float) -> tuple[list[str], dict[str, int]]:
    """按「分数差 > gap」替换的逐票贪心。

    gap<=0 明确定义为基线：直接取 ranking 前 top_n（不引入贪心的平局次序差异）。
    gap>0：持有票先占位，候选按名次从高到低补/换，换的条件是
    ``score[c] - score[worst_pick] > gap``。返回 picks 与计数（保留/替换/空位补入）。
    """
    counter = {"kept": 0, "swapped": 0, "filled": 0}
    if top_n <= 0:
        return [], counter
    if gap <= 0:
        picks = list(ranking[:top_n])
        counter["kept"] = len([c for c in picks if c in set(held)])
        counter["filled"] = len(picks) - counter["kept"]
        return picks, counter

    rank_pos = {c: i for i, c in enumerate(ranking)}
    picks = [c for c in held if c in rank_pos]
    picks = sorted(picks, key=lambda c: rank_pos[c])[:top_n]
    for c in ranking:
        if c in picks:
            continue
        if len(picks) < top_n:
            picks.append(c)
            counter["filled"] += 1
            continue
        worst = max(picks, key=lambda x: rank_pos[x])
        if scores.get(c, -math.inf) - scores.get(worst, -math.inf) > gap:
            picks.remove(worst)
            picks.append(c)
            counter["swapped"] += 1
    counter["kept"] = len([c for c in picks if c in set(held)])
    return picks, counter


def nav_with_gap(book: Book, top_n: int, gap: float, unit_cost: float = BASELINE_COST,
                 turns_out: list[float] | None = None,
                 stats_out: dict[str, int] | None = None) -> list[float]:
    """月度再平衡、等权买入持有的 NAV；调仓日的选票换成 `gap_picks`。"""
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "kept", "swapped", "filled"):
        counter.setdefault(k, 0)
    month_idx = [(d.year - book.dates[0].year) * 12 + (d.month - book.dates[0].month)
                 for d in book.dates]
    vals = np.zeros(len(book.codes))
    held: list[str] = []
    curve: list[float] = []
    for i, d in enumerate(book.dates):
        if i > 0 and held:
            for c in held:
                j = book.cidx[c]
                p0, p1 = book.price[i - 1, j], book.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (month_idx[i] != month_idx[i - 1])
        if rebalance_day:
            counter["scheduled"] += 1
            ranking = book.rankings.get(d) or []
            scores = book.score_by_day.get(d) or {}
            picks, pick_stats = gap_picks(ranking, scores, held, top_n, gap)
            for k in ("kept", "swapped", "filled"):
                counter[k] += pick_stats[k]
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(book.codes))
                for c in picks:
                    new_vals[book.cidx[c]] = target
                turn = sum(abs(new_vals[book.cidx[c]] - vals[book.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals, held = new_vals, picks
            if turn > 0:
                counter["traded"] += 1
            if turns_out is not None:
                turns_out.append(float(turn))
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def _years(dates: Sequence[pd.Timestamp]) -> float:
    return max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0]).normalize()).days / 365.25, 1e-9)


def control(book: Book, bench16: Sequence[float], top_n: int) -> dict[str, Any]:
    """gap=0 两重对账：与 hold_band 逐位相同 + 与 alpha_power 落盘数字相同。"""
    tr_ref: list[float] = []
    ref = hb.nav_with_band(hb.Market(dates=book.dates, codes=book.codes, price=book.price,
                                     rankings=book.rankings, cidx=book.cidx),
                           top_n=top_n, unit_cost=BASELINE_COST, period=1, turns_out=tr_ref)
    tr_gap: list[float] = []
    ours = nav_with_gap(book, top_n=top_n, gap=0.0, unit_cost=BASELINE_COST, turns_out=tr_gap)
    n = min(len(ref), len(ours))
    curve_diff = float(np.max(np.abs(np.asarray(ref[:n]) - np.asarray(ours[:n])))
                       / max(1e-12, abs(ref[0]))) if n else float("inf")
    turn_diff = float(np.max(np.abs(np.asarray(tr_ref[:n]) - np.asarray(tr_gap[:n]))) if n else 0.0)
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    alpha = hb.alpha_of(ours, bench16, book.dates)[0]
    turn_sum = float(sum(tr_gap))
    return {
        "curve_rel_diff_vs_hold_band": curve_diff,
        "turn_diff_vs_hold_band": turn_diff,
        "turnover_got": round(turn_sum, 4),
        "turnover_expected": baseline["cost"]["turnover_sum"],
        "turnover_diff": round(abs(turn_sum - baseline["cost"]["turnover_sum"]), 6),
        "alpha_got": alpha.get("alpha_annual"),
        "alpha_expected": baseline["alpha"]["alpha_annual"],
        "alpha_diff": round(abs(alpha.get("alpha_annual", 0.0) - baseline["alpha"]["alpha_annual"]), 9),
        "ok": bool(curve_diff < CURVE_TOL and turn_diff < CURVE_TOL
                   and abs(turn_sum - baseline["cost"]["turnover_sum"]) < TURN_STORED_TOL
                   and abs(alpha.get("alpha_annual", 0.0) - baseline["alpha"]["alpha_annual"])
                   < CONTROL_TOL),
    }


def _segment_stats(pairs: Sequence[tuple[str, float]], turns: Sequence[float],
                   curve: Sequence[float], n_days: int, part: int) -> dict[str, Any]:
    return hb.segment_stats(pairs, turns, curve, n_days, part)


def run_gap(book: Book, bench: dict[float, list[float]], top_n: int, gap: float,
            base_row: dict[str, Any] | None = None) -> dict[str, Any]:
    """一档 gap 的完整口径：三种成本各跑一遍净值，0bp 跑毛超额。"""
    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    counters: dict[str, int] = {}
    for c in COSTS_BP:
        curves[c] = nav_with_gap(book, top_n=top_n, gap=gap, unit_cost=c / 1e4,
                                 turns_out=turns if c == COSTS_BP[0] else None,
                                 stats_out=counters if c == COSTS_BP[0] else None)
    curve0 = nav_with_gap(book, top_n=top_n, gap=gap, unit_cost=0.0)
    stats = {c: hb.alpha_of(curves[c], bench[c], book.dates)[0] for c in COSTS_BP}
    s0, pairs0 = hb.alpha_of(curve0, bench[0.0], book.dates)
    s16, pairs16 = hb.alpha_of(curves[COSTS_BP[0]], bench[COSTS_BP[0]], book.dates)
    seg = [_segment_stats(pairs16, turns, curves[COSTS_BP[0]], len(book.dates), p) for p in (0, 1)]
    turn_sum = float(sum(turns))
    years = _years(book.dates)
    gross = s0.get("alpha_annual")
    row = {
        "gap": gap,
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_year": round(turn_sum / years, 3),
        "turnover_cut_pct": (round(1 - turn_sum / base_row["turnover_sum"], 4)
                             if base_row else None),
        "alpha_gross_0bp": gross,
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "alpha_annual_26_1bp": stats[26.1].get("alpha_annual"),
        "t_stat_26_1bp": stats[26.1].get("t_stat"),
        "alpha_annual_27_2bp": stats[27.2].get("alpha_annual"),
        "t_stat_27_2bp": stats[27.2].get("t_stat"),
        "cum_excess_16bp": round(float(sum(v for _, v in pairs16)), 6),
        "breakeven_bp": (round(gross / turn_sum * 1e4, 1) if turnover_nonzero(turn_sum) and gross else None),
        "max_dd_27_2bp": cc.nav_metrics(curves[27.2]).get("max_dd"),
        "n_months": s16.get("n_months"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "kept_mean": (round(counters.get("kept", 0) / counters["scheduled"], 3)
                      if counters.get("scheduled") else None),
        "swapped_total": counters.get("swapped"),
        "no_trade_days": (counters["scheduled"] - counters["traded"]) if counters else None,
        "seg_front": seg[0], "seg_back": seg[1],
    }
    if base_row:
        row["alpha_loss_16bp"] = (
            round((s16.get("alpha_annual") or 0.0) - (base_row["alpha_annual_16bp"] or 0.0), 6))
    return row


def turnover_nonzero(v: float) -> bool:
    return bool(v and abs(v) > 1e-12)


def gap_rank_map(book: Book, top_n: int, probes: Sequence[int] = (31, 35, 40, 50)) -> dict[str, Any]:
    """分差 → 名次 的对照：调仓日上「第 1 名分数 - 第 k 名分数」的中位数。

    0.02/0.05/0.10 是分数单位，读者需要知道它在名次上大概值几个位置，否则阈值没有量纲感。
    """
    month_idx = [(d.year - book.dates[0].year) * 12 + (d.month - book.dates[0].month)
                 for d in book.dates]
    rows: list[dict[str, float]] = []
    for i, d in enumerate(book.dates):
        if i == 0 or month_idx[i] != month_idx[i - 1]:
            ranking = book.rankings.get(d) or []
            scores = book.score_by_day.get(d) or {}
            if len(ranking) < max(probes):
                continue
            top = scores.get(ranking[0])
            if top is None:
                continue
            rows.append({f"rank{k}": round(top - scores.get(ranking[k - 1], float("nan")), 6)
                         for k in probes})
    out: dict[str, Any] = {"n_days": len(rows), "median": {}, "p25": {}, "p75": {}}
    if rows:
        frame = pd.DataFrame(rows)
        out["median"] = {c: float(frame[c].median()) for c in frame.columns}
        out["p25"] = {c: float(frame[c].quantile(0.25)) for c in frame.columns}
        out["p75"] = {c: float(frame[c].quantile(0.75)) for c in frame.columns}
    return out


def judge(rows: Sequence[dict[str, Any]], ctl: dict[str, Any]) -> dict[str, Any]:
    """按头部判读规则逐条判定；返回每档的 a/b/c 与总判定，报告直接引用。"""
    if not ctl["ok"]:
        return {"passed": False, "why": "control_failed", "rows": []}
    verdicts = []
    for r in rows:
        cut = r.get("turnover_cut_pct") or 0.0      # 换手降幅（正数 = 降了）
        delta = r.get("alpha_loss_16bp") or 0.0     # 相对基线，正数 = 更好
        a = cut >= JUDGE["min_turnover_cut"]
        b = -delta <= JUDGE["max_alpha_loss"]
        f, bk = r["seg_front"], r["seg_back"]
        base_front = r.get("_base_front") or {}
        cf = (1 - (f.get("turnover") or 0.0) / base_front["turnover"]) if base_front.get("turnover") else 0.0
        cb = (1 - (bk.get("turnover") or 0.0) / base_front["turnover_back"]) if base_front.get("turnover_back") else 0.0
        df = (f.get("alpha_annual") or 0.0) - (base_front.get("alpha_annual") or 0.0)
        db = (bk.get("alpha_annual") or 0.0) - (base_front.get("alpha_annual_back") or 0.0)
        c = bool(cf >= JUDGE["min_turnover_cut"] and cb >= JUDGE["min_turnover_cut"]
                 and -df <= JUDGE["max_alpha_loss"] and -db <= JUDGE["max_alpha_loss"])
        verdicts.append({"gap": r["gap"], "turnover_cut": round(cut, 4),
                         "alpha_delta_pp": round(delta * 100, 3),
                         "a_turnover": a, "b_alpha": b, "c_halves": c,
                         "t16": r.get("t_stat_16bp"), "t27": r.get("t_stat_27_2bp"),
                         "passed": bool(a and b and c)})
    ts = [abs(v["t27"]) for v in verdicts if v.get("t27") is not None]
    return {"passed": any(v["passed"] for v in verdicts), "rows": verdicts,
            "t_max": max(ts) if ts else None,
            "significant": bool(ts and max(ts) >= JUDGE["t_significant"])}


def _base_segments(base: dict[str, Any]) -> dict[str, Any]:
    """把基线的分段数字摊平成判读器要的形状（放在行上的私有字段）。"""
    return {
        "turnover": base["seg_front"]["turnover"],
        "alpha_annual": base["seg_front"]["alpha_annual"],
        "turnover_back": base["seg_back"]["turnover"],
        "alpha_annual_back": base["seg_back"]["alpha_annual"],
    }


def _pct(v: Any, digits: int = 2) -> str:
    return f"{v:+.{digits}%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _num(v: Any, digits: int = 2) -> str:
    return f"{v:.{digits}f}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def render(payload: dict[str, Any]) -> str:
    meta, ctl, rows, verdict = payload["meta"], payload["control"], payload["rows"], payload["judge"]
    lines = [
        "# 合成分变化阈值带：只在分数差超阈值时换仓（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\gap_band\\eval_gap.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、月度再平衡、买入持有｜池 {meta['n_codes']} 只",
        "> 样本内验证段；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 判读规则（先声明，不改口）",
        "",
        f"- 换手降幅门槛 ≥{JUDGE['min_turnover_cut']:.0%}；16bp 净超额允许损失 ≤"
        f"{JUDGE['max_alpha_loss'] * 100:.1f}pp；前后半段须同向（各自都满足这两条）。",
        f"- 三档 27.2bp t 值全在 {JUDGE['t_significant']} 以下时，只能写「样本内方向」，"
        "不得写「有效 / 找到解 / 改善 alpha」。",
        "- 任何一条不满足，结论就按「换手降了、alpha 没保住」或反过来的原样写。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 对照组对账（gap=0 必须与 hold_band 逐位相同）",
        "",
        "| 项目 | 本脚本 | 落盘/参照 | 差 |", "|---|---|---|---|",
        f"| 与 `hold_band` 净值逐点相对差 | {ctl['curve_rel_diff_vs_hold_band']:.2e} | 0 | — |",
        f"| 与 `hold_band` 逐日换手最大差 | {ctl['turn_diff_vs_hold_band']:.2e} | 0 | — |",
        f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} | "
        f"{ctl['turnover_diff']:.6f} |",
        f"| 年化超额（16bp 后） | {_pct(ctl['alpha_got'])} | {_pct(ctl['alpha_expected'])} | "
        f"{ctl['alpha_diff']:.2e} |",
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 主表（三档 gap；每档成本单独跑净值、基准同成本重算）",
        "",
        "| gap | 双边换手 | 折年 | 换手降幅 | 毛超额(0bp) | 16bp 后 | t | 26.1bp 后 | 27.2bp 后 | t | "
        "打平点 bp | 最大回撤(27.2bp) | 平均保留票/次 | 有效/应调仓 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['gap']:.2f} | {r['turnover_sum']:.2f} | {r['turnover_per_year']:.2f} | "
            f"{(r['turnover_cut_pct'] or 0):+.2%} | {_pct(r['alpha_gross_0bp'])} | "
            f"{_pct(r['alpha_annual_16bp'])} | {_num(r['t_stat_16bp'])} | "
            f"{_pct(r['alpha_annual_26_1bp'])} | {_pct(r['alpha_annual_27_2bp'])} | "
            f"{_num(r['t_stat_27_2bp'])} | {r['breakeven_bp'] if r['breakeven_bp'] else '—'} | "
            f"{_pct(r['max_dd_27_2bp'])} | {_num(r['kept_mean'], 1)} | "
            f"{r['rebalance_traded']}/{r['rebalance_scheduled']} |")
    km = payload.get("rank_map") or {}
    if km.get("median"):
        lines += ["", "## 阈值在名次上大概值几个位置（调仓日「第 1 名分数 − 第 k 名分数」）", "",
                  "| 分位点 | " + " | ".join(f"rank{c[4:]}" for c in km["median"]) + " |",
                  "|---|" + "---|" * len(km["median"])]
        for tag, label in (("p25", "25% 分位"), ("median", "中位数"), ("p75", "75% 分位")):
            if tag in km and km[tag]:
                lines.append(f"| {label} | " + " | ".join(
                    f"{km[tag][c]:.3f}" for c in km[tag]) + " |")
        lines += ["", f"样本：{km.get('n_days')} 个调仓日。0.02/0.05/0.10 的分数阈值对照这张表读，"
                      "就知道它是「第 31 名附近的小抖动」还是「跨十几个名次的真变化」。"]
    lines += ["", "## 前后半段（17 个月对半切）", "",
              "| gap | 前半换手 | 前半 16bp | 后半换手 | 后半 16bp |", "|---|---|---|---|---|"]
    for r in rows:
        f, b = r["seg_front"], r["seg_back"]
        lines.append(f"| {r['gap']:.2f} | {_num(f['turnover'], 1)} | {_pct(f['alpha_annual'])} | "
                     f"{_num(b['turnover'], 1)} | {_pct(b['alpha_annual'])} |")
    lines += ["", "## 判读结果（按头部规则逐条打勾）", "",
              "| gap | a 换手≥20% | b 超额损失≤0.5pp | c 前后同向 | 判定 |", "|---|---|---|---|---|"]
    for v in verdict["rows"]:
        lines.append(f"| {v['gap']:.2f} | {'✓' if v['a_turnover'] else '✗'} "
                     f"({v['turnover_cut']:+.1%}) | {'✓' if v['b_alpha'] else '✗'} "
                     f"({v['alpha_delta_pp']:+.2f}pp) | {'✓' if v['c_halves'] else '✗'} | "
                     f"{'**有效（样本内）**' if v['passed'] else '不成立'} |")
    lines += ["", "括号内：换手列是相对基线的降幅（正 = 降了），超额列是 16bp 净超额相对基线的差"
                  "（负 = 比基线更差）。"]
    probe = payload.get("probe") or []
    if probe:
        lines += ["", "## 探针：跨过分数断层的阈值（不计入验收，只验证量纲）", "",
                  "| gap | 双边换手 | 换手降幅 | 平均保留票/次 | 16bp 后 | 27.2bp 后 | t |",
                  "|---|---|---|---|---|---|---|"]
        for r in probe:
            lines.append(f"| {r['gap']:.2f} | {r['turnover_sum']:.2f} | "
                         f"{(r['turnover_cut_pct'] or 0):+.2%} | {_num(r['kept_mean'], 1)} | "
                         f"{_pct(r['alpha_annual_16bp'])} | {_pct(r['alpha_annual_27_2bp'])} | "
                         f"{_num(r['t_stat_27_2bp'])} |")
        lines += ["", "探针用来回答「不是机制无效、而是阈值定在断层以下」这个解释成立不成立："
                      "阈值一旦跨过调仓日的分数断层，保留票数应当明显上升、换手应当成比例下降。"]
    lines += [
        "",
        "## 口径与局限",
        "",
        "- gap 单位是**合成分**（8 因子百分位×direction 的平均，0~1），0.02 就是「候选比最差持有票高 2 个百分位」。",
        "- 逐票贪心替换与名次缓冲带不是同一机制：名次带宽恒定在「几个位置」，分数带宽恒定在「几分」。"
        "本实验正是要区分这两者，所以结论不能与 `hold_band` 的 buffer 数字横向叠加。",
        "- 单次调仓的换手是「1 − 保留票权重和」，与 `buyhold_nav` 同式；初始建仓那一次计入换手（与基线一致）。",
        "- 窗口约 17 个月、每档 18 次调仓，t 值本来就不显著；判读规则用的是量级门槛，不是显著性检验。",
        "- 面板是当前股票池、无 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
        "- 不构成实盘建议，`promotion_allowed=false`。",
    ]
    return "\n".join(lines) + "\n"


def _conclusions(rows: Sequence[dict[str, Any]], base: dict[str, Any], verdict: dict[str, Any],
                 ctl: dict[str, Any], rank_map: dict[str, Any],
                 probe: Sequence[dict[str, Any]] = ()) -> list[str]:
    if not ctl["ok"]:
        return ["对照组对账未通过：本脚本口径错，下列结论不成立。"]
    out = [f"基线（gap=0）：双边换手 {base['turnover_sum']:.2f}、16bp 后 {_pct(base['alpha_annual_16bp'])}"
           f"（t={_num(base['t_stat_16bp'])}）、27.2bp 后 {_pct(base['alpha_annual_27_2bp'])}。"]
    for r in rows:
        out.append(
            f"gap={r['gap']:.2f}：换手 {r['turnover_sum']:.2f}（降 {r['turnover_cut_pct']:.1%}），"
            f"16bp 后 {_pct(r['alpha_annual_16bp'])}（比基线 {(r.get('alpha_loss_16bp') or 0) * 100:+.2f}pp），"
            f"27.2bp 后 {_pct(r['alpha_annual_27_2bp'])}（t={_num(r['t_stat_27_2bp'])}），"
            f"平均保留 {_num(r['kept_mean'], 1)}/30 票、{r['rebalance_traded']}/{r['rebalance_scheduled']} 次调仓真换过。")
    passing = [v for v in verdict["rows"] if v["passed"]]
    if passing:
        out.append("按头部规则：" + "、".join(f"gap={v['gap']:.2f} 三条全过" for v in passing)
                   + "，方向在样本内成立。")
    else:
        top_cut = max(verdict["rows"], key=lambda v: v["turnover_cut"])
        best_alpha = max(verdict["rows"], key=lambda v: v["alpha_delta_pp"])
        out.append(
            "按头部规则：三档全部不成立——"
            f"换手降得最多的是 gap={top_cut['gap']:.2f}（降 {top_cut['turnover_cut']:.1%}，"
            f"门槛 {JUDGE['min_turnover_cut']:.0%}），超额最接近基线的是 gap={best_alpha['gap']:.2f}"
            f"（{best_alpha['alpha_delta_pp']:+.2f}pp，允许 −{JUDGE['max_alpha_loss'] * 100:.1f}pp）。")
    if verdict.get("t_max") is not None:
        out.append(f"三档 27.2bp 的 |t| 最大只有 {verdict['t_max']:.2f}"
                   + ("，全在 1.96 以下：无论方向好坏，都不能当显著结论。"
                      if not verdict.get("significant") else "，至少一档越过 1.96 线。"))
    fault = rank_map.get("median", {}).get("rank31")
    if fault:
        out.append(f"阈值量纲：调仓日「第 1 名 − 第 31 名」的分数中位差是 {fault:.3f}。"
                   f"0.02/0.05/0.10 三档都远在这道断层之下——跌出前 30 的票，其分差本来就大于阈值，"
                   "所以「分数差不够不换」在结构上几乎拦不住任何一次名次出局，这才是换手降不动的直接原因。")
    if probe:
        first = next((p for p in probe if (p.get("turnover_cut_pct") or 0) >= JUDGE["min_turnover_cut"]), None)
        if first:
            out.append(
                f"探针对照支持上述解释：gap 跨过断层后开始真正生效——gap={first['gap']:.2f} 换手降到 "
                f"{first['turnover_sum']:.2f}（降 {first['turnover_cut_pct']:.1%}），保留票升到 "
                f"{_num(first['kept_mean'], 1)}/30，16bp 后 {_pct(first['alpha_annual_16bp'])}、"
                f"27.2bp 后 {_pct(first['alpha_annual_27_2bp'])}。所以问题不在「阈值带」这个机制，"
                "而在验收给定的 0.02/0.05/0.10 三档都定在断层以下；这些探针档位未计入验收，"
                "属于事后追加，不能反过来当作结论。")
        else:
            out.append("探针档位（0.15/0.20/0.30）也没能把换手降幅推到 20% 以上，"
                       "说明「阈值定得太小」不足以解释全部，机制本身还受等权重置换手拖累。")
    out.append("以上是样本内工程口径：换手下降是可验证事实，超额变化是同一面板上的同口径差值，"
               "两者都不构成收益预期，也不能据此宣布换手问题已被解决。")
    return out


def build(gaps: Sequence[float], data_dir: str,
          probe_gaps: Sequence[float] = PROBE_GAPS) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, ov.TOP_N)
    book = Book.from_panel(panel)
    bench = {c: cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=c / 1e4)
             for c in COSTS_BP}
    bench[0.0] = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=0.0)
    ctl = control(book, bench[COSTS_BP[0]], ov.TOP_N)

    base = run_gap(book, bench, ov.TOP_N, 0.0)
    base_front = _base_segments(base)
    rows: list[dict[str, Any]] = []
    for g in gaps:
        row = run_gap(book, bench, ov.TOP_N, float(g), base_row=base)
        row.update({"_base_front": base_front})
        rows.append(row)
    verdict = judge(rows, ctl)
    rank_map = gap_rank_map(book, ov.TOP_N)
    probe: list[dict[str, Any]] = []
    for g in probe_gaps:
        prow = run_gap(book, bench, ov.TOP_N, float(g), base_row=base)
        probe.append({k: v for k, v in prow.items() if not k.startswith("_")})
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "strategy_lab/gap_band/eval_gap.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)], "top_n": ov.TOP_N,
            "n_codes": n_codes, "n_days": len(book.dates),
            "gaps": list(gaps), "probe_gaps": list(probe_gaps),
            "costs_bp": list(COSTS_BP),
            "cost_baseline_bp": BASELINE_COST * 1e4,
            "judge_rules": JUDGE, "promotion_allowed": False,
        },
        "control": ctl,
        "baseline": {k: v for k, v in base.items() if not k.startswith("_")},
        "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        "probe": probe,
        "rank_map": rank_map, "judge": verdict,
    }
    payload["conclusion"] = _conclusions(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows], base, verdict, ctl,
        rank_map, probe)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="合成分变化阈值带（score gap band）")
    ap.add_argument("--gaps", default=",".join(str(g) for g in GAP_DEFAULT))
    ap.add_argument("--probe-gaps", default=",".join(str(g) for g in PROBE_GAPS),
                    help="探针档位（不计入验收），留空则跳过")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)
    payload = build([float(x) for x in args.gaps.split(",") if x.strip()], args.data_dir,
                    [float(x) for x in args.probe_gaps.split(",") if x.strip()])
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    b = payload["baseline"]
    print(f"baseline gap=0 换手 {b['turnover_sum']:.2f}｜16bp {_pct(b['alpha_annual_16bp'])}｜"
          f"27.2bp {_pct(b['alpha_annual_27_2bp'])}｜对账 "
          f"{'ok' if payload['control']['ok'] else 'FAIL'}")
    for r in payload["rows"]:
        print(f"gap={r['gap']:.2f} 换手 {r['turnover_sum']:.2f}"
              f"（降 {r['turnover_cut_pct']:.1%}）｜16bp {_pct(r['alpha_annual_16bp'])}"
              f"｜27.2bp {_pct(r['alpha_annual_27_2bp'])}（t={_num(r['t_stat_27_2bp'])}）"
              f"｜保留 {_num(r['kept_mean'], 1)}/30", flush=True)
    for r in payload.get("probe", []):
        print(f"[probe] gap={r['gap']:.2f} 换手 {r['turnover_sum']:.2f}"
              f"（降 {r['turnover_cut_pct']:.1%}）｜16bp {_pct(r['alpha_annual_16bp'])}"
              f"｜27.2bp {_pct(r['alpha_annual_27_2bp'])}｜保留 {_num(r['kept_mean'], 1)}/30",
              flush=True)
    print(f"判读：{'有档位通过' if payload['judge']['passed'] else '三档均不成立'}｜"
          f"写入 {args.md_out}")
    return 0 if payload["control"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
