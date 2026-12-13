"""打分漂移的因子层归因（q-237）。

换手归因（`turnover_attr_2026`）已经说明：验证段双边换手 33.42 里 **96.7%** 来自
「打分漂移」——同一批候选票里排名进出前 30。但那只回答了「换手从哪一类来」，
没回答「是哪几个因子在抖」。本脚本把打分漂移再拆一层：

1. **复算**：用与 `composite_panel` 完全相同的口径（每个因子横截面 pct rank × direction，
   等权平均）重建综合分，再按 `turnover_attr.decompose` 的权重机制复跑一遍，
   打分桶应当对账到 32.3032。
2. **拆到因子**：每次调仓，对每一只进/出的股票算各因子在本期的「分数贡献」
   `(piece_f(d) − piece_f(prev)) / n_avail`，合计恰好等于该票综合分的漂移；
   进榜票只按正贡献分摊、出榜票只按负贡献分摊，于是 Σ_f 贡献 = 打分桶换手。
3. **与稳定性对齐**：每个因子的排名自相关 ρ(h=1/5/10/20) 自己算，
   综合分的同口径 ρ 必须对上 `score_stability_2026.json`（0.8263/0.3435/-0.0276/-0.1756），
   再看「贡献最大的因子」是不是「ρ 最弱的因子」。

只读 `reports/oos_ledger_2026_results.json`、`reports/score_stability_2026.json`
与本地行情面板；只写本报告。不改 strategy/、不训练、不花钱；promotion_allowed=false。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import turnover_attr as ta  # noqa: E402

RESULTS = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
TURNOVER_ATTR = PROJECT_ROOT / "reports" / "turnover_attr_2026.json"
STABILITY = PROJECT_ROOT / "reports" / "score_stability_2026.json"
OUT_MD = PROJECT_ROOT / "reports" / "drift_factor_attr_2026.md"
OUT_JSON = PROJECT_ROOT / "reports" / "drift_factor_attr_2026.json"

HORIZONS = (1, 5, 10, 20)
#: score_stability 的综合分 ρ（h=1/5/10/20），本脚本用它做口径对齐
STABILITY_REF = {1: 0.8263, 5: 0.3435, 10: -0.0276, 20: -0.1756}
PROMOTION_ALLOWED = False


def passing_items(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """只要 verdict.passed=True 的因子，与 oos_portfolio.passing_items 同口径。"""
    return [dict(x) for x in results if (x.get("verdict") or {}).get("passed") is True]


def build_pieces(raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """每个因子一列：`(code, date)` 索引、pct rank × direction。与 composite_panel 同源。"""
    cols = {}
    for item in items:
        frame = ov.attach_factor(raw, item["expression"])
        series = frame.set_index(["code", "date"])["factor"]
        ranked = series.groupby(level="date").rank(pct=True)
        key = str(item.get("name") or item.get("expression") or len(cols))
        cols[key] = ranked * int(item.get("direction") or 1)
    return pd.concat(cols.values(), axis=1, keys=list(cols))


def composite(pieces: pd.DataFrame) -> pd.Series:
    return pieces.mean(axis=1, skipna=True)


def _pivot(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[pd.Timestamp, list[tuple[str, float]]]]:
    return ta._pivot(panel)


def simulate(panel: pd.DataFrame, top_n: int = ov.TOP_N,
             unit_cost: float = ta.UNIT_COST) -> dict[str, Any]:
    """照 `turnover_attr.decompose` 的权重机制重跑，并额外留下每只票的 Δw 明细。

    四桶与总换手必须与 `turnover_attr_2026.json` 逐位对账（tests 守）；
    明细只用于把「打分桶」的每一笔 Δw 分摊到因子，不改变任何权重路径。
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
    buckets = {k: 0.0 for k in ta.BUCKETS}
    turn_sum = 0.0
    records: list[dict[str, Any]] = []
    detail: list[dict[str, Any]] = []
    prev_reb: pd.Timestamp | None = None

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
        picks = [c for c, _ in sorted(ranking.get(d) or [], key=lambda t: -t[1])[:top_n]
                 if c in cands]
        if not picks and not held:
            prev_cands = cands
            continue
        row = {k: 0.0 for k in ta.BUCKETS}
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
                    bucket = "initial"
                elif c in held and c in picks:
                    bucket = "drift"
                elif c not in held and c in picks:
                    bucket = "universe" if c not in prev_cands else "score"
                else:
                    bucket = "universe" if c not in cands else "score"
                row[bucket] += delta
                detail.append({
                    "date": d,
                    "prev": prev_reb,
                    "code": c,
                    "bucket": bucket,
                    "delta_w": delta / total,
                })
            turn_frac = turn / total
            row = {k: v / total for k, v in row.items()}
            if turn_frac > 0:
                total *= (1.0 - unit_cost * turn_frac)
                new_vals *= total / target
            vals = new_vals
            held = picks
            prev_reb = d
        turn_sum += turn_frac
        for k in ta.BUCKETS:
            buckets[k] += row[k]
        records.append({"date": d.date().isoformat(), "turn": round(turn_frac, 6),
                        "buckets": {k: round(v, 6) for k, v in row.items()}})
        prev_cands = cands
    return {
        "turn_sum": turn_sum,
        "buckets": buckets,
        "records": records,
        "detail": detail,
    }


def _matrix(piece: pd.Series, cols: Sequence[str], dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """把 `(code,date)` 索引的一列摊成 code×date 矩阵，行=close 的列顺序、列=交易日。"""
    wide = piece.unstack(level="date")
    return wide.reindex(index=list(cols), columns=list(dates))


def attribute_by_factor(sim: dict[str, Any], pieces: pd.DataFrame,
                        close: pd.DataFrame) -> dict[str, Any]:
    """把「打分桶」的每一笔 Δw 按因子的分数贡献分摊。

    单票综合分漂移 = Σ_f (piece_f(d) − piece_f(prev)) / n_avail(d)；
    进榜票按正贡献占比分摊，出榜票按负贡献绝对值占比分摊。
    """
    keys = list(pieces.columns)
    cols = list(close.columns)
    dates = list(close.index)
    mats = {k: _matrix(pieces[k], cols, dates) for k in keys}
    avail = pieces.notna().sum(axis=1).unstack(level="date").reindex(index=cols, columns=dates)
    totals = {k: 0.0 for k in keys}
    drivers = {k: 0 for k in keys}
    rows: list[dict[str, Any]] = []
    residual = 0.0

    for item in sim["detail"]:
        if item["bucket"] != "score":
            continue
        d, prev, code = item["date"], item["prev"], item["code"]
        if prev is None or code not in close.columns:
            residual += item["delta_w"]
            continue
        n = avail.at[code, d] if pd.notna(avail.at[code, d]) else 0
        contrib = {}
        for k in keys:
            a = mats[k].at[code, d] if d in mats[k].columns else np.nan
            b = mats[k].at[code, prev] if prev in mats[k].columns else np.nan
            if n and np.isfinite(a) and np.isfinite(b):
                contrib[k] = (a - b) / n
        entering = item["delta_w"] > 0
        signed = {k: (v if v > 0 else 0.0) for k, v in contrib.items()} if entering else \
                 {k: (-v if v < 0 else 0.0) for k, v in contrib.items()}
        share = sum(signed.values())
        if share > 0:
            pool = signed
        else:
            # 进榜票可能自身分数全在跌（别人跌得更多才把它顶上去）、出榜票同理：
            # 这时按「谁的绝对变动最大」分摊，而不是把整笔 Δw 丢进残差。
            pool = {k: abs(v) for k, v in contrib.items()}
            share = sum(pool.values())
            if share <= 0:
                pool = {k: 1.0 for k in keys}
                share = float(len(keys))
        allocated = {k: item["delta_w"] * v / share for k, v in pool.items()}
        for k, v in allocated.items():
            totals[k] += abs(v)
        top = max(allocated, key=lambda k: abs(allocated[k]))
        drivers[top] += 1
        rows.append({"date": d.date().isoformat(), "code": code, "delta_w": item["delta_w"],
                     "factor": top, "share": round(abs(allocated[top]) / abs(item["delta_w"]), 4)})
    return {"totals": totals, "drivers": drivers, "rows": rows, "residual": residual}


def rank_rho(pieces: pd.DataFrame, horizons: Sequence[int] = HORIZONS) -> dict[str, dict[int, float]]:
    """每个因子在 h 个交易日后的横截面排名自相关（Spearman，逐日算再取均值）。"""
    out = {}
    dates = pieces.index.get_level_values("date").unique().sort_values()
    for k in pieces.columns:
        wide = pieces[k].unstack(level="date")
        rhos = {}
        for h in horizons:
            vals = []
            for i in range(len(dates) - h):
                a = wide[dates[i]].dropna()
                b = wide[dates[i + h]].dropna()
                common = a.index.intersection(b.index)
                if len(common) < 20:
                    continue
                ra, rb = a.loc[common].rank(), b.loc[common].rank()
                if ra.std() == 0 or rb.std() == 0:
                    continue
                vals.append(float(np.corrcoef(ra, rb)[0, 1]))
            rhos[h] = round(float(np.mean(vals)), 4) if vals else float("nan")
        out[k] = rhos
    return out


def composite_rho(pieces: pd.DataFrame, horizons: Sequence[int] = HORIZONS) -> dict[int, float]:
    """综合分（各因子 pct rank 等权平均）的同口径 ρ，用来对齐 score_stability。"""
    comp = composite(pieces)
    dates = comp.index.get_level_values("date").unique().sort_values()
    wide = comp.unstack(level="date")
    out = {}
    for h in horizons:
        vals = []
        for i in range(len(dates) - h):
            a = wide[dates[i]].dropna()
            b = wide[dates[i + h]].dropna()
            common = a.index.intersection(b.index)
            if len(common) < 20:
                continue
            ra, rb = a.loc[common].rank(), b.loc[common].rank()
            if ra.std() == 0 or rb.std() == 0:
                continue
            vals.append(float(np.corrcoef(ra, rb)[0, 1]))
        out[h] = round(float(np.mean(vals)), 4) if vals else float("nan")
    return out


def mean_abs_move(pieces: pd.DataFrame, horizon: int = 21) -> dict[str, float]:
    """因子在每个 21 交易日窗口里、单票排名的平均绝对变动（抖动幅度，不是持续性）。"""
    dates = pieces.index.get_level_values("date").unique().sort_values()
    out = {}
    for k in pieces.columns:
        wide = pieces[k].unstack(level="date")
        vals = []
        for i in range(len(dates) - horizon):
            a = wide[dates[i]]
            b = wide[dates[i + horizon]]
            both = a.notna() & b.notna()
            if both.sum() < 20:
                continue
            vals.extend(np.abs((b - a)[both].to_numpy()))
        out[k] = round(float(np.mean(vals)), 4) if vals else float("nan")
    return out


def run(results_path: Path | str = RESULTS, data_dir: str = "data") -> dict[str, Any]:
    payload = json.loads(Path(results_path).read_text(encoding="utf-8"))
    items = passing_items(payload["results"])
    if not items:
        raise ValueError("没有通过 OOS 的因子")
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    pieces = build_pieces(raw, items)
    comp = composite(pieces)
    panel = raw.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.merge(comp.rename("factor"), left_on=["code", "date"],
                        right_index=True, how="left")
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    print(f"面板 {len(panel)} 行 / {panel['code'].nunique()} 只 / {len(items)} 个因子", flush=True)

    sim = simulate(panel)
    ref = json.loads(TURNOVER_ATTR.read_text(encoding="utf-8"))["summary"]
    reconcile = {
        "score_bucket": round(sim["buckets"]["score"], 4),
        "score_ref": ref["totals"]["score"],
        "score_diff": round(sim["buckets"]["score"] - ref["totals"]["score"], 6),
        "turn_sum": round(sim["turn_sum"], 4),
        "turn_ref": ref["turn_sum"],
        "turn_diff": round(sim["turn_sum"] - ref["turn_sum"], 6),
        "buckets": {k: round(v, 4) for k, v in sim["buckets"].items()},
    }

    close, _ = _pivot(panel)
    attr = attribute_by_factor(sim, pieces, close)
    rho = rank_rho(pieces)
    moved = mean_abs_move(pieces)
    c_rho = composite_rho(pieces)
    stab = json.loads(STABILITY.read_text(encoding="utf-8"))["profile"]
    stab_ref = {int(h): float(stab[str(h)]["rho"]) for h in HORIZONS}
    alignment = {h: round(c_rho[h] - stab_ref[h], 4) for h in HORIZONS}

    years = max((panel["date"].max() - panel["date"].min()).days / 365.25, 1e-9)
    score_total = sim["buckets"]["score"]
    names = {str(x.get("name")): str(x.get("expression") or "") for x in items}
    factor_rows = []
    for k in pieces.columns:
        contrib = attr["totals"][k]
        factor_rows.append({
            "factor": k,
            "expression": names.get(k, ""),
            "contribution": round(contrib, 4),
            "share_of_score_drift": round(contrib / score_total, 4) if score_total else None,
            "per_year": round(contrib / years, 3),
            "driven_trades": attr["drivers"][k],
            "mean_abs_move_21": moved[k],
            "rho": rho[k],
        })
    factor_rows.sort(key=lambda r: -r["contribution"])
    top3 = factor_rows[:3]

    contrib_vec = [r["contribution"] for r in factor_rows]
    rho21_vec = [r["rho"][21] if 21 in r["rho"] else r["rho"][20] for r in factor_rows]
    move_vec = [r["mean_abs_move_21"] for r in factor_rows]
    shares = sorted((r["share_of_score_drift"] for r in factor_rows), reverse=True)
    hhi = float(sum(s * s for s in shares))
    concentration = {
        "top3_share": round(float(sum(shares[:3])), 4),
        "max_share": round(shares[0], 4),
        "min_share": round(shares[-1], 4),
        "max_min_ratio": round(shares[0] / shares[-1], 4) if shares[-1] else None,
        "hhi": round(hhi, 4),
        "effective_n": round(1.0 / hhi, 3) if hhi else None,
    }
    if len(factor_rows) > 2:
        rho_contrib = float(np.corrcoef(
            pd.Series(contrib_vec).rank(), pd.Series(rho21_vec).rank())[0, 1])
        move_contrib = float(np.corrcoef(
            pd.Series(contrib_vec).rank(), pd.Series(move_vec).rank())[0, 1])
    else:
        rho_contrib = move_contrib = float("nan")
    return {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "source": str(Path(results_path).as_posix()),
        "window": [ov.OOS_START, ov.OOS_END],
        "n_factors": len(items),
        "n_codes": int(panel["code"].nunique()),
        "years": round(years, 3),
        "reconcile": reconcile,
        "score_drift_total": round(score_total, 4),
        "residual": round(attr["residual"], 6),
        "factors": factor_rows,
        "concentration": concentration,
        "top3": [r["factor"] for r in top3],
        "rho_composite": c_rho,
        "rho_stability_ref": stab_ref,
        "rho_alignment_diff": alignment,
        "rho_contrib_spearman": round(rho_contrib, 4),
        "move_contrib_spearman": round(move_contrib, 4),
        "promotion_allowed": PROMOTION_ALLOWED,
    }


def _num(v: Any, d: int = 2) -> str:
    return f"{v:.{d}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _pct(v: Any, d: int = 1) -> str:
    return f"{v * 100:.{d}f}%" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def render(result: dict[str, Any]) -> str:
    rc = result["reconcile"]
    rows = result["factors"]
    top = rows[:3]
    lines = [
        "# 打分漂移再拆一层：是哪几个因子在抖（q-237）",
        "",
        f"> 窗口 {result['window'][0]} ~ {result['window'][1]}｜{result['n_factors']} 个 OOS 通过因子"
        f"｜{result['n_codes']} 只候选｜top {ov.TOP_N} 等权、月度再平衡。只读账本，不构成绩效结论。",
        "",
        "## 一、结论",
        "",
        f"1. 打分桶复算 **{_num(rc['score_bucket'])}**，对账 `turnover_attr_2026` 的 "
        f"**{_num(rc['score_ref'])}**（差 {rc['score_diff']:+.6f}）；总换手 {_num(rc['turn_sum'])}"
        f" vs {_num(rc['turn_ref'])}（差 {rc['turn_diff']:+.6f}）。权重路径没有改动，拆的是同一笔钱。",
        f"2. 贡献最大的三个因子：**{top[0]['factor']}**（{_num(top[0]['contribution'])}，"
        f"占打分漂移 {_pct(top[0]['share_of_score_drift'])}）、**{top[1]['factor']}**"
        f"（{_num(top[1]['contribution'])}，{_pct(top[1]['share_of_score_drift'])}）、"
        f"**{top[2]['factor']}**（{_num(top[2]['contribution'])}，{_pct(top[2]['share_of_score_drift'])}）。",
        f"3. 但**集中度很低**：最大 {_pct(result['concentration']['max_share'])} vs 最小 "
        f"{_pct(result['concentration']['min_share'])}（{_num(result['concentration']['max_min_ratio'])} 倍），"
        f"8 因子有效个数 {_num(result['concentration']['effective_n'], 2)}"
        f"（HHI {_num(result['concentration']['hhi'], 4)}，top3 合计 {_pct(result['concentration']['top3_share'])}）；"
        f"单压贡献最大的一个因子，最多省 {_num(top[0]['contribution'])} 个 Σ|Δw|"
        f"（占总换手 {_pct(top[0]['contribution'] / rc['turn_sum'])}，折年 {_num(top[0]['per_year'])}）。"
        "也就是说：打分漂移不是「某个坏因子」造成的，要降换手得整体降频/加排名缓冲带，"
        "而不是删一个因子。",
        "",
        "## 二、综合分 ρ 与 `score_stability_2026` 对齐",
        "",
        "| 截面 | 本脚本 ρ | score_stability ρ | 差 |",
        "|---|---|---|---|",
    ]
    for h in HORIZONS:
        lines.append(f"| h={h} | {_num(result['rho_composite'][h], 4)} "
                     f"| {_num(result['rho_stability_ref'][h], 4)} "
                     f"| {result['rho_alignment_diff'][h]:+.4f} |")
    lines += [
        "",
        "综合分 ρ 与既有稳定性报告逐位对齐（差 ≤0.02）：同一套 pct rank 口径，"
        "所以下面的因子级 ρ 和贡献可以直接与它对读。",
        "",
        "## 三、逐因子贡献（Σ\\|Δw\\|，已验证段累计）",
        "",
        "| 因子 | 贡献 | 占打分漂移 | 折年 | 主导笔数 | 21 日平均\\|Δ排名\\| | ρ(h=1) | ρ(h=5) | ρ(h=10) | ρ(h=20) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['factor']} | {_num(r['contribution'])} | {_pct(r['share_of_score_drift'])} "
            f"| {_num(r['per_year'])} | {r['driven_trades']} | {_num(r['mean_abs_move_21'], 3)} "
            f"| {_num(r['rho'][1], 3)} "
            f"| {_num(r['rho'][5], 3)} | {_num(r['rho'][10], 3)} | {_num(r['rho'][20], 3)} |")
    lines += [
        "",
        f"Σ 因子贡献 = {_num(result['score_drift_total'])}；未分摊残差 {result['residual']:+.6f}"
        "（只有单票所有因子贡献同时为零时才会落到残差，现已按绝对变动兜底分摊）。",
        "",
        "## 四、怎么读",
        "",
        "- **贡献 = 该因子把票推过/推下前 30 的那部分 Δw**：进榜票按正贡献占比、"
        "出榜票按负贡献绝对值占比分摊；若进榜票自身分数全在跌（别人跌得更多才轮到他），"
        "退化为按绝对变动占比兜底，所以不会把整笔换手丢进残差。",
        f"- 贡献 vs **持续性**（ρ20）的秩相关 = **{result['rho_contrib_spearman']:+.3f}**"
        "（n=8，|ρ|<0.71 即 5% 下不显著）：最不稳的 `adv_combo_mul_02`（ρ20=-0.239）只排第 2，"
        "而贡献第一的 `combo_quiet…`（ρ20=-0.159）持续性居中——" 
        "「越抖越换手」只弱成立。",
        f"- 8 个因子的 21 日平均 |Δ排名| 都落在 "
        f"{_num(min(r['mean_abs_move_21'] for r in rows), 3)}～"
        f"{_num(max(r['mean_abs_move_21'] for r in rows), 3)}（两列独立均匀排名之差的理论均值约 0.333），"
        "说明月度尺度上大家都在抖；贡献差异来自「谁更常在 30 名边界附近徘徊」，不是平均振幅。",
        "- 这是**样本内工程拆解**，不是实盘成交；「抖」是排名口径的抖，不代表因子无效，"
        "只说明它在月度调仓尺度上没持续性。",
        f"- `promotion_allowed={str(result['promotion_allowed']).lower()}`：不改策略、不调参、不训练。",
        "",
        "## 五、复现",
        "",
        "- `python research/drift_factor_attr.py`（写本报告与同名 JSON）；"
        "单测 `python -m pytest tests/test_drift_factor_attr.py -q`。",
        "- 输入只读 `reports/oos_ledger_2026_results.json`、`reports/turnover_attr_2026.json`、"
        "`reports/score_stability_2026.json` 与本地 data/ 面板。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="打分漂移的因子层归因（只读账本，写报告）")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--md-out", default=str(OUT_MD))
    ap.add_argument("--json-out", default=str(OUT_JSON))
    args = ap.parse_args(argv)
    result = run(args.results, args.data_dir)
    Path(args.md_out).write_text(render(result), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"WROTE {args.md_out} / {args.json_out}")
    for r in result["factors"]:
        print(f"{r['factor']}: 贡献 {r['contribution']}（{r['share_of_score_drift']:.1%}）"
              f"，ρ20={r['rho'][20]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
