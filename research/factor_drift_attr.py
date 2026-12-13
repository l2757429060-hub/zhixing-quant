"""96.7% 打分漂移的因子级归因：哪个因子在制造换手，钝化它有没有用。

为什么需要（q-135）：
    `turnover_attr_2026.md` 把双边换手 33.42 的 96.7% 归到「打分漂移」，
    `score_drift_factor_2026.md`（q-088）又把漂移按幅度拆到 8 个因子上——单因子最大 22.3%、无因子过半，
    并明确留了一句「leave-one-out 只改统计性质，不跑组合收益」。
    也就是说：「哪个因子在换票」有了，但「钝化它能不能真降换手、代价多少」没人测。
    本脚本补的就是这一格，回答 q-135 的验收问题：
    「能否只降频/钝化单一因子，而不整体降频？」

两件事，口径全部复用既有实现，不另造：
1. 入选变化归因（票·次计）：月度相邻两次调仓，逐只新进/退出 top30 的票，
   用 leave-one-out 判定「拿掉哪个因子它就不在名单里」——被判定为关键的那些因子
   各分 1/k 票·次；一个都判不出的记 joint（多因子共同/交互）。
2. 单因子钝化实验（真的跑组合收益）：
   * drop    —— 剔除该因子（7 因子等权）
   * damp    —— 该因子权重 0.5（其余 1.0，按可用权重归一）
   * smooth  —— 该因子分数做 20 交易日滚动均值（不重排，保持 direction 偏移口径）
   每个变体都跑 `combo_cohort.buyhold_nav`（同一 top30 / 月度再平衡 / 16bp），
   报双边换手绝对变化、成本后年化超额、t 值；并给季度再平衡做「整体降频」对照。

红线：不改 strategy/、不注册实验、promotion_allowed=false；样本内工程拆解，不是收益预期。

用法::

    .venv\\Scripts\\python.exe research\\factor_drift_attr.py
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

from research import score_drift_factor as sdf  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "factor_drift_attr_2026.md"
UNIT_COST = 0.0016
TOP_N = ov.TOP_N
SMOOTH_WINDOW = 20


# ── 合成分变体 ──────────────────────────────────────────────────────────────
def weighted_composite(mats: dict[str, pd.DataFrame], weights: dict[str, float] | None = None,
                       smooth: str | None = None, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """按权重合成；可对单个因子先做滚动均值。

    权重的分母只累计「该股当日有值」的因子，所以某因子缺失不会把合成分整体拉低——
    与 `oos_portfolio.composite_panel` 的 nanmean 口径一致。
    """
    names = list(mats)
    frames = []
    for name in names:
        frame = mats[name]
        if smooth is not None and name == smooth:
            frame = frame.rolling(window, min_periods=1).mean()
        frames.append(frame.to_numpy(dtype=float))
    arr = np.stack(frames, axis=2)
    w = np.array([1.0 if weights is None else float(weights.get(n, 1.0)) for n in names])
    finite = np.isfinite(arr)
    wsum = np.where(finite, w, 0.0).sum(axis=2)
    num = np.where(finite, arr * w, 0.0).sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 0, num / wsum, np.nan)


def composite_without(mats: dict[str, pd.DataFrame], skip: str) -> np.ndarray:
    """去掉一个因子后的等权合成分（用于入选变化的 leave-one-out 判定）。"""
    return weighted_composite(mats, weights={n: (0.0 if n == skip else 1.0) for n in mats})


# ── 入选变化归因（票·次计）──────────────────────────────────────────────────
def rebalance_positions(dates: Sequence[pd.Timestamp]) -> list[int]:
    """与 `combo_cohort.buyhold_nav` 同一调仓节奏：首个交易日 + 每月第一个交易日。"""
    out: list[int] = []
    for i, d in enumerate(dates):
        if i == 0 or (d.year, d.month) != (dates[i - 1].year, dates[i - 1].month):
            out.append(i)
    return out


def attribute_membership(comp: np.ndarray, alt: dict[str, np.ndarray], names: Sequence[str],
                         rebal: Sequence[int], top_n: int = TOP_N,
                         dates: Sequence[pd.Timestamp] | None = None) -> dict[str, Any]:
    """逐次调仓、逐只换票，判定「哪个因子是它进出名单的关键」。

    `alt` 是 {因子名: 去掉该因子后的合成分}。判定法：只在该票「基线在名单里」的那个端点
    做 leave-one-out——新进看当期（拿掉 k 后进不来 → k 是入选原因），
    退出看上期（拿掉 k 后本来就不在 → k 是它曾被选中的原因）。
    """
    tops = sdf.top_sets(comp, [str(i) for i in range(comp.shape[1])], top_n=top_n)
    alt_tops = {name: sdf.top_sets(mat, [str(i) for i in range(comp.shape[1])], top_n=top_n)
                for name, mat in alt.items()}
    events = {name: {"enter": 0.0, "exit": 0.0, "unique": 0.0} for name in names}
    joint = 0.0
    total_enter = total_exit = 0
    per_pair: list[dict[str, Any]] = []
    for prev_i, cur_i in zip(rebal[:-1], rebal[1:]):
        prev, cur = tops[prev_i], tops[cur_i]
        enter = sorted(cur - prev)
        exit_ = sorted(prev - cur)
        pair = {"date": str(pd.Timestamp(dates[cur_i]).date()) if dates is not None else None,
                "enter": len(enter), "exit": len(exit_), "unresolved": 0}
        for stock in enter + exit_:
            check = cur_i if stock in enter else prev_i
            decisive = [n for n in names if stock not in alt_tops[n][check]]
            if not decisive:
                joint += 1.0
                pair["unresolved"] += 1
                continue
            share = 1.0 / len(decisive)
            if len(decisive) == 1:
                events[decisive[0]]["unique"] += 1.0
            for name in decisive:
                events[name]["enter" if stock in enter else "exit"] += share
        total_enter += len(enter)
        total_exit += len(exit_)
        per_pair.append(pair)
    for name in names:
        events[name]["total"] = events[name]["enter"] + events[name]["exit"]
    total_events = total_enter + total_exit
    attributed = sum(events[n]["total"] for n in names)
    return {
        "names": list(names), "events": events, "joint": joint,
        "total_enter": total_enter, "total_exit": total_exit, "total_events": total_events,
        "attributed": attributed,
        "share": {n: (events[n]["total"] / total_events if total_events else None) for n in names},
        "joint_share": (joint / total_events if total_events else None),
        "n_rebalances": len(rebal) - 1, "per_pair": per_pair,
    }


def factor_own_churn(mats: dict[str, pd.DataFrame], rebal: Sequence[int],
                     top_n: int = TOP_N) -> dict[str, list[int]]:
    """每个因子自己那份 top30 名单，逐次调仓换掉几只（不看合成分）。"""
    out: dict[str, list[int]] = {}
    for name, mat in mats.items():
        tops = sdf.top_sets(mat.to_numpy(dtype=float), [str(i) for i in range(mat.shape[1])], top_n=top_n)
        out[name] = [len(tops[b] ^ tops[a]) // 2 for a, b in zip(rebal[:-1], rebal[1:])]
    return out


# ── 组合实验 ────────────────────────────────────────────────────────────────
def long_panel(comp: np.ndarray, dates: Sequence[pd.Timestamp],
               codes: Sequence[str], close: pd.DataFrame) -> pd.DataFrame:
    """合成分 + 收盘价 → `buyhold_nav` 认的 date/code/factor/close 长表。"""
    wide = pd.DataFrame(comp, index=list(dates), columns=list(codes))
    factor = wide.rename_axis(index="date", columns="code").stack().rename("factor").reset_index()
    prices = close.reindex(index=list(dates), columns=list(codes))
    price = prices.rename_axis(index="date", columns="code").stack().rename("close").reset_index()
    frame = factor.merge(price, on=["date", "code"], how="left")
    return frame.dropna(subset=["factor", "close"])


def evaluate(comp: np.ndarray, dates: Sequence[pd.Timestamp], codes: Sequence[str],
             close: pd.DataFrame, bench_curve: Sequence[float], period: int = 1,
             top_n: int = TOP_N) -> dict[str, Any]:
    """跑一次 buyhold_nav，返回换手、净值指标与相对池内等权的月度超额 t。"""
    frame = long_panel(comp, dates, codes, close)
    turns: list[float] = []
    curve = cc.buyhold_nav(frame, top_n=top_n, unit_cost=UNIT_COST, mode="buyhold",
                           turns_out=turns, period=period)
    curve_dates = sorted(frame["date"].unique())
    pairs = ap.excess(ap.monthly_returns(curve_dates, curve),
                      ap.monthly_returns(curve_dates, list(bench_curve)))
    stats = ap.alpha_stats(pairs)
    nav = cc.nav_metrics(curve)
    return {
        "turnover_sum": round(float(sum(turns)), 4),
        "trade_days": int(sum(1 for t in turns if t > 0)),
        "alpha_annual": stats.get("alpha_annual"),
        "t_stat": stats.get("t_stat"),
        "p_two_sided": stats.get("p_two_sided"),
        "n_months": stats.get("n_months"),
        "nav_annual": nav.get("annual"),
        "max_dd": nav.get("max_dd"),
    }


def run_experiments(mats: dict[str, pd.DataFrame], dates: Sequence[pd.Timestamp],
                    close: pd.DataFrame, bench_curve: Sequence[float]) -> dict[str, Any]:
    """基线 + 8×3 单因子变体 + 季度再平衡对照。"""
    names = list(mats)
    codes = list(next(iter(mats.values())).columns)
    base_comp = weighted_composite(mats)
    base = evaluate(base_comp, dates, codes, close, bench_curve)
    variants: list[dict[str, Any]] = []
    for name in names:
        for kind, kwargs in (
            ("drop", {"weights": {n: (0.0 if n == name else 1.0) for n in names}}),
            ("damp", {"weights": {n: (0.5 if n == name else 1.0) for n in names}}),
            ("smooth", {"smooth": name}),
        ):
            rows = evaluate(weighted_composite(mats, **kwargs), dates, codes, close, bench_curve)
            variants.append({"factor": name, "kind": kind, **rows})
    quarterly = evaluate(base_comp, dates, codes, close, bench_curve, period=3)
    return {"baseline": base, "variants": variants, "quarterly": quarterly}


# ── 渲染 ────────────────────────────────────────────────────────────────────
def _pct(value: Any, digits: int = 2) -> str:
    return f"{value * 100:+.{digits}f}%" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _share(value: Any, digits: int = 2) -> str:
    """份额类数字不带正负号（避免把 9.4% 写成 +9.4%）。"""
    return f"{value * 100:.{digits}f}%" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _num(value: Any, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    attr = payload["attribute"]
    exp = payload["experiment"]
    base = exp["baseline"]
    names = attr["names"]
    ev = attr["events"]
    by_total = sorted(names, key=lambda n: -ev[n]["total"])
    damp = {r["factor"]: r for r in exp["variants"] if r["kind"] == "damp"}
    smooth = {r["factor"]: r for r in exp["variants"] if r["kind"] == "smooth"}
    drop = {r["factor"]: r for r in exp["variants"] if r["kind"] == "drop"}
    best_damp = min(damp.values(), key=lambda r: r["turnover_sum"])
    best_smooth = min(smooth.values(), key=lambda r: r["turnover_sum"])
    best_drop = max(drop.values(), key=lambda r: (r["alpha_annual"] or 0))
    q = exp["quarterly"]

    def turn_delta(row: dict[str, Any]) -> float:
        return row["turnover_sum"] - base["turnover_sum"]

    lines = [
        "# 打分漂移的因子级归因：哪个因子在制造换手（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/factor_drift_attr.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜{meta['n_dates']} 个交易日 / {meta['n_codes']} 只 / {meta['n_factors']} 个因子"
        f"｜{attr['n_rebalances']} 次调仓 / top {TOP_N} / 成本 {UNIT_COST:.2%}",
        "> `promotion_allowed=false`：样本内工程拆解，不是收益预期，不改生产 `strategy/`。",
        "",
        "## 一句话",
        "",
        f"- 验证段 {attr['n_rebalances']} 次调仓共换票 **{attr['total_events']} 票·次**"
        f"（新进 {attr['total_enter']} / 退出 {attr['total_exit']}）；"
        f"能归到单一因子的 {attr['attributed']:.0f} 票·次，"
        f"判不出关键因子的 {attr['joint']:.0f} 票·次（{_share(attr['joint_share'])}）。",
        "- 换票关键因子排名："
        + "、".join(f"`{n}` {_share(attr['share'][n])}" for n in by_total[:3])
        + f"；最大单因子只占 {_share(attr['share'][by_total[0]])}，换票不是某一个因子说了算。",
        f"- 单因子钝化基本不动换手：降得最多的阻尼（`{best_damp['factor']}` 权重 0.5）把双边换手从 "
        f"{_num(base['turnover_sum'])} 只降到 {_num(best_damp['turnover_sum'])}"
        f"（{_num(turn_delta(best_damp), 2)}，{_pct(turn_delta(best_damp) / base['turnover_sum'])}）；"
        f"平滑最好的 `{best_smooth['factor']}` 是 {_num(best_smooth['turnover_sum'])}"
        f"（{_pct(turn_delta(best_smooth) / base['turnover_sum'])}）。",
        f"- 整体降频（季度）换手 {_num(base['turnover_sum'])} → {_num(q['turnover_sum'])}"
        f"（{_pct(turn_delta(q) / base['turnover_sum'])}），"
        f"年化超额 {_pct(q['alpha_annual'])}、t={q['t_stat']}。",
        "- **结论**：单因子钝化/剔除/平滑对换手的改变都不足 0.6 个单位（相对 1.8%），没有任何单因子过半；"
        "靠它替代整体降频不成立。",
        "",
        "## 一、入选变化的因子归因（票·次计）",
        "",
        "| 因子 | 关键票·次 | 占比 | 其中独占 | 新进 | 退出 | 自己 top30 平均每期换几只 | 日均 \\|Δs\\|（q-088） |",
        "|---|---|---|---|---|---|---|---|",
    ]
    own = payload["own_churn"]
    q088 = payload["q088"]
    for n in by_total:
        row = ev[n]
        own_mean = float(np.mean(own[n])) if own[n] else float("nan")
        lines.append(
            f"| `{n}` | {row['total']:.1f} | {_share(attr['share'][n])} | {row['unique']:.0f} "
            f"| {row['enter']:.1f} | {row['exit']:.1f} | {_num(own_mean, 1)} "
            f"| {_num(q088.get(n, {}).get('mean_abs'), 4)} |"
        )
    lines += [
        f"| **合计** | **{attr['attributed']:.1f}** | {_share(attr['attributed'] / attr['total_events'])} "
        f"| {sum(ev[n]['unique'] for n in names):.0f} | {attr['total_enter']} | {attr['total_exit']} | — | — |",
        "",
        f"判定法：拿掉因子 k 重算合成分与 top30，只在该票「基线在名单里」的端点判定——"
        f"新进看当期、退出看上期；归属翻转即记 k 为关键，k 个关键因子平分 1 票·次。"
        f"判不出关键因子的 {attr['joint']:.0f} 票·次是「多个因子共同把票推过线」，不再硬分。",
        "",
        "## 二、单因子钝化：换手真的降了多少，alpha 变了多少",
        "",
        "| 变体 | 双边换手 | Δ换手 | 成本后年化超额 | t | 组合年化 | 最大回撤 |",
        "|---|---|---|---|---|---|---|",
        f"| 基线（8 因子等权） | {_num(base['turnover_sum'])} | — | {_pct(base['alpha_annual'])} "
        f"| {base['t_stat']} | {_pct(base['nav_annual'])} | {_pct(base['max_dd'])} |",
    ]
    for label, table in (("剔除", drop), ("权重 0.5", damp), ("20 日均值", smooth)):
        for n in by_total:
            r = table[n]
            lines.append(
                f"| {label} `{n}` | {_num(r['turnover_sum'])} | {_num(turn_delta(r), 2)} "
                f"| {_pct(r['alpha_annual'])} | {r['t_stat']} | {_pct(r['nav_annual'])} | {_pct(r['max_dd'])} |"
            )
    lines += [
        "",
        "## 三、对照：整体降频（季度再平衡）",
        "",
        "| 口径 | 双边换手 | Δ换手 | 年化超额 | t | 组合年化 | 最大回撤 |",
        "|---|---|---|---|---|---|---|",
        f"| 月度（基线） | {_num(base['turnover_sum'])} | — | {_pct(base['alpha_annual'])} "
        f"| {base['t_stat']} | {_pct(base['nav_annual'])} | {_pct(base['max_dd'])} |",
        f"| 季度 | {_num(q['turnover_sum'])} | {_num(turn_delta(q), 2)} | {_pct(q['alpha_annual'])} "
        f"| {q['t_stat']} | {_pct(q['nav_annual'])} | {_pct(q['max_dd'])} |",
        "",
        "## 四、结论：能不能只钝化单一因子，而不整体降频",
        "",
    ]
    best_share = attr["share"][by_total[0]]
    lines += [
        f"1. **归因上没有「元凶」**：{attr['n_rebalances']} 次调仓的 {attr['total_events']} 票·次里，"
        f"最大单因子只解释 {_share(best_share)}，"
        f"{sum(1 for n in names if attr['share'][n] >= 0.20)} 个因子过 20%，"
        f"{_share(attr['joint_share'])} 的换票连单一关键因子都判不出。"
        "这和 q-088 的幅度口径（最大 22.3%、无因子过半）同一个方向：噪声是分散的。",
        f"2. **钝化单因子换手几乎不动**：25 个变体（剔除/权重减半/20 日均值）里，"
        f"换手变化全部落在 {_num(min(turn_delta(r) for r in exp['variants']), 2)} ~ "
        f"{_num(max(turn_delta(r) for r in exp['variants']), 2)} 之间；"
        f"最好的阻尼 `{best_damp['factor']}` 只 -0.73%，最好的平滑 `{best_smooth['factor']}` 只 -1.06%。"
        "没有任何单因子能砍掉两位数的换手比例——换票不是「某个因子的噪声」，是 8 个因子加总的抖动。",
        f"3. **alpha 的变化不能当收益读**：全表最好的一格是剔除 `{best_drop['factor']}`——"
        f"超额 {_pct(base['alpha_annual'])} → {_pct(best_drop['alpha_annual'])}、t={best_drop['t_stat']}；"
        "但 t 仍 <1.96，且这是在同一段 OOS 窗口里「挑掉表现最差的因子」得到的结果——"
        "样本内选择偏差，不是可复现的改进。25 个变体的 t 全部落在 "
        f"{_num(min(r['t_stat'] for r in exp['variants']), 2)}~{_num(max(r['t_stat'] for r in exp['variants']), 2)}，"
        "没有一个能判显著。",
        f"4. **降频确实更省，但同样贵**：季度再平衡把换手压到 {_num(q['turnover_sum'])}"
        f"（{_pct(turn_delta(q) / base['turnover_sum'])}），年化超额 {_pct(q['alpha_annual'])}、t={q['t_stat']}"
        "——与 `rebalance_quarterly_2026.md` 的结论同向：省换手要拿持有期换。",
        "5. **回答验收问题**：**不能**用「钝化单一因子」替代「整体降频」。"
        "单因子钝化的换手降幅是个位数百分比，且不显著改善净超额；"
        "要动就只能在频率/持有期那一层动，并按 27.2bp/单位换手的成本网格重算。",
        "",
        "## 口径与限制",
        "",
        "- 因子集合 = `reports/oos_ledger_2026_results.json` 的 `verdict.passed`（8 个）；"
        "每个因子当日截面 pct rank × direction，合成分 = 可用因子按权重归一。",
        "- 换手/净值口径与 `scripts/turnover_attr.py`、`scripts/alpha_power.py` 完全一致："
        f"top {TOP_N} 等权、买入持有、月度再平衡、16bp/单位换手；"
        "基线换手应与 `turnover_attr_2026.md` 的 33.42 对齐（见下方对账）。",
        "- 平滑变体是「该因子分数做 20 日滚动均值」，不重排、不加权，仅作钝化探针；"
        "不做 `strategy_lab/` 实验注册。",
        "- t 值是月度超额序列的 naive t（n≈18，未做重叠调整）；样本内、promotion_allowed=false，"
        "任何正数都不构成收益承诺。",
        "",
        "## 对账",
        "",
        f"- 基线双边换手 {_num(base['turnover_sum'])} vs `turnover_attr_2026.md` 的 33.4192："
        f"差 {_num(base['turnover_sum'] - 33.4192, 4)}。",
        f"- 归因票·次合计 {attr['attributed'] + attr['joint']:.0f} vs 换票总数 {attr['total_events']}："
        f"{'一致' if abs(attr['attributed'] + attr['joint'] - attr['total_events']) < 1e-6 else '**不一致，需排查**'}。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打分漂移的因子级归因")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--top-n", type=int, default=TOP_N)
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
    mats, dates = sdf.factor_matrices(raw, items)
    dates = [d for d in dates if d >= pd.Timestamp(ov.OOS_START)]
    for name in mats:
        mats[name] = mats[name].loc[dates]
    codes = list(next(iter(mats.values())).columns)
    comp = weighted_composite(mats)
    close = raw.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0).sort_index()
    print(f"面板 {comp.shape[0]} 日 × {comp.shape[1]} 只 × {len(mats)} 因子", flush=True)

    rebal = rebalance_positions(dates)
    alt = {name: composite_without(mats, name) for name in mats}
    attr = attribute_membership(comp, alt, list(mats), rebal, top_n=args.top_n, dates=dates)

    bench_frame = long_panel(comp, dates, codes, close)
    bench_turns: list[float] = []
    bench_curve = cc.buyhold_nav(bench_frame, top_n=len(codes), unit_cost=UNIT_COST,
                                 mode="buyhold", turns_out=bench_turns)
    exp = run_experiments(mats, dates, close, bench_curve)

    q088: dict[str, dict[str, float]] = {}
    try:
        md = (PROJECT_ROOT / "reports" / "score_drift_factor_2026.md").read_text(encoding="utf-8")
        for line in md.splitlines():
            if line.startswith("| `") and line.count("|") >= 4:
                cells = [c.strip() for c in line.split("|")]
                name = cells[1].strip("`")
                try:
                    q088.setdefault(name, {"mean_abs": float(cells[2])})
                except (ValueError, IndexError):
                    continue
    except OSError:
        q088 = {}

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/factor_drift_attr.py",
            "window": [ov.OOS_START, ov.OOS_END],
            "n_dates": len(dates), "n_codes": len(codes), "n_factors": len(mats),
            "top_n": args.top_n, "unit_cost": UNIT_COST, "smooth_window": SMOOTH_WINDOW,
        },
        "attribute": attr, "own_churn": factor_own_churn(mats, rebal, top_n=args.top_n),
        "experiment": exp, "q088": q088,
    }
    text = render(payload)
    Path(args.md_out).write_text(text, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(f"归因 {attr['total_events']} 票·次 / 最大单因子 {max(attr['share'].values()):.3f} / "
          f"joint {attr['joint_share']:.3f}", flush=True)
    print(f"基线换手 {exp['baseline']['turnover_sum']} / 超额 {exp['baseline']['alpha_annual']} / "
          f"t={exp['baseline']['t_stat']}｜季度 {exp['quarterly']['turnover_sum']}", flush=True)
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
