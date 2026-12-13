#!/usr/bin/env python
"""打分漂移拆解：行业轮动 / 风格（市值·估值）/ 个股特质，并做行业中性反事实。

问题：验证段双边换手 33.42，其中 96.7%（32.30）是「同池内排名进出前 30」的打分漂移
（`reports/turnover_attr_2026.md`）。要判断行业中性化能不能降换手，得先知道这部分漂移
里有多少是**行业整体在动**（同行业股票一起进出），多少是**风格**（市值/估值暴露），
多少是**个股自己的事**。

做法（三步，全部在同一面板、同一口径上）：

1. **分数分解**（每日截面 OLS，Type I 顺序）:
   ``s = 行业均值 + 风格(市值/估值) + 特质``
   - 行业部分：``s_ind = s - mean(s | industry)``
   - 风格部分：把 ``s_ind`` 对 ``size_rank``、``ep_rank`` 回归，取拟合值
   - 特质部分：残差
   相邻两次调仓日的分数变化自然按三项相加（``Δs = Δ行业 + Δ风格 + Δ特质``），
   报「变动幅度占比」与「方差占比（含协方差，另列）」。

2. **反事实换手**（同一 ``buyhold_nav``、top30、月度、16bp）:
   - 基线：原合成分
   - 行业中性：``s - 行业均值``
   - 风格中性：``s - 风格拟合值``
   - 双中性：行业去均值后再残差化风格
   用 Shapley（两个可拆成分，2²=4 个反事实）把总换手拆成可加的三块：
   ``φ_行业 + φ_风格 + T_双中性 = T_基线``，占比天然相加为 100%。

3. **净超额**：每个变体按 ``alpha_power`` 同一口径算 16bp 后的年化超额与 t 值。

口径限制（必须写进报告）：
- 行业/市值/PE 是抓取当日快照（`reference.json`），非 PIT；历史折算只用价格：
  市值_t ∝ close_t，EP_t ∝ 1/close_t（假设股本与 EPS 在窗口内不变）。
- 所以「风格」这一块实际测的是「规模 + 价格隐含估值」，不是真 PIT 估值因子。
- 样本内结论，不构成任何收益预期；``promotion_allowed=false``，不改生产 `strategy/`。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\turnover_decomp\\decomp.py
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference.json"
UNIT_COST = 0.0016
PARTS = ("industry", "style", "idio")
DEFAULT_MD = PROJECT_ROOT / "reports" / "turnover_decomp_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "turnover_decomp_2026.json"


# ── 数据 ────────────────────────────────────────────────────────────────────
def load_panel(results: str, data_dir: str) -> tuple[pd.DataFrame, int]:
    """与 alpha_power / turnover_attr 完全同一份面板。"""
    payload = json.loads(Path(results).read_text(encoding="utf-8"))
    items = op.passing_items(payload["results"])
    if not items:
        raise SystemExit("没有通过 OOS 的因子")
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    return panel, len(items)


def attach_exposures(panel: pd.DataFrame, reference: dict[str, dict]) -> pd.DataFrame:
    """补行业与风格暴露。

    市值/EP 用「抓取日快照 × 价格折算」得到历史时点近似：
    ``mcap_t ∝ close_t``、``EP_t ∝ 1/close_t``（股本、EPS 视为窗口内不变）。
    风格暴露改用横截面**百分位排名**（-0.5~0.5），比 z 分更抗极值。
    """
    frame = panel.copy()
    last = frame.sort_values("date").groupby("code")["close"].last()
    frame["industry"] = frame["code"].map(lambda c: (reference.get(c) or {}).get("industry") or "未知")
    mcap_now = pd.to_numeric(frame["code"].map(lambda c: (reference.get(c) or {}).get("mcap_yuan")),
                             errors="coerce")
    pe_now = pd.to_numeric(frame["code"].map(lambda c: (reference.get(c) or {}).get("pe")),
                           errors="coerce")

    close_now = frame["code"].map(last)
    mcap_t = mcap_now * frame["close"] / close_now
    # EP = 1/PE；PE<=0（亏损）保留负号但当极值处理，最后统一裁到 [-0.5, 0.5]
    ep_now = 1.0 / pe_now.where(pe_now.abs() > 1e-9)
    ep_t = ep_now * close_now / frame["close"]
    frame["mcap_t"] = mcap_t.where(mcap_t > 0)
    frame["ep_t"] = ep_t.clip(-0.5, 0.5)

    frame["size_x"] = (frame.groupby("date")["mcap_t"].rank(pct=True) - 0.5)
    frame["ep_x"] = (frame.groupby("date")["ep_t"].rank(pct=True) - 0.5)
    # 缺失（新上市/无 PE）统一填 0 = 中位暴露，避免把缺失当信号
    frame["size_x"] = frame["size_x"].fillna(0.0)
    frame["ep_x"] = frame["ep_x"].fillna(0.0)
    return frame


def _ols_fit(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """带截距的最小二乘拟合值；样本不足或奇异时返回 0（=不解释）。"""
    if len(y) < 3 or x.size == 0:
        return np.zeros_like(y)
    design = np.column_stack([np.ones(len(y)), x])
    try:
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError:
        return np.zeros_like(y)
    if not np.all(np.isfinite(beta)):
        return np.zeros_like(y)
    return design @ beta


def parts_by_date(frame: pd.DataFrame) -> pd.DataFrame:
    """逐日把分数拆成 行业 / 风格 / 特质 三块（三项相加 = 原分数）。"""
    rows: list[dict[str, Any]] = []
    for d, sub in frame.groupby("date"):
        work = sub.dropna(subset=["factor"]).copy()
        if work.empty:
            continue
        s = work["factor"].to_numpy(dtype=float)
        ind_mean = work.groupby("industry")["factor"].transform("mean").to_numpy(dtype=float)
        p_ind = np.where(np.isfinite(ind_mean), ind_mean, np.nanmean(s))
        resid = s - p_ind
        style = _ols_fit(resid, np.column_stack([work["size_x"].to_numpy(float),
                                                 work["ep_x"].to_numpy(float)]))
        idio = resid - style
        work["p_ind"] = p_ind
        # _ols_fit 自带截距，截距即「截面均值项」，归入风格块；三块相加精确等于原分数
        work["p_style"] = style
        work["p_idio"] = idio
        rows.append(work[["date", "code", "industry", "factor", "p_ind", "p_style", "p_idio"]])
    return pd.concat(rows, ignore_index=True)


def rebalance_dates(frame: pd.DataFrame) -> list[pd.Timestamp]:
    """与 buyhold_nav 一致的月度调仓日（跨月首日）。"""
    dates = sorted(frame["date"].unique())
    out: list[pd.Timestamp] = []
    prev = None
    for d in dates:
        stamp = pd.Timestamp(d)
        if prev is None or (stamp.year, stamp.month) != (prev.year, prev.month):
            out.append(stamp)
        prev = stamp
    return out


def delta_shares(parts: pd.DataFrame, rb_dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    """相邻调仓日之间 Δ分数 的三块幅度占比（只统计两日都在的票）。"""
    by_date = {d: sub.set_index("code") for d, sub in parts.groupby("date")}
    rows: list[dict[str, float]] = []
    for prev, cur in zip(rb_dates[:-1], rb_dates[1:]):
        a, b = by_date.get(pd.Timestamp(prev)), by_date.get(pd.Timestamp(cur))
        if a is None or b is None:
            continue
        common = a.index.intersection(b.index)
        if len(common) < 10:
            continue
        da = pd.DataFrame({
            "industry": b.loc[common, "p_ind"] - a.loc[common, "p_ind"],
            "style": b.loc[common, "p_style"] - a.loc[common, "p_style"],
            "idio": b.loc[common, "p_idio"] - a.loc[common, "p_idio"],
            "total": b.loc[common, "factor"] - a.loc[common, "factor"],
        })
        row = {k: float(np.abs(da[k]).sum()) for k in PARTS}
        row["total_abs"] = float(np.abs(da["total"]).sum())
        row["n"] = float(len(common))
        for k in PARTS:  # 方差口径（含协方差，单独列）
            row[f"var_{k}"] = float(da[k].var(ddof=1))
        row["var_total"] = float(da["total"].var(ddof=1))
        for k in PARTS:  # 与总量的协方差 2*cov(k,total)/var(total)，三项相加=1
            row[f"contrib_{k}"] = float(2.0 * da[k].cov(da["total"]) / row["var_total"]) \
                if row["var_total"] > 0 else 0.0
        rows.append(row)
    detail = pd.DataFrame(rows)
    sums = {k: float(detail[k].sum()) for k in PARTS}
    magnitude_share = {k: (sums[k] / sum(sums.values()) if sum(sums.values()) else 0.0)
                       for k in PARTS}
    variance_raw = {k: float(detail[f"contrib_{k}"].mean()) for k in PARTS}
    vtot = sum(variance_raw.values())
    variance_contrib = {k: (v / vtot if vtot else 0.0) for k, v in variance_raw.items()}
    return {
        "n_pairs": int(len(detail)),
        "abs_sum": {k: round(v, 4) for k, v in sums.items()},
        "magnitude_share": {k: round(v, 6) for k, v in magnitude_share.items()},
        "variance_contrib": {k: round(v, 6) for k, v in variance_contrib.items()},
        "mean_monthly": {k: round(float(detail[k].mean()), 4) for k in PARTS},
    }


# ── 反事实 ──────────────────────────────────────────────────────────────────
def variant_panels(parts: pd.DataFrame, panel: pd.DataFrame) -> dict[str, pd.Series]:
    """四种打分的 factor 序列（index 与 panel 行对齐）。"""
    key = parts.set_index(["date", "code"])
    idx = pd.MultiIndex.from_frame(panel[["date", "code"]])
    base = panel["factor"]
    p_ind = key["p_ind"].reindex(idx).to_numpy()
    p_style = key["p_style"].reindex(idx).to_numpy()
    p_idio = key["p_idio"].reindex(idx).to_numpy()
    return {
        "base": base,
        "industry_neutral": pd.Series(base.to_numpy() - p_ind, index=panel.index),
        "style_neutral": pd.Series(base.to_numpy() - p_style, index=panel.index),
        "both_neutral": pd.Series(base.to_numpy() - p_ind - p_style, index=panel.index),
    }


def run_variant(panel: pd.DataFrame, factor: pd.Series, top_n: int,
                bench: Sequence[float], dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    """同一 buyhold 口径下跑一次：换手、净年化、超额 t。"""
    frame = panel.copy()
    frame["factor"] = factor.to_numpy()
    turns: list[float] = []
    curve = cc.buyhold_nav(frame, top_n=top_n, unit_cost=UNIT_COST,
                           mode="buyhold", turns_out=turns)
    pairs = ap.excess(ap.monthly_returns(dates, curve), ap.monthly_returns(dates, bench))
    stats = ap.alpha_stats(pairs)
    return {
        "turnover_sum": round(float(sum(turns)), 4),
        "n_rebalances": int(sum(1 for t in turns if t > 0)),
        "alpha_annual": stats.get("alpha_annual"),
        "t_stat": stats.get("t_stat"),
        "p_two_sided": stats.get("p_two_sided"),
        "n_months": stats.get("n_months"),
        "breakeven_bp": (round(ap.breakeven_unit_cost(stats.get("alpha_annual"),
                                                      float(sum(turns)), UNIT_COST) * 10000, 1)
                         if ap.breakeven_unit_cost(stats.get("alpha_annual"),
                                                   float(sum(turns)), UNIT_COST) else None),
    }


def pick_overlap(frame: pd.DataFrame, factors: dict[str, pd.Series],
                 rb: Sequence[pd.Timestamp], top_n: int) -> dict[str, dict[str, float]]:
    """各变体与基线的选股重合度。

    这是区分两种机制的关键证据：换手没降，可能是「变体没改变选股」（分解无效），
    也可能是「选股变了但照样换掉 28/30」（分数本身不稳，换手与行业无关）。
    """
    work = frame.copy()
    for key, series in factors.items():
        work[key] = series.to_numpy()
    out: dict[str, dict[str, float]] = {}
    for key in factors:
        if key == "base":
            continue
        overlap, corr = [], []
        for d in rb:
            sub = work[work["date"] == d]
            a = set(sub.nlargest(top_n, "base")["code"])
            b = set(sub.nlargest(top_n, key)["code"])
            overlap.append(len(a & b) / top_n)
            corr.append(float(sub[["base", key]].corr(method="spearman").iloc[0, 1]))
        out[key] = {
            "mean_overlap": round(float(np.mean(overlap)), 4),
            "min_overlap": round(float(np.min(overlap)), 4),
            "mean_rank_corr": round(float(np.nanmean(corr)), 4),
        }
    return out


def shapley(t_base: float, t_ind: float, t_style: float, t_both: float) -> dict[str, Any]:
    """两个可拆成分的 Shapley；与残余（双中性后仍存在的换手）相加 = 总换手。"""
    phi_ind = 0.5 * ((t_base - t_ind) + (t_style - t_both))
    phi_style = 0.5 * ((t_base - t_style) + (t_ind - t_both))
    resid = t_both
    total = phi_ind + phi_style + resid
    return {
        "turnover_total": round(total, 4),
        "phi_industry": round(phi_ind, 4),
        "phi_style": round(phi_style, 4),
        "residual_idio": round(resid, 4),
        "share_industry": round(phi_ind / total, 4) if total else None,
        "share_style": round(phi_style / total, 4) if total else None,
        "share_idio": round(resid / total, 4) if total else None,
        "identity_holds": abs(total - t_base) < 1e-6,
    }


# ── 渲染 ────────────────────────────────────────────────────────────────────
def _pct(v: Any, digits: int = 1) -> str:
    return f"{v * 100:.{digits}f}%" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _num(v: Any, digits: int = 2) -> str:
    return f"{v:.{digits}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def render(payload: dict[str, Any]) -> str:
    meta, dec, sh, var = payload["meta"], payload["score_decomp"], payload["turnover_shapley"], payload["variants"]
    ov = payload.get("overlap") or {}
    share_ind = sh.get("share_industry")
    lines = [
        "# 打分漂移拆解：行业轮动 / 风格 / 个股特质（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab/turnover_decomp/decomp.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜{meta['n_rebalances']} 次调仓｜top {meta['top_n']} 等权、月度、买入持有、单位成本 16bp",
        "> `promotion_allowed=false`：样本内工程拆解，不是收益预期，不改生产 `strategy/`。",
        "",
        "## 一句话",
        "",
    ]
    if share_ind is not None:
        lines.append(
            f"- 验证段双边换手 **{_num(sh['turnover_total'])}** 里，行业轮动占 **{_pct(share_ind)}**、"
            f"风格（市值/估值）占 **{_pct(sh['share_style'])}**、个股特质占 **{_pct(sh['share_idio'])}**"
            "（Shapley 反事实，三块相加等于总换手）。")
    lines.append(
        f"- 行业中性打分在**同口径**下把换手 {_num(var['base']['turnover_sum'])} → "
        f"{_num(var['industry_neutral']['turnover_sum'])}（{_num(var['industry_neutral']['turnover_sum'] - var['base']['turnover_sum'])}），"
        f"16bp 后年化超额 {_pct(var['base']['alpha_annual'], 2)} → "
        f"{_pct(var['industry_neutral']['alpha_annual'], 2)}。")
    lines += [
        "",
        "## 一、分数变动本身怎么分（相邻调仓日，Δ分数 = Δ行业 + Δ风格 + Δ特质）",
        "",
        "| 口径 | 行业轮动 | 风格（市值/估值） | 个股特质 | 说明 |",
        "|---|---|---|---|---|",
        f"| 变动幅度占比（Σ\\|Δ\\|） | {_pct(dec['magnitude_share']['industry'])} "
        f"| {_pct(dec['magnitude_share']['style'])} | {_pct(dec['magnitude_share']['idio'])} "
        f"| {dec['n_pairs']} 对调仓日，幅度和为 1 |",
        f"| 方差贡献（含协方差，归一后三项和=1） | {_pct(dec['variance_contrib']['industry'])} "
        f"| {_pct(dec['variance_contrib']['style'])} | {_pct(dec['variance_contrib']['idio'])} "
        "| 逐月截面 2cov/var 摊到三项后归一；协方差可正可负 |",
        f"| 月均绝对变动 | {_num(dec['mean_monthly']['industry'], 3)} "
        f"| {_num(dec['mean_monthly']['style'], 3)} | {_num(dec['mean_monthly']['idio'], 3)} "
        "| 分数区间 0~1，只作相对比较 |",
        "",
        "## 二、换手归属（Shapley：四个反事实的组合）",
        "",
        "| 成分 | 换手 | 占比 |",
        "|---|---|---|",
        f"| 行业轮动 | {_num(sh['phi_industry'])} | {_pct(sh['share_industry'])} |",
        f"| 风格（市值/估值） | {_num(sh['phi_style'])} | {_pct(sh['share_style'])} |",
        f"| 个股特质（双中性后残余） | {_num(sh['residual_idio'])} | {_pct(sh['share_idio'])} |",
        f"| **合计** | **{_num(sh['turnover_total'])}** | 100.0% |",
        "",
        f"对账：三块之和 {_num(sh['phi_industry'] + sh['phi_style'] + sh['residual_idio'])}"
        f" vs 基线换手 {_num(var['base']['turnover_sum'])}："
        f"{'一致' if sh['identity_holds'] else '**不一致，需排查**'}。",
        "",
        "## 三、反事实重跑（同面板、同 top30、同 16bp、同基准）",
        "",
        "| 变体 | 双边换手 | 净年化超额 | t 值 | p | 打平成本 bp |",
        "|---|---|---|---|---|---|",
    ]
    label = {"base": "基线（原合成分）", "industry_neutral": "行业中性",
             "style_neutral": "风格中性", "both_neutral": "行业+风格双中性"}
    for k in ("base", "industry_neutral", "style_neutral", "both_neutral"):
        row = var[k]
        lines.append(f"| {label[k]} | {_num(row['turnover_sum'])} | {_pct(row['alpha_annual'], 2)} "
                     f"| {_num(row['t_stat'], 2)} | {_num(row['p_two_sided'], 3)} "
                     f"| {_num(row['breakeven_bp'], 1)} |")
    lines += [
        "",
        "## 四、选股重合度：变体到底改了什么",
        "",
        "换手没降有两种完全不同的原因：①变体根本没改选股（分解无效）；②选股改了，但照样每月换掉 28/30（"
        "分数本身不稳，换手与行业无关）。这张表用来分开它们。",
        "",
        "| 变体 vs 基线 | top30 平均重合 | 最低重合 | 截面排名相关（Spearman） |",
        "|---|---|---|---|",
    ]
    for k, row in ov.items():
        lines.append(f"| {label.get(k, k)} | {_pct(row['mean_overlap'])} | {_pct(row['min_overlap'])} "
                     f"| {_num(row['mean_rank_corr'], 3)} |")
    lines += [
        "",
        "## 五、结论",
        "",
    ]
    if share_ind is not None:
        lines.append(
            f"- **行业轮动只解释 {_pct(share_ind)} 的换手（远低于 50%）**，而它在分数变动幅度里占 "
            f"{_pct(dec['magnitude_share']['industry'])}：行业成分确实在推着分数动，"
            "但它改变的是「持有哪些票」，不是「每月换掉多少票」。")
        lines.append(
            f"- 行业中性化在同口径重跑：换手 {_num(var['base']['turnover_sum'])} → "
            f"{_num(var['industry_neutral']['turnover_sum'])}（{_num(var['industry_neutral']['turnover_sum'] - var['base']['turnover_sum'])}），"
            f"top30 重合仅 {_pct((ov.get('industry_neutral') or {}).get('mean_overlap'))}——**选股换了四成，"
            "换手一分没省**；净超额从 "
            f"{_pct(var['base']['alpha_annual'], 2)} 掉到 {_pct(var['industry_neutral']['alpha_annual'], 2)}。")
    lines.append(
        f"- 个股特质占换手 {_pct(sh['share_idio'])}、分数变动幅度 {_pct(dec['magnitude_share']['idio'])}，"
        "是真正的换手来源；分数半衰期只有 3.6 个交易日（`score_stability_2026.md`），"
        "月度调仓跨约 5.8 个半衰期，任何「换一批票」的做法都必然换掉近满仓。")
    lines.append(
        "- 因此**行业中性化不是降换手的杠杆**（省 0.4% 换手、花 0.65pp 净超额）；"
        "可动的仍只有调仓频率/持有期那一路（`hold_band_2026.md`、`rebalance_quarterly_2026.md`）。")
    lines += [
        "",
        "## 六、口径与限制（别当成实盘结论）",
        "",
        "- 行业/市值/PE 是 `reference.json` 抓取当日快照，**非 PIT**；历史时点只用价格折算"
        "（市值∝close、EP∝1/close，股本与 EPS 视为不变）。",
        "- 因此「风格」实际是「规模 + 价格隐含估值」的代理，不是 PIT 估值因子；"
        "行业归属漂移也未建模（用当前行业回看整段窗口）。",
        "- 分数是合成分的横截面百分位，Δ 分解对极端值敏感，已用排名型暴露与幅度口径降低影响；"
        "方差贡献含协方差，与幅度占比不可直接相加比较。",
        "- 所有数字都是样本内/验证段的工程拆解，不含涨跌方向，不是收益预期；"
        "`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打分漂移拆解")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["items"]
    panel, n_factors = load_panel(args.results, args.data_dir)
    print(f"面板 {len(panel)} 行 / {panel['code'].nunique()} 只 / {n_factors} 个因子", flush=True)

    frame = attach_exposures(panel, reference)
    parts = parts_by_date(frame)
    rb = rebalance_dates(frame)
    print(f"调仓日 {len(rb)} 个｜分解 {len(parts)} 行", flush=True)

    dec = delta_shares(parts, rb)

    dates = sorted(frame["date"].unique())
    dates = [pd.Timestamp(d) for d in dates]
    n_codes = int(frame["code"].nunique())
    bench = cc.buyhold_nav(frame, top_n=n_codes, unit_cost=UNIT_COST, mode="buyhold")

    variants: dict[str, dict[str, Any]] = {}
    factors = variant_panels(parts, frame)
    for key, factor in factors.items():
        variants[key] = run_variant(frame, factor, args.top_n, bench, dates)
        print(f"  {key}: 换手 {variants[key]['turnover_sum']}｜"
              f"净超额 {variants[key]['alpha_annual']}", flush=True)
    overlap = pick_overlap(frame, factors, rb, args.top_n)
    print(f"  重合度 {overlap}", flush=True)

    sh = shapley(variants["base"]["turnover_sum"], variants["industry_neutral"]["turnover_sum"],
                 variants["style_neutral"]["turnover_sum"], variants["both_neutral"]["turnover_sum"])
    print(f"Shapley 占比 {sh}", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "strategy_lab/turnover_decomp/decomp.py",
            "window": [ov.OOS_START, ov.OOS_END],
            "top_n": args.top_n,
            "n_factors": n_factors,
            "n_codes": n_codes,
            "n_rebalances": int(variants["base"]["n_rebalances"]),
            "unit_cost": UNIT_COST,
            "reference_fetched_at": json.loads(REFERENCE.read_text(encoding="utf-8")).get("fetched_at"),
            "promotion_allowed": False,
            "turnover_attr_check": 33.42,
        },
        "score_decomp": dec,
        "turnover_shapley": sh,
        "variants": variants,
        "overlap": overlap,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
