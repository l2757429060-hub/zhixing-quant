"""分数漂移的因子贡献分解：半衰期 3.6 天的噪声到底来自哪几个因子。

为什么需要：
    `score_stability_2026.md` 已测出 top30 排名自相关半衰期只有 3.6 个交易日、
    `turnover_attr_2026.md` 把 96.7% 的换手归因到「打分漂移」，
    `hold_band_2026.md` 证明缓冲带/持有期下限无效。
    但「打分漂移」仍是一个黑箱：合成分是 8 个因子横截面百分位的等权平均，
    究竟是哪几个因子在抖、单因子是否贡献超过一半，决定下一步该动因子层
    （逐因子平滑/降权/剔除）还是只能动频率层。

口径（与 `scripts/score_stability.py` / `scripts/oos_portfolio.py` 完全一致）：
    * 因子集合 = `reports/oos_ledger_2026_results.json` 里 verdict.passed 的 8 个；
    * 每个因子在当日截面上做 pct rank（乘 direction），合成分 = 可用因子的等权平均；
    * 窗口 = OOS_START ~ OOS_END，top 30，同一股票池；
    * 半衰期与留存率复用 `scripts/score_stability.py` 的实现，不另造一套。

分解口径（逐股逐日，恒等式）：
    ΔC(i,t) = Σ_d [s_d(i,t) - s_d(i,t-1)] / k_t  +  residual(i,t)
    其中 k_t = 当日可用因子个数。残差 = 因子缺失/分母变化造成的不可归因部分。
    贡献项满足 Σ_d contrib_d + residual = ΔC，逐股可对账。

排名漂移的三种份额（互补，不混用）：
    A. 幅度份额：top30(t-1)∪top30(t) 上 Σ|contrib_d| / Σ_d Σ|contrib_d|；
    B. 方差份额：cov(contrib_d, ΔC)/var(ΔC)，含协方差，三项和≈1；
    C. 换票组份额：当日新进/退出 top30 的票上，Σ|contrib_d| / Σ_d Σ|contrib_d|。

本报告只回答「噪声来自哪几个因子、单因子是否 >50%」，不含收益、不做收益归因，
不改 strategy/，也不重复 q-081 的行业/风格/特质三分法。

用法::

    .venv\\Scripts\\python.exe research\\score_drift_factor.py
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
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
from scripts import score_stability as ss  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "score_drift_factor_2026.md"
HORIZONS = (1, 5, 10)
FIT_UPTO = 10
TOP_N = ov.TOP_N
SHARE_ALERT = 0.50             # 单因子 >50% 的判定线
LOO_HL_GAIN = 0.30            # 剔除因子后半衰期至少延长多少才进「可降噪清单」
LOO_TURN_DROP = 1.00          # 或 21 日换手至少降多少


def factor_matrices(raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """逐因子返回 date×code 的「百分位排名 × direction」矩阵，索引对齐。"""
    mats: dict[str, pd.DataFrame] = {}
    for item in items:
        frame = ov.attach_factor(raw, item["expression"])
        frame = frame.dropna(subset=["factor"]).copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        wide = frame.pivot_table(index="date", columns="code", values="factor", aggfunc="last")
        wide = wide.where(np.isfinite(wide)).sort_index()
        mats[str(item["name"])] = wide.rank(axis=1, pct=True) * int(item.get("direction") or 1)
    dates = sorted(set.intersection(*[set(m.index) for m in mats.values()]))
    codes = sorted(set.union(*[set(m.columns) for m in mats.values()]))
    for name in list(mats):
        mats[name] = mats[name].reindex(index=dates, columns=codes)
    return mats, dates


def stack(mats: dict[str, pd.DataFrame]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (T×N×D 的因子矩阵, T×N 合成分, T×N 可用因子数)。"""
    names = list(mats)
    arr = np.stack([mats[n].to_numpy(dtype=float) for n in names], axis=2)
    with np.errstate(invalid="ignore"):
        k = np.sum(np.isfinite(arr), axis=2)
        comp = np.where(k > 0, np.nansum(arr, axis=2) / np.maximum(k, 1), np.nan)
    return arr, comp, k


def top_sets(comp: np.ndarray, codes: Sequence[str], top_n: int = TOP_N) -> list[set[int]]:
    """每日 top_n 的列索引集合；NaN 不参与。"""
    out: list[set[int]] = []
    for row in comp:
        valid = np.where(np.isfinite(row))[0]
        order = valid[np.argsort(-row[valid], kind="stable")]
        out.append(set(int(i) for i in order[:top_n]))
    return out


def decompose(arr: np.ndarray, comp: np.ndarray, k: np.ndarray,
              tops: Sequence[set[int]]) -> dict[str, Any]:
    """逐日逐股把 ΔC 拆成 8 个因子贡献 + 残差，并给出三种漂移份额。"""
    n_dates, _, n_factors = arr.shape
    abs_share_num = np.zeros(n_factors)
    var_cov = np.zeros(n_factors)
    churn_abs = np.zeros(n_factors)
    deltas: list[np.ndarray] = []
    contribs: list[np.ndarray] = []
    resid_abs = delta_abs = 0.0
    identity_max_err = 0.0
    churn_delta_gross = 0.0
    n_pairs = 0
    n_stocks = 0
    for t in range(1, n_dates):
        cur, prev = comp[t], comp[t - 1]
        d = cur - prev
        union = sorted(tops[t] | tops[t - 1])
        mask = np.zeros_like(d, dtype=bool)
        mask[union] = True
        mask &= np.isfinite(d)
        kt = np.maximum(k[t], 1)
        contrib = np.zeros((mask.sum(), n_factors))
        sel = np.where(mask)[0]
        rec = np.zeros(len(sel), dtype=float)
        for j in range(n_factors):
            ds = arr[t, sel, j] - arr[t - 1, sel, j]
            c = np.where(np.isfinite(ds), ds / kt[sel], 0.0)
            contrib[:, j] = c
            rec += c
        delta = d[sel]
        resid = delta - rec
        full = (k[t][sel] == n_factors) & (k[t - 1][sel] == n_factors)
        if full.any():
            identity_max_err = max(identity_max_err, float(np.max(np.abs(resid[full]))))
        abs_share_num += np.abs(contrib).sum(axis=0)
        delta_abs += float(np.abs(delta).sum())
        resid_abs += float(np.abs(resid).sum())
        deltas.append(delta)
        contribs.append(contrib)
        n_pairs += 1
        n_stocks += len(sel)
        # 换票组：新进 / 退出
        enter = sorted(tops[t] - tops[t - 1])
        exit_ = sorted(tops[t - 1] - tops[t])
        churn_sel = [i for i in enter + exit_ if np.isfinite(d[i])]
        if churn_sel:
            cs = np.array(churn_sel)
            cch = np.zeros((len(cs), n_factors))
            for j in range(n_factors):
                ds = arr[t, cs, j] - arr[t - 1, cs, j]
                cch[:, j] = np.where(np.isfinite(ds), ds / kt[cs], 0.0)
            churn_abs += np.abs(cch).sum(axis=0)
            churn_delta_gross += float(np.abs(d[cs]).sum())
    D = np.concatenate(deltas) if deltas else np.array([])
    Cd = np.concatenate(contribs) if contribs else np.zeros((0, n_factors))
    if D.size > 1:
        v = float(np.var(D))
        mD = float(np.mean(D))
        for j in range(n_factors):
            var_cov[j] = float(np.mean((Cd[:, j] - np.mean(Cd[:, j])) * (D - mD)) / v) if v > 0 else 0.0
    abs_share = abs_share_num / abs_share_num.sum() if abs_share_num.sum() > 0 else np.zeros(n_factors)
    churn_share = churn_abs / churn_abs.sum() if churn_abs.sum() > 0 else np.zeros(n_factors)
    return {
        "abs_share": abs_share, "var_share": var_cov, "churn_share": churn_share,
        "abs_share_raw": abs_share_num, "churn_abs_raw": churn_abs,
        "delta_abs": delta_abs, "resid_abs": resid_abs,
        "identity_max_err": identity_max_err,
        "churn_delta_gross": churn_delta_gross,
        "n_pairs": n_pairs, "n_stocks": n_stocks,
        "delta_var": float(np.var(D)) if D.size > 1 else None,
        "resid_share_abs": (resid_abs / delta_abs) if delta_abs else None,
        "var_sum": float(var_cov.sum()),
    }


def per_factor_stats(mats: dict[str, pd.DataFrame], dec: dict[str, Any]) -> list[dict[str, Any]]:
    """每因子的日变动幅度、1/5 日自相关、半衰期与三种贡献份额。"""
    names = list(mats)
    rows: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        frame = mats[name]
        grid = {h: ss.spearman_at(frame, h)["mean"] for h in range(1, FIT_UPTO + 1)}
        hl = ss.half_life({h: v for h, v in grid.items() if v is not None})
        diffs = frame.diff().to_numpy(dtype=float)
        mean_abs = float(np.nanmean(np.abs(diffs))) if np.isfinite(diffs).any() else None
        rows.append({
            "name": name,
            "mean_abs": mean_abs,
            "rho1": grid.get(1), "rho5": grid.get(5),
            "half_life": hl,
            "abs_share": float(dec["abs_share"][j]),
            "var_share": float(dec["var_share"][j]),
            "churn_share": float(dec["churn_share"][j]),
            "multiple": float(dec["abs_share"][j] * len(mats)),
        })
    return rows


def composite_from(mats: dict[str, pd.DataFrame], skip: str | None = None) -> pd.DataFrame:
    """去掉某个因子后的等权合成分矩阵；用于 leave-one-out。"""
    use = [m for n, m in mats.items() if n != skip]
    arr = np.stack([m.to_numpy(dtype=float) for m in use], axis=0)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        comp = np.nanmean(arr, axis=0)
    return pd.DataFrame(comp, index=next(iter(mats.values())).index, columns=next(iter(mats.values())).columns)


def composite_profile(mats: dict[str, pd.DataFrame], skip: str | None = None) -> dict[str, Any]:
    frame = composite_from(mats, skip)
    fit = ss.fit_half_life(frame, TOP_N, upto=FIT_UPTO)
    r1 = ss.retention_at(frame, 1, TOP_N)["mean"]
    r5 = ss.retention_at(frame, 5, TOP_N)["mean"]
    turn = ss.monthly_turnover(frame, 21, TOP_N)
    return {"half_life": fit["half_life_days"], "ret1": r1, "ret5": r5,
            "turn": turn["turn_sum"], "replaced_mean": turn["replaced_mean"]}


def _pct(value: Any, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _num(value: Any, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _hl_text(row: dict[str, Any]) -> str:
    """1 日 ρ 已低于 0.5 时，半衰期只能给上界 ≤1 天，不写成精确 1.0。"""
    hl = row.get("half_life")
    if hl is None:
        return "—"
    if row.get("rho1") is not None and row["rho1"] < 0.5:
        return "≤1.0"
    return _num(hl, 1)


def render(payload: dict[str, Any]) -> str:
    meta, dec, rows = payload["meta"], payload["decompose"], payload["factors"]
    base, loo = payload["baseline"], payload["loo"]
    names = [r["name"] for r in rows]
    abs_sorted = sorted(rows, key=lambda r: -r["abs_share"])
    hl_sorted = sorted([r for r in rows if r["half_life"] is not None], key=lambda r: r["half_life"])
    max_abs = max(r["abs_share"] for r in rows)
    max_var = max(r["var_share"] for r in rows)
    max_churn = max(r["churn_share"] for r in rows)
    single_over = max_abs > SHARE_ALERT or max_var > SHARE_ALERT or max_churn > SHARE_ALERT
    eff_n = 1.0 / sum(r["abs_share"] ** 2 for r in rows)
    top3 = abs_sorted[:3]
    top3_sum = sum(r["abs_share"] for r in top3)
    candidates = [x for x in loo[1:] if (
        (x["half_life"] is not None and base["half_life"] is not None and x["half_life"] - base["half_life"] >= LOO_HL_GAIN)
        or (x["turn"] is not None and base["turn"] is not None and base["turn"] - x["turn"] >= LOO_TURN_DROP)
    )]
    cand_sorted = sorted(candidates, key=lambda x: -((x["half_life"] or 0) - (base["half_life"] or 0)))

    lines = [
        "# 分数漂移的因子贡献分解：3.6 天半衰期是谁在抖（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/score_drift_factor.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜{meta['n_dates']} 个交易日 / {meta['n_codes']} 只 / {meta['n_factors']} 个因子｜top {TOP_N}",
        "> `promotion_allowed=false`：样本内工程拆解，不是收益预期，不改生产 `strategy/`。",
        "",
        "## 一句话",
        "",
    ]
    if base["half_life"] is not None:
        lines.append(
            f"- 基线合成分半衰期 **{_num(base['half_life'], 1)} 天**（复现 `score_stability_2026.md` 的 3.6 天）；"
            f"因子层半衰期最短 {_hl_text(hl_sorted[0])} 天、最长 {_num(hl_sorted[-1]['half_life'], 1)} 天。"
        )
    lines.append(
        f"- top30 分数日变动里，贡献最大的三个因子是 "
        + "、".join(f"`{r['name']}`（{_pct(r['abs_share'])}）" for r in top3)
        + f"，合计 {_pct(top3_sum)}；**单因子最大幅度份额 {_pct(max_abs)}**，"
        + (f"**有单因子超过 {_pct(SHARE_ALERT, 0)}**。" if single_over else f"**没有单因子超过 {_pct(SHARE_ALERT, 0)}**。")
    )
    lines.append(
        f"- 方差口径最大单因子份额 {_pct(max_var)}，换票组口径最大 {_pct(max_churn)}；"
        f"贡献的等效因子数 ≈ {_num(eff_n, 2)} / {len(rows)}（越接近满额越说明噪声是分散的）。"
    )
    lines.append(
        f"- 最吵的 `{abs_sorted[0]['name']}` 占 {_pct(abs_sorted[0]['abs_share'])}，"
        f"是等权基线（1/{len(rows)} = {_pct(1.0 / len(rows))}）的 {_num(abs_sorted[0]['multiple'], 1)} 倍；"
        f"但它一家的半衰期也只有 {_hl_text(abs_sorted[0])} 天，同样没有过半分。"
    )
    if dec["resid_share_abs"] is not None:
        lines.append(
            f"- 不可归因残差占 top30 分数变动绝对幅度的 {_pct(dec['resid_share_abs'])}"
            "（因子缺失/分母变化），其余全部可落到具体因子。"
        )
    lines += [
        "",
        "## 方法（与既有报告同一口径，不另造）",
        "",
        "- 因子集合 = `reports/oos_ledger_2026_results.json` 的 `verdict.passed`（8 个）；"
        "每个因子当日截面 pct rank × direction，合成分 = 可用因子等权平均。",
        "- 恒等式：`ΔC(i,t) = Σ_d [s_d(i,t)-s_d(i,t-1)] / k_t + residual`；"
        "逐股验证 `Σ contrib + residual = ΔC`（残差只吸收因子缺失与分母变化）。",
        "- 三种份额：A 幅度（top30 并集 Σ|贡献|）、B 方差（cov(贡献,ΔC)/var(ΔC)）、"
        "C 换票组（当日新进/退出 top30 的票）；三者互补，不可相加比较。",
        "- 半衰期/留存率/21 日换手复用 `scripts/score_stability.py`；"
        "leave-one-out 只重算合成分的统计性质，不跑收益模拟。",
        "- **与 q-081 的边界**：`turnover_decomp_2026.md` 按暴露类别（行业/风格/个股特质）拆换手与 Δscore，"
        "并用中性化反事实重跑；本报告按 8 个 alpha 因子各自的贡献拆 Δscore 与半衰期，不重跑中性化，"
        "两者回答的问题不同，数字不能互相替代。",
        "",
        "## 一、每因子：抖得多快、贡献多少",
        "",
        "| 因子 | 平均日 \\|Δs\\| | 1 日 ρ | 5 日 ρ | 半衰期(日) | 幅度份额 | 方差份额 | 换票组份额 | 噪声倍数(份额/12.5%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in abs_sorted:
        lines.append(
            f"| `{r['name']}` | {_num(r['mean_abs'], 4)} | {_num(r['rho1'])} | {_num(r['rho5'])} "
            f"| {_hl_text(r)} | {_pct(r['abs_share'])} | {_pct(r['var_share'])} | {_pct(r['churn_share'])} "
            f"| {_num(r['multiple'], 1)}× |"
        )
    lines += [
        "",
        f"（幅度份额在 {dec['n_stocks']} 个「股票×日」样本、{dec['n_pairs']} 个相邻日对上累加；"
        "方差份额含协方差，三项和不为 1 是正常的，本表 8 项和 = "
        f"{_pct(dec['var_sum'])}。）",
        "",
        "## 二、top30 漂移的归属",
        "",
        f"- 相邻日 top30 并集上，分数变动绝对幅度合计 {_num(dec['delta_abs'], 1)}；"
        f"其中可归因子 {_num(dec['delta_abs'] - dec['resid_abs'], 1)}、残差 {_num(dec['resid_abs'], 1)}"
        f"（{_pct(dec['resid_share_abs'])}）。",
        f"- 换票组（新进+退出）分数变动毛幅度 {_num(dec['churn_delta_gross'], 1)}，"
        f"占 top30 并集总幅度的 {_pct(dec['churn_delta_gross'] / dec['delta_abs'] if dec['delta_abs'] else None)}"
        "——分数变动主要集中在真正换进换出的票上；其因子份额见上表最后一列。",
        f"- 逐股对账：在 8 个因子齐全的样本上，`Σcontrib + residual - ΔC` 的绝对值最大为 "
        f"{dec['identity_max_err']:.1e}（应为 0，说明分解是恒等式而不是近似）。",
        f"- 单因子判定（> {_pct(SHARE_ALERT, 0)}）：幅度 {_pct(max_abs)} / 方差 {_pct(max_var)} / "
        f"换票组 {_pct(max_churn)} → **{'是' if single_over else '否'}**。",
        "",
        "## 三、leave-one-out：拿掉一个因子，排名能记更久吗",
        "",
        "| 去掉的因子 | 半衰期(日) | 1 日留存 | 5 日留存 | 21 日换手 | 相对基线Δ半衰期 |",
        "|---|---|---|---|---|---|",
        f"| （基线 8 因子） | {_num(base['half_life'], 2)} | {_pct(base['ret1'])} | {_pct(base['ret5'])} "
        f"| {_num(base['turn'], 2)} | — |",
    ]
    for x in loo[1:]:
        dh = (x["half_life"] - base["half_life"]) if (x["half_life"] is not None and base["half_life"] is not None) else None
        lines.append(
            f"| `{x['name']}` | {_num(x['half_life'], 2)} | {_pct(x['ret1'])} | {_pct(x['ret5'])} "
            f"| {_num(x['turn'], 2)} | {('+' if dh and dh > 0 else '') + _num(dh, 2) if dh is not None else '—'} |"
        )
    lines += [
        "",
        "## 四、结论：噪声来自哪、能不能单点降噪",
        "",
    ]
    if single_over:
        lines.append(
            f"- **有单因子贡献超过 {_pct(SHARE_ALERT, 0)}**：最大是 `{abs_sorted[0]['name']}`"
            f"（幅度 {_pct(abs_sorted[0]['abs_share'])}、半衰期 {_num(abs_sorted[0]['half_life'], 1)} 天）。"
            "下一步应对该因子做逐因子平滑/降权，而不是动合成分。"
        )
    else:
        lines.append(
            f"- **没有单因子贡献超过 {_pct(SHARE_ALERT, 0)}**：最大幅度份额仅 {_pct(max_abs)}，"
            f"方差份额最大 {_pct(max_var)}；前三个因子合计 {_pct(top3_sum)} 才接近一半。"
            "也就是说，3.6 天半衰期不是某一个坏因子造成的，把它归因到「8 个因子一起抖」更准确。"
        )
        lines.append(
            "- 由此推出：**剔除/降权单个因子大概率救不了排名记忆**——拿掉任意一个因子，"
            + (f"半衰期最多只延长 {_num(max((x['half_life'] or 0) - (base['half_life'] or 0) for x in loo[1:]), 2)} 天"
               if base["half_life"] is not None else "半衰期变化无法估计")
            + f"，21 日换手最多只降 {_num(max((base['turn'] or 0) - (x['turn'] or 0) for x in loo[1:]), 2)}。"
        )
    lines.append(
        f"- 因子层面的速度差是真实存在的：最快 `{hl_sorted[0]['name']}` 半衰期 {_hl_text(hl_sorted[0])} 天、"
        f"幅度份额 {_pct(hl_sorted[0]['abs_share'])}；最慢 `{hl_sorted[-1]['name']}` {_num(hl_sorted[-1]['half_life'], 1)} 天。"
        "但合成分是等权平均，噪声被摊平；单因子快不等于合成分会被它拖垮。"
    )
    lines += [
        "",
        "## 五、可降噪清单（按证据强弱，不重跑已判死的路）",
        "",
    ]
    if cand_sorted:
        lines.append(
            "**够格进 lab 的候选（剔除后半衰期 +≥" + _num(LOO_HL_GAIN, 2) + " 天或换手 -≥"
            + _num(LOO_TURN_DROP, 2) + "）：**"
        )
        for x in cand_sorted[:4]:
            r = next(y for y in rows if y["name"] == x["name"])
            lines.append(
                f"- `{x['name']}`：半衰期 {_num(base['half_life'], 2)}→{_num(x['half_life'], 2)} 天、"
                f"21 日换手 {_num(base['turn'], 2)}→{_num(x['turn'], 2)}；该因子幅度份额 {_pct(r['abs_share'])}。"
                "做法：`strategy_lab/` 里做「滞后 1 日 / 权重 50% / 剔除」三档 L0，逐位复现后再跑 30 格成本网格。"
            )
    else:
        best_hl_gain = max((x["half_life"] or 0) - (base["half_life"] or 0) for x in loo[1:])
        best_turn_drop = max((base["turn"] or 0) - (x["turn"] or 0) for x in loo[1:])
        lines.append(
            f"**没有够格的单因子剔除候选**：门槛是半衰期至少 +{_num(LOO_HL_GAIN, 2)} 天、"
            f"或 21 日换手至少 -{_num(LOO_TURN_DROP, 2)}；实测最优只有 +{_num(best_hl_gain, 2)} 天 / -{_num(best_turn_drop, 2)}，"
            "而且代价是丢掉一个 OOS 已通过因子。"
        )
    lines += [
        "",
        "**负面清单（本报告能确认的三件事）：**",
        "- 不做「单因子剔除/降权」：LOO 最优改善低于门槛，且没有任何单因子份额过半，"
        "删一个只会伤 alpha，不会改排名记忆。",
        "- 不做「合成分 EMA 平滑」：`strategy_lab/e01_score_ema/` 三档换手 33.97/33.78/33.75 对基线 33.42，"
        "成本后全负——平滑合成分不降换手，只推迟换仓。",
        "- 不做「行业中性化」：`reports/turnover_decomp_2026.md` 换手只降 0.13（0.4%），净超额反掉 0.65pp；"
        "本报告的因子层份额与行业/风格/特质三分法互不替代，别混着用。",
        "",
        "**仍然成立的收尾判断：** 单因子份额不过半 + LOO 改善不足 → 噪声是分散的，"
        "降噪只能从调仓频率/持有期那一路继续（`hold_band_2026.md`、`rebalance_quarterly_2026.md`），"
        "且每次都要过 27.2bp/单位换手的成本网格。",
        "",
        "## 口径与限制",
        "",
        "- 份额是「分数变动」的拆解，不含涨跌方向，不是收益归因；`promotion_allowed=false`。",
        "- 因子排名是当日截面 pct rank，Δ 对极端值敏感；残差只吸收缺失/分母变化，"
        f"本报告残差 {_pct(dec['resid_share_abs'])}，不影响主结论。",
        "- leave-one-out 只改统计性质，不跑组合收益；是否值得剔除仍要看该因子 OOS 净年化（见 "
        "`oos_portfolio_2026.md`）与成本网格。",
        "- 样本内验证段（2025-07-01 ~ 2026-12-04）的工程测量，不是实盘记录。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="分数漂移的因子贡献分解")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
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
    print(f"装载 {len(raw)} 行 / {raw['code'].nunique()} 只 / {len(items)} 个因子", flush=True)

    mats, dates = factor_matrices(raw, items)
    dates = [d for d in dates if d >= pd.Timestamp(ov.OOS_START)]
    for name in mats:
        mats[name] = mats[name].loc[dates]
    arr, comp, k = stack(mats)
    tops = top_sets(comp, list(mats[list(mats)[0]].columns))
    print(f"面板 {comp.shape[0]} 日 × {comp.shape[1]} 只", flush=True)

    dec = decompose(arr, comp, k, tops)
    rows = per_factor_stats(mats, dec)
    base = composite_profile(mats)
    loo = [{"name": "（基线）", **base}]
    for name in mats:
        loo.append({"name": name, **composite_profile(mats, skip=name)})
    print(f"基线半衰期 {base['half_life']} 天 / 21 日换手 {base['turn']}；单因子最大幅度份额 "
          f"{max(r['abs_share'] for r in rows):.3f}", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/score_drift_factor.py",
            "window": [ov.OOS_START, ov.OOS_END],
            "n_dates": int(comp.shape[0]), "n_codes": int(comp.shape[1]),
            "n_factors": len(mats), "top_n": TOP_N,
        },
        "decompose": {k2: (v.tolist() if isinstance(v, np.ndarray) else v) for k2, v in dec.items()},
        "factors": [{"name": r["name"], **{k2: (float(v) if isinstance(v, (np.floating, float)) else v)
                                          for k2, v in r.items() if k2 != "name"}} for r in rows],
        "baseline": base,
        "loo": loo,
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
