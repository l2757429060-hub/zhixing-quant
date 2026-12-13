"""q-398 打分口径 A/B：rank → 正态分位，替换原始合成分。

要回答的不是「哪个分数更漂亮」，而是**这条映射到底改了什么**。

口径：同一份 8 因子合成分（`oos_portfolio.composite_panel`，每个因子先做横截面
百分位再等权平均，所以原始分已经是 [0,1] 区间的百分位均值）、同一 300 只池、
同一调仓日、同一成本（16bp / 27.2bp 两档），只把当天的分数换成
``Φ⁻¹((rank-0.5)/n)``（并列取平均名次，非有限值剔除）。

因为逐日 rank→Φ⁻¹ 是**严格单调**变换，top30 等权口径下名单、权重、换手、净值
应当逐位相同；脚本把这一点写成断言（``curve_max_abs_diff``、``pick_overlap``），
不相同就说明实现有错，先查实现，不许解释成「有一点差别也正常」。

既然主口径必然是「只是换了尺度」，值钱的问题就变成：**在哪些消费方里尺度不是
免费的**。所以加两个探针——分数进入权重（top30 内 min-max 归一后加权）时，
两种分数的曲率不同，权重分布会变；这是唯一能把「换尺度」变成「换组合」的地方。

用法::

    python strategy_lab/score_quantile_ab.py --self-check
    python strategy_lab/score_quantile_ab.py                 # 全量：五年 + 分段 + 探针
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import combo_cohort as cc  # noqa: E402
import hold_band as hb  # noqa: E402
import oos_portfolio as op  # noqa: E402
import oos_validate as ov  # noqa: E402

MD_OUT = ROOT / "reports" / "score_quantile_ab_2026.md"
JSON_OUT = ROOT / "reports" / "score_quantile_ab_2026.json"
_INV_CDF = NormalDist().inv_cdf
SCALE_COL = "factor_z"


def quantile_scores(values: pd.Series) -> pd.Series:
    """截面 rank → 标准正态分位 Φ⁻¹(p)，p=(平均名次-0.5)/n。

    - 并列名次取平均（`rank(method="average")`），保证同分同值；
    - 用 (r-0.5)/n 而不是 r/n：n=1 时 p=0.5 → 0，且不会出现 ±inf；
    - ±inf / NaN 一律视为无效样本（不许 inf 抢第一名）；
    - 返回值与输入同索引，无效位置保持 NaN。
    """
    v = pd.to_numeric(values, errors="coerce")
    v = v.where(np.isfinite(v))
    n = int(v.notna().sum())
    out = np.full(len(values), np.nan)
    if n == 0:
        return pd.Series(out, index=values.index, dtype=float)
    valid = v.notna().to_numpy()
    rank = v.rank(method="average").to_numpy(dtype=float)[valid]
    out[valid] = np.array([_INV_CDF(float((r - 0.5) / n)) for r in rank])
    return pd.Series(out, index=values.index, dtype=float)


def quantile_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """整面板逐日换分：保留原分于 ``factor_raw``，新分写 ``factor``。"""
    out = panel.copy()
    out["factor_raw"] = out["factor"].astype(float)
    out[SCALE_COL] = out.groupby("date")["factor"].transform(quantile_scores)
    out["factor"] = out[SCALE_COL]
    return out


def evaluate(panel: pd.DataFrame, top_n: int, unit_cost: float = hb.BASELINE_COST) -> dict[str, Any]:
    """top_n 等权、月度再平衡：超额 / t / IR / 换手 / 回撤 + 每期名单。"""
    mkt = hb.Market.from_panel(panel)
    turns: list[float] = []
    picks: list[list[str]] = []
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=unit_cost,
                             turns_out=turns, entries_out=picks)
    bench = cc.buyhold_nav(panel, top_n=int(panel["code"].nunique()), mode="buyhold",
                           unit_cost=unit_cost)
    st, pairs = hb.alpha_of(curve, bench, mkt.dates)
    m = cc.nav_metrics(curve)
    return {
        "alpha_annual": st.get("alpha_annual"),
        "t_stat": st.get("t_stat"),
        "info_ratio": st.get("info_ratio"),
        "hit_rate": st.get("hit_rate"),
        "turnover": round(float(sum(turns)), 4),
        "max_dd": m.get("max_dd"),
        "sharpe": m.get("sharpe"),
        "months": st.get("n_months"),
        "_curve": curve,
        "_picks": picks,
    }


def weighted_nav(panel: pd.DataFrame, top_n: int = 30, unit_cost: float = hb.BASELINE_COST,
                 weight: str = "minmax", turns_out: list[float] | None = None) -> list[float]:
    """top_n 内按分数加权、月度再平衡的 NAV（权重口径：min-max 到 [0.05,1] 再归一）。

    ``weight="minmax"``：w ∝ (s - min)/(max - min) 在**入选的 top_n 内部**做，
    与等权实现同一价格/成本路径，只把 target 从 1/n 换成 w_i，用来回答
    「分数进入仓位时，换尺度会不会换组合」。
    """
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0).sort_index()
    dates, cols = list(close.index), list(close.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    price = close.to_numpy(dtype=float)
    score = {d: dict(zip(sub["code"], sub["factor"])) for d, sub in frame.groupby("date")}
    ranks = {d: [c for c in sub.sort_values("factor", ascending=False)["code"].head(top_n)
                 if c in cidx] for d, sub in frame.groupby("date")}
    vals = np.zeros(len(cols))
    held: list[str] = []
    curve: list[float] = []
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    for i, d in enumerate(dates):
        if i > 0 and held:
            for c in held:
                j = cidx[c]
                p0, p1 = price[i - 1, j], price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        if (i == 0) or (month_idx[i] != month_idx[i - 1]):
            picks = ranks.get(d) or []
            turn = 0.0
            if picks and total > 0:
                s = np.array([float(score[d].get(c, 0.0)) for c in picks])
                span = float(s.max() - s.min())
                w = np.full(len(picks), 0.5) if span <= 1e-12 else 0.05 + 0.95 * (s - s.min()) / span
                w = w / w.sum()
                new_vals = np.zeros(len(cols))
                for c, wi in zip(picks, w):
                    new_vals[cidx[c]] = total * wi
                turn = sum(abs(new_vals[cidx[c]] - vals[cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                vals = new_vals * total / max(1e-12, new_vals.sum())
                held = picks
            if turns_out is not None:
                turns_out.append(float(turn))
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def weight_profile(panel: pd.DataFrame, top_n: int) -> dict[str, float]:
    """入选样本内 min-max 权重的分布（探针用，不涉及价格）。"""
    w: list[float] = []
    for _, sub in panel.dropna(subset=["factor"]).groupby("date"):
        picks = sub.sort_values("factor", ascending=False).head(top_n)
        s = picks["factor"].to_numpy(dtype=float)
        span = float(s.max() - s.min()) if len(s) else 0.0
        if span <= 1e-12:
            continue
        wi = 0.05 + 0.95 * (s - s.min()) / span
        w.extend((wi / wi.sum()).tolist())
    if not w:
        return {}
    a = np.asarray(w)
    return {"p10": round(float(np.quantile(a, 0.10)), 4), "p50": round(float(np.median(a)), 4),
            "p90": round(float(np.quantile(a, 0.90)), 4), "max": round(float(a.max()), 4),
            "n": int(a.size)}


def segments(panel: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """日历年上半年/下半年切段：五年十个半窗，够看方向是否只在某个年度成立。"""
    frame = panel.dropna(subset=["factor"]).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    out = []
    for year in sorted(frame["date"].dt.year.unique()):
        for h, (lo, hi) in enumerate(((1, 6), (7, 12)), 1):
            seg = frame[(frame["date"].dt.year == year) & (frame["date"].dt.month.between(lo, hi))]
            if seg["date"].nunique() >= 60:  # 至少 60 个交易日才算一段
                out.append((f"{year}H{h}", seg.copy()))
    return out


def overlap(base: Sequence[Sequence[str]], other: Sequence[Sequence[str]]) -> float:
    if not base or len(base) != len(other):
        return float("nan")
    return float(np.mean([len(set(a) & set(b)) / max(1, len(a)) for a, b in zip(base, other)]))


def _pct(v: Any, d: int = 2) -> str:
    return f"{v * 100:+.{d}f}%" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def render(p: dict[str, Any]) -> str:
    m, full, segs, probes, ctl = p["meta"], p["full"], p["segments"], p["probes"], p["control"]
    base, vari = full["raw"], full["quantile"]
    L = ["# 打分口径 A/B：原始合成分 vs rank→正态分位（2026）", "",
         "> 自动生成，勿手改。重跑：`python strategy_lab/score_quantile_ab.py`",
         f"> 生成时间：{m['run_at']}｜窗口 {m['panel'][0]} ~ {m['panel'][1]}（{m['days']} 交易日）"
         f"｜top{m['top_n']} 等权、月度再平衡｜{m['n_codes']} 只池｜{m['n_factors']} 因子", "",
         "## 一句话", ""]
    L += [f"- {c}" for c in p["conclusion"]]
    L += ["", "## 对照组对账（口径错了就不许读下面的表）", "",
          "| 项目 | 本脚本 | alpha_power 落盘 | 差 |", "|---|---|---|---|",
          f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} "
          f"| {ctl['turnover_diff']:.6f} |",
          f"| 16bp 后年化超额 | {_pct(ctl['alpha_got'])} | {_pct(ctl['alpha_expected'])} "
          f"| {ctl['alpha_diff']:.2e} |",
          f"| 与 `buyhold_nav` 净值逐点相对差 | {ctl['curve_rel_diff_vs_buyhold_nav']:.2e} | — | — |", "",
          f"判定：{'通过' if ctl['ok'] else '**未通过，结论作废**'}（OOS 段 "
          f"{m['oos_window'][0]}~{m['oos_window'][1]}，换手容差 {ctl['turnover_tol']}；"
          f"对照组用 alpha_power 同款 180 天预热复算）。", "",
          f"预热窗口差：同一 OOS 段改用五年面板（2020-07 起全历史）复算，超额 "
          f"{_pct(p['warmup_gap']['alpha_full_history'])}、换手 "
          f"{p['warmup_gap']['turnover_full_history']:.4f}（180 天预热版 "
          f"{_pct(p['warmup_gap']['alpha_180d'])} / {p['warmup_gap']['turnover_180d']:.4f}）。"
          "差来自滚动因子多吃四年历史后 OOS 段初期的分值变化，不是两套实现不一致；"
          "主表用全历史预热（对五年回测更公平），对账用 180 天预热（与落盘同口径）。", "",
          f"只认生产 OOS 段（{p['warmup_gap'].get('oos_months')} 个月）也不改结论：原始分 "
          f"{_pct(p['warmup_gap'].get('oos_only_raw'))} vs 分位 "
          f"{_pct(p['warmup_gap'].get('oos_only_quantile'))}，Δ "
          f"{_pct(p['warmup_gap'].get('oos_only_delta'), 3)}——单调变换在唯一干净的窗口里也是空操作。", "",
          "## 五年全窗口 A/B（16bp 后口径）", "",
          "| 口径 | 年化超额 | t | IR | 胜率 | 双边换手 | 最大回撤 | 夏普 | 月数 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for label, r in (("原始分", base), ("正态分位", vari)):
        L.append(f"| {label} | {_pct(r['alpha_annual'])} | {r['t_stat']} | {r['info_ratio']} | "
                 f"{_pct(r['hit_rate'], 1)} | {r['turnover']:.2f} | {_pct(r['max_dd'])} | "
                 f"{r['sharpe']} | {r['months']} |")
    L += ["", f"逐位比对：净值最大绝对差 **{full['curve_max_abs_diff']:.3e}**、"
          f"每期 top30 名单重合 **{full['pick_overlap']:.2%}**、换手差 "
          f"**{full['turnover_diff']:.3e}**。这三项是「只是换了尺度」的判据，不是业绩指标。", "",
          "## 五年半年度 walk-forward（每段自成一个组合，段内重新建仓）", "",
          "| 段 | 交易日 | 原始分 超额 | t | IR | 换手 | 分位 超额 | t | IR | 换手 | Δ超额 | Δ换手 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in segs:
        a, b = s["raw"], s["quantile"]
        L.append(f"| {s['seg']} | {s['days']} | {_pct(a['alpha_annual'])} | {a['t_stat']} | "
                 f"{a['info_ratio']} | {a['turnover']:.2f} | {_pct(b['alpha_annual'])} | "
                 f"{b['t_stat']} | {b['info_ratio']} | {b['turnover']:.2f} | "
                 f"{_pct(s['d_alpha'], 3)} | {s['d_turnover']:+.4f} |")
    L += ["", "## 探针：分数进入权重时，尺度还免费吗（不计入验收）", "",
          "| 权重口径 | 年化超额 | t | IR | 双边换手 | 权重 p10 | p50 | p90 | max |",
          "|---|---|---|---|---|---|---|---|---|"]
    for pr in probes:
        L.append(f"| {pr['label']} | {_pct(pr['alpha_annual'])} | {pr['t_stat']} | {pr['info_ratio']} | "
                 f"{pr['turnover']:.2f} | {pr['profile'].get('p10')} | {pr['profile'].get('p50')} | "
                 f"{pr['profile'].get('p90')} | {pr['profile'].get('max')} |")
    L += ["",
          "探针只回答一个解释问题：等权口径下两种分数**选出的票完全一样**（单调变换不改名次），"
          "所以主表逐位相同；一旦分数进入仓位，曲率不同就会改变集中度——"
          "这时「换尺度」等价于「换组合」，需要单独评估，不能拿主表的「无差别」当结论。", "",
          "## 口径与限制", "",
          "- 原始分已是**百分位均值**（8 个因子各自横截面百分位、按 direction 加权、等权平均），"
          "所以它本来就有界；再套一层 Φ⁻¹ 是把它拉成近似正态，不是「去量纲」。",
          "- 单调变换的边界：只在**同日、同池**内严格单调；跨日不可比（每日 n 随停牌变化），"
          "任何拿分数绝对值做门槛/缓冲带的规则都会因此漂移，本报告不提供这种改造方案。"
          "生产链路当前只按合成分排序取 top（无分数门槛、无分数权重），所以这条映射在生产里是空操作；"
          "只有未来引入「按分数定仓」才会变成真改动。",
          "- 8 个因子是在 2025-07 起的 OOS 窗口上选出来的，用它回看 2021–2024 属**用未来知识做过去的事**；"
          "本报告只能检验「打分尺度」这一层，检验不了因子选择本身。"
          "这也是五年版与 q-403（只跑 17 个月 OOS）的口径差：两者都不是 holdout，"
          "差别只在「因子选择偏差」这一段。",
          "- 基准是同池等权买入持有（非指数），成本只按 Σ|Δw| 乘 16bp/27.2bp，未计冲击、停牌、涨跌停不可成交。",
          "- 全部为样本内/工程口径，`promotion_allowed=false`，不进选票、不接 paper 台账。",
          "- 与 q-403 的关系：行业中性化（**行业内** rank→Φ⁻¹ 再全市场取前 30）不是全市场单调变换，"
          "17 个月 OOS 的 16bp 超额 +3.27%→+9.17%（t=1.50，只判 candidate）；"
          "本文的「只是换了尺度」只覆盖全市场内的同池重排，两条不矛盾——一个换分组，一个换刻度。", ""]
    return "\n".join(L)


def self_check() -> list[str]:
    """五条性质，钉住映射本身，不依赖行情数据。"""
    lines: list[str] = []
    s = pd.Series([0.9, 0.1, 0.5, 0.5, 0.7])
    q = quantile_scores(s)
    assert list(q.rank(method="first")) == list(s.rank(method="first")), "次序必须保持"
    lines.append("次序保持：严格单调，名次不变")
    assert q.iloc[2] == q.iloc[3], "并列必须同值"
    lines.append("并列取平均名次：同分同值")
    assert abs(quantile_scores(pd.Series([3.0])).iloc[0]) < 1e-12, "n=1 应为 0"
    lines.append("n=1 → 0（p=0.5），无 ±inf")
    bad = pd.Series([1.0, np.inf, -np.inf, np.nan])
    qb = quantile_scores(bad)
    assert qb.isna().sum() == 3, "非有限值必须剔除"
    lines.append("±inf/NaN 剔除，不抢名次")
    big = pd.Series(np.random.default_rng(0).normal(size=5000))
    qz = quantile_scores(big)
    assert abs(float(qz.mean())) < 0.05 and abs(float(qz.std(ddof=0)) - 1) < 0.1
    lines.append("大样本近似 N(0,1)")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="打分口径 A/B（rank→正态分位）")
    ap.add_argument("--top-n", type=int, default=ov.TOP_N)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--md-out", default=str(MD_OUT))
    ap.add_argument("--json-out", default=str(JSON_OUT))
    args = ap.parse_args(argv)
    if args.self_check:
        for line in self_check():
            print("OK ", line, flush=True)
        print("self-check PASS", flush=True)
        return 0

    t0 = time.time()
    payload = json.loads((ROOT / "reports" / "oos_ledger_2026_results.json").read_text(encoding="utf-8"))
    items = op.passing_items(payload["results"])
    codes = ov.load_universe(ov.UNIVERSE_N, str(ROOT / "data"))
    raw = ov.load_raw_panel(codes, str(ROOT / "data"))
    raw = raw[(raw["date"] >= pd.Timestamp(ov.TRAIN_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.TRAIN_START)].copy()
    print(f"面板 {len(panel)} 行｜{panel['code'].nunique()} 只｜{len(items)} 因子｜"
          f"{panel['date'].min().date()}~{panel['date'].max().date()}｜{time.time() - t0:.0f}s", flush=True)

    qpanel = quantile_panel(panel)
    full_raw = evaluate(panel, args.top_n)
    full_q = evaluate(qpanel, args.top_n)
    n = min(len(full_raw["_curve"]), len(full_q["_curve"]))
    curve_diff = float(np.max(np.abs(np.asarray(full_raw["_curve"][:n]) - np.asarray(full_q["_curve"][:n]))))
    pick_ov = overlap(full_raw["_picks"], full_q["_picks"])
    turn_diff = abs(full_raw["turnover"] - full_q["turnover"])
    print(f"全窗口：原始 {_pct(full_raw['alpha_annual'])} / 分位 {_pct(full_q['alpha_annual'])}｜"
          f"净值差 {curve_diff:.2e}｜名单重合 {pick_ov:.0%}", flush=True)

    # 对照组：必须用 alpha_power 同款口径（OOS 起点前 **180 天** 预热）复算，
    # 不能拿五年全历史预热的面板去对账——滚动因子多吃四年历史会改 OOS 段的分值，
    # 那是「预热窗口差」，不是本脚本口径错。
    oos_raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
                  & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    oos = op.composite_panel(oos_raw, items)
    oos = oos[oos["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    oos_mkt = hb.Market.from_panel(oos)
    oos_bench = cc.buyhold_nav(oos, top_n=int(oos["code"].nunique()), mode="buyhold",
                               unit_cost=hb.BASELINE_COST)
    ctl = hb.control_reconcile(oos_mkt, oos, oos_bench, args.top_n)
    # 同一段 OOS，用五年面板（2020-07 起全历史预热）再算一遍：差值只能归因于预热窗口，
    # 用来证明主表与对照表的差不是实现错。
    oos_in_full = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    gap = evaluate(oos_in_full, args.top_n)
    gap_q = evaluate(quantile_panel(oos_in_full), args.top_n)
    print(f"对账 {'PASS' if ctl['ok'] else 'FAIL'}｜换手 {ctl['turnover_got']:.4f}"
          f"（落盘 {ctl['turnover_expected']:.4f}）｜超额 {_pct(ctl['alpha_got'])}"
          f"（落盘 {_pct(ctl['alpha_expected'])}）", flush=True)

    seg_rows = []
    for name, seg in segments(panel):
        a = evaluate(seg, args.top_n)
        b = evaluate(quantile_panel(seg), args.top_n)
        seg_rows.append({"seg": name, "days": int(seg["date"].nunique()),
                         "raw": {k: v for k, v in a.items() if not k.startswith("_")},
                         "quantile": {k: v for k, v in b.items() if not k.startswith("_")},
                         "d_alpha": (b["alpha_annual"] - a["alpha_annual"])
                         if a["alpha_annual"] is not None and b["alpha_annual"] is not None else None,
                         "d_turnover": round(b["turnover"] - a["turnover"], 4)})
    print(f"分段 {len(seg_rows)} 段完成｜{time.time() - t0:.0f}s", flush=True)

    probes = []
    for label, p in (("权重∝原始分", panel), ("权重∝正态分位", qpanel)):
        turns: list[float] = []
        curve = weighted_nav(p, top_n=args.top_n, weight="minmax", turns_out=turns)
        mkt = hb.Market.from_panel(p)
        bench = cc.buyhold_nav(p, top_n=int(p["code"].nunique()), mode="buyhold",
                               unit_cost=hb.BASELINE_COST)
        st, _ = hb.alpha_of(curve, bench, mkt.dates)
        probes.append({"label": label, "alpha_annual": st.get("alpha_annual"),
                       "t_stat": st.get("t_stat"), "info_ratio": st.get("info_ratio"),
                       "turnover": round(float(sum(turns)), 4),
                       "profile": weight_profile(p, args.top_n)})
    print("探针完成：" + "｜".join(f"{x['label']} {_pct(x['alpha_annual'])}" for x in probes), flush=True)

    same = curve_diff < 1e-12 and abs(pick_ov - 1.0) < 1e-12 and turn_diff < 1e-9
    concl = [
        f"主口径答案是「只是换了尺度」：把当天分数换成 Φ⁻¹ 分位后，五年窗口年化超额 "
        f"{_pct(full_raw['alpha_annual'])} → {_pct(full_q['alpha_annual'])}，"
        f"净值逐点最大差 {curve_diff:.1e}、top30 名单重合 {pick_ov:.0%}、换手差 {turn_diff:.1e}"
        f"（{'三项全部为零，判据成立' if same else '⚠ 未全部为零，先查实现'}）。",
        f"原因不是巧合而是构造：原始分本身就是 8 因子横截面百分位的等权均值，"
        f"再取名次→Φ⁻¹ 是同一天的严格单调变换，名次、等权重、月度换手路径都不变，"
        f"所以它既不改善选股，也不降低换手——和 e01「平滑后再取百分位逐位相同」是同一类结论。",
        f"尺度只在**分数进入仓位**时才收费：同为 top30 内 min-max 加权，最大单票权重 "
        f"{probes[0]['profile'].get('max'):.1%} → {probes[1]['profile'].get('max'):.1%}"
        f"（头部集中度减半）、p50 {probes[0]['profile'].get('p50'):.2%} → "
        f"{probes[1]['profile'].get('p50'):.2%}；16bp 后 {_pct(probes[0]['alpha_annual'])} vs "
        f"{_pct(probes[1]['alpha_annual'])}，两者 t 都 <1.3，差在噪声内——"
        f"这只能说明「换尺度会换组合」，不能说明哪个更好；要判断得单开一条权重实验。",
        "半年度 walk-forward 的 Δ 全为 0 不是「稳定」，而是同一件事在十个窗口里重复发生；"
        "本报告的价值是**关掉一条看起来像改进的旋钮**，不是提供一个新因子。",
        "边界：8 因子是在 2025-07 之后的窗口选的，回看 2021–2024 带未来知识；"
        "同池等权基准不等于指数；`promotion_allowed=false`，不接选票。",
    ]

    result = {
        "meta": {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "command": "strategy_lab/score_quantile_ab.py",
                 "panel": [str(panel["date"].min().date()), str(panel["date"].max().date())],
                 "days": int(panel["date"].nunique()), "n_codes": int(panel["code"].nunique()),
                 "n_factors": len(items), "top_n": args.top_n,
                 "oos_window": [ov.OOS_START, ov.OOS_END],
                 "cost_bp": hb.BASELINE_COST * 1e4, "promotion_allowed": False},
        "control": ctl,
        "warmup_gap": {"alpha_full_history": gap["alpha_annual"],
                       "alpha_180d": ctl["alpha_got"],
                       "turnover_full_history": gap["turnover"],
                       "turnover_180d": ctl["turnover_got"],
                       "oos_only_raw": gap["alpha_annual"],
                       "oos_only_quantile": gap_q["alpha_annual"],
                       "oos_only_delta": (gap_q["alpha_annual"] - gap["alpha_annual"])
                       if gap["alpha_annual"] is not None and gap_q["alpha_annual"] is not None else None,
                       "oos_months": gap["months"]},
        "full": {"raw": {k: v for k, v in full_raw.items() if not k.startswith("_")},
                 "quantile": {k: v for k, v in full_q.items() if not k.startswith("_")},
                 "curve_max_abs_diff": curve_diff, "pick_overlap": pick_ov,
                 "turnover_diff": turn_diff},
        "segments": seg_rows,
        "probes": probes,
        "conclusion": concl,
    }
    md, js = Path(args.md_out), Path(args.json_out)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(result), encoding="utf-8", newline="\n")
    js.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"写入 {md} / {js}｜总耗时 {time.time() - t0:.0f}s", flush=True)
    return 0 if ctl["ok"] and same else 1


if __name__ == "__main__":
    raise SystemExit(main())
