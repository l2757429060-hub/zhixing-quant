"""打分尺度 × 池规模：rank 正态分位 vs 原始百分位合成，在 100/300/500 只池上量名单与超额差。

问题来源：合成分是「每个因子先做横截面百分位、再等权平均」。百分位的分母是**当天可比的股票数**，
所以分数天然依赖池子有多大；而另一种常见做法是把每个因子先换成 rank 正态分位
``Φ⁻¹((rank-0.5)/n)`` 再平均。两件事要分开问：

1. **尺度本身**：同一池子里，原始百分位均值 → 正态分位均值，是不是「只是换了刻度」？
   不是——平均在变换之后与变换之前不可交换，所以两种尺度的 top30 名单可以不同。
2. **池规模**：同一个分数体系换一个更大的池子，分母变了，名单与超额跟着变多少。

口径（不另设标准）：
- 因子与合成都走现存实现：`oos_portfolio.composite_panel` 的同一批 passing items
  （`reports/oos_ledger_2026_results.json`），方向、窗口、成本都沿用
  `hold_band` / `rebalance_freq` 的口径；本文件只多了一条「每因子先取正态分位再平均」。
- 池子用 `factor_discovery.evaluator.load_universe(n)`（seed 42、按板块均衡抽样），
  已验证 100 ⊂ 300 ⊂ 500 严格嵌套，所以三档之间的差来自「新进来的名字」，不是换了另一个池子。
- 净值/换手：`hold_band.nav_with_band`（top30 等权、月度、买入持有、16bp）；
  基准：`rebalance_freq.bench_at(panel, n_codes)` = 该池全池等权、同成本。
- 锚点：pool=300 + 原始百分位合成必须复现已落盘的换手 33.4192、16bp 后超额 +3.27%、
  打平点 25.8bp（`alpha_power_2026.json`）。复现不上，结论一律作废。
- 全部是**验证段样本内**工程拆解，不是收益预测、不是「可盈利」证据，`promotion_allowed=false`。

用法::

    .venv\\Scripts\\python.exe research\\score_pool_size.py
    .venv\\Scripts\\python.exe research\\score_pool_size.py --pools 100,300 --top-n 30
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import cost_units as cu  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "score_pool_size_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "score_pool_size_2026.json"
DEFAULT_POOLS = "100,300,500"
BASELINE_BP = cu.BASELINE_16BP_BP      # 16bp / 单位 Σ|Δw|，与 alpha_power / hold_band 同一列
SCALE_LABEL = {"raw": "原始百分位均值", "norm": "rank 正态分位均值"}

# 锚点：pool=300 + 原始合成必须逐位复现 alpha_power 落盘的三列
ANCHOR = {"turnover": 33.419, "alpha_16bp": 0.032696, "breakeven_bp": 25.8}
TURN_TOL = 5e-4      # 落盘换手留 3 位小数
ALPHA_TOL = 1e-6     # 落盘超额留 6 位
BREAKEVEN_TOL = 0.1  # 落盘打平点留 1 位小数


def _ndtri(q: np.ndarray) -> np.ndarray:
    """标准正态分位函数；scipy 在就用 scipy，不在退回 statistics（慢但结果同）。"""
    try:
        from scipy.special import ndtri

        return ndtri(q)
    except Exception:  # pragma: no cover - 兜底路径只在没装 scipy 时走到
        nd = NormalDist()
        return np.array([nd.inv_cdf(float(x)) for x in q])


def factor_series(raw: pd.DataFrame,
                  items: Sequence[dict[str, Any]]) -> list[tuple[dict[str, Any], pd.Series]]:
    """把每个因子在整块 raw 上算一次（与 composite_panel 同一入口），后面按池子切子集再排名。"""
    out: list[tuple[dict[str, Any], pd.Series]] = []
    for item in items:
        frame = ov.attach_factor(raw, item["expression"])
        out.append((item, frame.set_index(["code", "date"])["factor"]))
    return out


def scaled_composite(raw: pd.DataFrame,
                     series_items: Sequence[tuple[dict[str, Any], pd.Series]],
                     codes: Sequence[str], scale: str) -> pd.DataFrame:
    """一种尺度 + 一个池子 → 带 factor 列的面板（窗口裁到 OOS 起点之后，与 hold_band 一致）。"""
    code_set = set(codes)
    pieces: list[pd.Series] = []
    for item, series in series_items:
        sub = series[series.index.get_level_values("code").isin(code_set)]
        if scale == "raw":
            ranked = sub.groupby(level="date").rank(pct=True)
        elif scale == "norm":
            ranks = sub.groupby(level="date").rank(method="average")
            counts = sub.groupby(level="date").count()
            nvals = counts.reindex(ranks.index.get_level_values("date")).to_numpy(dtype=float)
            q = (ranks.to_numpy(dtype=float) - 0.5) / nvals
            q = np.clip(q, 1e-9, 1 - 1e-9)
            ranked = pd.Series(_ndtri(q), index=ranks.index)
        else:
            raise ValueError(f"未知尺度：{scale}")
        pieces.append(ranked * int(item.get("direction") or 1))
    composite = pd.concat(pieces, axis=1).mean(axis=1, skipna=True)
    panel = raw[raw["code"].isin(code_set)].copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.merge(composite.rename("factor"), left_on=["code", "date"],
                        right_index=True, how="left")
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)]
    return panel


def breakeven_alpha_power_bp(alpha_16bp: Any, turnover_sum: Any,
                             current_cost: float = BASELINE_BP / 1e4) -> float | None:
    """alpha_power 口径打平点：先把 16bp 净超额还原成毛超额，再除以换手。"""
    if alpha_16bp is None or turnover_sum is None:
        return None
    if not (math.isfinite(float(alpha_16bp)) and math.isfinite(float(turnover_sum))):
        return None
    if float(turnover_sum) <= 0:
        return None
    gross = float(alpha_16bp) + float(turnover_sum) * float(current_cost)
    if gross <= 0:
        return None
    return round(gross / float(turnover_sum) * 10000.0, 1)


def pool_cell(panel: pd.DataFrame, pool: int, scale: str, top_n: int) -> dict[str, Any]:
    """一个 (池规模 × 尺度) 单元格：净值、换手、超额、打平点，以及每次调仓的实际持仓。"""
    mkt = hb.Market.from_panel(panel)
    bench = rf.bench_at(panel, len(mkt.codes), BASELINE_BP)
    turns: list[float] = []
    entries: list[list[str]] = []
    counters: dict[str, int] = {}
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_BP / 1e4, period=1,
                             turns_out=turns, entries_out=entries, stats_out=counters)
    stats, _pairs = hb.alpha_of(curve, bench, mkt.dates)
    turnover = float(sum(turns))
    metrics = cc.nav_metrics(curve)
    return {
        "pool": pool,
        "scale": scale,
        "n_codes": int(len(mkt.codes)),
        "n_dates": int(len(mkt.dates)),
        "turnover_sum": round(turnover, 4),
        "alpha_annual_16bp": stats.get("alpha_annual"),
        "t_stat_16bp": stats.get("t_stat"),
        "p_two_sided_16bp": stats.get("p_two_sided"),
        "n_months": stats.get("n_months"),
        "breakeven_bp": breakeven_alpha_power_bp(stats.get("alpha_annual"), turnover),
        "max_dd_16bp": metrics.get("max_dd"),
        "sharpe_16bp": metrics.get("sharpe"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "entries": entries,
    }


def overlap(a: Sequence[Sequence[str]], b: Sequence[Sequence[str]], top_n: int) -> dict[str, Any]:
    """按调仓序号对齐比较两次持仓名单：平均重合只数 / 比例 / 最低重合。"""
    n = min(len(a), len(b))
    if n == 0:
        return {"n_compared": 0, "mean_shared": None, "mean_share": None, "min_share": None}
    shared = [len(set(a[i]) & set(b[i])) for i in range(n)]
    share = [s / float(top_n) for s in shared]
    return {
        "n_compared": n,
        "mean_shared": round(float(np.mean(shared)), 3),
        "mean_share": round(float(np.mean(share)), 4),
        "min_share": round(float(np.min(share)), 4),
        "max_share": round(float(np.max(share)), 4),
    }


def anchor_check(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """pool=300 + 原始合成必须复现 alpha_power 落盘数，否则后面的表都不许读。"""
    base = next((c for c in cells if c["pool"] == 300 and c["scale"] == "raw"), None)
    if base is None:
        return {"ok": False, "note": "缺少 pool=300/raw 单元格"}
    turn_diff = abs(float(base["turnover_sum"]) - ANCHOR["turnover"])
    alpha_got = base["alpha_annual_16bp"]
    alpha_diff = abs(float(alpha_got) - ANCHOR["alpha_16bp"]) if alpha_got is not None else float("inf")
    be_got = base["breakeven_bp"]
    be_diff = abs(float(be_got) - ANCHOR["breakeven_bp"]) if be_got is not None else float("inf")
    return {
        "turnover_got": base["turnover_sum"], "turnover_expected": ANCHOR["turnover"],
        "turnover_diff": round(turn_diff, 6),
        "alpha_got": alpha_got, "alpha_expected": ANCHOR["alpha_16bp"],
        "alpha_diff": round(float(alpha_diff), 9),
        "breakeven_got": be_got, "breakeven_expected": ANCHOR["breakeven_bp"],
        "breakeven_diff": round(float(be_diff), 4),
        "ok": bool(turn_diff <= TURN_TOL and alpha_diff <= ALPHA_TOL and be_diff <= BREAKEVEN_TOL),
    }


def _pct(v: Any, digits: int = 2) -> str:
    """带正负号的百分比（超额、回撤这类有方向的数）。"""
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v) * 100:+.{digits}f}%"
    return "—"


def _share(v: Any, digits: int = 1) -> str:
    """不带正负号的比例（名单重合度这类量），免得 95.2% 被写成 +95.2%。"""
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v) * 100:.{digits}f}%"
    return "—"


def _n1(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):.{digits}f}"
    return "—"


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else float("nan")


def _pp(a: Any, b: Any) -> float | None:
    """两个比例相减，换成百分点；任一缺失就返回 None（不拿 0 冒充）。"""
    if a is None or b is None:
        return None
    if not (math.isfinite(float(a)) and math.isfinite(float(b))):
        return None
    return round((float(a) - float(b)) * 100.0, 3)


def build_analysis(cells: Sequence[dict[str, Any]], pools: Sequence[int],
                   top_n: int) -> dict[str, Any]:
    """把 6 个单元格收成两张对照：同池换尺度、同尺度换池。"""
    by_key = {(c["pool"], c["scale"]): c for c in cells}
    baseline = by_key.get((300, "raw"))
    scale_pairs: list[dict[str, Any]] = []
    pool_pairs: list[dict[str, Any]] = []
    for pool in pools:
        raw = by_key.get((pool, "raw"))
        norm = by_key.get((pool, "norm"))
        if raw and norm:
            scale_pairs.append({
                "pool": pool,
                "overlap": overlap(raw["entries"], norm["entries"], top_n),
                "alpha_raw": raw["alpha_annual_16bp"],
                "alpha_norm": norm["alpha_annual_16bp"],
                "alpha_diff_pp": _pp(norm["alpha_annual_16bp"], raw["alpha_annual_16bp"]),
                "turnover_raw": raw["turnover_sum"],
                "turnover_norm": norm["turnover_sum"],
                "breakeven_raw": raw["breakeven_bp"],
                "breakeven_norm": norm["breakeven_bp"],
            })
        if raw and baseline and pool != 300:
            pool_pairs.append({
                "pool": pool,
                "overlap": overlap(raw["entries"], baseline["entries"], top_n),
                "alpha_diff_pp": _pp(raw["alpha_annual_16bp"], baseline["alpha_annual_16bp"]),
                "turnover_diff": round(raw["turnover_sum"] - baseline["turnover_sum"], 4),
                "breakeven_diff_bp": (round(raw["breakeven_bp"] - baseline["breakeven_bp"], 1)
                                      if raw["breakeven_bp"] is not None
                                      and baseline["breakeven_bp"] is not None else None),
            })
    return {"scale_pairs": scale_pairs, "pool_pairs": pool_pairs}


def conclusions(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    anc = payload["anchor"]
    if not anc["ok"]:
        out.append("**锚点未复现**：pool=300 + 原始百分位合成没有对上 `alpha_power_2026.json` 的 "
                   "33.4192 / +3.27% / 25.8bp，本例结论作废，只留差异表。")
        return out
    out.append(f"锚点复现：pool=300/原始合成 换手 {anc['turnover_got']:.4f}、16bp 后 "
               f"{_pct(anc['alpha_got'])}、打平点 {_n1(anc['breakeven_got'])}bp——与落盘一致。")

    sp = payload["analysis"]["scale_pairs"]
    if sp:
        best = max(sp, key=lambda r: abs(r["alpha_diff_pp"] or 0.0))
        parts = []
        for r in sp:
            share = r["overlap"]["mean_share"]
            parts.append(f"{r['pool']} 只池重合 {_share(share, 1)}")
        worst = min(r["overlap"]["mean_share"] or 0.0 for r in sp)
        out.append(
            "同一池子里只换尺度（原始百分位均值 → rank 正态分位均值）："
            + "、".join(parts)
            + f"；超额差最大在 {best['pool']} 只池（{best['alpha_diff_pp']:+.2f}pp）。"
            + ("名单重合不满 30/30，说明两种尺度不是「只换刻度」——它们对 8 个因子做了"
              "不可交换的平均，改变了排序。"
              if worst < 0.999
              else "名单逐位相同，尺度在这套口径下确实是免费的。"))

    pp = payload["analysis"]["pool_pairs"]
    if pp:
        parts = []
        for r in pp:
            if r["alpha_diff_pp"] is None:
                continue
            share = r["overlap"]["mean_share"]
            parts.append(
                f"{r['pool']} 只池重合 {_share(share, 1)}"
                f"、换手 {r['turnover_diff']:+.2f}、超额 {r['alpha_diff_pp']:+.2f}pp"
                f"、打平点 {r['breakeven_diff_bp']:+.1f}bp")
        out.append(
            "同一尺度换池子（相对 300 只池）：" + "；".join(parts)
            + "。池子越大，原池里的名字百分位整体下移，少数掉出前 30 的位置让给新名字——"
              "这就是「分数依赖分母」的实际代价。")

    turns = [c["turnover_sum"] for c in payload["cells"]]
    ts = [abs(_num(c["t_stat_16bp"])) for c in payload["cells"] if c["t_stat_16bp"] is not None]
    if ts:
        t_txt = f"{min(ts):.2f}~{max(ts):.2f}"
    else:
        t_txt = "—"
    out.append(f"6 个单元格换手 {min(turns):.2f}~{max(turns):.2f}；16bp 后 |t| {t_txt}"
               + ("，全部低于 1.96——档位之间的超额差都还在噪声里，"
                  "不能据此选池子或选尺度。" if ts and max(ts) < 1.96
                  else "，已有个别单元格越过 1.96，但多档比较会放大假阳性，仍不足以定论。"))
    out.append("以上是样本内工程口径，只说明「尺度改变排序、池规模改变分母」这两条机制，"
               "不是收益预测；生产打分口径未改动，`promotion_allowed=false`。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    anc = payload["anchor"]
    lines = [
        "# 打分尺度 × 池规模：rank 正态分位与原始合成，在 100/300/500 只池上的名单与超额差（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/score_pool_size.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、月度、16bp｜池 ∈ {{{', '.join(str(p) for p in meta['pools'])}}}",
        "> 样本内验证段拆解，不是收益预测；生产打分口径未改动；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 锚点对账（复现不上，下面的表一律不许读）",
        "",
        "| 换手（本例 pool=300/raw） | 落盘 | 差 | 16bp 后超额 | 落盘 | 差 | 打平点 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| {anc.get('turnover_got', float('nan')):.4f} | {anc['turnover_expected']:.4f} "
        f"| {anc.get('turnover_diff', float('nan')):.6f} "
        f"| {_pct(anc.get('alpha_got', float('nan')))} | {_pct(anc['alpha_expected'])} "
        f"| {anc.get('alpha_diff', float('nan')):.2e} "
        f"| {_n1(anc.get('breakeven_got', float('nan')))}bp | {_n1(anc['breakeven_expected'])}bp "
        f"| {anc.get('breakeven_diff', float('nan')):.2f} | {'通过' if anc['ok'] else '**未通过**'} |",
        "",
        f"容差：换手 {TURN_TOL}、超额 {ALPHA_TOL}、打平点 {BREAKEVEN_TOL}bp。"
        f"判定：{'通过对账' if anc['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 六个单元格",
        "",
        "| 池（只） | 尺度 | 面板只数 | 双边换手 | 16bp 后超额 | t | 打平点 bp | 最大回撤 | 实际换仓/应调仓 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in payload["cells"]:
        lines.append(
            f"| {c['pool']} | {SCALE_LABEL[c['scale']]} | {c['n_codes']} | {c['turnover_sum']:.2f} "
            f"| {_pct(c['alpha_annual_16bp'])} | {_n1(c['t_stat_16bp'], 2)} "
            f"| {_n1(c['breakeven_bp'])} | {_pct(c['max_dd_16bp'])} "
            f"| {c['rebalance_traded']}/{c['rebalance_scheduled']} |")
    lines += [
        "",
        "## 同一池子换尺度（原始百分位均值 → rank 正态分位均值）",
        "",
        "| 池（只） | 平均名单重合 | 最低重合 | 比较次数 | 原始超额 | 正态超额 | 差 | 原始换手 | 正态换手 "
        "| 原始打平 | 正态打平 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["analysis"]["scale_pairs"]:
        o = r["overlap"]
        lines.append(
            f"| {r['pool']} | {_share(o.get('mean_share'), 1)} | {_share(o.get('min_share'), 1)} "
            f"| {o.get('n_compared')} | {_pct(r['alpha_raw'])} | {_pct(r['alpha_norm'])} "
            f"| {r['alpha_diff_pp']:+.2f}pp | {r['turnover_raw']:.2f} | {r['turnover_norm']:.2f} "
            f"| {_n1(r['breakeven_raw'])}bp | {_n1(r['breakeven_norm'])}bp |")
    lines += [
        "",
        "## 同一尺度换池子（原始合成，相对 300 只池）",
        "",
        "| 池（只） | 平均名单重合 | 最低重合 | 比较次数 | 超额差 | 换手差 | 打平点差 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in payload["analysis"]["pool_pairs"]:
        o = r["overlap"]
        lines.append(
            f"| {r['pool']} | {_share(o.get('mean_share'), 1)} | {_share(o.get('min_share'), 1)} "
            f"| {o.get('n_compared')} | {r['alpha_diff_pp']:+.2f}pp | {r['turnover_diff']:+.2f} "
            f"| {r['breakeven_diff_bp']:+.1f}bp |")
    if not payload["analysis"]["pool_pairs"]:
        lines.append("| — | — | — | — | — | — | — |")
    lines += [
        "",
        "两边重合都按**每次调仓的实际持仓**逐期对齐后取平均（不是拿最后的名单比一次），"
        "所以「平均重合 22/30」这种数字意味着每期要换掉 8 只左右才能换池子/换尺度。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打分尺度 × 池规模稳定性")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--pools", default=DEFAULT_POOLS)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--scales", default="raw,norm")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    pools = sorted({int(x) for x in args.pools.split(",") if x.strip()})
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    top_n = int(args.top_n)

    payload_in = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json")
                            .read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    codes_max = ov.load_universe(max(pools), args.data_dir)
    raw = ov.load_raw_panel(codes_max, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    print(f"面板 {len(raw)} 行｜最大池 {len(codes_max)} 只｜因子 {len(items)} 个", flush=True)

    series_items = factor_series(raw, items)
    print("因子在整块面板上算完，开始按池子切子集排名", flush=True)

    cells: list[dict[str, Any]] = []
    for pool in pools:
        codes = set(ov.load_universe(pool, args.data_dir))
        for scale in scales:
            panel = scaled_composite(raw, series_items, codes, scale)
            if panel["factor"].notna().sum() == 0:
                raise SystemExit(f"pool={pool}/{scale} 合成分全为空，检查因子与池子交集")
            cell = pool_cell(panel, pool, scale, top_n)
            cells.append(cell)
            print(f"pool={pool:>3} {scale:<4}：换手 {cell['turnover_sum']:.2f}｜"
                  f"16bp {_pct(cell['alpha_annual_16bp'])}｜t={_n1(cell['t_stat_16bp'], 2)}｜"
                  f"打平 {_n1(cell['breakeven_bp'])}bp", flush=True)

    anchor = anchor_check(cells)
    analysis = build_analysis(cells, pools, top_n)
    stripped = [{k: v for k, v in c.items() if k != "entries"} for c in cells]
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/score_pool_size.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "pools": pools,
            "scales": scales,
            "top_n": top_n,
            "n_items": len(items),
            "cost_bp": BASELINE_BP,
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
                "池子嵌套来自 seed 42 的均衡抽样，换池不是「换一个独立池」，只是加入更多名字；"
                "不能当成「两个策略」对照。",
                "两种尺度共用同一批因子与同一方向，差只来自「先平均再变换 vs 先变换再平均」的不可交换性。",
                "不得作为晋升或实盘依据；生产打分口径未改动；promotion_allowed=false。",
            ],
        },
        "anchor": anchor,
        "cells": stripped,
        "analysis": analysis,
        "conclusion": conclusions({"anchor": anchor, "cells": cells, "analysis": analysis}),
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False,
                                              separators=(",", ":")) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if anchor["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
