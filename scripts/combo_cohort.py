"""合成因子组合的「每日 cohort」分布：如果每天照这套规则买前 30 只，5/20 天后是什么结果。

为什么还要这个：组合级 OOS 只给了一个年化数字（12.57%），看不出"明天开始跑，多久能看到结果、
结果大概长什么样"。这里把验证段里**每一个交易日**都当成一次独立信号，统计前 30 只等权的
5/20 日远期收益分布（均值/中位/胜率/P10/P90），用来：

1. 给 paper 台账一个先验区间（真跑出来的数字应该落在这个带子里，否则说明链路有问题）；
2. 算清楚需要多少个样本才可能把"正收益"和"噪声"分开。

注意：相邻交易日的前瞻窗口高度重叠，naive t 会高估显著性，所以同时给一列按 sqrt(h) 打折的
overlap-adjusted t。这是**样本内统计**，不是收益承诺。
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

DEFAULT_MD = PROJECT_ROOT / "reports" / "combo_cohort_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "combo_cohort_2026.json"
MIN_COVERAGE = 0.8


def cohort_returns(panel: pd.DataFrame, top_n: int = 30,
                   horizons: Sequence[int] = (5, 20)) -> dict[int, list[tuple[pd.Timestamp, float]]]:
    """每个交易日取合成分数前 top_n，算 h 个交易日后的等权收益。"""
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0).sort_index()  # 0/负价视为不可定价，不许算成 -100%
    dates = list(close.index)
    pos = {d: i for i, d in enumerate(dates)}
    frame = frame.sort_values(["date", "factor"], ascending=[True, False])

    out: dict[int, list[tuple[pd.Timestamp, float]]] = {h: [] for h in horizons}
    for day, sub in frame.groupby("date", sort=True):
        i = pos.get(pd.Timestamp(day))
        if i is None:
            continue
        codes = [c for c in list(sub["code"].head(top_n)) if c in close.columns]
        if not codes:
            continue
        for h in horizons:
            j = i + h
            if j >= len(dates):
                continue
            row_a = close.iloc[i][codes]
            row_b = close.iloc[j][codes]
            rets = (row_b / row_a - 1.0).replace([np.inf, -np.inf], np.nan).dropna()
            if len(rets) < max(1, math.ceil(len(codes) * MIN_COVERAGE)):
                continue
            out[h].append((pd.Timestamp(day), float(rets.mean())))
    return out


def nav_metrics(nav: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(nav, dtype=float)
    if arr.size < 2 or not np.isfinite(arr).all() or arr[0] <= 0:
        return {"n_days": int(arr.size)}
    total = float(arr[-1] / arr[0] - 1.0)
    n = arr.size
    rets = np.diff(arr) / arr[:-1]
    std = float(rets.std(ddof=1)) if rets.size > 1 else float("nan")
    return {
        "n_days": n,
        "total": round(total, 6),
        "annual": round((1 + total) ** (252.0 / n) - 1, 6),
        "max_dd": round(float(np.min(arr / np.maximum.accumulate(arr) - 1.0)), 6),
        "sharpe": round(float(rets.mean() / std * math.sqrt(252)), 3) if std > 0 else None,
    }


def buyhold_nav(panel: pd.DataFrame, top_n: int = 30, unit_cost: float = 0.0016,
                mode: str = "buyhold", turns_out: list[float] | None = None,
                period: int = 1) -> list[float]:
    """月度再平衡、持仓权重随价格漂移的真实 NAV（不是每日复位）。

    ``mode="constant"`` 保留每日等权复位，用来单独量化"再平衡假设"带来的差。
    unit_cost 默认 0.16%（双边万三 + 卖出印花税 0.1%），按换手比例计。
    ``turns_out`` 不为 None 时，逐日 append 当天的换手比例（不调仓日为 0），
    供 alpha 成本打平点等下游口径复用，避免第二处实现漂移。
    ``period`` 是再平衡间隔（月）：1=月度，3=季度，6=半年，用来量「降换手换多少 alpha」。
    """
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0).sort_index()
    dates = list(close.index)
    cols = list(close.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    price = close.to_numpy(dtype=float)
    ranking = {d: [c for c in sub.sort_values("factor", ascending=False)["code"].head(top_n) if c in cidx]
               for d, sub in frame.groupby("date")}

    vals = np.zeros(len(cols))
    held: list[str] = []
    curve: list[float] = []
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    step = max(1, int(period))
    for i, d in enumerate(dates):
        if i > 0 and held:
            for c in held:
                j = cidx[c]
                p0, p1 = price[i - 1, j], price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        if i > 0 and mode == "constant" and held:
            vals = np.zeros(len(cols))
            for c in held:
                vals[cidx[c]] = total / len(held)
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))
        if rebalance_day:
            picks = ranking.get(d) or []
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(cols))
                for c in picks:
                    new_vals[cidx[c]] = target
                turn = sum(abs(new_vals[cidx[c]] - vals[cidx[c]]) for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
            if turns_out is not None:
                turns_out.append(float(turn))
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def stats(rows: Sequence[tuple[pd.Timestamp, float]], horizon: int) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    vals = np.asarray([v for _, v in rows], dtype=float)
    n = int(vals.size)
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if n > 1 else float("nan")
    t_naive = mean / (std / math.sqrt(n)) if std and std > 0 else float("nan")
    return {
        "n": n,
        "mean": round(mean, 6),
        "median": round(float(np.median(vals)), 6),
        "std": round(std, 6) if np.isfinite(std) else None,
        "hit_rate": round(float((vals > 0).mean()), 4),
        "p10": round(float(np.percentile(vals, 10)), 6),
        "p90": round(float(np.percentile(vals, 90)), 6),
        "worst": round(float(vals.min()), 6),
        "best": round(float(vals.max()), 6),
        "annualized": round(mean * (252.0 / horizon), 6),
        "t_naive": round(t_naive, 3) if np.isfinite(t_naive) else None,
        "t_overlap_adj": round(t_naive / math.sqrt(horizon), 3) if np.isfinite(t_naive) else None,
    }


def by_year(rows: Sequence[tuple[pd.Timestamp, float]]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for ts, v in rows:
        buckets.setdefault(str(pd.Timestamp(ts).year), []).append((ts, v))
    return {y: stats(v, 1) for y, v in sorted(buckets.items())}


def _pct(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 合成因子组合的每日 cohort 分布（样本内）",
        "",
        f"- 运行时间：{meta['run_at']}；验证段 {meta['window'][0]} ~ {meta['window'][1]}；"
        f"每日取合成分数前 {meta['top_n']} 只等权。",
        "- **每个交易日都当成一次信号**，统计 h 个交易日后的等权收益；相邻窗口重叠，naive t 高估显著性，"
        "同时给按 sqrt(h) 打折的 adjusted t。",
        "- 这是样本内统计，用来给 paper 台账定先验区间，不是收益承诺。",
        "",
        "| 持有期 | 样本数 | 均值 | 中位 | 胜率 | P10 | P90 | 最差 | 最好 | 年化 | naive t | 重叠调整 t |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for h in ("5", "20"):
        s = payload["cohort"][h]
        if not s.get("n"):
            lines.append(f"| {h} 日 | 0 | — | — | — | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {h} 日 | {s['n']} | {_pct(s['mean'])} | {_pct(s['median'])} | {s['hit_rate']:.0%} | "
            f"{_pct(s['p10'])} | {_pct(s['p90'])} | {_pct(s['worst'])} | {_pct(s['best'])} | "
            f"{_pct(s['annualized'])} | {s['t_naive']} | {s['t_overlap_adj']} |"
        )
    lines += [
        "",
        "## 月度再平衡的真实 NAV（买入持有 vs 每日等权复位）",
        "",
        "| 口径 | 交易日 | 累计 | 年化 | 最大回撤 | 夏普 |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in (("buyhold", "买入持有（权重随价格漂移）"), ("constant", "每日等权复位"),
                       ("bench", payload.get("bench", {}).get("label") or "池内等权基准")):
        m = payload.get("nav", {}).get(key) or {}
        if not m.get("n_days"):
            continue
        lines.append(f"| {label} | {m['n_days']} | {_pct(m['total'])} | {_pct(m['annual'])} | "
                     f"{_pct(m['max_dd'])} | {m.get('sharpe')} |")
    lines += [
        "",
        "买入持有是更接近真实月度调仓的口径：买入后不每日调回等权，成本按换手 × 0.16%（双边万三 + 卖出印花税 0.1%）计。",
        "两者差多少，就是「每日再平衡」这个假设白送了多少收益。",
        "",
    ]
    bench = payload.get("bench") or {}
    if bench.get("annual_gap") is not None:
        lines += [
            "## 相对基准：选前 30 只，比全买这批票强多少",
            "",
            f"- 基准 = 当日在面板里有完整因子的**全部 {bench.get('n_codes')} 只候选股票**等权，"
            "同样月度再平衡、同 0.16% 成本。",
            f"- 年化差 **{_pct(bench['annual_gap'])}**；验证段末组合净值相对基准 "
            f"**{_pct(bench.get('relative_total'))}**。",
            "- 这是**池内**基准：候选池本身已被策略筛选过，所以它只能回答「选前 30 只 vs 全买这 300 只」"
            "的选股增量，**不构成跑赢全市场的证据**（仓库内没有指数日线，无法算沪深 300 对照）。",
            "- 若年化差 ≤ 0，说明这套打分在候选池内没有排序价值，应当先修排序而不是加仓。",
            "",
            "### 与 `oos_portfolio_2026.md` 的 12.57% 怎么对上",
        "",
        "| 口径 | 成本假设 | 年化 |",
        "|---|---|---|",
        "| 组合模拟（`run_simulation`） | 双边万三 + 1 tick 滑点，**不含印花税** | 12.57% |",
        "| 组合模拟 + 印花税敏感性 | 再加卖出 0.1% × 换手 12.01 | ≈11.37% |",
        "| 本表买入持有 | 换手 × 0.16%（含印花税）+ 不剔除 ST/停牌 | 见上表 |",
        "",
        "三个数字不是矛盾，是成本假设与成分过滤不同：本表更保守（不剔除 ST、成本按整笔换手计），"
        "**估收益时应取更低的那一档**，不要把 12.57% 当基准。",
        "",
        "## 分年（20 日）", "", "| 年份 | 样本数 | 均值 | 胜率 | 最差 |", "|---|---|---|---|---|"]
    for year, s in payload["by_year"]["20"].items():
        if not s.get("n"):
            continue
        lines.append(f"| {year} | {s['n']} | {_pct(s['mean'])} | {s['hit_rate']:.0%} | {_pct(s['worst'])} |")
    lines += [
        "",
        "## 怎么用",
        "",
        "- paper 台账跑出来的 5/20 日均值如果长期落在 P10 以下，说明实盘链路（成交价、停牌、成分）有问题，不是策略问题。",
        "- 重叠调整 t 才是判断「是否显著为正」的口径；按这张表可以反推还需要多少个独立月份。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="合成因子组合的每日 cohort 分布")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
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
    # 因子要 warmup（60 日窗口等），所以面板必须多取一段，只在统计时裁到验证段
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)]
    print(f"面板 {len(panel)} 行 / {panel['code'].nunique()} 只 / {len(items)} 个因子", flush=True)

    cohort = cohort_returns(panel, top_n=args.top_n)
    n_pool = int(panel["code"].nunique())
    curve_combo = buyhold_nav(panel, top_n=args.top_n, mode="buyhold")
    # 基准：同一批候选股票全买、同样月度再平衡与同样成本。池子本身是策略筛过的，
    # 所以它只能回答"选前 30 只比全买这批票强多少"，不等于跑赢全市场。
    curve_bench = buyhold_nav(panel, top_n=n_pool, mode="buyhold")
    nav = {
        "buyhold": nav_metrics(curve_combo),
        "constant": nav_metrics(buyhold_nav(panel, top_n=args.top_n, mode="constant")),
        "bench": nav_metrics(curve_bench),
    }
    a_ann = nav["buyhold"].get("annual")
    b_ann = nav["bench"].get("annual")
    bench = {
        "label": "池内等权（全部候选股票，月度再平衡，同成本）",
        "n_codes": n_pool,
        "annual_gap": (round(float(a_ann) - float(b_ann), 6)
                       if isinstance(a_ann, (int, float)) and isinstance(b_ann, (int, float)) else None),
        "relative_total": (round(float(curve_combo[-1] / curve_bench[-1] - 1.0), 6)
                           if curve_combo and curve_bench and curve_bench[-1] > 0 else None),
    }
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/combo_cohort.py",
            "top_n": args.top_n,
            "window": ["2025-07-01", ov.OOS_END],
            "n_factors": len(items),
        },
        "cohort": {str(h): stats(rows, h) for h, rows in cohort.items()},
        "by_year": {str(h): by_year(rows) for h, rows in cohort.items()},
        "nav": nav,
        "bench": bench,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    for h in ("5", "20"):
        s = payload["cohort"][h]
        print(f"{h} 日：n={s.get('n')} 均值 {s.get('mean')} 胜率 {s.get('hit_rate')} "
              f"调整t {s.get('t_overlap_adj')}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
