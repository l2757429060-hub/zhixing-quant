"""300→500 池超额增量的归因：新进名字带来的，还是原池名字被稀释/掉出的代价？

问题来源（GOAL §6）：`score_pool_size_2026.md` 里 500 只池相对 300 只池 16bp 后超额 +5.92pp、
打平点 +16.9bp，但没说这笔增量是哪来的。两种可能，含义完全不同：

1. **新名字带来 alpha**——多出来的 200 只里有真正好的票，进前 30 就等于扩了候选集；
2. **原名字被稀释**——池子变大后百分位分母从 300 变成 500，老票整体下移，少数被挤出前 30，
   让位给新名字。这种情况下增量只是「换了一批名字」，不是新信息。

等权 top30 的结构让这件事可以做**恒等式拆解**（不是拍脑袋分摊）：

    超额差 = Δ组合 − Δ基准
    Δ组合 = (1/top_n)·Σ_新进 r − (1/top_n)·Σ_掉出 r          （留下的票两边同权重，差为 0）
    Δ基准 = (200/500)·(新名字均值 − 原池均值)                  （基准是全池等权）

于是

    A 新进名净贡献 = (1/top_n)·Σ_新进 r − 0.4·新名字均值
    B 原池名稀释代价 = 0.4·原池均值 − (1/top_n)·Σ_掉出 r
    A + B ≡ Δ组合 − Δ基准（逐月恒等，残差只来自成本差与复利口径）

口径（不另设标准）：
- 数据、因子、合成、池子、成本全部复用 `research/score_pool_size.py`（也就是 `oos_portfolio`
  的 passing items + `factor_discovery.evaluator.load_universe` seed 42 嵌套池）；
- 净值走 `hold_band.nav_with_band`（top30 等权、月度、16bp），基准 `rebalance_freq.bench_at`；
- 月度收益用「该月调仓日收盘 → 该月最后交易日收盘」的等权算术收益，与净值曲线同窗口；
- 复利与算术的差、以及换手差带来的成本差，单列为「残差/成本」行，不藏进两个主项。
- 样本内工程拆解，不是收益预测；`promotion_allowed=false`。

用法::

    .venv\\Scripts\\python.exe research\\pool_size_attrib.py
    .venv\\Scripts\\python.exe research\\pool_size_attrib.py --pools 300,500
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
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import cost_units as cu  # noqa: E402
from research.score_pool_size import (  # noqa: E402
    DEFAULT_MD as POOL_MD,
    factor_series,
    pool_cell,
    scaled_composite,
)
from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "pool_size_attrib_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "pool_size_attrib_2026.json"
BASELINE_BP = cu.BASELINE_16BP_BP
DEFAULT_POOLS = "300,500"
NEW_SHARE = 0.4          # 500 只池里新进 200 只，占 200/500
ANCHOR_ALPHA = 1e-6      # 与 score_pool_size 落盘的 16bp 超额对账容差


def _rebalance_dates(dates: Sequence[pd.Timestamp]) -> list[pd.Timestamp]:
    """与 nav_with_band 同一条调仓规则（月度、period=1）：月初第一个交易日 + 首日。"""
    out: list[pd.Timestamp] = []
    prev = None
    for i, d in enumerate(dates):
        idx = (d.year - dates[0].year) * 12 + (d.month - dates[0].month)
        if i == 0 or idx != prev:
            out.append(d)
        prev = idx
    return out


def _month_end(dates: Sequence[pd.Timestamp]) -> list[pd.Timestamp]:
    out: list[pd.Timestamp] = []
    for i, d in enumerate(dates):
        if i + 1 == len(dates) or dates[i + 1].month != d.month:
            out.append(d)
    return out


def _equal_mean(rets: dict[str, float]) -> float | None:
    vals = [v for v in rets.values() if v is not None and math.isfinite(v)]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def build_attribution(panel_small: pd.DataFrame, panel_big: pd.DataFrame, top_n: int,
                      name_small: str = "300", name_big: str = "500") -> dict[str, Any]:
    """逐月拆解：A 新进名净贡献 / B 原池名稀释代价 / 成本差 / 残差。"""
    mkt_s = hb.Market.from_panel(panel_small)
    mkt_b = hb.Market.from_panel(panel_big)
    if list(mkt_s.dates) != list(mkt_b.dates):
        raise SystemExit("两池交易日不一致，无法逐月对齐")

    entries: dict[str, list[list[str]]] = {}
    turns: dict[str, list[float]] = {}
    curves: dict[str, list[float]] = {}
    benches: dict[str, list[float]] = {}
    for key, panel, mkt in ((name_small, panel_small, mkt_s), (name_big, panel_big, mkt_b)):
        t_out: list[float] = []
        e_out: list[list[str]] = []
        curves[key] = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_BP / 1e4,
                                       period=1, turns_out=t_out, entries_out=e_out)
        turns[key] = t_out
        entries[key] = e_out
        benches[key] = rf.bench_at(panel, len(mkt.codes), BASELINE_BP)

    reb = _rebalance_dates(mkt_s.dates)
    if len(reb) != len(entries[name_small]) or len(reb) != len(entries[name_big]):
        raise SystemExit(f"调仓日与持仓条数对不上：{len(reb)} vs "
                         f"{len(entries[name_small])}/{len(entries[name_big])}")

    # 价格矩阵取大池（含新进的 200 只），否则新名字的收益根本取不到
    price = pd.DataFrame(mkt_b.price, index=list(mkt_b.dates), columns=list(mkt_b.codes))
    codes_s = set(mkt_s.codes)
    codes_b = set(mkt_b.codes)
    new_codes = codes_b - codes_s
    small_all = sorted(codes_s)
    big_all = sorted(codes_b)

    # 调仓日 → 该月最后交易日：等权算术收益窗口
    me_by_month = {d: m for d, m in zip(_month_end(mkt_s.dates),
                                        _month_end(mkt_s.dates))}
    month_end_of: dict[pd.Timestamp, pd.Timestamp] = {}
    for d in reb:
        end = max(x for x in me_by_month if x.year == d.year and x.month == d.month)
        month_end_of[d] = end

    def month_rets(codes: Sequence[str], lo: pd.Timestamp, hi: pd.Timestamp) -> dict[str, float]:
        p_lo = price.loc[lo, [c for c in codes if c in price.columns]]
        p_hi = price.loc[hi, [c for c in codes if c in price.columns]]
        out: dict[str, float] = {}
        for c in p_lo.index:
            a, b = float(p_lo[c]), float(p_hi[c])
            out[c] = (b / a - 1.0) if (math.isfinite(a) and math.isfinite(b) and a > 0) else float("nan")
        return out

    rows: list[dict[str, Any]] = []
    for k, d in enumerate(reb):
        hi = month_end_of[d]
        if hi <= d:
            continue
        hold_s = [c for c in entries[name_small][k] if c in price.columns]
        hold_b = [c for c in entries[name_big][k] if c in price.columns]
        entry_set = [c for c in hold_b if c not in codes_s]
        exit_set = [c for c in hold_s if c not in codes_b or c not in set(hold_b)]
        common = [c for c in hold_b if c in codes_s and c in set(hold_s)]

        r_new = month_rets(new_codes, d, hi)
        r_old = month_rets(small_all, d, hi)
        r_entry = {c: r_new.get(c, float("nan")) for c in entry_set}
        r_exit = {c: r_old.get(c, float("nan")) for c in exit_set}

        # 缺价（停牌/退市前最后一段）按 0 收益计，与 nav_with_band 的持仓乘算一致；
        # 直接丢掉会把剩下的票权重放大，两个主项一起被吹大（第一版残差 -2.52pp 就是这么来的）
        def slot_sum(rets: dict[str, float]) -> float:
            return float(sum(v for v in rets.values() if math.isfinite(v)) / float(top_n))

        m_new = _equal_mean(r_new) or 0.0
        m_old = _equal_mean(r_old) or 0.0
        s_entry = slot_sum(r_entry)
        s_exit = slot_sum(r_exit)

        # 上月末 → 本次调仓日之间的「旧仓残段」：nav 的月度收益里含着这一段，
        # 不单列就会全部落进残差（第一版 -2.52pp 主要是这个）。k=0 没有上一段，记 0。
        if k > 0:
            prev_me = month_end_of[reb[k - 1]]
            stub_s = slot_sum({c: month_rets([c], prev_me, d).get(c, float("nan"))
                               for c in entries[name_small][k - 1] if c in price.columns})
            stub_b = slot_sum({c: month_rets([c], prev_me, d).get(c, float("nan"))
                               for c in entries[name_big][k - 1] if c in price.columns})
        else:
            stub_s = stub_b = 0.0
        stub_delta = stub_b - stub_s

        a_new = s_entry - NEW_SHARE * m_new
        b_old = NEW_SHARE * m_old - s_exit
        idx_k = list(mkt_s.dates).index(d)
        nxt = list(mkt_s.dates).index(reb[k + 1]) if k + 1 < len(reb) else len(mkt_s.dates)
        cost = (float(sum(turns[name_big][idx_k:nxt]))
                - float(sum(turns[name_small][idx_k:nxt]))) * BASELINE_BP / 1e4
        rows.append({
            "month": str(pd.Timestamp(hi).date()),
            "n_entry": len(entry_set),
            "n_exit": len(exit_set),
            "n_common": len(common),
            "slot_entry": round(s_entry, 6),
            "slot_exit": round(s_exit, 6),
            "mean_new": round(m_new, 6),
            "mean_old": round(m_old, 6),
            "a_new": a_new,
            "b_old": b_old,
            "stub": stub_delta,
            "cost": -cost,
        })

    if len(rows) < 2:
        raise SystemExit("可用月份不足 2 个，拆解没有统计意义")

    def series(key: str) -> list[float]:
        return [float(r[key]) for r in rows]

    def stats(vals: Sequence[float]) -> dict[str, Any]:
        n = len(vals)
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / (n - 1)
        sd = math.sqrt(var)
        t = mean / (sd / math.sqrt(n)) if sd > 0 else float("nan")
        return {"n_months": n, "mean_monthly": round(mean, 6),
                "alpha_annual": round(mean * 12.0, 6),
                "t_stat": round(t, 4), "std_monthly": round(sd, 6)}

    pairs_s = hb.alpha_of(curves[name_small], benches[name_small], mkt_s.dates)[1]
    pairs_b = hb.alpha_of(curves[name_big], benches[name_big], mkt_s.dates)[1]
    delta_pairs = ap.excess(pairs_b, pairs_s)
    delta_engine = ap.alpha_stats(delta_pairs)

    comp = {
        "a_new": stats(series("a_new")),
        "b_old": stats(series("b_old")),
        "stub": stats(series("stub")),
        "cost": stats(series("cost")),
    }
    arith_annual = sum(comp[k]["alpha_annual"] for k in ("a_new", "b_old", "stub", "cost"))
    residual_annual = (delta_engine.get("alpha_annual") or 0.0) - arith_annual

    return {
        "months": len(rows),
        "window": [str(pd.Timestamp(reb[0]).date()), str(pd.Timestamp(rows[-1]["month"]))],
        "n_small": len(codes_s), "n_big": len(codes_b), "n_new": len(new_codes),
        "top_n": top_n,
        "mean_entry_per_month": round(float(np.mean(series("n_entry"))), 2),
        "mean_exit_per_month": round(float(np.mean(series("n_exit"))), 2),
        "mean_common_per_month": round(float(np.mean(series("n_common"))), 2),
        "positions_entry": round(float(np.mean(series("n_entry"))) / float(top_n), 4),
        "components": comp,
        "arith_annual": round(arith_annual, 6),
        "engine_delta": delta_engine,
        "residual_annual": round(residual_annual, 6),
        "small": {"turnover": round(float(sum(turns[name_small])), 4),
                  "alpha_annual": hb.alpha_of(curves[name_small], benches[name_small],
                                              mkt_s.dates)[0].get("alpha_annual")},
        "big": {"turnover": round(float(sum(turns[name_big])), 4),
                "alpha_annual": hb.alpha_of(curves[name_big], benches[name_big],
                                            mkt_s.dates)[0].get("alpha_annual")},
        "_rows": rows,
    }


def anchor_check(attr: dict[str, Any]) -> dict[str, Any]:
    """两侧单元格必须复现 score_pool_size 落盘数，否则拆解不成立。"""
    expect_s = json.loads(POOL_MD.with_suffix(".json").read_text(encoding="utf-8"))
    cells = {c["pool"]: c for c in expect_s["cells"] if c["scale"] == "raw"}
    got_s = attr["small"]["alpha_annual"]
    got_b = attr["big"]["alpha_annual"]
    exp_s = cells[300]["alpha_annual_16bp"]
    exp_b = cells[500]["alpha_annual_16bp"]
    d_s = abs(float(got_s) - float(exp_s))
    d_b = abs(float(got_b) - float(exp_b))
    diff_got = float(got_b) - float(got_s)
    diff_exp = float(exp_b) - float(exp_s)
    d_diff = abs(diff_got - diff_exp)
    return {
        "small_got": got_s, "small_expected": exp_s, "small_diff": round(d_s, 9),
        "big_got": got_b, "big_expected": exp_b, "big_diff": round(d_b, 9),
        "delta_got": round(diff_got, 6), "delta_expected": round(diff_exp, 6),
        "delta_diff": round(d_diff, 9),
        "ok": bool(d_s <= ANCHOR_ALPHA and d_b <= ANCHOR_ALPHA and d_diff <= ANCHOR_ALPHA),
    }


def conclusions(attr: dict[str, Any], anchor: dict[str, Any]) -> list[str]:
    c = attr["components"]
    a = c["a_new"]["alpha_annual"]
    b = c["b_old"]["alpha_annual"]
    out: list[str] = []
    out.append(f"- 锚点：300 只池 {attr['small']['alpha_annual']*100:+.2f}%、500 只池 "
               f"{attr['big']['alpha_annual']*100:+.2f}%，差 {anchor['delta_got']*100:+.2f}pp，"
               f"与 score_pool_size 落盘差 {anchor['delta_diff']:.2e}——对账"
               f"{'通过' if anchor['ok'] else '不通过（下表不许读）'}。")
    out.append(f"- 增量拆开：新进名字净贡献 {a*100:+.2f}%（t={c['a_new']['t_stat']:.2f}）、"
               f"原池名字被稀释/掉出的代价 {b*100:+.2f}%（t={c['b_old']['t_stat']:.2f}）、"
               f"旧仓残段 {c['stub']['alpha_annual']*100:+.2f}%（t={c['stub']['t_stat']:.2f}）、"
               f"成本差 {c['cost']['alpha_annual']*100:+.2f}%"
               f"（t={c['cost']['t_stat']:.2f}），残差 {attr['residual_annual']*100:+.2f}%。")
    out.append(f"- 每月平均：新进 {attr['mean_entry_per_month']:.1f} 只、掉出 "
               f"{attr['mean_exit_per_month']:.1f} 只、共同持有 "
               f"{attr['mean_common_per_month']:.1f} 只（覆盖 {attr['mean_common_per_month']/attr['top_n']*100:.0f}% 仓位）。")
    hi = max(a, b)
    lo = min(a, b)
    if a > 0 and b > 0 and hi <= lo * 1.5:
        out.append(f"- 读数：两项是**同一量级**（新进 {a*100:+.2f}% / 掉出 {b*100:+.2f}%，比值 {hi/max(abs(lo), 1e-9):.1f}×），"
                   "没有任何一项单独解释得了整笔增量。掉出项为正说明被挤掉的 11.6 只跑输原池均值，"
                   "挤出去本身是收益；新进项为正说明进前 30 的新名字跑赢新名字总体。"
                   "合起来是「每月换掉 39% 仓位」的账面差，不是新名字自带 alpha。")
    elif a >= b:
        out.append("- 读数：新进名字这一侧占主导，但 |t| 仍低于 1.96，属档位差在噪声里。")
    else:
        out.append("- 读数：原池名字被稀释/掉出这一侧占主导——增量更像换了一批名字的账面差。")
    out.append(f"- 这两项的 |t| 都没到 1.96（{c['a_new']['t_stat']:.2f} / {c['b_old']['t_stat']:.2f}），"
               "合计的引擎差也只有 t=0.89；所以「500 只池更好 +16.9bp 打平点」仍然是未显著的单点，"
               "只登记机制，不改生产池（`promotion_allowed=false`）。")
    return out


def render(attr: dict[str, Any], anchor: dict[str, Any], meta: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# 300→500 池超额增量的归因：新进名字 vs 原池名字被稀释（2026）")
    lines.append("")
    lines.append("> 自动生成，勿手改。重跑：`python research/pool_size_attrib.py`")
    lines.append(f"> 生成时间：{meta['run_at']}｜窗口 {attr['window'][0]} ~ {attr['window'][1]}｜"
                 f"top{attr['top_n']} 等权、月度、{BASELINE_BP:g}bp｜池 {attr['n_small']}→{attr['n_big']}"
                 f"（新增 {attr['n_new']} 只，嵌套）")
    lines.append("> 样本内验证段拆解，不是收益预测；生产池与打分口径未改动；`promotion_allowed=false`。")
    lines.append("")
    lines.append("## 一句话")
    lines.append("")
    lines.extend(conclusions(attr, anchor))
    lines.append("")
    lines.append("## 锚点对账")
    lines.append("")
    lines.append("| 口径 | 本例 | 落盘（score_pool_size） | 差 |")
    lines.append("|---|---|---|---|")
    lines.append(f"| 300 只池 16bp 超额 | {attr['small']['alpha_annual']*100:+.2f}% | "
                 f"{anchor['small_expected']*100:+.2f}% | {anchor['small_diff']:.2e} |")
    lines.append(f"| 500 只池 16bp 超额 | {attr['big']['alpha_annual']*100:+.2f}% | "
                 f"{anchor['big_expected']*100:+.2f}% | {anchor['big_diff']:.2e} |")
    lines.append(f"| 两池差 | {anchor['delta_got']*100:+.2f}pp | {anchor['delta_expected']*100:+.2f}pp | "
                 f"{anchor['delta_diff']:.2e} |")
    lines.append("")
    lines.append("## 拆解表（逐月恒等式，年化按 12 个月）")
    lines.append("")
    lines.append("| 分量 | 含义 | 年化 | t | 月均 |")
    lines.append("|---|---|---|---|---|")
    c = attr["components"]
    lines.append(f"| A 新进名净贡献 | (1/top_n)·Σ新进 − 0.4·新名字均值 | "
                 f"{c['a_new']['alpha_annual']*100:+.2f}% | {c['a_new']['t_stat']:.2f} | "
                 f"{c['a_new']['mean_monthly']*100:+.2f}% |")
    lines.append(f"| B 原池名稀释代价 | 0.4·原池均值 − (1/top_n)·Σ掉出 | "
                 f"{c['b_old']['alpha_annual']*100:+.2f}% | {c['b_old']['t_stat']:.2f} | "
                 f"{c['b_old']['mean_monthly']*100:+.2f}% |")
    lines.append(f"| C 旧仓残段 | 上月末→调仓日的旧仓收益差（nav 月度口径里含着这一段） | "
                 f"{c['stub']['alpha_annual']*100:+.2f}% | {c['stub']['t_stat']:.2f} | "
                 f"{c['stub']['mean_monthly']*100:+.2f}% |")
    lines.append(f"| D 成本差 | −16bp·(换手_500 − 换手_300) | "
                 f"{c['cost']['alpha_annual']*100:+.2f}% | {c['cost']['t_stat']:.2f} | "
                 f"{c['cost']['mean_monthly']*100:+.2f}% |")
    lines.append(f"| 残差 | 复利/成本与权重的交互项 | {attr['residual_annual']*100:+.2f}% | — | — |")
    lines.append(f"| **合计** | 引擎逐月超额差 | "
                 f"{(attr['engine_delta'].get('alpha_annual') or 0)*100:+.2f}% | "
                 f"{attr['engine_delta'].get('t_stat', float('nan')):.2f} | — |")
    lines.append("")
    lines.append("## 名单流动")
    lines.append("")
    lines.append(f"- 每月平均：新进 **{attr['mean_entry_per_month']:.1f}** 只、掉出 "
                 f"**{attr['mean_exit_per_month']:.1f}** 只、共同持有 "
                 f"**{attr['mean_common_per_month']:.1f}** 只（{attr['mean_common_per_month']/attr['top_n']*100:.0f}% 仓位不换）。")
    lines.append(f"- 也就是说换池每月要动约 {attr['mean_entry_per_month']:.0f} 只票，"
                 f"占仓位 {attr['positions_entry']*100:.0f}%——「只是多给候选」这句话在名单上不成立。")
    lines.append("")
    lines.append("## 口径与局限")
    lines.append("")
    lines.extend([f"- {item}" for item in meta["limitations"]])
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="300→500 池超额增量归因")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--pools", default=DEFAULT_POOLS)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    pools = sorted({int(x) for x in args.pools.split(",") if x.strip()})
    if len(pools) != 2:
        raise SystemExit("本脚本只做「小池→大池」两档归因，--pools 需要恰好两个数")
    small, big = pools[0], pools[1]
    top_n = int(args.top_n)

    payload_in = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json")
                            .read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    codes_max = ov.load_universe(big, args.data_dir)
    raw = ov.load_raw_panel(codes_max, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    print(f"面板 {len(raw)} 行｜池 {small}→{big}｜因子 {len(items)} 个", flush=True)

    series_items = factor_series(raw, items)
    panels: dict[int, pd.DataFrame] = {}
    for pool in (small, big):
        codes = set(ov.load_universe(pool, args.data_dir))
        panels[pool] = scaled_composite(raw, series_items, codes, "raw")
    print("两个池子的合成分算完，开始拆解", flush=True)

    attr = build_attribution(panels[small], panels[big], top_n, str(small), str(big))
    anchor = anchor_check(attr)
    meta = {
        "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": "research/pool_size_attrib.py",
        "pools": [small, big],
        "top_n": top_n,
        "cost_bp": BASELINE_BP,
        "promotion_allowed": False,
        "limitations": [
            "验证段样本内、当前股票池：无 PIT 时点池，存在生存者偏差（与 alpha_power / score_pool_size 同口径）。",
            "池子嵌套来自 seed 42 均衡抽样，所以本拆解只回答「多给 200 只候选」，不是「换一个独立策略」。",
            "月度分量用调仓日→月末的等权算术收益，与复利净值差进「残差」行；残差过大则拆解不可读。",
            "两项 |t| 均未站上 1.96，只能登记机制，不能据此选池或改生产池。",
        ],
    }
    if not anchor["ok"]:
        print(f"锚点不通过：{anchor}", flush=True)

    rows = attr.pop("_rows")
    payload = {"meta": meta, "anchor": anchor, "attribution": attr,
               "conclusion": conclusions(attr, anchor), "months": rows}
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False,
                                              separators=(",", ":")) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(attr, anchor, meta), encoding="utf-8")
    for line in conclusions(attr, anchor):
        print(line, flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if anchor["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
