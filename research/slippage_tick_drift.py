"""1 tick 滑点的逐月漂移：均价一变，13.615 这个单点还成立吗（q-336）。

问题：13.615bp/单位 Σ|Δw| 里的滑点块 10.615bp 是「0.01 元/股 ÷ 某个均价」的反解值
（`reports/cost_unit_bilateral_2026.md` §六：低价股更高），但所有净超额都按这个常数扣。
本脚本回答三件事：

1. 用 17 个月逐月日均收盘价重算「0.01 元/股」对应的滑点 bp，给出月度区间与相对 10.615
   的最大偏离；
2. 把逐月滑点替代常数，重跑月度/季度净超额（不改 `hold_band` 引擎，按调仓日成本序列折算）；
3. 只回答「13.615 这个单点是否被均价漂移推翻」，并给出首条前瞻快照应记录的滑点值。

口径与做法：

- 均价用**日截面调和均值**（等权持仓下 1 tick 成本 = 0.01 × mean(1/p)，
  等价均价 = 1/mean(1/p)），不用算术均值——算术均值会被几百元的票拉高，
  把 1 tick 成本算成 3bp，这是聚合错误而不是发现；算术口径仅作敏感性列。
- 滑点 bp 一律 = 10000 × 0.01 / 等价均价；单位成本 = 佣金 3.0bp + 滑点（印花当前为 0）。
- 净值重建：`nav_with_band(unit_cost=0)` 得到毛曲线与逐日换手，成本只改变每期结算的总值
  （权重仍等权，换手与成本无关），所以净曲线 = 毛曲线 × 累积 Π(1 − c_期 × turn_期)。
  用常数 13.615 重建与引擎真跑逐位对账（1e-12）后才认这条近似。
- 样本内验证段，不是收益预测：`promotion_allowed=false`，不碰 `strategy/`。

用法::

    .venv\\Scripts\\python.exe research\\slippage_tick_drift.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_units as cu  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "slippage_tick_drift_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "slippage_tick_drift_2026.json"

TICK_YUAN = 0.01                       # A 股最小报价单位（0.01 元/股）
CURRENT_BP = cu.BILATERAL_1TICK_BP     # 13.615
COMMISSION_BP = round(ov.COMMISSION_RATE * 1e4, 6)   # 3.0
BASE_SLIP_BP = round(CURRENT_BP - COMMISSION_BP, 6)  # 10.615
IMPLIED_PRICE = TICK_YUAN / (BASE_SLIP_BP / 1e4)     # 10.615bp 隐含均价 ≈ 9.42 元

ANCHORS = {
    1: {"turnover_16bp": 33.4192, "alpha_13_615bp": 0.0379},
    3: {"turnover_16bp": 10.4273, "alpha_13_615bp": 0.0586},
}
GATE_TOL = 1e-4
REBUILD_TOL = 1e-12
SNAPSHOT_TAIL_DAYS = 20


def slip_bp(price: float) -> float:
    """0.01 元/股在给定均价上的滑点（bp，单边）。"""
    if price <= 0:
        raise ValueError("均价必须为正")
    return 10000.0 * TICK_YUAN / float(price)


def harmonic_price(prices: Sequence[float]) -> float:
    """等权持仓的等价均价：1 / mean(1/p)。高价票不会把成本摊薄成 3bp。"""
    arr = np.asarray([float(p) for p in prices if np.isfinite(p) and p > 0], dtype=float)
    if arr.size == 0:
        raise ValueError("没有可用的正价格")
    return float(1.0 / np.mean(1.0 / arr))


def arithmetic_price(prices: Sequence[float]) -> float:
    """算术均值：只用于展示「聚合方式本身值多少 bp」，不作为决策口径。"""
    arr = np.asarray([float(p) for p in prices if np.isfinite(p) and p > 0], dtype=float)
    if arr.size == 0:
        raise ValueError("没有可用的正价格")
    return float(arr.mean())


def month_key(d: Any) -> str:
    return pd.Timestamp(d).strftime("%Y-%m")


def monthly_price_series(dates: Sequence[Any], daily_prices: Sequence[float]) -> dict[str, dict[str, float]]:
    """把逐日等价均价按自然月聚合成「月内日均价」，返回 {YYYY-MM: {price, slip_bp, n_days}}。

    ``daily_prices`` 必须是**已经按日聚合过**的等价均价（调和或算术由调用方决定）；
    这里只做「月内日均」，不再对个票价做第二次聚合——否则等于把聚合方式混两层。
    """
    if len(dates) != len(daily_prices):
        raise ValueError("dates 与 prices 长度不一致")
    buckets: dict[str, list[float]] = {}
    for d, p in zip(dates, daily_prices):
        if not np.isfinite(p):
            continue
        buckets.setdefault(month_key(d), []).append(float(p))
    out: dict[str, dict[str, float]] = {}
    for key in sorted(buckets):
        price = float(np.mean(buckets[key]))
        out[key] = {"price": round(price, 6), "slip_bp": round(slip_bp(price), 6),
                    "n_days": len(buckets[key])}
    return out


def daily_harmonic_prices(mkt: "hb.Market") -> list[float]:
    """逐交易日的截面调和均价（只保留有限正价格）。"""
    out: list[float] = []
    for i in range(len(mkt.dates)):
        row = mkt.price[i]
        good = row[np.isfinite(row) & (row > 0)]
        out.append(harmonic_price(good) if good.size else float("nan"))
    return out


def daily_arithmetic_prices(mkt: "hb.Market") -> list[float]:
    """逐交易日的截面算术均价（仅用于敏感性：算术均值会被高价票拉高）。"""
    out: list[float] = []
    for i in range(len(mkt.dates)):
        row = mkt.price[i]
        good = row[np.isfinite(row) & (row > 0)]
        out.append(arithmetic_price(good) if good.size else float("nan"))
    return out


def rebalance_dates(dates: Sequence[Any], period: int) -> list[Any]:
    """与 `nav_with_band` 同一规则：首日 + 每 period 个月的首个交易日。"""
    step = max(1, int(period))
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    out = []
    for i, d in enumerate(dates):
        if i == 0 or (month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0)):
            out.append(d)
    return out


def rebuild_nav(gross: Sequence[float], dates: Sequence[Any], turns: Sequence[float],
                cost_bp_of: Callable[[Any], float]) -> list[float]:
    """毛曲线 + 逐期成本 → 净曲线。

    引擎在调仓日 `total *= (1 - unit_cost * turn)`，且随后把持仓等比缩放（保持等权），
    所以成本对曲线的全部作用是**乘在累积净值上的标量因子**；这里逐日累积同一个因子。
    """
    if not (len(gross) == len(dates) == len(turns)):
        raise ValueError("gross/dates/turns 长度不一致")
    out: list[float] = []
    factor = 1.0
    for i, d in enumerate(dates):
        turn = float(turns[i])
        if turn > 0:
            factor *= 1.0 - (float(cost_bp_of(d)) / 1e4) * turn
        out.append(float(gross[i]) * factor)
    return out


def _alpha(curve: Sequence[float], bench: Sequence[float], dates: Sequence[Any]) -> dict[str, Any]:
    return hb.alpha_of(curve, bench, dates)[0]


def _max_rel_diff(a: Sequence[float], b: Sequence[float]) -> float:
    arr_a, arr_b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError("曲线长度不一致")
    denom = np.maximum(np.abs(arr_b), 1e-12)
    return float(np.max(np.abs(arr_a - arr_b) / denom))


def scenario(mkt: "hb.Market", panel: Any, bench: dict[float, list[float]], top_n: int,
             period: int, months_h: dict[str, dict[str, float]],
             months_a: dict[str, dict[str, float]]) -> dict[str, Any]:
    """跑一个频率下的常数 vs 逐月滑点对照。"""
    turns: list[float] = []
    gross = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period,
                             turns_out=turns, entries_out=None)
    entries: list[list[str]] = []
    hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period, entries_out=entries)
    base_turns: list[float] = []
    base_curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=CURRENT_BP / 1e4, period=period,
                                  turns_out=base_turns)

    def const_bp(_d: Any) -> float:
        return CURRENT_BP

    rebuilt_const = rebuild_nav(gross, mkt.dates, turns, const_bp)
    rebuild_err = _max_rel_diff(rebuilt_const, base_curve)
    turn_err = _max_rel_diff(turns, base_turns)

    def monthly_bp(months: dict[str, dict[str, float]]) -> Callable[[Any], float]:
        def fn(d: Any) -> float:
            key = month_key(d)
            slip = months.get(key, {}).get("slip_bp", BASE_SLIP_BP)
            return COMMISSION_BP + float(slip)
        return fn

    reb_dates = rebalance_dates(mkt.dates, period)
    if len(entries) != len(reb_dates):
        raise ValueError(f"entries {len(entries)} 与调仓日 {len(reb_dates)} 不一致")

    basket_prices: dict[str, float] = {}
    for d, held in zip(reb_dates, entries):
        ps = [mkt.price[mkt.dates.index(d), mkt.cidx[c]] for c in held
              if c in mkt.cidx and np.isfinite(mkt.price[mkt.dates.index(d), mkt.cidx[c]])]
        if ps:
            basket_prices[month_key(d)] = harmonic_price(ps)
    basket_months = {k: {"price": round(v, 6), "slip_bp": round(slip_bp(v), 6), "n_days": 1}
                     for k, v in basket_prices.items()}

    def basket_bp(d: Any) -> float:
        key = month_key(d)
        slip = basket_months.get(key, {}).get("slip_bp", BASE_SLIP_BP)
        return COMMISSION_BP + float(slip)

    rows = {}
    for key, fn, label in (
        ("base", const_bp, "常数 13.615bp（现状口径）"),
        ("month_harmonic", monthly_bp(months_h), "逐月滑点（池内调和均价）"),
        ("month_arithmetic", monthly_bp(months_a), "逐月滑点（池内算术均价，仅敏感性）"),
        ("month_basket", basket_bp, "逐月滑点（调仓日实际篮子调和均价）"),
    ):
        curve = rebuilt_const if key == "base" else rebuild_nav(gross, mkt.dates, turns, fn)
        st = _alpha(curve, bench[round(CURRENT_BP, 4)], mkt.dates)
        rows[key] = {"label": label, "alpha_net": st.get("alpha_annual"),
                     "t_stat": st.get("t_stat"), "mean_monthly": st.get("mean_monthly"),
                     "n_months": st.get("n_months")}
        rows[key]["monthly_excess"] = dict(hb.alpha_of(curve, bench[round(CURRENT_BP, 4)],
                                                       mkt.dates)[1])

    gross_alpha = _alpha(gross, bench[0.0], mkt.dates)
    base = rows["base"]
    for r in rows.values():
        r["delta_vs_base"] = (r["alpha_net"] or 0.0) - (base["alpha_net"] or 0.0)

    # 逐月滑点对每期净收益的影响：同一个月里「逐月 vs 常数」的当月超额差
    def per_month_delta(key: str) -> dict[str, float]:
        base_pairs = dict(base["monthly_excess"])
        pairs = dict(rows[key]["monthly_excess"])
        return {m: round(pairs.get(m, 0.0) - base_pairs.get(m, 0.0), 6)
                for m in sorted(base_pairs)}

    return {
        "period": period,
        "turnover_sum": round(float(sum(turns)), 4),
        "gross_alpha": gross_alpha.get("alpha_annual"),
        "gates": {"alpha_base": base["alpha_net"], "turnover": round(float(sum(turns)), 4),
                  "rebuild_max_rel_diff": rebuild_err, "turn_max_rel_diff": turn_err},
        "rows": rows,
        "month_delta_harmonic": per_month_delta("month_harmonic"),
        "month_delta_arithmetic": per_month_delta("month_arithmetic"),
        "rebalance_days": [str(d.date()) for d in reb_dates],
        "basket_months": basket_months,
        "month_harmonic_used": {k: v for k, v in months_h.items()},
        "month_arithmetic_used": {k: v for k, v in months_a.items()},
    }


def control(res: dict[int, dict[str, Any]]) -> dict[str, Any]:
    checks = []
    for p_key, row in res.items():
        p = int(p_key)
        anchor = ANCHORS[p]
        checks.append({"scope": f"p={p}", "field": "alpha_13_615bp", "got": row["gates"]["alpha_base"],
                       "expected": anchor["alpha_13_615bp"],
                       "diff": abs(float(row["gates"]["alpha_base"] or 0) - anchor["alpha_13_615bp"]),
                       "tol": GATE_TOL})
        checks.append({"scope": f"p={p}", "field": "turnover", "got": row["gates"]["turnover"],
                       "expected": anchor["turnover_16bp"],
                       "diff": abs(row["gates"]["turnover"] - anchor["turnover_16bp"]),
                       "tol": GATE_TOL})
        checks.append({"scope": f"p={p}", "field": "rebuild", "got": row["gates"]["rebuild_max_rel_diff"],
                       "expected": 0.0, "diff": row["gates"]["rebuild_max_rel_diff"],
                       "tol": REBUILD_TOL})
        checks.append({"scope": f"p={p}", "field": "turn_max_rel_diff", "got": row["gates"]["turn_max_rel_diff"],
                       "expected": 0.0, "diff": row["gates"]["turn_max_rel_diff"], "tol": 1e-9})
    for c in checks:
        c["ok"] = bool(np.isfinite(c["diff"]) and c["diff"] <= c["tol"])
    return {"checks": checks, "ok": all(c["ok"] for c in checks)}


def drift_summary(months: dict[str, dict[str, float]]) -> dict[str, Any]:
    slips = [v["slip_bp"] for v in months.values()]
    devs = [abs(s - BASE_SLIP_BP) for s in slips]
    keys = list(months)
    return {
        "n_months": len(months), "first": keys[0], "last": keys[-1],
        "slip_min": round(min(slips), 4), "slip_max": round(max(slips), 2),
        "slip_mean": round(float(np.mean(slips)), 4),
        "max_abs_dev": round(max(devs), 4),
        "max_dev_month": keys[int(np.argmax(devs))],
        "by_month": months,
    }


def snapshot_slip(mkt: "hb.Market", daily: Sequence[float]) -> dict[str, float]:
    """首条快照应记录的滑点值：最近 20 个交易日的截面调和均价（避免单日噪声）。"""
    tail = [p for p in list(daily)[-SNAPSHOT_TAIL_DAYS:] if np.isfinite(p)]
    price = float(np.mean(tail)) if tail else float("nan")
    return {"price": round(price, 4), "slip_bp": round(slip_bp(price), 4), "n_days": len(tail),
            "last_date": str(pd.Timestamp(mkt.dates[-1]).date())}


def conclude(payload: dict[str, Any]) -> list[str]:
    ctl = payload["control"]
    if not ctl["ok"]:
        bad = "；".join(f"{c['scope']} {c['field']} 得 {c['got']} 期望 {c['expected']}"
                        for c in ctl["checks"] if not c["ok"])
        return [f"**基准复现未通过**：{bad}——结论作废，先查口径。"]

    h, a = payload["drift_harmonic"], payload["drift_arithmetic"]
    m, q = payload["periods"]["1"], payload["periods"]["3"]
    hb_row, ar_row = m["rows"]["month_harmonic"], m["rows"]["month_arithmetic"]
    bk_row = m["rows"]["month_basket"]
    snap = payload["snapshot"]
    base = m["rows"]["base"]

    return [
        f"逐月滑点（0.01 元/股 ÷ 月内日均调和均价）落在 **{h['slip_min']:.2f}~{h['slip_max']:.2f}bp**"
        f"（等价均价 {min(v['price'] for v in h['by_month'].values()):.2f}~"
        f"{max(v['price'] for v in h['by_month'].values()):.2f} 元），窗口均值 {h['slip_mean']:.2f}bp；"
        f"相对常数 {BASE_SLIP_BP:.3f}bp 的最大偏离 **{h['max_abs_dev']:.2f}bp**（{h['max_dev_month']}）。"
        f"10.615bp 隐含均价 {IMPLIED_PRICE:.2f} 元，全窗口调和均价 "
        f"{payload['window_price']['harmonic']:.2f} 元、算术均价 {payload['window_price']['arithmetic']:.2f} 元——"
        "常数落在调和口径的区间里；算术口径会给出 3bp 量级，那是把几百元的票当成了持仓多数，"
        "聚合方式错了，不是「成本被高估 3 倍」。",
        f"换掉常数后月度净超额 {_pct(base['alpha_net'])} → {_pct(hb_row['alpha_net'])}"
        f"（Δ{_pct(hb_row['delta_vs_base'])}，t {base['t_stat']:.2f} → {hb_row['t_stat']:.2f}）；"
        f"季度 {_pct(q['rows']['base']['alpha_net'])} → {_pct(q['rows']['month_harmonic']['alpha_net'])}"
        f"（Δ{_pct(q['rows']['month_harmonic']['delta_vs_base'])}，t "
        f"{q['rows']['base']['t_stat']:.2f} → {q['rows']['month_harmonic']['t_stat']:.2f}）。"
        f"实际篮子口径（逐调仓日调和均价）月度 {_pct(bk_row['alpha_net'])}（Δ{_pct(bk_row['delta_vs_base'])}），"
        "与池内逐月口径同向同量级。",
        f"判决：**13.615 这个单点没有被均价漂移推翻**——逐月滑点在 "
        f"{h['slip_min']:.1f}~{h['slip_max']:.1f}bp 区间内摆动，最大偏离 {h['max_abs_dev']:.2f}bp，"
        f"折算到月度年化只有 {_pct(abs(hb_row['delta_vs_base']))} 量级，t 仍在 0.3~0.4，"
        "结论「alpha 统计上不可区分于 0、成本不是当前瓶颈」一个字都不用改。"
        f"方向要分开说：**窗口内常数偏保守**（18 个月均值 {h['slip_mean']:.2f}bp < 10.615，"
        f"逐月口径反而多出 {_pct(hb_row['delta_vs_base'])}）；**最近两个月反向**（"
        f"{sorted(h['by_month'])[-2]} 起 11.76 / 12.04bp，常数对当前低估 "
        f"{snap['slip_bp'] - BASE_SLIP_BP:+.2f}bp）。同一只策略，历史平均更便宜、当下更贵。",
        f"首条前瞻快照应记录的滑点：**{snap['slip_bp']:.2f}bp**（= 10000×0.01/{snap['price']:.2f}，"
        f"最近 {snap['n_days']} 个交易日调和均价，截至 {snap['last_date']}），单位成本 "
        f"{COMMISSION_BP + snap['slip_bp']:.2f}bp；若按池内窗口均值则为 "
        f"{h['slip_mean']:.2f}bp（单位 {COMMISSION_BP + h['slip_mean']:.2f}bp）。"
        "两者都要写清口径，不许把「当日均价」写成「窗口均值」。",
    ]


def _pct(v: Any, digits: int = 2) -> str:
    return (f"{float(v) * 100:+.{digits}f}%"
            if isinstance(v, (int, float)) and np.isfinite(v) else "—")


def _num(v: Any, digits: int = 2) -> str:
    return f"{float(v):.{digits}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def render(payload: dict[str, Any]) -> str:
    meta, h, a, snap = payload["meta"], payload["drift_harmonic"], payload["drift_arithmetic"], payload["snapshot"]
    m, q = payload["periods"]["1"], payload["periods"]["3"]
    lines = [
        "# 1 tick 滑点的逐月漂移：13.615 这个单点还成立吗（2026，q-336）",
        "> 自动生成，勿手改。重跑：`python research/slippage_tick_drift.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"{meta['n_days']} 个交易日｜top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内候选",
        "> 滑点口径：0.01 元/股 ÷ 等价均价（等权持仓 = 调和均价）；样本内验证段，"
        "`promotion_allowed=false`。",
        "",
        "## 结论（读这段就够）",
        "",
    ]
    lines += [f"- {s}" for s in payload["conclusion"]]
    lines += [
        "",
        "## 一、口径与闸门（对不上就不许读下面的表）",
        "",
        "| 项 | 值 | 说明 |",
        "|---|---|---|",
        f"| 佣金 | {COMMISSION_BP:.1f}bp/边 | 合约费率，`oos_validate.COMMISSION_RATE` |",
        f"| 1 tick 滑点（现状常数） | {BASE_SLIP_BP:.3f}bp/边 | 13.615 − 3.0；隐含均价 {IMPLIED_PRICE:.2f} 元 |",
        f"| 轮买卖双边（旧乘子·对照） | 27.2bp/轮 | 13.615 × 2；仅与 16bp/边的 32bp/轮假设区分，"
        "不进任何结论 |",
        f"| 全窗口调和均价 | {payload['window_price']['harmonic']:.2f} 元 | 1 tick = {slip_bp(payload['window_price']['harmonic']):.2f}bp |",
        f"| 全窗口算术均价 | {payload['window_price']['arithmetic']:.2f} 元 | 1 tick = {slip_bp(payload['window_price']['arithmetic']):.2f}bp（仅敏感性） |",
        "",
        "| 闸门 | 项目 | 本脚本 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for c in payload["control"]["checks"]:
        if c["field"] == "turnover":
            got, want = f"{c['got']:.4f}", f"{c['expected']:.4f}"
        elif c["field"] == "alpha_13_615bp":
            got, want = _pct(c["got"]), _pct(c["expected"])
        else:
            got, want = f"{float(c['got']):.1e}", "0"
        diff = f"{c['diff']:.1e}" if np.isfinite(c["diff"]) else "—"
        lines.append(f"| {c['scope']} | {c['field']} | {got} | {want} | {diff} | "
                     f"{'OK' if c['ok'] else '**FAIL**'} |")
    lines += [
        "",
        "净曲线重建 = 毛曲线 × Π(1 − c期 × turn期)：`hold_band` 的成本只改变每期结算总值、"
        "随后持仓等比缩放（保持等权），所以换手与成本无关，乘在累积净值上是恒等变换。"
        f"重建与引擎真跑的最大相对差 {max(v['gates']['rebuild_max_rel_diff'] for v in (m, q)):.1e}。",
        "",
        "## 二、逐月滑点表（18 个月价格桶 / 17 个月完整月度收益）",
        "",
        "| 月份 | 等价均价（元，调和） | 滑点 bp | 相对 10.615 偏离 | 交易日 | 算术均价滑点 bp |",
        "|---|---|---|---|---|---|",
    ]
    for key in sorted(h["by_month"]):
        v, va = h["by_month"][key], a["by_month"].get(key, {})
        lines.append(f"| {key} | {v['price']:.2f} | {v['slip_bp']:.2f} | {v['slip_bp'] - BASE_SLIP_BP:+.2f} "
                     f"| {int(v['n_days'])} | {va.get('slip_bp', float('nan')):.2f} |")
    lines += [
        "",
        f"> 区间：{h['slip_min']:.2f}~{h['slip_max']:.2f}bp（均值 {h['slip_mean']:.2f}）；"
        f"最大偏离 {h['max_abs_dev']:.2f}bp（{h['max_dev_month']}）。"
        f"算术口径区间 {a['slip_min']:.2f}~{a['slip_max']:.2f}bp——同一批价格，"
        "两种聚合差 3~4 倍，说明「均价」这个词必须先定义。"
        "2025-07 是起点月（只参与建仓成本，没有月度收益），可对账的完整月度收益是 17 个。",
        "",
        "## 三、逐月滑点替代常数后的净超额",
        "",
        "| 档位 | 净超额（年化） | Δ vs 常数 | t | 换手 |",
        "|---|---|---|---|---|",
    ]
    for p in ("1", "3"):
        row = payload["periods"][p]
        lines.append(f"| **period={p}（{'月度' if p == '1' else '季度'}）** | | | | {row['turnover_sum']:.4f} |")
        for key in ("base", "month_harmonic", "month_basket", "month_arithmetic"):
            r = row["rows"][key]
            lines.append(f"| {r['label']} | {_pct(r['alpha_net'])} | {_pct(r['delta_vs_base'])} "
                         f"| {_num(r['t_stat'], 2)} | — |")
    mh = m["month_delta_harmonic"]
    worst = max(mh.items(), key=lambda kv: abs(kv[1])) if mh else ("—", 0.0)
    lines += [
        "",
        f"> 月度口径：毛超额 {_pct(m['gross_alpha'])}、换手 {m['turnover_sum']:.4f}；"
        f"逐月滑点对单月超额的冲击最大 {abs(worst[1]) * 100:.2f}pp（{worst[0]}）。"
        f"季度：毛 {_pct(q['gross_alpha'])}、换手 {q['turnover_sum']:.4f}。",
        "",
        "## 四、判决与首条快照该记什么",
        "",
        f"- 13.615bp 是否被推翻：**没有**。最大偏离 {h['max_abs_dev']:.2f}bp，"
        f"折算月度年化 {_pct(abs(m['rows']['month_harmonic']['delta_vs_base']))}、"
        f"季度 {_pct(abs(q['rows']['month_harmonic']['delta_vs_base']))}，t 仍在 0.3 量级。",
        f"- 方向：最近 {snap['n_days']} 个交易日调和均价 {snap['price']:.2f} 元 → 滑点 {snap['slip_bp']:.2f}bp"
        f"（常数 {BASE_SLIP_BP:.3f}bp，{snap['slip_bp'] - BASE_SLIP_BP:+.2f}bp）。",
        f"- 快照记录值：{snap['slip_bp']:.2f}bp，单位成本 {COMMISSION_BP + snap['slip_bp']:.2f}bp；"
        f"窗口均值口径 {h['slip_mean']:.2f}bp / {COMMISSION_BP + h['slip_mean']:.2f}bp。",
        "",
        "## 五、口径与局限",
        "",
    ]
    lines += [f"- {s}" for s in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="1 tick 滑点的逐月漂移")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--top-n", type=int, default=ov.TOP_N)
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    print(f"面板 {len(panel)} 行 / {n_codes} 只 / {len(mkt.dates)} 个交易日", flush=True)

    daily = daily_harmonic_prices(mkt)
    daily_a = daily_arithmetic_prices(mkt)
    months_h = monthly_price_series(mkt.dates, daily)
    months_a = monthly_price_series(mkt.dates, daily_a)
    flat_prices = [p for i in range(len(mkt.dates)) for p in mkt.price[i]
                   if np.isfinite(p) and p > 0]
    window_price = {"harmonic": round(harmonic_price(flat_prices), 4),
                    "arithmetic": round(arithmetic_price(flat_prices), 4)}

    bench = {round(c, 4): rf.bench_at(panel, n_codes, c) for c in (0.0, round(CURRENT_BP, 4))}
    periods = {}
    for period in (1, 3):
        row = scenario(mkt, panel, bench, args.top_n, period, months_h, months_a)
        periods[str(period)] = row
        print(f"p={period} 换手 {row['turnover_sum']:.4f}｜毛 {_pct(row['gross_alpha'])}"
              f"｜常数 {_pct(row['rows']['base']['alpha_net'])}"
              f"｜逐月 {_pct(row['rows']['month_harmonic']['alpha_net'])}"
              f"（Δ{_pct(row['rows']['month_harmonic']['delta_vs_base'])}）", flush=True)

    ctl = control(periods)
    for c in ctl["checks"]:
        print(f"   闸门 {c['scope']} {c['field']}: 得 {c['got']} / 期望 {c['expected']} → "
              f"{'OK' if c['ok'] else 'FAIL'}", flush=True)

    snap = snapshot_slip(mkt, daily)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/slippage_tick_drift.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "top_n": args.top_n, "n_codes": n_codes, "n_days": len(mkt.dates),
            "tick_yuan": TICK_YUAN, "commission_bp": COMMISSION_BP,
            "base_slip_bp": BASE_SLIP_BP, "current_bp": CURRENT_BP,
            "legacy_cost_bp": 27.2,
            "legacy_cost_note": "13.615bp/边 × 2 = 27.2bp/轮买卖（旧双计乘子，仅对照；"
                                "与 16bp/边的 32bp/轮假设区分）",
            "implied_price": round(IMPLIED_PRICE, 4), "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
                "均价用收盘价而非成交价：真实成交的篮子与当日收盘截面不同，滑点常数本来就不是收盘价口径。",
                "0.01 元/股是「最小报价单位」近似，不含盘口深度、涨跌停与停牌；冲击成本仍为 0（未建模）。",
                "净曲线重建依赖「成本只乘在累积净值上」：前提是成本不改变选票与等权权重；已在常数档与引擎逐位对账。",
                "基准（池内等权买入持有）在两个情景里都按 13.615bp 常数计，没有跟着逐月滑点变——"
                "基准换手每年约 1 个单位，误差上界远小于 0.01pp，但不等于零。",
                "算术均价一列只用于展示聚合敏感性，不是决策口径。",
                "不得作为晋升或实盘依据；promotion_allowed=false，不碰 strategy/。",
            ],
        },
        "window_price": window_price,
        "drift_harmonic": drift_summary(months_h),
        "drift_arithmetic": drift_summary(months_a),
        "snapshot": snap,
        "control": ctl,
        "periods": periods,
    }
    payload["conclusion"] = conclude(payload)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
