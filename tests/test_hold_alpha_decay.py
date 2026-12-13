"""持有期衰减的口径守门（q-175）。

不跑真实数据：只验证
1. 用 entries 重算的 NAV 必须与 `hold_band` 曲线/换手逐位相同（守门本身）；
2. 篮子逐日累计收益与净值路径同一套逻辑（单票时可手算对照）；
3. 「首次转负 / 衰减一半」的定义；
4. 尾部篮子够不到 63 日时按实际可跟踪日统计，不硬凑；
5. 名单被篡改时守门必须失败，且结论拒绝——不许拿错名单的衰减当结论。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import hold_alpha_decay as had  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _panel(days: int = 80, codes: dict[str, float] | None = None) -> pd.DataFrame:
    """构造日线：每个代码一条指数价格路径，factor 固定（排名稳定、每月名单不变）。"""
    rates = codes or {"W": 0.02, "L": -0.01, "M": 0.0}
    dates = list(pd.bdate_range("2024-07-01", periods=days))
    rows = []
    for k, (code, rate) in enumerate(rates.items()):
        price = 10.0 * (1.0 + rate) ** np.arange(days)
        for i, d in enumerate(dates):
            rows.append({"date": d, "code": code, "factor": 1.0 / (k + 1),
                         "close": float(price[i])})
    return pd.DataFrame(rows)


def _mkt(codes: dict[str, float] | None = None, days: int = 80) -> "hb.Market":
    return hb.Market.from_panel(_panel(days, codes))


def test_nav_from_entries_reproduces_curve_and_turns():
    mkt = _mkt()
    run = had.run_holdings(mkt, top_n=1, period=1)
    g = had.gate_entries(mkt, run)
    assert g["ok"] is True
    assert g["curve_rel_diff"] < had.NAV_TOL
    assert g["turn_diff"] < had.TURN_TOL
    assert g["n_rebalances"] == len(run["idxs"]) == len(run["entries"])


def test_single_name_basket_equals_price_ratio():
    """top_n=1、排名稳定 → 篮子在 h 日的累计收益必须等于价格比。"""
    mkt = _mkt()
    run = had.run_holdings(mkt, top_n=1, period=1)
    i = run["idxs"][1]
    held = run["entries"][1]
    assert held == ["W"]
    pool = list(mkt.codes)
    bench0 = [1.0 + 0.0 * k for k in range(len(mkt.dates))]
    prof = had.forward_profile(mkt, i, held, pool, bench0, max_h=20)
    h = 5
    expect = mkt.price[i + h, mkt.cidx["W"]] / mkt.price[i, mkt.cidx["W"]] - 1.0
    assert prof[h - 1]["basket"] == pytest.approx(expect, rel=1e-12)
    # 超额 = 篮子 − 全池等权（这里 W/L/M 三个，全池均值）
    pool_expect = float(np.mean([mkt.price[i + h, mkt.cidx[c]] / mkt.price[i, mkt.cidx[c]]
                                 for c in pool])) - 1.0
    assert prof[h - 1]["excess"] == pytest.approx(expect - pool_expect, rel=1e-12)


def test_first_negative_and_half_life_definitions():
    assert had.first_negative([0.01, 0.02, 0.03]) is None
    assert had.first_negative([0.01, -0.001, 0.05]) == 2
    assert had.first_negative([0.0, 0.0]) is None          # 0 不算转负
    assert had.half_life([0.04, 0.03, 0.02, 0.01]) == 3    # 0.04 的一半是 0.02，第 3 日才到
    assert had.half_life([-0.01, -0.02]) is None           # 1 日值已为负 → 无定义
    assert had.half_life([0.04, 0.03]) is None             # 没掉到一半


def test_decay_block_counts_only_reachable_horizons():
    mkt = _mkt()
    run = had.run_holdings(mkt, top_n=1, period=1)
    blk = had.decay_block(mkt, run, [1.0] * len(mkt.dates), top_n=1, max_h=63)
    s = blk["summary"]
    assert s["n_baskets"] == len(run["idxs"])
    # 最后一个篮子离窗口末只有几个交易日，必须体现成「可跟踪日 < 63」
    assert blk["rows"][-1]["available_h"] < 63
    assert s["max_available_h"] == max(r["available_h"] for r in blk["rows"])
    for c in blk["curve"]:
        assert c["n"] == sum(1 for r in blk["rows"] if c["h"] in r["by_h"])
        assert c["n"] <= s["n_baskets"]
    # W 每月都涨 2%，篮子长期跑赢平池 → 均值曲线不转负
    assert s["first_negative_mean_h"] is None


def test_gate_fails_on_tampered_entries_and_conclusion_refuses():
    mkt = _mkt()
    run = had.run_holdings(mkt, top_n=1, period=1)
    tampered = [list(e) for e in run["entries"]]
    tampered[1] = ["L"]
    g = had.gate_entries(mkt, {**run, "entries": tampered})
    assert g["ok"] is False and g["curve_rel_diff"] > had.NAV_TOL

    payload = {"gate": {"reference": {"window": ["2025-07-01", "2026-12-04"], "ok": False},
                        "under_test": {"window": ["2024-07-01", "2025-06-30"], "ok": True}},
               "windows": {}, "cross": {}}
    out = had.conclude(payload)
    assert len(out) == 1
    assert "名单守门未通过" in out[0] and "作废" in out[0]


def _point(mean: float, n: int = 10, med: float | None = None) -> dict:
    return {"n": n, "mean": mean, "median": mean if med is None else med,
            "share_pos": 0.6, "mean_vs_canonical": mean}


def _window(means: dict[int, float], peak_h: int = 20, first_neg: int | None = None,
            sustained: int | None = None) -> dict:
    pts = {h: _point(means.get(h, 0.0)) for h in had.HORIZONS}
    peak = max(means.values()) if means else 0.0
    return {"n_codes": 300, "summary": {
        "n_baskets": 17, "n_build": 1, "max_available_h": 63,
        "h1_mean": means.get(1, 0.0), "peak_h": peak_h, "peak_mean": peak, "peak_n": 10,
        "first_negative_mean_h": first_neg, "first_sustained_negative_h": sustained,
        "first_negative_median_h": first_neg, "half_life_mean_h": 4,
        "baskets_negative_within_max": 12,
        "first_negative_basket_range": [2, 40], "first_negative_basket_median": 9.0,
        "point": pts},
        "rows": [], "curve": [{"h": h, "n": 10, "mean": means.get(h, 0.0), "median": 0.0,
                               "share_pos": 0.6, "mean_vs_canonical": 0.0}
                              for h in range(1, 64)]}


def _payload(ref_means: dict[int, float], und_means: dict[int, float],
             ref_peak: int = 20, und_peak: int = 20,
             ref_neg: int | None = None, und_neg: int | None = None) -> dict:
    p = {"meta": {"run_at": "2026-12-07T02:30+08:00", "top_n": 30, "n_factors": 3,
                  "limitations": ["样本内"], "promotion_allowed": False},
         "gate": {"reference": {"window": ["2025-07-01", "2026-12-04"], "n_rebalances": 18,
                                "n_days": 400, "curve_rel_diff": 0.0, "turn_diff": 0.0, "ok": True},
                  "under_test": {"window": ["2024-07-01", "2025-06-30"], "n_rebalances": 12,
                                 "n_days": 250, "curve_rel_diff": 0.0, "turn_diff": 0.0, "ok": True}},
         "windows": {"reference": _window(ref_means, ref_peak, ref_neg, 50),
                     "under_test": _window(und_means, und_peak, und_neg, None)},
         "cross": {"common_h": 63, "sign_agree_share": 0.8, "corr": 0.6,
                   "ref_first_neg": ref_neg, "und_first_neg": und_neg,
                   "ref_h1": ref_means.get(1), "und_h1": und_means.get(1),
                   "ref_h20": ref_means.get(20), "und_h20": und_means.get(20),
                   "ref_h63": ref_means.get(63), "und_h63": und_means.get(63)},
         "conclusion": []}
    p["conclusion"] = had.conclude(p)
    assert len(p["conclusion"]) >= 4
    return p


RISE_REF = {1: -0.0012, 5: 0.0006, 10: 0.0012, 20: 0.0030, 40: 0.0032, 63: -0.0063}
RISE_UND = {1: 0.0007, 5: 0.0011, 10: 0.0051, 20: 0.0225, 40: 0.0248, 63: 0.0186}


def test_conclusion_refuses_decay_misreading_when_alpha_accrues_first():
    text = " ".join(had.conclude(_payload(RISE_REF, RISE_UND, 40, 40, 1, None)))
    assert "两窗都不支持「alpha 一个月内就衰减掉」" in text
    assert "排名半衰期 3.6 日" in text
    assert "持有期上限不许外推" in text


def test_conclusion_both_fade_after_40_days():
    ref = {**RISE_REF, 63: -0.020}
    und = {**RISE_UND, 63: -0.010}
    text = " ".join(had.conclude(_payload(ref, und, 40, 40, 50, 55)))
    assert "先长后衰" in text


def test_conclusion_disagreement_is_not_a_verdict():
    ref = {1: 0.001, 20: -0.002, 63: -0.004}
    und = {1: 0.001, 20: 0.003, 63: 0.002}
    text = " ".join(had.conclude(_payload(ref, und, 1, 20, 5, None)))
    assert "窗口特征" in text and "不能拿来给" in text


def test_render_lists_both_windows_and_no_profit_claims():
    p = _payload(RISE_REF, RISE_UND, 40, 40, 1, None)
    p["windows"]["reference"]["window"] = ["2025-07-01", "2026-12-04"]
    text = had.render(p)
    assert "参照窗" in text and "独立窗" in text
    assert "持有日数" in text and "首次转负" in text and "曲线峰值" in text
    assert "promotion_allowed=false" in text
    assert "可盈利" not in " ".join(p["conclusion"])
