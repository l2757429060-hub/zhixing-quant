"""q-191 的闸门测试：ADV20 口径、反解公式、波动口径与判读不能被事后改写。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import impact_nonlinear as inl  # noqa: E402
from research import participation_adv as pa  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _raw(n_codes: int = 6, n_days: int = 150, seed: int = 11) -> pd.DataFrame:
    """合成日线：amount 逐票逐日不同，adv20 用与生产同一公式算出（含预热段）。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-03-03", periods=n_days)
    rows = []
    for k in range(n_codes):
        base = 5e7 * (1 + 0.25 * k)
        for i, d in enumerate(dates):
            rows.append({"date": d, "code": f"S{k:02d}",
                         "amount": float(base * (1 + 0.2 * math.sin(i / 6 + k))
                                          + rng.normal(scale=base * 0.02))})
    frame = pd.DataFrame(rows)
    frame["adv20"] = pa.adv20_from_amount(frame)
    return frame


def _adv_by_code(raw: pd.DataFrame) -> dict[str, pd.Series]:
    adv = pa.adv_frame(raw)
    return {str(c): adv[c] for c in adv.columns}


def _mkt(n_codes: int = 6, n_days: int = 120, seed: int = 7) -> hb.Market:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-03-03", periods=n_days)
    rows = []
    for i, d in enumerate(dates):
        for k in range(n_codes):
            rows.append({"date": d, "code": f"S{k:02d}",
                         "factor": float(rng.normal() + 0.1 * k),
                         "close": float(10.0 + 0.01 * i + 0.2 * k)})
    return hb.Market.from_panel(pd.DataFrame(rows))


# ——————————————— 1) ADV20 与篮子 ———————————————
def test_adv20_uses_amount_and_shift_one() -> None:
    """ADV20 必须是「前 20 日均额」，当日成交额不得进入当日 ADV。"""
    raw = _raw(n_days=40)
    first = raw[raw["code"] == "S00"].sort_values("date").iloc[:25].reset_index(drop=True)
    # 前 5 天 min_periods 起点：第 6 行起有值，且值等于前 5 日均额
    expect_first = float(first["amount"].iloc[:5].mean())
    assert np.isclose(first["adv20"].iloc[5], expect_first)
    # 第 20 行（index 20）的 ADV = 前 20 行均额，不含当日
    expect_21 = float(first["amount"].iloc[1:21].mean())
    assert np.isclose(first["adv20"].iloc[21], expect_21)


def test_adv20_ignores_today_when_amount_jumps() -> None:
    raw = _raw(n_days=40)
    row = raw[(raw["code"] == "S00") & (raw["date"] == raw["date"].iloc[30])].index[0]
    bumped = raw.copy()
    bumped.loc[row, "amount"] = bumped.loc[row, "amount"] * 100
    recalc = pa.adv20_from_amount(bumped)
    old = float(raw.loc[row, "adv20"])
    assert np.isclose(float(recalc.loc[row]), old)          # 当日不变
    # 次日（shift 后）会被这根巨量影响
    nxt = raw[raw["code"] == "S00"].sort_values("date").index
    pos = list(nxt).index(row)
    nxt_row = nxt[pos + 1]
    assert float(recalc.loc[nxt_row]) > old


def test_adv_gate_passes_on_same_formula_and_flags_mismatch() -> None:
    raw = _raw()
    gate = pa.adv_gate(raw)
    assert gate["ok"] and gate["n_mismatch"] == 0 and gate["max_abs_diff"] == 0.0
    bad = raw.copy()
    bad.loc[bad.index[40], "adv20"] += 1.0
    assert not pa.adv_gate(bad)["ok"]


def test_basket_totals_sum_names_and_count_missing() -> None:
    raw = _raw()
    adv_by_code = _adv_by_code(raw)
    date = pd.Timestamp(raw["date"].max())
    totals = pa.basket_adv_totals({date: ["S00", "S01", "NOPE"]}, adv_by_code)
    got = totals[date]
    assert got["n_names"] == 3 and got["n_missing"] == 1
    expect = float(adv_by_code["S00"].loc[date]) + float(adv_by_code["S01"].loc[date])
    assert np.isclose(got["total"], expect)


def test_top_and_held_names_are_topn_subsets() -> None:
    mkt = _mkt()
    top = pa.top30_names(mkt, 3)
    assert all(len(v) <= 3 for v in top.values())
    held = pa.held_names(mkt, 3, 1)
    reb = pa.rebalance_dates(mkt, 1)
    assert len(held) == len(reb)
    assert all(len(v) <= 3 for v in held.values())


def test_held_daily_forwards_fill_between_rebalances() -> None:
    mkt = _mkt()
    reb = pa.rebalance_dates(mkt, 3)
    daily = pa.held_daily_names(mkt, 3, 3)
    reb_names = pa.held_names(mkt, 3, 3)
    assert len(daily) == len(mkt.dates)
    # 调仓日取新名单，非调仓日沿用它
    for d in mkt.dates:
        if d in reb_names:
            assert daily[d] == reb_names[d]
    assert daily[mkt.dates[1]] == reb_names[reb[0]]


# ——————————————— 2) 分布与反解 ———————————————
def test_adv_profile_percentiles_and_cv() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    prof = pa.adv_profile(values)
    assert prof["n"] == 5 and np.isclose(prof["median"], 3.0)
    assert np.isclose(prof["p25"], 2.0) and np.isclose(prof["p75"], 4.0)
    assert prof["cv"] > 0
    assert np.isclose(prof["p10_over_median"], 1.4 / 3.0)


def test_participation_roundtrip() -> None:
    for p in pa.PARTICIPATION_GRID:
        for turn in (1.88, 1.9, 1.93):
            adv = 1.2e10
            cap = pa.capital_for_participation(p, turn, adv)
            assert np.isclose(pa.participation_for_capital(cap, turn, adv), p)


def test_capital_scales_linearly_in_adv_and_p_and_inversely_in_turn() -> None:
    base = pa.capital_for_participation(0.01, 1.9, 1e10)
    assert np.isclose(pa.capital_for_participation(0.01, 1.9, 2e10), 2 * base)
    assert np.isclose(pa.capital_for_participation(0.02, 1.9, 1e10), 2 * base)
    assert np.isclose(pa.capital_for_participation(0.01, 3.8, 1e10), base / 2)


def test_capital_matches_manual_single_side_math() -> None:
    """手算：1% 参与率、turn=1.9、篮子 100 亿 → 单边 1 亿 → 资金 = 1 亿/0.95。"""
    adv = 1e10
    cap = pa.capital_for_participation(0.01, pa.QUARTER_TURN, adv)
    single_side = 0.5 * pa.QUARTER_TURN * cap
    assert np.isclose(single_side / adv, 0.01)
    assert np.isclose(cap, 1e8 / 0.95)


def test_cap_grid_units() -> None:
    adv = 1e10
    grid = pa.cap_grid(adv, 1.9)
    assert [round(g["p"], 4) for g in grid] == [0.005, 0.01, 0.02, 0.05]
    assert np.isclose(grid[1]["capital_yi"], grid[1]["capital_yuan"] / pa.YI)
    assert np.isclose(grid[1]["capital_wan"], grid[1]["capital_yuan"] / pa.WAN)


def test_share_over_threshold_counts_low_adv_days() -> None:
    values = [1e11, 5e10, 5e9, 2.5e9]
    cap = pa.capital_for_participation(0.01, 1.9, 1e10)
    got = pa.share_over_threshold(values, cap, 1.9, 0.01)
    assert got["n"] == 4 and got["n_over"] == 2
    assert np.isclose(got["share_over"], 0.5)
    assert np.isclose(got["p_max"], 0.04)


def test_empty_share_is_reported_not_crashed() -> None:
    got = pa.share_over_threshold([], 1e8, 1.9, 0.01)
    assert got["n"] == 0 and got["share_over"] is None


# ——————————————— 3) 与 q-180 逐字对齐 ———————————————
def test_k_anchor_is_q180_value() -> None:
    assert np.isclose(pa.K_BP, 10.0 / math.sqrt(0.10))
    assert np.isclose(pa.K_BP, inl.K_BP)
    assert pa.ANCHOR_P == inl.ANCHOR_P
    assert np.isclose(pa.TICK_BP_BILATERAL, inl.TICK_BP)


def test_q180_beta_scales_map_back_to_participation() -> None:
    """q-180 的 beta 档位（0.5%/1%/2%）在 turn=1.9 时必须反解回同一组参与率。"""
    for beta, p in zip(inl.BETAS, (0.005, 0.010, 0.020)):
        assert np.isclose(pa.participation(pa.QUARTER_TURN, beta), p, rtol=1e-3)


def test_impact_bilateral_and_tick_crossover() -> None:
    # 外锚是「单边 10bp @ 10% 参与率」；双边单位上摊成 0.5×k×sqrt(p)
    assert np.isclose(pa.impact_bilateral_bp(0.10), 5.0)
    assert np.isclose(pa.impact_bilateral_bp(0.01), 0.5 * pa.K_BP * 0.1)
    assert np.isclose(pa.impact_bilateral_bp(pa.TICK_CROSSOVER_P),
                      pa.TICK_BP_BILATERAL)
    assert np.isclose(pa.impact_bilateral_bp(0.0), 0.0)


def test_tick_table_columns_and_monotonicity() -> None:
    rows = pa.tick_table(1e10, 1.9)
    assert len(rows) == len(pa.PARTICIPATION_GRID) + 1
    assert rows[-1]["is_crossover"] and np.isclose(rows[-1]["impact_over_tick"], 1.0)
    caps = [r["capital_yi"] for r in rows[:-1]]
    assert caps == sorted(caps)


# ——————————————— 4) 一个窗口跑通 + 判读不可改写 ———————————————
@pytest.fixture(scope="module")
def synthetic_rows() -> tuple[dict, dict]:
    mkt = _mkt()
    raw = _raw()
    adv_by_code = _adv_by_code(raw)
    rows = pa.run_window({"mkt": mkt}, top_n=3, adv_by_code=adv_by_code)
    return rows, rows


def test_run_window_shape_and_variants(synthetic_rows) -> None:
    rows, _ = synthetic_rows
    for key in ("any_day", "m1", "m3", "m1_daily", "m3_daily"):
        assert key in rows["variants"]
        assert rows["variants"][key]["profile"]["n"] > 0
    for key in ("quarter_median_adv", "quarter_p25_adv", "quarter_daily_p25_adv",
                "monthly_median_adv"):
        assert len(rows["caps"][key]) == len(pa.PARTICIPATION_GRID)


def test_compare_declares_boundary_and_no_promotion(synthetic_rows) -> None:
    rows, _ = synthetic_rows
    lines = pa.compare(rows, rows)
    text = "\n".join(lines)
    assert "promotion_allowed=false" in text
    assert "1%" in text and "1 tick" in text
    assert "保守上限" in text          # 「1% 就失效」这个说法被显式否掉
    assert "P25" in text


def test_render_contains_gate_units_and_conclusion(synthetic_rows) -> None:
    rows, _ = synthetic_rows
    payload = {
        "meta": {"run_at": "2026-12-07T02:00:00+08:00",
                 "reference_window": list(pa.qw.WINDOW_REFERENCE),
                 "under_test_window": list(pa.qw.WINDOW_UNDER_TEST),
                 "limitations": ["样本内"]},
        "gate": {"max_abs_diff": 0.0, "n_mismatch": 0},
        "rows": {"reference": rows, "under_test": rows},
        "conclusion": pa.compare(rows, rows),
    }
    md = pa.render(payload)
    assert "promotion_allowed=false" in md
    assert "亿元" in md and "亿元" in md
    assert "45" in md or "打平" in md
    assert "1 tick" in md
