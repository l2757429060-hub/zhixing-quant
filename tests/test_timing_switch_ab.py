"""strategy_lab/timing_switch_ab.py 的状态机、时序、全满仓/全空仓边界与归因（q-410）。

只测纯计算与合成面板，不跑真实行情；实跑证据在
`reports/timing_switch_ab_2026.md`（脚本头写了重跑命令）。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "strategy_lab_timing_switch_ab", ROOT / "strategy_lab" / "timing_switch_ab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TS = _load()
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


# ── 合成面板 ───────────────────────────────────────────────────────────────
def _panel(n_codes: int = 12, n_days: int = 80, seed: int = 5, drift: float = 0.003) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    codes = [f"{i:06d}" for i in range(n_codes)]
    px = {c: 10.0 for c in codes}
    rows = []
    for d in pd.bdate_range("2024-01-01", periods=n_days):
        scores = rng.normal(size=n_codes)
        for i, c in enumerate(codes):
            px[c] *= float(np.exp(rng.normal(drift, 0.02)))
            rows.append({"date": d, "code": c, "close": px[c], "factor": float(scores[i])})
    return pd.DataFrame(rows)


def _flat_panel(n_codes: int = 12, n_days: int = 80, seed: int = 7) -> pd.DataFrame:
    """价格恒定：任何净值变动都只能来自成本，用来单独量换手收费。"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2024-01-01", periods=n_days):
        scores = rng.normal(size=n_codes)
        for i in range(n_codes):
            rows.append({"date": d, "code": f"{i:06d}", "close": 10.0, "factor": float(scores[i])})
    return pd.DataFrame(rows)


def _setup(panel: pd.DataFrame, top_n: int = 3):
    mkt = hb.Market.from_panel(panel)
    idx = TS.rebalance_indices(mkt, 0)
    picks = {mkt.dates[i]: TS.qp.picks_at(mkt, i, top_n) for i in idx}
    return mkt, idx, picks


# ── 0AMV 状态机 ─────────────────────────────────────────────────────────────
def test_amv_entry_at_exact_4pct_and_exit_below_2_3pct():
    s = TS.amv_states([("2024-01-01", 100.0), ("2024-01-02", 104.0),
                       ("2024-01-03", 101.5), ("2024-01-04", 101.51),
                       ("2024-01-05", 97.7), ("2024-01-06", 97.69)])
    assert not bool(s.iloc[0])
    assert bool(s.iloc[1]), "104=+4%（等于阈值）必须转多"
    assert not bool(s.iloc[2]), "101.5 < 104×0.977 必须转空"
    assert not bool(s.iloc[3]), "101.51 仍在上方，转空后保持"
    assert not bool(s.iloc[4]), "97.7 = 101.51×0.977 等于边界，不许再判一次"
    assert not bool(s.iloc[5])


def test_amv_holds_state_between_thresholds():
    s = TS.amv_states([("2024-01-01", 100.0), ("2024-01-02", 104.0), ("2024-01-03", 103.0)])
    assert bool(s.iloc[1]) and bool(s.iloc[2]), "未触阈值必须沿用多头"


def test_amv_rejects_invalid_series():
    for bad in ([], [("2024-01-01", 0.0)]):
        try:
            TS.amv_states(bad)
        except ValueError:
            continue
        raise AssertionError(f"必须拒绝非法序列：{bad}")


def test_amv_matches_production_state_machine():
    """真实环境里 `utils/amv_timing.OriginalAmvTiming` 是唯一实现，本脚本不许漂移。"""
    from utils.amv_timing import OriginalAmvTiming

    closes = [100.0, 104.2, 104.0, 103.0, 101.4, 101.3, 105.5, 105.0,
              100.0, 99.0, 102.5, 103.0, 103.2, 99.5, 96.0, 96.2]
    dates = pd.bdate_range("2024-01-01", periods=len(closes))
    rows = [[d.strftime("%Y%m%d"), c, c, c, c, 1.0, 1.0] for d, c in zip(dates, closes)]
    prod = OriginalAmvTiming(rows)
    mine = TS.amv_states([(d.strftime("%Y-%m-%d"), c) for d, c in zip(dates, closes)])
    for d in prod.states:
        assert bool(prod.states[d]["active"]) == bool(mine[pd.Timestamp(d)]), f"{d} 状态不一致"


# ── 时序 ───────────────────────────────────────────────────────────────────
def test_effective_gate_shifts_one_day():
    states = pd.Series([True, False, True],
                       index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    eff = TS.effective_gate(states, states.index)
    assert list(eff) == [False, True, False], "收盘状态只能作用于次日"


def test_effective_gate_fails_closed_on_missing_date():
    states = pd.Series([True], index=pd.to_datetime(["2024-01-01"]))
    dates = pd.to_datetime(["2024-01-01", "2024-01-03"])
    eff = TS.effective_gate(states, dates)
    assert list(eff) == [False, True]
    dates2 = pd.to_datetime(["2024-01-02", "2024-01-03"])
    assert not TS.effective_gate(states, dates2).any(), "缺 AMV 的日期必须 fail closed"


def test_no_lookahead_first_exposure_day_is_next_day():
    """第 1 天收盘转多 → 第 2 天收盘才建仓 → 只吃第 2→3 天的涨跌。"""
    panel = _panel(n_days=10, drift=0.02)
    mkt, idx, picks = _setup(panel)
    raw = pd.Series(False, index=pd.DatetimeIndex(mkt.dates))
    raw.iloc[1] = True  # 第 1 天收盘：多头
    eff = TS.effective_gate(raw, mkt.dates)
    run = TS.nav_with_timing(mkt, eff, picks, idx, 0.0016, 0, mode="daily", reentry="immediate")
    assert run["cash_flags"][0] and run["cash_flags"][1], "第 1 天收盘的信号不许当天吃涨跌"
    assert not run["cash_flags"][2], "第 2 天收盘建仓"
    # 建仓当天只扣成本，不吃当天涨跌
    assert abs(run["curve"][2] / run["curve"][1] - (1 - 0.0016)) < 1e-9
    assert run["curve"][3] != run["curve"][2]


def test_liquidation_charges_one_unit_of_cost():
    panel = _flat_panel(n_days=50)
    mkt, idx, picks = _setup(panel)
    gate = np.ones(len(mkt.dates), dtype=bool)
    gate[idx[1]:] = False  # 第二个月起空仓
    run = TS.nav_with_timing(mkt, gate, picks, idx, 0.0016, 0)
    sells = [a for a in run["actions"] if a["to"] == "空仓"]
    assert sells, "必须发生清仓"
    assert abs(sells[0]["turn"] - 1.0) < 1e-9
    # 价格平走 → 清仓那一日的日环比跌幅只能是成本 0.16%
    k = next(i for i, d in enumerate(mkt.dates) if str(d.date()) == sells[0]["date"])
    assert abs(run["curve"][k] / run["curve"][k - 1] - (1 - 0.0016)) < 1e-9


# ── 全满仓 / 全空仓 ────────────────────────────────────────────────────────
def test_full_gate_matches_buyhold_nav():
    panel = _panel()
    mkt, idx, picks = _setup(panel)
    ctl = TS.parity_full_gate(mkt, picks, idx, panel, 0, 0.0016, top_n=3)
    assert ctl["ok"], ctl


def test_empty_gate_is_flat_with_no_trades():
    panel = _panel()
    mkt, idx, picks = _setup(panel)
    ctl = TS.parity_empty_gate(mkt, picks, idx, 0, 0.0016)
    assert ctl["ok"], ctl


def test_empty_gate_curve_equals_one():
    panel = _panel(n_days=30)
    mkt, idx, picks = _setup(panel)
    run = TS.nav_with_timing(mkt, np.zeros(len(mkt.dates), dtype=bool), picks, idx, 0.0016, 0)
    assert np.allclose(run["curve"], 1.0)
    assert run["turnover_sum"] == 0.0
    assert run["cash_days_ratio"] == 1.0
    assert run["switches"] == 0


# ── 成本 ───────────────────────────────────────────────────────────────────
def test_zero_cost_reproduces_gross_path():
    panel = _panel()
    mkt, idx, picks = _setup(panel)
    run = TS.nav_with_timing(mkt, np.ones(len(mkt.dates), dtype=bool), picks, idx, 0.0, 0)
    ref = cc.buyhold_nav(panel, top_n=3, unit_cost=0.0, mode="buyhold", period=1)
    assert np.max(np.abs(np.asarray(run["curve"]) - np.asarray(ref))) <= 1e-12


# ── 归因 ───────────────────────────────────────────────────────────────────
def test_decompose_product_equals_total():
    panel = _panel()
    mkt, idx, picks = _setup(panel)
    base = TS.nav_with_timing(mkt, np.ones(len(mkt.dates), dtype=bool), picks, idx, 0.0016, 0)
    gate = np.zeros(len(mkt.dates), dtype=bool)
    for i in idx:
        gate[i] = bool((i // 10) % 2)
    on = TS.nav_with_timing(mkt, gate, picks, idx, 0.0016, 0)
    dec = TS.decompose(base["curve"], on["cash_flags"])
    prod = (1 + dec["cum_on"]) * (1 + dec["cum_off"]) - 1
    assert abs(prod - (base["curve"][-1] / base["curve"][0] - 1)) < 1e-9
    assert dec["days_on"] + dec["days_off"] == len(base["curve"]) - 1


def test_worst_dd_episode_matches_nav_metrics():
    panel = _panel()
    mkt, idx, picks = _setup(panel)
    run = TS.nav_with_timing(mkt, np.ones(len(mkt.dates), dtype=bool), picks, idx, 0.0016, 0)
    ep = TS.worst_dd_episode(run["curve"])
    assert 0 <= ep["peak"] < ep["trough"] < len(run["curve"])
    assert abs(ep["dd"] - cc.nav_metrics(run["curve"])["max_dd"]) < 1e-6


def test_dd_split_share_is_fraction():
    panel = _panel()
    mkt, idx, picks = _setup(panel)
    base = TS.nav_with_timing(mkt, np.ones(len(mkt.dates), dtype=bool), picks, idx, 0.0016, 0)
    ep = TS.worst_dd_episode(base["curve"])
    flags = [False] * len(base["curve"])
    for i in range(ep["peak"] + 1, ep["trough"] + 1, 2):
        flags[i] = True
    sp = TS.dd_episode_split(base["curve"], flags, ep["peak"], ep["trough"])
    assert -1.0 <= sp["share"] <= 1.0
    assert sp["avoided"] <= 0


# ── 探针 / 逐年 / 评价 ─────────────────────────────────────────────────────
def test_ma_gate_needs_full_window():
    dates = pd.bdate_range("2024-01-01", periods=80)
    close = pd.Series(np.linspace(10.0, 20.0, 80), index=dates)
    st = TS.ma_gate_states(close, dates, window=60)
    assert not st.iloc[:59].any(), "均线未成形前不许出信号"
    assert st.iloc[60:].all(), "单调上涨时 close > MA 必须为真"


def test_year_rows_cover_every_year_once():
    panel = _panel(n_days=300)
    mkt, idx, picks = _setup(panel)
    run = TS.nav_with_timing(mkt, np.ones(len(mkt.dates), dtype=bool), picks, idx, 0.0016, 0)
    bench = cc.buyhold_nav(panel, top_n=12, unit_cost=0.0016, mode="buyhold")
    rows = TS.yearly_rows(run["curve"], bench, mkt.dates, run["cash_flags"])
    years = [r["year"] for r in rows]
    assert years == sorted(set(years))
    assert all(r["cash_ratio"] == 0.0 for r in rows), "全满仓的逐年空仓占比必须为 0"


def test_evaluate_reports_required_fields():
    panel = _panel()
    mkt, idx, picks = _setup(panel)
    run = TS.nav_with_timing(mkt, np.ones(len(mkt.dates), dtype=bool), picks, idx, 0.0016, 0)
    bench = cc.buyhold_nav(panel, top_n=12, unit_cost=0.0016, mode="buyhold")
    ev = TS.evaluate(run, bench, mkt.dates, 16.0)
    for key in ("annual_return", "max_dd", "alpha_annual", "t_stat", "turnover_sum",
                "cash_days_ratio", "switches"):
        assert key in ev, key
    assert abs(ev["cash_days_ratio"]) == 0.0
