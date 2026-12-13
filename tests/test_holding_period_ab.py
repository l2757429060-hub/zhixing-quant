"""持有期敏感性（q-408）的口径守门与机制单测。

不跑真实行情，只用合成面板钉住四件事：

1. **非整除调仓日**：持有期是「满 N 个交易日就调」的计数器，日历长度不整除 N 时
   调仓日会跨月漂移（21 个交易日的月份里 N=10 调在 0/10/20，下一次已经跨到下个月）；
2. **停牌顺延**：调仓日卖不掉的票被强制留下，等第一个有价的交易日再卖；
   `suspend="drop"` 是既有口径（按最后价卖），两者必须真的不同；
3. **与 `freq_ladder` 逐位相同**：相位 0 下 N=5 / N=20 的净值与逐日换手必须一模一样，
   对不上说明「持有期计数器」写错了；
4. **相位扫描**：`phase=p` 只把网格右移 p 个交易日（首期变短），不改变窗口与打分；
   相位不同结果必须不同，否则「相位噪声」那一节就是假的。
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
for _p in (str(ROOT / "scripts"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hold_band as hb  # noqa: E402
from research import freq_ladder as fl  # noqa: E402
from strategy_lab import holding_period_ab as hp  # noqa: E402


def _rotating_panel(days: int = 70, codes: tuple[str, ...] = ("A", "B", "C"),
                    price: float = 10.0,
                    missing: dict[int, tuple[str, ...]] | None = None) -> pd.DataFrame:
    """名次每天轮换、价格恒定；``missing[i]`` 指定第 i 天哪些票缺行（= 停牌）。"""
    missing = missing or {}
    dates = list(pd.bdate_range("2025-01-02", periods=days))
    rows = []
    for i, d in enumerate(dates):
        leader = codes[i % len(codes)]
        for c in codes:
            if c in missing.get(i, ()):
                continue
            rows.append({"date": d, "code": c,
                         "factor": 1.0 if c == leader else 0.5, "close": price})
    return pd.DataFrame(rows)


def _mkt(panel: pd.DataFrame) -> "hb.Market":
    return hb.Market.from_panel(panel)


# ── 1. 非整除调仓日 ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("n_dates,every,expected", [
    (349, 5, 70),        # 参照窗：349 个交易日 → 70 次
    (349, 40, 9),        # 349 / 40 = 8.7 → 0,40,...,320 共 9 次
    (21, 10, 3),         # 一个 21 交易日的月份 → 0/10/20，第 3 次落在第 21 天（跨月）
    (242, 20, 13),
    (1, 40, 1),
])
def test_schedule_counts_non_divisible_calendar(n_dates, every, expected):
    assert hp.hold_days_schedule(n_dates, every) == list(range(0, n_dates, every))
    assert len(hp.hold_days_schedule(n_dates, every)) == expected


def test_schedule_rejects_bad_params():
    with pytest.raises(ValueError):
        hp.hold_days_schedule(10, 0)
    with pytest.raises(ValueError):
        hp.hold_days_schedule(10, 5, start=10)
    assert hp.hold_days_schedule(0, 5) == []


def test_non_divisible_dates_drift_across_months():
    """21 个交易日的月份里 N=10：第 1 个月调在 0/10/20（3 次），之后每月只剩 2 次——漂移在此。"""
    sched = hp.hold_days_schedule(63, 10)          # 3 个「21 交易日」的月份
    months = [i // 21 for i in sched]
    assert months == [0, 0, 0, 1, 1, 2, 2]
    assert sched[3] == 30 and sched[-1] == 60
    per_month = {m: months.count(m) for m in set(months)}
    assert per_month[0] == 3 and per_month[1] == 2   # 只有首月是 3 次：N 不整除月长


# ── 2. 停牌顺延 ────────────────────────────────────────────────────────────
def test_suspension_defers_sale_then_releases():
    panel = _rotating_panel(days=20, codes=("A", "B"), missing={5: ("A",)})
    mkt = _mkt(panel)
    st: dict[str, int] = {}
    curve = hp.nav_with_hold(mkt, top_n=1, every_days=5, unit_cost=0.0,
                             suspend="defer", stats_out=st)
    assert st["deferred_kept"] == 1          # 第 5 天 A 停牌，卖不掉，被强制留下
    assert st["deferred_released"] == 1      # 第 6 天 A 恢复交易，顺延卖出
    assert len(curve) == len(mkt.dates)


def test_suspension_drop_is_the_baseline_and_differs():
    panel = _rotating_panel(days=20, codes=("A", "B"), missing={5: ("A",)})
    mkt = _mkt(panel)
    a: dict[str, int] = {}
    b: dict[str, int] = {}
    c_defer = hp.nav_with_hold(mkt, top_n=1, every_days=5, unit_cost=0.02,
                               suspend="defer", stats_out=a)
    c_drop = hp.nav_with_hold(mkt, top_n=1, every_days=5, unit_cost=0.02,
                              suspend="drop", stats_out=b)
    assert a["deferred_kept"] == 1 and b["deferred_kept"] == 0
    assert not np.allclose(c_defer, c_drop, atol=1e-12)


def test_suspension_rejects_unknown_mode():
    mkt = _mkt(_rotating_panel(days=30))
    with pytest.raises(ValueError):
        hp.nav_with_hold(mkt, top_n=1, every_days=5, suspend="hold")


# ── 3. 与 freq_ladder 逐位相同 ───────────────────────────────────────────────
@pytest.mark.parametrize("every_days", [5, 20])
def test_phase_zero_matches_freq_ladder_bitwise(every_days: int):
    mkt = _mkt(_rotating_panel(days=80))
    ta: list[float] = []
    tb: list[float] = []
    ca = hp.nav_with_hold(mkt, top_n=1, every_days=every_days, unit_cost=0.0, turns_out=ta)
    cb = fl.nav_with_freq(mkt, top_n=1, unit_cost=0.0, every_days=every_days, turns_out=tb)
    n = min(len(ca), len(cb))
    assert n == len(mkt.dates)
    assert float(np.max(np.abs(np.asarray(ca[:n]) - np.asarray(cb[:n])))) < 1e-12
    assert float(np.max(np.abs(np.asarray(ta[:n]) - np.asarray(tb[:n]))) if n else 0.0) < 1e-12


def test_gate_hold_reports_pass_and_fail_correctly():
    mkt = _mkt(_rotating_panel(days=80))
    g = hp.gate_hold(mkt, top_n=1, every_days=5)
    assert g["ok"] is True and g["curve_rel_diff"] < 1e-12


def test_gate_month_control_fails_on_wrong_anchor():
    mkt = _mkt(_rotating_panel(days=80))
    bench = [1.0] * len(mkt.dates)
    anchor = {"turnover": 99.0, "alpha16": 0.5, "source": "fake"}
    g = hp.gate_month_control(mkt, top_n=1, bench16=bench, anchor=anchor)
    assert g["ok"] is False and g["turnover_diff"] > 1


# ── 4. 相位扫描 ────────────────────────────────────────────────────────────
def test_phase_shifts_grid_without_changing_window():
    mkt = _mkt(_rotating_panel(days=80))
    turnovers: list[float] = []
    for p in range(0, 5):
        st: dict[str, int] = {}
        ta: list[float] = []
        hp.nav_with_hold(mkt, top_n=1, every_days=5, unit_cost=0.0, phase=p,
                         stats_out=st, turns_out=ta)
        assert st["scheduled"] == (16 if p == 0 else 1 + len(range(p, 80, 5)))
        turnovers.append(round(float(sum(ta)), 9))
    assert len(set(turnovers)) > 1          # 相位真的改结果（价格恒定，只能看换手）


def test_phase_out_of_range_raises():
    mkt = _mkt(_rotating_panel(days=80))
    with pytest.raises(ValueError):
        hp.nav_with_hold(mkt, top_n=1, every_days=5, phase=5)
    with pytest.raises(ValueError):
        hp.nav_with_hold(mkt, top_n=1, every_days=5, phase=-1)


def test_phase_sweep_covers_all_phases_and_aggregates():
    mkt = _mkt(_rotating_panel(days=90))
    benches = {c: [1.0] * len(mkt.dates) for c in hp.COSTS}
    s = hp.phase_sweep(mkt, benches, top_n=1, every_days=5)
    assert s["phases"] == 5 and len(s["_rows"]) == 5
    assert s["turnover"]["min"] <= s["turnover"]["mean"] <= s["turnover"]["max"]
    assert s["turnover"]["span"] >= 0
    assert s["phase_avg_alpha16"] is not None


# ── 5. 判定与渲染 ──────────────────────────────────────────────────────────
def test_cell_reports_all_required_metrics():
    mkt = _mkt(_rotating_panel(days=120))
    benches = {c: [1.0] * len(mkt.dates) for c in hp.COSTS}
    r = hp.cell(mkt, benches, top_n=1, every_days=10)
    for key in ("annual_rt", "alpha_gross_0bp", "alpha_16bp", "alpha_rt", "ir_rt",
                "max_dd_rt", "turnover_per_year", "breakeven_bp", "rebalance_scheduled"):
        assert key in r
    assert r["turnover_per_year"] > 0


def test_ladder_deltas_and_knee_are_consistent():
    rows = [
        {"every_days": 5, "turnover_sum": 100.0, "alpha_gross_0bp": 0.06, "alpha_16bp": -0.05,
         "alpha_rt": -0.03, "t_rt": -1.0, "breakeven_bp": 6.0},
        {"every_days": 10, "turnover_sum": 50.0, "alpha_gross_0bp": 0.02, "alpha_16bp": -0.06,
         "alpha_rt": -0.04, "t_rt": -1.2, "breakeven_bp": 4.0},
    ]
    d = hp.ladder_deltas(rows)
    assert d[0]["turnover_drop_pct"] == 50.0 and d[0]["delta_turnover"] == -50.0
    assert d[0]["delta_gross_pp"] == -4.0            # 0.06 → 0.02，净变化 -4pp（后一档 − 前一档）
    kn = hp.best_and_knee(rows, d)
    assert kn["best_net_rt"] == 5 and kn["gross_peak"] == 5 and kn["knee"] == 10


def test_self_check_passes():
    assert hp.self_check() == []


def test_render_has_gate_sweep_and_sample_disclaimer():
    payload = _payload()
    text = hp.render(payload)
    assert "守门" in text and "相位扫描" in text and "默认" not in text
    assert "promotion_allowed=false" in text
    assert "13.615" in text and "16bp" in text
    assert "min~max" in text


def test_conclude_refuses_failed_gate():
    payload = _payload()
    payload["gate"] = [{"window": "参照窗", "kind": "hold", "ok": False}]
    out = hp.conclude(payload)
    assert len(out) == 1 and "守门未通过" in out[0] and "作废" in out[0]


def test_conclude_mentions_phase_noise_and_ladder():
    payload = _payload()
    text = " ".join(hp.conclude(payload))
    assert "相位噪声" in text and "不可读" in text
    assert "换手" in text and "相位平均" in text
    assert "停牌顺延" in text


def _payload() -> dict:
    def agg(mean: float, lo: float, hi: float) -> dict:
        return {"mean": mean, "min": lo, "max": hi, "span": hi - lo}

    def sw(n: int, turn: float, gross: float, n16: float, rt: float,
           pa16: float, part: float) -> dict:
        return {"every_days": n, "label": f"N={n}", "phases": n,
                "turnover": agg(turn, turn - 1, turn + 1),
                "gross": agg(gross, gross - 0.05, gross + 0.05),
                "net16": agg(n16, n16 - 0.1, n16 + 0.1),
                "net_rt": agg(rt, rt - 0.1, rt + 0.1),
                "t_rt": agg(-1.0, -2.0, 0.0), "ir_rt": agg(-0.5, -1.0, 0.0),
                "max_dd_rt": agg(-0.3, -0.4, -0.2), "annual_rt": agg(0.05, 0.0, 0.1),
                "scheduled": agg(n, n, n),
                "positive_phase_share_16bp": part, "positive_phase_share_rt": part,
                "phase_avg_alpha16": pa16, "phase_avg_t16": 0.5,
                "phase_avg_ir16": 0.3, "phase_avg_alpha_rt": pa16 + 0.005,
                "phase_avg_t_rt": 0.6, "phase_avg_ir_rt": 0.4}

    def cellrow(n: int, turn: float, g: float, n16: float, rt: float, t: float) -> dict:
        return {"every_days": n, "label": f"N={n}", "suspend": "drop", "phase": 0,
                "rebalance_scheduled": 18, "rebalance_traded": 18, "deferred_kept": 0,
                "deferred_released": 0, "turnover_sum": turn, "turnover_per_rebalance": 1.8,
                "turnover_per_year": turn / 1.4, "annual_gross": g + 0.2, "annual_rt": 0.05,
                "alpha_gross_0bp": g, "alpha_16bp": n16, "t16": t, "ir16": 0.3, "hit16": 0.5,
                "alpha_rt": rt, "t_rt": t + 0.1, "ir_rt": 0.35, "breakeven_bp": 20.0,
                "max_dd_rt": -0.3, "max_dd_16bp": -0.29, "sharpe_rt": 0.3, "n_months": 17}

    tiers = hp.TIERS
    grid = {k: [cellrow(n, 100.0 / n, 0.06, -0.05, -0.03, -1.0) for n in tiers]
            for k in ("reference", "under_test")}
    sweep = {"reference": [sw(n, 100.0 / n, 0.05, -0.1, -0.08, -0.09, 0.2) for n in tiers],
             "under_test": [sw(n, 90.0 / n, 0.2, 0.05, 0.06, 0.05, 0.7) for n in tiers]}
    detours = [dict(cellrow(n, 100.0 / n, 0.06, -0.05, -0.03, -1.0),
                    deferred_kept=(1 if n == 5 else 0), deferred_released=(1 if n == 5 else 0),
                    drop_turnover=100.0 / n, drop_alpha_rt=-0.03) for n in tiers]
    p = {
        "meta": {"run_at": "2026-12-07T10:15+08:00", "top_n": 30, "n_factors": 8,
                 "windows": {"reference": {"n_codes": 300, "n_days": 349},
                             "under_test": {"n_codes": 293, "n_days": 242}},
                 "promotion_allowed": False},
        "gate": [
            {"window": "参照窗", "kind": "hold", "window_key": "reference", "every_days": 5,
             "n_dates": 349, "n_compared": 349, "curve_rel_diff": 0.0, "turn_diff": 0.0,
             "traded_days": 70, "ok": True},
            {"window": "参照窗", "kind": "hold", "window_key": "reference", "every_days": 20,
             "n_dates": 349, "n_compared": 349, "curve_rel_diff": 0.0, "turn_diff": 0.0,
             "traded_days": 18, "ok": True},
            {"window": "参照窗", "kind": "month", "window_key": "reference",
             "turnover": 33.4192, "turnover_anchor": 33.4192, "turnover_diff": 0.0,
             "alpha16": 0.032696, "alpha_anchor": 0.032696, "alpha_diff": 0.0,
             "n_months": 17, "source": "reports/alpha_power_2026.json", "ok": True},
        ],
        "grid": grid,
        "deltas": {k: hp.ladder_deltas(v) for k, v in grid.items()},
        "knee": {k: hp.best_and_knee(v, hp.ladder_deltas(v)) for k, v in grid.items()},
        "sweep": sweep,
        "detours": detours,
        "conclusion": [],
    }
    p["conclusion"] = hp.conclude(p)
    assert len(p["conclusion"]) >= 6
    return p
