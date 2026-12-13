"""打平点相位稳健性（q-569）的单位换算、日历与判据单测。

真实行情的复验不在这里跑；这里只钉住四件事，任何一条坏了结论就不能读：

1. **16bp/单位 ↔ 32bp/轮买卖**：`cost_units.py` 记录过「把 per-unit 当每轮」的
   高估一倍事故，本模块所有 bp 都是 per-unit，换算必须只有 2 倍、不是 1 倍；
2. **调仓日历**：首日建仓 + 第 p 个交易日起每 N 日一调；p<N 时必须与
   `holding_period_ab.nav_with_hold(phase=p)` 逐位相同，p≥N 时也要真的换手；
3. **打平点公式**：与 q-408 相位 0 的 5.5bp 同源；换手为 0 时无定义（None），不填 0；
4. **单点/区间判据**：窄分布判「单点」、宽分布判「区间」，判据由分布宽度决定，
   不看锚点大小。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "strategy_lab")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hold_band as hb  # noqa: E402
from research import breakeven_phase_robust as bpr  # noqa: E402
from research import cost_units as cu  # noqa: E402
from strategy_lab import holding_period_ab as hpa  # noqa: E402


def _rotating_panel(days: int = 60, codes: tuple[str, ...] = ("A", "B", "C", "D"),
                    price: float = 10.0) -> pd.DataFrame:
    dates = list(pd.bdate_range("2025-01-02", periods=days))
    rows = []
    for i, d in enumerate(dates):
        leader = codes[i % len(codes)]
        for c in codes:
            rows.append({"date": d, "code": c,
                         "factor": 1.0 if c == leader else 0.5, "close": price})
    return pd.DataFrame(rows)


# ── 1. 单位换算 ─────────────────────────────────────────────────────────────
def test_unit_per_unit_to_round_is_double():
    """16bp/单位 Σ|Δw| = 32bp/轮买卖；13.615bp/单位 = 27.23bp/轮（不是 13.6）。"""
    assert bpr.bp_per_unit_to_bp_per_round(16.0) == 32.0
    assert bpr.bp_per_unit_to_bp_per_round(13.615) == pytest.approx(27.23)
    assert bpr.bp_per_unit_to_bp_per_round(0.0) == 0.0
    pairs = bpr.cost_pairs_bp()
    assert pairs["baseline_16bp"]["per_unit_bp"] == 16.0
    assert pairs["baseline_16bp"]["per_round_bp"] == 32.0
    assert pairs["current_1tick"]["per_round_bp"] == pytest.approx(27.23, abs=1e-3)
    # 两个方向的字面量必须与 cost_units 同一来源，不许写裸字面量
    assert pairs["baseline_16bp"]["unit_cost"] == cu.BASELINE_16BP
    assert pairs["current_1tick"]["unit_cost"] == cu.BILATERAL_1TICK
    assert cu.BILATERAL_1TICK * 1e4 == pytest.approx(13.615)


def test_legacy_272_is_not_current():
    """27.2bp 是旧写法（= 54.4bp/轮实收），只能出现在对账分支，不能被当现状。"""
    pairs = bpr.cost_pairs_bp()
    assert pairs["legacy_272"]["per_unit_bp"] == 27.2
    assert pairs["legacy_272"]["per_round_bp"] == pytest.approx(54.4)
    assert pairs["legacy_272"]["unit_cost"] != pairs["current_1tick"]["unit_cost"]


# ── 2. 调仓日历 ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n_dates,every,start,expected", [
    (21, 10, 0, [0, 10, 20]),
    (21, 10, 7, [0, 7, 17]),          # 首期 7 天，之后每 10 天
    (349, 5, 0, list(range(0, 349, 5))),
    (349, 40, 0, list(range(0, 349, 40))),
    (21, 5, 5, [0, 5, 10, 15, 20]),   # start=N 与 start=0 同一张网格
    (10, 20, 3, [0, 3]),              # 窗口不够一个周期
])
def test_start_schedule(n_dates, every, start, expected):
    assert bpr.start_schedule(n_dates, every, start) == expected


def test_start_schedule_rejects_bad_args():
    with pytest.raises(ValueError):
        bpr.start_schedule(10, 0, 0)
    with pytest.raises(ValueError):
        bpr.start_schedule(10, 5, -1)
    assert bpr.start_schedule(0, 5, 0) == []


def test_nav_with_start_matches_holding_period_ab():
    """p<N 时必须与 q-408 的相位网格逐位相同（净值与逐日换手都要一致）。"""
    panel = _rotating_panel(days=60, codes=("A", "B", "C", "D"))
    mkt = hb.Market.from_panel(panel)
    for every in (5, 10):
        for start in range(every):
            ta, tb = [], []
            ca = bpr.nav_with_start(mkt, top_n=2, every_days=every, start=start,
                                    unit_cost=0.0, turns_out=ta)
            cb = hpa.nav_with_hold(mkt, top_n=2, every_days=every, phase=start,
                                   unit_cost=0.0, turns_out=tb)
            assert len(ca) == len(cb) == len(mkt.dates)
            assert np.max(np.abs(np.asarray(ca) - np.asarray(cb))) < 1e-12
            assert np.max(np.abs(np.asarray(ta) - np.asarray(tb))) < 1e-12


def test_nav_with_start_beyond_n():
    """p≥N 不是空转：要有换手、曲线长度不变，且与 p-N 不同（真的少一次早期调仓）。"""
    panel = _rotating_panel(days=60)
    mkt = hb.Market.from_panel(panel)
    ta, tb = [], []
    ca = bpr.nav_with_start(mkt, top_n=2, every_days=5, start=7,
                            unit_cost=0.0, turns_out=ta)
    cb = bpr.nav_with_start(mkt, top_n=2, every_days=5, start=2,
                            unit_cost=0.0, turns_out=tb)
    assert len(ca) == len(mkt.dates)
    assert sum(ta) > 0
    # 名次每天轮换、价格恒定：少一次调仓就必须少一截换手
    assert sum(ta) < sum(tb)


# ── 3. 打平点公式 ───────────────────────────────────────────────────────────
def test_breakeven_formula_matches_q408_phase0():
    """N=5 相位 0：毛超额 5.94%、换手 108.79 → 5.46bp（q-408 表里 5.5bp）。"""
    assert bpr.breakeven_bp(0.0594, 108.79) == pytest.approx(5.46, abs=0.01)
    assert bpr.breakeven_bp(-0.117588, 33.7771) == pytest.approx(-34.81, abs=0.01)
    assert bpr.breakeven_bp(0.1, 0.0) is None     # 没换手 → 无定义，不填 0
    assert bpr.breakeven_bp(None, 10.0) is None
    assert bpr.breakeven_bp(0.0, 10.0) == 0.0


# ── 4. 分位与判据 ───────────────────────────────────────────────────────────
def test_quantiles_order_and_anchor_share():
    q = bpr.quantiles([-10, -5, 0, 5, 10, 20, 30])
    assert q["min"] == -10 and q["max"] == 30 and q["n"] == 7
    assert q["p5"] <= q["p25"] <= q["median"] <= q["p75"] <= q["p95"]
    assert q["median"] == 5
    assert 0.0 <= q["frac_ge_anchor"] <= 1.0
    assert q["frac_ge_anchor"] == pytest.approx(1 / 7)   # 只有 30 ≥ 26.1
    assert q["frac_positive"] == pytest.approx(4 / 7)  # 5/10/20/30 四个正


def test_quantiles_empty_is_none():
    q = bpr.quantiles([])
    assert q["n"] is None and q["p50"] is None and q["span"] is None


def test_verdict_point_vs_range():
    narrow = bpr.quantiles([26.0, 26.05, 26.1, 26.15, 26.2])
    assert bpr.verdict(narrow)["verdict"] == "单点"
    wide = bpr.quantiles([-40, -20, 0, 25, 40, 60])
    v = bpr.verdict(wide)
    assert v["verdict"] == "区间"
    assert v["width_p5_p95"] >= bpr.ANCHOR_BP
    assert v["is_range"] is True


def test_verdict_without_data():
    assert bpr.verdict(bpr.quantiles([]))["verdict"] == "无数据"


# ── 5. 锚点读落盘（不重估） ──────────────────────────────────────────────────
def test_anchor_read_from_cost_grid():
    a = bpr.anchor_source()
    if not bpr.COST_GRID_JSON.exists():
        pytest.skip("缺 cost_grid_2026.json")
    assert a["be_bp"] == pytest.approx(26.1, abs=0.05)
    assert "cost_grid_2026.json" in a["source"]
    assert a["grid_step_bp"] == 5.0
