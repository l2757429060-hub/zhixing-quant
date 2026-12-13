"""季度权重漂移 vs 调回等权的口径守门（q-313）。

不跑真实数据：24 个月 × 40 只合成面板，只验证脚本自己的机制——
等权拆解必须与 ``hold_band.nav_with_band`` 逐位一致、稳定排名下漂移确实省复位换手、
全换手时两条路径等价，以及结论里不许把 6 次换仓的小样本写成「漂移更好」。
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

from research import quarterly_weight_drift as qwd  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

TOP_N = 5
MONTHS = 24


def _panel(mode: str = "stable", n_codes: int = 40, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=MONTHS * 21)
    rows = []
    for code_i in range(n_codes):
        code = f"{code_i:06d}"
        rets = rng.normal(0.0, 0.012, len(dates))
        close = 10.0 * np.cumprod(1.0 + rets)
        for k, d in enumerate(dates):
            quarter = (d.year - 2021) * 4 + (d.month - 1) // 3
            if mode == "stable":
                factor = -(code_i + 1) + rng.normal(0, 0.001)
            elif mode == "rotate":
                factor = (-(code_i + 1) + rng.normal(0, 0.001) if quarter % 2 == 0
                          else (code_i + 1) + rng.normal(0, 0.001))
            else:
                factor = float(np.sin((code_i + 1) * (d.month + 1) * 0.7)) + rng.normal(0, 0.05)
            rows.append({"date": d, "code": code, "close": float(close[k]), "factor": factor})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def mkt_stable() -> "hb.Market":
    return hb.Market.from_panel(_panel("stable"))


@pytest.fixture(scope="module")
def mkt_rotate() -> "hb.Market":
    return hb.Market.from_panel(_panel("rotate"))


def test_equal_detail_reproduces_nav_with_band(mkt_stable):
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt_stable, top_n=TOP_N, unit_cost=0.0016,
                                 period=3, turns_out=turns_ref)
    turns_new: list[float] = []
    detail: list[dict] = []
    curve_new = qwd.nav_equal_detail(mkt_stable, top_n=TOP_N, unit_cost=0.0016,
                                     period=3, turns_out=turns_new, detail_out=detail)
    assert len(curve_ref) == len(curve_new)
    assert float(np.max(np.abs(np.asarray(curve_ref) - np.asarray(curve_new)))) < 1e-12
    assert float(np.max(np.abs(np.asarray(turns_ref) - np.asarray(turns_new)))) < 1e-12
    # 每次调仓的换手必须等于「换票 + 复位」，且合计等于总换手
    for row in detail:
        assert row["entry_turn"] + row["reset_turn"] == pytest.approx(row["turn"], abs=1e-6)
    assert sum(x["entry_turn"] + x["reset_turn"] for x in detail) == pytest.approx(sum(turns_new), abs=1e-6)


def test_stable_ranking_drift_saves_reset_turnover(mkt_stable):
    turns_eq: list[float] = []
    hb.nav_with_band(mkt_stable, top_n=TOP_N, unit_cost=0.0, period=3, turns_out=turns_eq)
    turns_dr: list[float] = []
    qwd.nav_drift(mkt_stable, top_n=TOP_N, unit_cost=0.0, period=3, turns_out=turns_dr)
    assert turns_eq[0] == pytest.approx(1.0, abs=1e-9) and turns_dr[0] == pytest.approx(1.0, abs=1e-9)
    # 排名完全稳定：老仓全留，漂移路径此后一笔不交易；等权路径每季仍要复位
    assert sum(turns_dr[1:]) == pytest.approx(0.0, abs=1e-9)
    assert sum(turns_eq[1:]) > 0.05
    assert sum(turns_dr) < sum(turns_eq)


def test_full_rotation_makes_both_paths_equivalent(mkt_rotate):
    turns_eq: list[float] = []
    turns_dr: list[float] = []
    hb.nav_with_band(mkt_rotate, top_n=TOP_N, unit_cost=0.0, period=3, turns_out=turns_eq)
    qwd.nav_drift(mkt_rotate, top_n=TOP_N, unit_cost=0.0, period=3, turns_out=turns_dr)
    assert sum(turns_eq) == pytest.approx(sum(turns_dr), abs=1e-9)
    # 每季全换手：首日建仓 1.0 + 每次 2.0（turns_out 逐日记录，非调仓日为 0）
    nonzero = [t for t in turns_dr if t > 0]
    assert nonzero[0] == pytest.approx(1.0, abs=1e-9)
    assert all(t == pytest.approx(2.0, abs=1e-9) for t in nonzero[1:])
    nonzero_eq = [t for t in turns_eq if t > 0]
    assert len(nonzero_eq) == len(nonzero)


def test_control_refuses_on_mismatch():
    bad = {"turnover_sum": 9.0, "net_by_cost_bp": {"16": 0.01}}
    ctl = qwd.control_check(bad)
    assert ctl["ok"] is False
    out = qwd.conclude({"rebalance_scheduled": 6, "n_months": 17, "rebalance_traded": 6,
                        "turnover_sum": 9.0, "entry_turnover_sum": 8.0, "reset_turnover_sum": 1.0,
                        "net_by_cost_bp": {"13.615": 0.01, "16": 0.01},
                        "t_by_cost_bp": {"13.615": 0.1, "16": 0.1},
                        "breakeven_bp": 10.0},
                       {"turnover_sum": 9.0, "net_by_cost_bp": {"13.615": 0.01, "16": 0.01},
                        "t_by_cost_bp": {"13.615": 0.1, "16": 0.1}, "breakeven_bp": 10.0,
                        "max_weight_last": 0.05, "eff_n_last": 20.0},
                       ctl)
    assert len(out) == 1 and "对照组未通过" in out[0]


def test_conclusions_are_numbers_not_hopes():
    ok = {"ok": True, "turnover_got": 10.4273, "turnover_expected": 10.4273,
          "alpha16_got": 0.0573, "alpha16_expected": 0.0573}
    equal = {"rebalance_scheduled": 6, "n_months": 17, "rebalance_traded": 6,
             "turnover_sum": 10.4273, "entry_turnover_sum": 10.0, "reset_turnover_sum": 0.4273,
             "net_by_cost_bp": {"13.615": 0.0586, "16": 0.0573},
             "t_by_cost_bp": {"13.615": 0.68, "16": 0.66}, "breakeven_bp": 63.2,
             "max_weight_last": 0.038, "eff_n_last": 28.0}
    drift = {"rebalance_scheduled": 6, "n_months": 17, "rebalance_traded": 6,
             "turnover_sum": 10.0, "net_by_cost_bp": {"13.615": 0.0575, "16": 0.0562},
             "t_by_cost_bp": {"13.615": 0.67, "16": 0.65}, "breakeven_bp": 64.0,
             "max_weight_last": 0.085, "eff_n_last": 18.0}
    out = qwd.conclude(equal, drift, ok)
    text = " ".join(out)
    assert "10.43" in text and "10.00" in text
    assert "复位" in text
    assert "+0.59pp" in text or "-0.59pp" in text or "差 " in text
    assert "不能据此说漂移更好或更坏" in text
    assert "1.96" in text
    assert "实盘" not in text and "可盈利" not in text
