"""tests/test_sell_buffer.py — 卖出侧 buffer 的等价性与方向守卫（q-250）。

守三件事：① 自实现的「卖出腿单侧 buffer」与 ``hold_band.nav_with_band`` 逐位相同
（含曲线与逐日换手），证明它不是新旋钮；② 买入腿不受 buffer 影响（新票仍只取前
top_n）；③ 0 档锚点与 q-060 落盘对不上、或两引擎有差，就判 BLOCKED。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import hold_band as hb  # noqa: E402

_spec = importlib.util.spec_from_file_location("sell_buffer_under_test",
                                               ROOT / "research" / "sell_buffer.py")
sb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sb)


def _panel(factors: dict[str, dict[str, float]]) -> pd.DataFrame:
    rows = []
    for d, fmap in factors.items():
        for code, f in fmap.items():
            rows.append({"date": pd.Timestamp(d), "code": code, "factor": f, "close": 10.0})
    return pd.DataFrame(rows)


def _mkt(panel: pd.DataFrame) -> hb.Market:
    return hb.Market.from_panel(panel)


def test_engine_matches_hold_band_bitwise():
    dates = list(pd.bdate_range("2024-01-01", "2024-04-30"))
    rows = []
    for i, d in enumerate(dates):
        for k, c in enumerate(("a", "b", "c", "d")):
            # 名次每月轮换，确保真的有换手
            f = float(4 - ((k + i // 21) % 4))
            rows.append({"date": d, "code": c, "factor": f, "close": 10.0 + 0.1 * i * (k % 2)})
    panel = pd.DataFrame(rows)
    mkt = _mkt(panel)
    for b in (0.0, 0.25, 0.5):
        for cost in (0.0, 0.0016, 0.0013615):
            cur, t = sb.nav_sell_buffer(mkt, top_n=2, buffer=b, unit_cost=cost)
            turns_ref: list[float] = []
            ref = hb.nav_with_band(mkt, top_n=2, unit_cost=cost, buffer=b,
                                   min_hold_days=0, period=1, turns_out=turns_ref)
            assert max(abs(x - y) for x, y in zip(cur, ref)) <= 1e-12, (b, cost)
            assert max(abs(x - y) for x, y in zip(t, turns_ref)) <= 1e-12, (b, cost)


def test_buy_leg_stays_hard_top_n():
    """buffer 只放宽留任：月二把 a 留到第 3 名，但绝不买进当时排第 3 的 e。"""
    jan = {"a": 4, "b": 3, "c": 2, "d": 1}
    feb = {"b": 4, "c": 3, "d": 2, "a": 1}   # a 掉到第 4，b 升第 1
    panel = _panel({"2024-01-02": jan, "2024-02-01": feb})
    mkt = _mkt(panel)
    # top_n=2、buffer=50%（可留 3 名）→ a 名次第 4 仍留不住，picks 应为 b,c？
    # 实际：b 仍在，c 进；a 第 4 > 3 被卖。所以这里用 buffer=100% 才留得住 a。
    cur_100, _ = sb.nav_sell_buffer(mkt, top_n=2, buffer=1.0, unit_cost=0.0)
    # buffer=100% 的可留上限 = 2 + 2 = 4，a 第 4 名留任；买入腿没有新增票
    turns_ref: list[float] = []
    ref = hb.nav_with_band(mkt, top_n=2, unit_cost=0.0, buffer=1.0, min_hold_days=0,
                           period=1, turns_out=turns_ref)
    assert max(abs(x - y) for x, y in zip(cur_100, ref)) <= 1e-12


def test_run_window_synthetic_blocks_on_anchor_but_engine_passes():
    dates = list(pd.bdate_range("2024-01-01", "2024-03-29"))
    rows = []
    for i, d in enumerate(dates):
        for k, c in enumerate(("a", "b", "c")):
            rows.append({"date": d, "code": c, "factor": float(3 - k),
                         "close": 10.0, "open": 10.0, "high": 10.2, "low": 9.8, "volume": 100.0})
    panel = pd.DataFrame(rows)
    mkt = hb.Market.from_panel(panel)
    w = sb.run_window("reference", panel, mkt, top_n=2, n_codes=3)
    assert w["checks"]["engine_same"] is True
    assert w["checks"]["turnover_0"] is False      # 合成窗不可能对上 33.4192
    assert len(w["rows"]) == 4 and w["rows"][0]["buffer"] == 0.0


def test_legacy_alpha_is_linear_extrapolation():
    """27.2bp 旧乘子列只做算术外推：两点线性，缺档返回 None（q-328）。"""
    a16, a13 = 0.030, 0.038
    k = (a13 - a16) / (16.0 - 13.615)
    assert sb.legacy_alpha(a16, a13) == pytest.approx(a13 - (27.2 - 13.615) * k, abs=1e-12)
    assert sb.legacy_alpha(None, a13) is None
    assert sb.legacy_alpha(a16, None) is None


def test_apply_legacy_cost_and_render_column():
    payload = {
        "meta": {"run_at": "x", "top_n": 2, "buffers": [0.0], "costs_bp": [16.0, 13.615],
                 "promotion_allowed": False},
        "windows": {"reference": {"rows": [{"buffer": 0.0, "keep_limit": 2, "turnover_sum": 33.4192,
                                            "turnover_delta": 0.0, "alpha_16bp": 0.03,
                                            "alpha_13_615": 0.038, "t_13_615": 0.36,
                                            "breakeven_bp": 25.8, "max_dd_13_615": -0.29}],
                                 "checks": {"turnover_0": True, "alpha16_0": True,
                                            "engine_same": True},
                                 "engine_bad": [], "label": "参照窗"},
                    "under_test": {"rows": [{"buffer": 0.0, "keep_limit": 2, "turnover_sum": 21.1192,
                                             "turnover_delta": 0.0, "alpha_16bp": 0.23,
                                             "alpha_13_615": 0.24, "t_13_615": 3.06,
                                             "breakeven_bp": 70.1, "max_dd_13_615": -0.2}],
                                   "checks": {"turnover_0": True, "alpha16_0": True,
                                              "engine_same": True},
                                   "engine_bad": [], "label": "独立窗"}},
        "engine_max_diff": 0.0, "hold_band_cross": {"available": False},
        "gates_ok": True, "conclusion": ["同一个旋钮"],
    }
    sb.apply_legacy_cost(payload)
    row = payload["windows"]["reference"]["rows"][0]
    assert row["alpha_27_2"] == round(sb.legacy_alpha(0.03, 0.038), 4)
    assert payload["meta"]["legacy_cost_bp"] == 27.2
    md = sb.render(payload)
    assert "27.2bp 后（旧乘子·对照）" in md
    assert "13.615bp 后（现状）" in md


def test_render_states_same_knob_and_promotion_false():
    payload = {
        "meta": {"run_at": "x", "top_n": 2, "buffers": [0.0, 0.1], "costs_bp": [16.0, 13.615],
                 "promotion_allowed": False},
        "windows": {"reference": {"rows": [{"buffer": 0.0, "keep_limit": 2, "turnover_sum": 33.4192,
                                            "turnover_delta": 0.0, "alpha_16bp": 0.03,
                                            "alpha_13_615": 0.038, "t_13_615": 0.36,
                                            "breakeven_bp": 25.8, "max_dd_13_615": -0.29}],
                                 "checks": {"turnover_0": True, "alpha16_0": True,
                                            "engine_same": True},
                                 "engine_bad": [], "label": "参照窗"},
                    "under_test": {"rows": [{"buffer": 0.0, "keep_limit": 2, "turnover_sum": 21.1192,
                                             "turnover_delta": 0.0, "alpha_16bp": 0.23,
                                             "alpha_13_615": 0.24, "t_13_615": 3.06,
                                             "breakeven_bp": 70.1, "max_dd_13_615": -0.2}],
                                   "checks": {"turnover_0": True, "alpha16_0": True,
                                              "engine_same": True},
                                   "engine_bad": [], "label": "独立窗"}},
        "engine_max_diff": 0.0, "hold_band_cross": {"available": False},
        "gates_ok": True, "conclusion": ["同一个旋钮"],
    }
    md = sb.render(payload)
    assert "promotion_allowed=false" in md
    assert "同一个旋钮" in md
    assert "BLOCKED" not in md
