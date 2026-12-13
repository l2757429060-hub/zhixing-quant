"""tests/test_year2024q4_attrib.py — q-609 行业/选股归因的纯函数覆盖。

覆盖：行业映射与「未分类」兜底、逐日收益对缺失价的处理、权重模拟（与 nav_from_picks 同逻辑）、
逐日 Brinson 恒等、精确链接恒等（链接后加总 = 复利差，不是近似）、区间分解对账、月度切窗、
以及事先钉死的 PREREG 判据。全部离线，不读行情数据。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import year2024q4_attrib as ya  # noqa: E402


def _dates(start: str, n: int) -> list[pd.Timestamp]:
    return list(pd.bdate_range(start, periods=n))


# ---------------------------------------------------------------- 行业映射
def test_load_industry_map_wrapped_and_flat(tmp_path):
    p = tmp_path / "m.json"
    p.write_text('{"meta": {}, "map": {"000001": "银行", "600000": " 银行 "}}', encoding="utf-8")
    assert ya.load_industry_map(p) == {"000001": "银行", "600000": "银行"}
    p.write_text('{"000001": "银行"}', encoding="utf-8")
    assert ya.load_industry_map(p) == {"000001": "银行"}


def test_sector_assign_unknown_goes_last_and_coverage():
    sa = ya.sector_assign(["a", "b", "c"], {"a": "电子", "b": "银行"})
    assert sa["sectors"] == ["电子", "银行", "未分类"]
    assert list(sa["sec_of"]) == [0, 1, 2]
    assert sa["missing"] == ["c"] and sa["coverage"] == pytest.approx(2 / 3)


def test_sector_assign_all_known_no_unknown_bucket():
    sa = ya.sector_assign(["a", "b"], {"a": "电子", "b": "银行"})
    assert "未分类" not in sa["sectors"] and sa["coverage"] == 1.0


# ---------------------------------------------------------------- 逐日收益
def test_price_returns_skips_missing_and_nonpositive():
    price = np.array([[10.0, 20.0], [11.0, np.nan], [11.0, 22.0], [np.nan, 22.0], [12.0, 24.0]])
    r = ya.price_returns(price)
    assert r.shape == (4, 2)
    assert r[0] == pytest.approx([0.1, 0.0])          # 第二只缺前价 → 0
    assert r[1] == pytest.approx([0.0, 0.0])
    assert r[2] == pytest.approx([0.0, 0.0])          # 前价缺失 → 0
    assert r[3] == pytest.approx([0.0, 24 / 22 - 1])


# ---------------------------------------------------------------- 权重模拟
def test_simulate_equal_weight_cost_and_turnover():
    price = np.array([[10.0, 20.0], [11.0, 22.0], [11.0, 22.0]])
    dates = _dates("2024-01-02", 3)
    sim = ya.simulate(price, dates, {dates[0]: ["a", "b"]}, {"a": 0, "b": 1}, 16.0 / 1e4)
    assert sim["turns"][0] == pytest.approx(1.0)
    assert sim["nav"][0] == pytest.approx(1.0 - 16.0 / 1e4)
    assert sim["nav"][1] == pytest.approx((1.0 - 16.0 / 1e4) * 1.1)
    assert sim["nav"][2] == pytest.approx(sim["nav"][1])
    assert sim["weights"][0] == pytest.approx([0.5, 0.5])
    assert sim["weights"][1] == pytest.approx([0.5, 0.5])     # 漂移后两只同收益，仍各半


def test_simulate_drift_weights_follow_prices():
    price = np.array([[10.0, 10.0], [20.0, 10.0]])
    dates = _dates("2024-01-02", 2)
    sim = ya.simulate(price, dates, {dates[0]: ["a", "b"]}, {"a": 0, "b": 1}, 0.0)
    # a 翻倍后权重 2/3、1/3
    assert sim["weights"][1] == pytest.approx([2 / 3, 1 / 3])


# ---------------------------------------------------------------- 逐日 Brinson
def test_brinson_day_identity_and_signs():
    # 2 行业各 2 只：行业 0 收益高（+10%），行业 1 平；组合超配行业 0
    sec_of = np.array([0, 0, 1, 1])
    wp = np.array([0.4, 0.2, 0.2, 0.2])
    wb = np.array([0.25, 0.25, 0.25, 0.25])
    r = np.array([0.10, 0.10, 0.0, 0.0])
    d = ya.brinson_day(wp, wb, r, sec_of, 2)
    assert d["Rp"] == pytest.approx(0.06)
    assert d["Rb"] == pytest.approx(0.05)
    assert d["alloc"].sum() + d["sel"].sum() == pytest.approx(d["Rp"] - d["Rb"])
    # 超配高收益行业 → 该行业配置贡献为正（低配的行业另一侧为负）
    assert d["alloc"][0] == pytest.approx((0.6 - 0.5) * (0.10 - 0.05))
    assert d["alloc"][1] == pytest.approx((0.4 - 0.5) * (0.0 - 0.05))
    assert d["alloc"].sum() == pytest.approx(d["Rp"] - d["Rb"])
    # 行业内权重与基准一致（各半）→ 选股贡献 0
    assert d["sel"] == pytest.approx([0.0, 0.0], abs=1e-12)


def test_brinson_day_selection_when_weights_match_benchmark():
    sec_of = np.array([0, 0, 1, 1])
    wp = np.array([0.32, 0.18, 0.30, 0.20])      # 行业权重与基准同（各 50%），但行业内偏票
    wb = np.array([0.25, 0.25, 0.25, 0.25])
    r = np.array([0.10, 0.0, 0.0, 0.05])
    d = ya.brinson_day(wp, wb, r, sec_of, 2)
    assert d["alloc"] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert d["sel"].sum() == pytest.approx(d["Rp"] - d["Rb"])
    # 行业 0 里超配了涨的那只 → 选股为正；行业 1 里超配了不涨的那只 → 选股为负
    assert d["sel"][0] > 0 and d["sel"][1] < 0


def test_brinson_day_empty_portfolio_sector():
    sec_of = np.array([0, 0, 1, 1])
    wp = np.array([0.5, 0.5, 0.0, 0.0])
    wb = np.array([0.25, 0.25, 0.25, 0.25])
    r = np.array([0.10, 0.0, 0.0, 0.20])
    d = ya.brinson_day(wp, wb, r, sec_of, 2)
    assert d["sel"][1] == pytest.approx(0.0)
    assert d["alloc"].sum() + d["sel"].sum() == pytest.approx(d["Rp"] - d["Rb"])


# ---------------------------------------------------------------- 精确链接
def test_link_factors_exact():
    rp = np.array([0.02, -0.01, 0.03, 0.005, -0.02])
    rb = np.array([0.001, 0.002, -0.003, 0.004, 0.001])
    L = ya.link_factors(rp, rb)
    lhs = float(((rp - rb) * L).sum())
    rhs = float(np.prod(1 + rp) - np.prod(1 + rb))
    assert lhs == pytest.approx(rhs, abs=1e-12)
    assert L[0] == pytest.approx(np.prod(1 + rb[1:]))
    assert L[-1] == pytest.approx(np.prod(1 + rp[:-1]))


def test_link_factors_empty():
    assert ya.link_factors([], []).size == 0


# ---------------------------------------------------------------- 区间分解
def _toy(weights_p, weights_b, rets, sec_of, turns=None, unit=0.0):
    n = rets.shape[0] + 1
    return ya.decompose(np.asarray(weights_p, float), np.asarray(weights_b, float),
                        np.asarray(rets, float), np.asarray(sec_of), 2,
                        turns or [0.0] * n, turns or [0.0] * n, unit, 0, n)


def test_decompose_identities_and_compounding():
    sec_of = np.array([0, 0, 1, 1])
    wp = np.tile([0.4, 0.2, 0.2, 0.2], (5, 1))
    wb = np.tile([0.25, 0.25, 0.25, 0.25], (5, 1))
    r = np.array([[0.02, 0.02, -0.01, -0.01]] * 5)
    d = _toy(wp, wb, r, sec_of)
    assert d["identity_day"] <= ya.IDENTITY_TOL
    assert d["identity_link"] <= ya.IDENTITY_TOL
    assert d["excess_pp"] == pytest.approx(float(np.prod(1 + (wp * r).sum(1)) - 1
                                                 - (np.prod(1 + (wb * r).sum(1)) - 1)) * 100)
    assert d["alloc_pp"] + d["sel_pp"] + d["cost_pp"] == pytest.approx(d["excess_pp"], abs=1e-9)
    assert d["sector_ret_p"].shape == (2,)


def test_decompose_cost_bucket_is_negative_when_portfolio_trades():
    sec_of = np.array([0, 1])
    wp = np.tile([0.5, 0.5], (3, 1))
    wb = np.tile([0.5, 0.5], (3, 1))
    r = np.array([[0.01, 0.02]] * 2)
    d = ya.decompose(wp, wb, r, sec_of, 2, [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], 16.0 / 1e4, 1, 3)
    assert d["cost_pp"] < 0                       # 组合多付成本 → 负贡献
    assert d["identity_link"] <= ya.IDENTITY_TOL


def test_decompose_rejects_short_segment():
    with pytest.raises(ValueError):
        ya.decompose(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((0, 1)), np.array([0]), 1,
                     [0.0], [0.0], 0.0, 0, 1)


# ---------------------------------------------------------------- 月度切窗
def test_month_windows_covers_segment_without_overflow():
    dates = list(pd.bdate_range("2024-10-01", "2024-12-31"))
    lo, hi = 0, len(dates)
    rows = ya.month_windows(dates, lo, hi)
    assert [r["label"] for r in rows] == ["2024-10", "2024-11", "2024-12"]
    assert rows[0]["lo"] == 0 and rows[-1]["hi"] == hi
    assert sum(r["n_days"] for r in rows) == hi


# ---------------------------------------------------------------- PREREG 判据
def _q(alloc, sel, active=5.0, top3=0.5):
    return {"alloc_pp": alloc, "sel_pp": sel, "cost_pp": -0.9, "max_active_pp": active,
            "avg_abs_active_pp": 36.0, "alloc_top3_share": top3}


def test_verdict_selection_dominant():
    v = ya.verdict(_q(3.0, 9.0))
    assert v["code"] == "selection_dominant"
    assert "选股" in v["text"]


def test_verdict_allocation_dominant():
    v = ya.verdict(_q(9.0, 3.0))
    assert v["code"] == "allocation_dominant"


def test_verdict_mixed():
    v = ya.verdict(_q(6.0, 6.0))
    assert v["code"] == "mixed"


def test_verdict_unclear_when_gross_small():
    v = ya.verdict(_q(0.2, 0.3))
    assert v["code"] == "unclear"


def test_verdict_marks_structural_active_weight_and_concentration():
    """主动权重只作结构性说明（不设门槛），配置集中度要写进文案。"""
    v = ya.verdict(_q(3.0, 9.0, active=1.0, top3=0.8))
    assert "结构性" in v["text"] and "80%" in v["text"]
    assert v["code"] == "selection_dominant"


def test_verdict_without_top3_share_still_renders():
    v = ya.verdict({"alloc_pp": 4.0, "sel_pp": 8.0, "cost_pp": -0.9, "avg_abs_active_pp": 36.0})
    assert "不读成单次押注" in v["text"] and "配置贡献前三个行业" not in v["text"]
