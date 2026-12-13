"""tests/test_score_weight.py — 分档权重与倾斜净值的口径守卫（q-164）。

守四件事：

1. 分档权重必须归一化（合计 1），等权档就是 1/n；倍数只影响档内相对权重；
2. `nav_weighted` 在等权档必须与 `quarterly_permutation_test.nav_from_picks` **逐位相同**
   ——否则「倾斜后 +8.23%」就不能跟「等权 +3.27%」放在同一张表里比；
3. 守门：alpha_power 月度落盘 33.4192 / +3.2696% / t=0.309，差一点就 BLOCKED；
4. 判据三分支（alpha_gain / vol_only / no_change），措辞不把样本内方向说成 alpha。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

import quarterly_permutation_test as qp  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

_spec = importlib.util.spec_from_file_location("score_weight_under_test",
                                               ROOT / "research" / "score_weight.py")
sw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sw)


def _mkt() -> hb.Market:
    """5 个月初、5 只票的合成面板：只为逐位对账，不依赖真实数据。"""
    dates = [pd.Timestamp(f"2026-0{m}-01") for m in range(1, 6)]
    codes = [f"c{i}" for i in range(5)]
    price = np.array([
        [10.0, 20.0, 30.0, 40.0, 50.0],
        [11.0, 18.0, 33.0, 38.0, 52.0],
        [12.0, 19.0, 31.0, 41.0, 49.0],
        [13.0, 21.0, 35.0, 39.0, 53.0],
        [14.0, 22.0, 34.0, 42.0, 51.0],
    ])
    return hb.Market(dates=dates, codes=codes, price=price,
                     rankings={d: list(codes) for d in dates},
                     cidx={c: i for i, c in enumerate(codes)})


def _mkt_n(n: int) -> hb.Market:
    """n 只票、5 个月初：价格互不相同，用来验证「同一名单、只改权重」会走出不同净值。"""
    dates = [pd.Timestamp(f"2026-0{m}-01") for m in range(1, 6)]
    codes = [f"c{i:02d}" for i in range(n)]
    price = np.array([[10.0 + i for i in range(n)],
                      [10.5 + 1.2 * i for i in range(n)],
                      [11.0 + 0.8 * i for i in range(n)],
                      [10.2 + 1.5 * i for i in range(n)],
                      [11.5 + 1.1 * i for i in range(n)]])
    return hb.Market(dates=dates, codes=codes, price=price,
                     rankings={d: list(codes) for d in dates},
                     cidx={c: i for i, c in enumerate(codes)})


def test_tier_weights_normalize_and_are_uniform_for_equal():
    w = sw.tier_weights(30, sw.MODES["equal"])
    assert w.sum() == pytest.approx(1.0)
    assert np.allclose(w, 1 / 30)

    w = sw.tier_weights(30, sw.MODES["strong"])
    assert w.sum() == pytest.approx(1.0)
    assert w[0] / w[10] == pytest.approx(3 / 2)
    assert w[10] / w[20] == pytest.approx(2.0)
    assert np.allclose(w[:10], w[0]) and np.allclose(w[10:20], w[10])

    small = sw.tier_weights(12, sw.MODES["mild"])   # 名额不足三档也要归一化
    assert small.sum() == pytest.approx(1.0)


def test_equal_mode_matches_nav_from_picks_exactly():
    """等权档是守门本身：任何一位不同，倾斜档的对比就不成立。"""
    mkt = _mkt()
    picks = {mkt.dates[0]: ["c0", "c1", "c2"], mkt.dates[2]: ["c1", "c3", "c4"]}
    curve_ref, turns_ref = qp.nav_from_picks(mkt, picks, 0.0016)
    curve, turns = sw.nav_weighted(mkt, picks, 0.0016, sw.MODES["equal"])
    assert curve == pytest.approx(curve_ref, abs=1e-12)
    assert turns == pytest.approx(turns_ref, abs=1e-12)


def test_tilt_changes_weights_but_not_the_names():
    """30 只票全在前三档：名单一样，倾斜档的前 10 名拿的钱更多，末位更少。"""
    mkt = _mkt_n(30)
    picks = {mkt.dates[0]: list(mkt.codes)}
    curve, turns = sw.nav_weighted(mkt, picks, 0.0, sw.MODES["strong"])
    assert len(turns) == len(mkt.dates) and turns[0] == pytest.approx(1.0)
    equal, _ = sw.nav_weighted(mkt, picks, 0.0, sw.MODES["equal"])
    assert curve[-1] != pytest.approx(equal[-1])


def test_anchor_check_passes_and_fails_honestly():
    good = {str(sw.PRIMARY): {"alpha_annual": 0.032696, "t_stat": 0.309, "turnover_sum": 33.4192}}
    assert sw.anchor_check(good)["passed"] is True

    bad = {str(sw.PRIMARY): {"alpha_annual": 0.04, "t_stat": 0.309, "turnover_sum": 33.4192}}
    out = sw.anchor_check(bad)
    assert out["passed"] is False and out["checks"]["alpha_16"] is False


def _rows(*, alpha_eq=0.033, alpha_best=0.082, t_eq=0.31, t_best=0.73, dd_eq=-0.296, dd_best=-0.296):
    def block(a, t, dd):
        return {"0.0": {"alpha_annual": a, "t_stat": t},
                "16.0": {"alpha_annual": a, "t_stat": t},
                "27.2": {"alpha_annual": a, "t_stat": t, "max_dd": dd},
                "13.615": {"alpha_annual": a, "t_stat": t}}
    return {"equal": block(alpha_eq, t_eq, dd_eq),
            "mild": block(alpha_eq + 0.002, t_eq + 0.1, dd_best),
            "mid": block(alpha_eq + 0.005, t_eq + 0.2, dd_best),
            "strong": block(alpha_best, t_best, dd_best)}


def test_verdict_alpha_gain_still_refuses_to_call_it_alpha():
    v = sw.verdict(_rows())
    assert v["code"] == "alpha_gain"
    assert "不能当 alpha" in v["text"] and "抬到 +8.20%" in v["text"]


def test_verdict_vol_only_when_drawdown_deepens_without_alpha():
    v = sw.verdict(_rows(alpha_best=0.033, t_best=0.32, dd_best=-0.35))
    assert v["code"] == "vol_only"
    assert "买到的是波动" in v["text"]


def test_verdict_no_change_for_small_differences():
    v = sw.verdict(_rows(alpha_best=0.038, t_best=0.36))
    assert v["code"] == "no_change"


def _payload(anchor_ok=True) -> dict:
    rows = _rows()
    for name in rows:
        rows[name]["weights"] = [0.04] * 10 + [0.033] * 10 + [0.027] * 10
        for cost in ("0.0", "16.0", "27.2", "13.615"):
            rows[name][cost].update({"turnover_sum": 33.5, "annualized_return": 0.1,
                                     "sharpe": 0.5, "n_months": 17})
    anchor = sw.anchor_check({str(sw.PRIMARY): {"alpha_annual": 0.032696, "t_stat": 0.309,
                                               "turnover_sum": 33.4192}})
    if not anchor_ok:
        anchor = {**anchor, "passed": False, "checks": {**anchor["checks"], "alpha_16": False}}
    return {"meta": {"generated_at": "2026-12-07T02:00:00+08:00",
                     "window": ["2025-07-01", "2026-12-04"], "n_codes": 300,
                     "top_n": 30, "period": 1, "costs_bp": [0.0, 16.0, 27.2, 13.615],
                     "promotion_allowed": False},
            "anchor": anchor, "rows": rows, "verdict": sw.verdict(rows)}


def test_render_shows_table_and_blocks_on_anchor_failure():
    text = sw.render(_payload())
    # 表头必须同时有现状 13.615bp 列和旧乘子对照列
    assert "13.615bp 净超额(现状)" in text and "27.2bp 净超额(旧乘子·对照)" in text
    assert "| equal | +3.30% | +3.30% | 0.310 |" in text
    assert "promotion_allowed=false" in text
    assert "不能当 alpha" in text

    blocked = sw.render(_payload(anchor_ok=False))
    assert "BLOCKED" in blocked
    assert "| 档位 | 0bp 净超额 |" not in blocked
