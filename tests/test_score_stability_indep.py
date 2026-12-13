"""research/score_stability_indep.py 的单测：切窗、指标复用、参照窗复现、两窗一致性判定。

全部用合成面板/合成 payload 驱动，不读真实行情、不联网、不依赖 oos_ledger。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import score_stability_indep as si


def _decaying_frame(n_days: int = 40, n_codes: int = 30) -> pd.DataFrame:
    """合成「排名记忆有限」的面板：base 信号 + AR(1) 游走扰动（φ=0.75）。

    φ^h 决定远期相关，逐日累积的扰动让 h 越大的秩相关越低，半衰期落在 3~4 日。
    """
    rng = np.random.RandomState(7)
    base = rng.randn(n_codes) * 3.0
    walk = np.zeros((n_days, n_codes))
    for t in range(1, n_days):
        walk[t] = 0.75 * walk[t - 1] + rng.randn(n_codes) * 3.0
    vals = base[None, :] + walk
    dates = pd.bdate_range("2024-07-01", periods=n_days)
    codes = [f"c{i:02d}" for i in range(n_codes)]
    return pd.DataFrame(vals, index=dates, columns=codes)


def _profile(rho1: float, rho5: float, rho10: float, rho20: float,
             ret1: float, ret5: float, ret10: float, ret20: float,
             n: int = 200) -> dict:
    out = {}
    for h, rho, ret in ((1, rho1, ret1), (5, rho5, ret5),
                        (10, rho10, ret10), (20, rho20, ret20)):
        out[str(h)] = {"h": h, "n": n, "mean": ret, "median": ret,
                       "min": 0.0, "max": ret, "rho": rho, "rho_n": n,
                       "replaced_mean": round(30 * (1 - ret), 2),
                       "replaced_min": 0.0, "replaced_max": 30.0}
    return out


def _window(rho1=0.82, rho5=0.33, rho10=-0.03, rho20=-0.15,
            ret1=0.53, ret5=0.22, ret10=0.08, ret20=0.06,
            hl=3.5, n_dates=242, n_codes=293, turn_sum=20.93, n_reb=12,
            window=("2024-07-01", "2025-06-30")) -> dict:
    grid = {1: rho1, 2: 0.67, 3: 0.55, 4: 0.44, 5: rho5,
            6: 0.23, 7: 0.15, 8: 0.07, 9: 0.01, 10: rho10}
    return {
        "window": list(window),
        "n_dates": n_dates, "n_codes": n_codes,
        "profile": _profile(rho1, rho5, rho10, rho20, ret1, ret5, ret10, ret20),
        "half_life": {"grid": grid, "half_life_days": hl},
        "turnover": {"step": 21, "n_rebalances": n_reb, "turn_sum": turn_sum,
                     "turns": [], "replaced": [28],
                     "replaced_min": 26, "replaced_mean": 28.4, "replaced_max": 30},
    }


def _payload(under: dict, ref: dict, rec: dict, ver: dict) -> dict:
    return {
        "meta": {"run_at": "2026-12-07T07:00:00+08:00",
                 "command": "research/score_stability_indep.py",
                 "n_factors": 8, "top_n": 30, "step": 21,
                 "under_test_window": ["2024-07-01", "2025-06-30"],
                 "reference_window": ["2025-07-01", "2026-12-04"]},
        "windows": {"under_test": under, "reference": ref},
        "compare": [], "reproduction": rec, "verdict": ver,
    }


def test_slice_raw_wraps_warmup_and_clips_end():
    raw = pd.DataFrame({"date": pd.to_datetime(
        ["2024-01-02", "2024-02-01", "2024-07-02", "2025-06-30", "2025-07-01", "2025-09-01"]),
        "code": ["a"] * 6, "close": [1.0] * 6})
    out = si.slice_raw(raw, "2024-07-01", "2025-06-30")
    lo = pd.Timestamp("2024-01-03")       # 180 天预热起点：2024-01-02 之外
    assert out["date"].min() >= lo
    assert out["date"].max() <= pd.Timestamp("2025-06-30")
    assert (out["date"] == pd.Timestamp("2025-07-01")).sum() == 0   # 窗口右端外的一天不进来
    assert len(out) == 3                    # 预热 1 天 + 窗口内 2 天


def test_slice_raw_no_warmup_keeps_window_only():
    raw = pd.DataFrame({"date": pd.to_datetime(["2024-06-01", "2024-07-05"]),
                        "code": ["a", "a"], "close": [1.0, 2.0]})
    out = si.slice_raw(raw, "2024-07-01", "2025-06-30", warmup_days=0)
    assert len(out) == 1


def test_evaluate_decaying_frame_gives_monotone_rho_and_half_life():
    frame = _decaying_frame()
    out = si.evaluate(frame, top_n=10, step=10, upto=10)
    rho = {h: out["profile"][str(h)]["rho"] for h in (1, 5, 10, 20)}
    assert rho[1] > rho[5] > rho[10]
    assert out["half_life"]["half_life_days"] is not None
    assert 1.0 <= out["half_life"]["half_life_days"] <= 10.0
    assert out["n_dates"] == frame.shape[0] and out["n_codes"] == frame.shape[1]
    assert out["turnover"]["n_rebalances"] >= 2


def test_check_reproduction_exact_pass_and_tolerance_fail():
    ref_payload = {"profile": _profile(0.82, 0.33, -0.03, -0.15, 0.55, 0.23, 0.08, 0.05, n=300),
                   "half_life": {"grid": {}, "half_life_days": 3.6}}
    computed = {"profile": _profile(0.82, 0.33, -0.03, -0.15, 0.55, 0.23, 0.08, 0.05, n=300),
                "half_life": {"grid": {}, "half_life_days": 3.6},
                "turnover": _window()["turnover"]}
    ok = si.check_reproduction(computed, ref_payload, tol=1e-3)
    assert ok["ok"] is True and ok["max_abs_diff"] == 0.0

    bad = {**computed, "profile": _profile(0.82, 0.33, -0.03, -0.15, 0.55, 0.23, 0.08, 0.053, n=300)}
    out = si.check_reproduction(bad, ref_payload, tol=1e-3)
    assert out["ok"] is False
    assert out["max_abs_diff"] == pytest.approx(0.003, abs=1e-6)
    failed = [r["metric"] for r in out["rows"] if not r["ok"]]
    assert failed == ["retention_mean_h20", "retention_median_h20"]


def test_check_reproduction_requires_identical_pair_counts():
    ref_payload = {"profile": _profile(0.82, 0.33, -0.03, -0.15, 0.53, 0.22, 0.08, 0.06, n=348),
                   "half_life": {"grid": {}, "half_life_days": 3.6}}
    computed = {"profile": _profile(0.82, 0.33, -0.03, -0.15, 0.53, 0.22, 0.08, 0.06, n=241),
                "half_life": {"grid": {}, "half_life_days": 3.6},
                "turnover": _window()["turnover"]}
    out = si.check_reproduction(computed, ref_payload)
    assert out["ok"] is False
    assert {r["metric"] for r in out["rows"] if not r["ok"]} == {
        "pair_n_h1", "pair_n_h5", "pair_n_h10", "pair_n_h20"}


def test_verdict_agreement_when_both_windows_structural():
    under = _window(hl=3.44)
    ref = _window(hl=3.6, n_codes=300, window=("2025-07-01", "2026-12-04"))
    ver = si.verdict(under, ref)
    assert ver["agreement"] is True and ver["failed_checks"] == []
    assert ver["half_life_gap"] == pytest.approx(0.16, abs=1e-9)
    assert ver["half_life_ratio"] == pytest.approx(0.956, abs=1e-3)
    assert ver["promotion_allowed"] is False


def test_verdict_disagreement_never_promotes_and_names_failed_checks():
    # 被测窗里排名记忆很长：半衰期 12 日、10 日 ρ 仍 +0.30、20 日留存 40%
    under = _window(rho10=0.30, rho20=0.22, ret20=0.40, hl=12.0)
    ref = _window(hl=3.6, window=("2025-07-01", "2026-12-04"))
    ver = si.verdict(under, ref)
    assert ver["agreement"] is False
    assert set(ver["failed_checks"]) == {
        "half_life_in_band", "no_info_by_10d", "retention_below_random_at_20d"}
    assert ver["promotion_allowed"] is False


def test_verdict_non_monotone_rho_counts_as_disagreement():
    under = _window(rho1=0.5, rho5=0.7)
    ver = si.verdict(under, _window())
    assert ver["under_test"]["monotone_decay"] is False
    assert "monotone_decay" in ver["failed_checks"]


def test_per_cycle_normalizes_rebalance_count():
    assert si._per_cycle({"turn_sum": 20.93, "n_rebalances": 12}) == pytest.approx(
        (20.93 - 1.0) / 11, abs=1e-3)
    assert si._per_cycle({"turn_sum": 31.27, "n_rebalances": 17}) == pytest.approx(
        (31.27 - 1.0) / 16, abs=1e-3)
    assert si._per_cycle({"turn_sum": 1.0, "n_rebalances": 1}) is None
    assert si._per_cycle({"turn_sum": None, "n_rebalances": 3}) is None


def test_render_shows_both_windows_tolerance_and_no_return_claims():
    under = _window(hl=3.44)
    ref = _window(hl=3.6, n_codes=300, window=("2025-07-01", "2026-12-04"))
    ver = si.verdict(under, ref)
    rec = si.check_reproduction(under, {"profile": under["profile"],
                                       "half_life": under["half_life"]})
    text = si.render(_payload(under, ref, rec, ver))
    assert "2024-07-01" in text and "2025-07-01" in text
    assert "守门 1" in text and "容差 0.001" in text
    assert "两窗一致：True" in text
    assert "promotion_allowed = false" in text
    assert "被测窗不是 OOS" in text
    assert "不含收益" in text
    assert not any(word in text for word in ("年化", "夏普", "超额收益"))


def test_render_disagreement_says_do_not_extrapolate():
    under = _window(rho10=0.30, rho20=0.22, ret20=0.40, hl=12.0)
    ref = _window(hl=3.6, window=("2025-07-01", "2026-12-04"))
    ver = si.verdict(under, ref)
    rec = si.check_reproduction(under, {"profile": under["profile"],
                                       "half_life": under["half_life"]})
    text = si.render(_payload(under, ref, rec, ver))
    assert "两窗不一致，不外推" in text
    assert "单窗结论" in text
