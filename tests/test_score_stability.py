"""scripts/score_stability.py 的单测：留存率、秩相关、半衰期、月度换手对账。

全部用合成面板驱动，不读真实行情、不联网、不依赖 oos_ledger。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts import score_stability as ss


def _frame(values: list[list[float]], codes: list[str] | None = None) -> pd.DataFrame:
    """直接造 date × code 的合成分宽表（score_frame 的输出形态）。"""
    codes = codes or [f"c{i:02d}" for i in range(len(values[0]))]
    dates = pd.bdate_range("2025-07-01", periods=len(values))
    return pd.DataFrame(values, index=dates, columns=codes, dtype=float)


def _rotating(n_days: int = 7, step: int = 3, n_codes: int = 12) -> pd.DataFrame:
    """每 step 天只替换 1 只票的前 3 名：用来验证换手计数公式。"""
    rows = []
    for i in range(n_days):
        block = i // step
        vals = [float(i % 5) for _ in range(n_codes)]  # 其余票分数低且不参与前 3
        vals[block] = 100.0                            # 本块新票
        vals[-1], vals[-2] = 50.0, 40.0                # 两只常驻票
        rows.append(vals)
    return _frame(rows)


def test_score_frame_keeps_finite_and_last_duplicate():
    panel = pd.DataFrame({
        "date": ["2025-07-01", "2025-07-01", "2025-07-02"],
        "code": ["a", "a", "a"],
        "factor": [1.0, 2.0, np.nan],
    })
    frame = ss.score_frame(panel)
    assert frame.shape[1] == 1                     # 单只票
    assert frame.iloc[0, 0] == pytest.approx(2.0)  # 同日重复取最后一个
    assert all(np.isfinite(v) for v in frame.iloc[:, 0])  # NaN 行被丢掉


def test_retention_identical_and_fully_rotated():
    same = _frame([[9.0, 8.0, 7.0, 6.0]] * 5)
    assert ss.retention_at(same, 1, top_n=2)["mean"] == pytest.approx(1.0)
    rot = _frame([[9.0, 8.0, 1.0, 0.0], [1.0, 0.0, 9.0, 8.0]] * 3)
    assert ss.retention_at(rot, 1, top_n=2)["mean"] == pytest.approx(0.0)
    assert ss.retention_at(rot, 1, top_n=2)["min"] == pytest.approx(0.0)


def test_retention_window_too_short_returns_empty():
    frame = _frame([[9.0, 8.0, 7.0]])
    for h in (1, 5, 20):
        out = ss.retention_at(frame, h, top_n=2)
        assert out["n"] == 0 and out["mean"] is None
    assert ss.spearman_at(frame, 1)["mean"] is None
    assert ss.half_life({1: 0.9}) is None


def test_spearman_perfect_and_reversed():
    base = [5.0, 4.0, 3.0, 2.0, 1.0]
    same = _frame([base, base])
    assert ss.spearman_at(same, 1, min_cross=3)["mean"] == pytest.approx(1.0)
    rev = _frame([base, [-v for v in base]])
    assert ss.spearman_at(rev, 1, min_cross=3)["mean"] == pytest.approx(-1.0)


def test_spearman_uses_common_names_and_min_cross():
    a = [5.0, 4.0, 3.0, 2.0, 1.0]
    b = [5.0, 4.0, np.nan, np.nan, 1.0]
    frame = _frame([a, b])
    # 共同可比只有 3 只：min_cross=4 时不计入，=2 时计入且完全同序
    assert ss.spearman_at(frame, 1, min_cross=4)["n"] == 0
    out = ss.spearman_at(frame, 1, min_cross=2)
    assert out["n"] == 1 and out["mean"] == pytest.approx(1.0)


def test_half_life_interpolates_and_handles_edges():
    # 0.8@1 → 0.6@2 → 0.4@4：0.5 落在 (2,4)，插值 2 + 0.1/0.2*2 = 3.0
    assert ss.half_life({1: 0.8, 2: 0.6, 4: 0.4}) == pytest.approx(3.0)
    assert ss.half_life({1: 0.45, 2: 0.3}) == pytest.approx(1.0)   # 起点已低于 0.5
    assert ss.half_life({1: 0.9, 2: 0.7, 4: 0.55}) is None         # 从未跌破 0.5
    assert ss.half_life({}) is None


def test_monthly_turnover_matches_count_formula():
    frame = _rotating(n_days=7, step=3)
    out = ss.monthly_turnover(frame, step=3, top_n=3)
    # 3 次调仓：首期 1.0，之后两次各换 1 票 → 2*(1/3)
    assert out["n_rebalances"] == 3
    assert out["turn_sum"] == pytest.approx(1.0 + 2 * (1 / 3) * 2, abs=1e-3)
    assert out["replaced"] == [1, 1]
    assert out["replaced_min"] == out["replaced_max"] == 1


def test_monthly_turnover_short_window_and_profile_fields():
    out = ss.monthly_turnover(_frame([[1.0, 0.0]]), step=21, top_n=2)
    assert out["n_rebalances"] == 0 and out["turn_sum"] is None
    prof = ss.profile(_frame([[9.0, 8.0, 7.0, 6.0]] * 6), horizons=(1, 5), top_n=2)
    assert prof["1"]["replaced_mean"] == pytest.approx(0.0)
    assert prof["5"]["replaced_min"] == pytest.approx(0.0)   # 每期最小换手=0（名单不变）


def test_reconcile_band():
    assert ss.reconcile(31.27)["ok"] is True          # -6.4%，带内
    assert ss.reconcile(33.42)["ok"] is True          # 正中心
    assert ss.reconcile(40.0)["ok"] is False          # +19.7%，带外
    assert ss.reconcile(None)["ok"] is False


def test_render_states_reconciliation_and_no_return_claim():
    frame = _rotating(n_days=40, step=21, n_codes=60)
    prof = ss.profile(frame, horizons=(1, 5, 10, 20), top_n=3)
    turn = ss.monthly_turnover(frame, step=21, top_n=3)
    payload = {
        "meta": {"run_at": "2026-12-06T19:34:00+08:00", "window": ["2025-07-01", "2026-12-04"],
                 "n_dates": 40, "n_codes": 60, "n_factors": 8, "top_n": 3, "step": 21},
        "profile": prof,
        "half_life": {"grid": {1: 0.8, 2: 0.4}, "half_life_days": 1.5},
        "turnover": turn,
        "reconcile": ss.reconcile(turn["turn_sum"]),
    }
    text = ss.render(payload)
    assert "排名半衰期" in text
    assert "对账带" in text
    assert "不含收益" in text
    assert "随机重合基线" in text
    assert not any(word in text for word in ("年化", "夏普", "超额收益"))
