"""`research/pool_size_attrib.py` 的守门测试：拆解的恒等式、调仓日历、锚点纪律与结论措辞。

只测纯逻辑与口径，不跑真实回测（真实跑由报告本身留证）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from research import pool_size_attrib as ps  # noqa: E402


def _dates(months: int = 4) -> list[pd.Timestamp]:
    """每月 4 个交易日的合成日历，跨年一次，用来验月度切分。"""
    out: list[pd.Timestamp] = []
    y, m = 2025, 11
    for _ in range(months):
        out += [pd.Timestamp(year=y, month=m, day=d) for d in (3, 10, 17, 24)]
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def test_rebalance_dates_one_per_month_and_first_day_is_first_trading_day():
    dates = _dates(4)
    reb = ps._rebalance_dates(dates)
    assert reb == [pd.Timestamp("2025-11-03"), pd.Timestamp("2025-12-03"),
                   pd.Timestamp("2026-01-03"), pd.Timestamp("2026-02-03")]


def test_month_end_picks_last_trading_day_of_each_month():
    dates = _dates(3)
    me = ps._month_end(dates)
    assert me == [pd.Timestamp("2025-11-24"), pd.Timestamp("2025-12-24"),
                  pd.Timestamp("2026-01-24")]


def test_new_share_is_the_arithmetic_of_500_minus_300():
    # 500 只池 = 300 只旧池 + 200 只新名字，基准等权 → 新名字权重 200/500
    assert ps.NEW_SHARE == pytest.approx(0.4)
    assert 200 / 500 == pytest.approx(ps.NEW_SHARE)


def _fake_attr(a_annual: float, b_annual: float, t_a: float, t_b: float,
               engine_annual: float) -> dict:
    def stat(v: float, t: float) -> dict:
        return {"n_months": 18, "mean_monthly": v / 12.0, "alpha_annual": v,
                "t_stat": t, "std_monthly": 0.01}
    return {
        "months": 18, "window": ["2025-07-01", "2026-12-04"],
        "n_small": 300, "n_big": 500, "n_new": 200, "top_n": 30,
        "mean_entry_per_month": 11.6, "mean_exit_per_month": 11.6,
        "mean_common_per_month": 18.4, "positions_entry": 0.386,
        "components": {"a_new": stat(a_annual, t_a), "b_old": stat(b_annual, t_b),
                       "stub": stat(-0.0153, -1.02), "cost": stat(-0.0011, -3.60)},
        "arith_annual": a_annual + b_annual - 0.0153 - 0.0011,
        "engine_delta": {"n_months": 18, "alpha_annual": engine_annual, "t_stat": 0.89},
        "residual_annual": engine_annual - (a_annual + b_annual - 0.0153 - 0.0011),
        "small": {"turnover": 33.4192, "alpha_annual": 0.032696},
        "big": {"turnover": 34.4467, "alpha_annual": 0.091896},
    }


def _fake_anchor(ok: bool = True, delta: float = 0.0592) -> dict:
    return {"small_got": 0.032696, "small_expected": 0.032696, "small_diff": 0.0,
            "big_got": 0.091896, "big_expected": 0.091896, "big_diff": 0.0,
            "delta_got": delta, "delta_expected": 0.0592, "delta_diff": 0.0, "ok": ok}


def test_conclusions_same_magnitude_does_not_claim_new_names_carry_alpha():
    attr = _fake_attr(0.0442, 0.0390, 0.87, 0.82, 0.0592)
    lines = ps.conclusions(attr, _fake_anchor())
    text = "\n".join(lines)
    assert "同一量级" in text
    assert "不是新名字自带 alpha" in text
    assert "promotion_allowed=false" in text
    # 两个主项的 t 都不显著，结论里不许出现「更好」这种肯定句
    assert "500 只池更好" in text and "未显著" in text


def test_conclusions_flag_anchor_failure():
    attr = _fake_attr(0.0442, 0.0390, 0.87, 0.82, 0.0592)
    text = "\n".join(ps.conclusions(attr, _fake_anchor(ok=False)))
    assert "不通过" in text


def test_anchor_check_accepts_identical_numbers(tmp_path, monkeypatch):
    payload = {"cells": [
        {"pool": 300, "scale": "raw", "alpha_annual_16bp": 0.032696},
        {"pool": 500, "scale": "raw", "alpha_annual_16bp": 0.091896},
    ]}
    md = tmp_path / "score_pool_size_2026.md"
    md.write_text("# stub\n", encoding="utf-8")
    md.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(ps, "POOL_MD", md)
    attr = _fake_attr(0.0442, 0.0390, 0.87, 0.82, 0.0592)
    got = ps.anchor_check(attr)
    assert got["ok"] is True
    assert got["delta_diff"] == pytest.approx(0.0, abs=1e-12)


def test_anchor_check_rejects_drift(tmp_path, monkeypatch):
    payload = {"cells": [
        {"pool": 300, "scale": "raw", "alpha_annual_16bp": 0.010000},
        {"pool": 500, "scale": "raw", "alpha_annual_16bp": 0.091896},
    ]}
    md = tmp_path / "score_pool_size_2026.md"
    md.write_text("# stub\n", encoding="utf-8")
    md.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(ps, "POOL_MD", md)
    attr = _fake_attr(0.0442, 0.0390, 0.87, 0.82, 0.0592)
    got = ps.anchor_check(attr)
    assert got["ok"] is False
