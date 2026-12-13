"""独立窗口复验的口径守门（q-120）。

不跑真实数据：只验证窗口切法、覆盖统计、调仓月落点、与 alpha_power 的对照组，
以及「两窗不一致时不许把结论写成可外推」这条文字纪律。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import quarterly_window_2024 as qw  # noqa: E402


def _raw() -> pd.DataFrame:
    """两只票：A 覆盖全年，B 只有 20 根（应被判「数据不足」）。"""
    dates = pd.bdate_range("2024-01-01", "2025-06-30")
    rows = [{"date": d, "code": "000001", "close": 10.0} for d in dates]
    rows += [{"date": d, "code": "000002", "close": 8.0} for d in dates[-20:]]
    return pd.DataFrame(rows)


def test_slice_window_keeps_warmup_but_excludes_later_dates():
    raw = _raw()
    sub = qw.slice_window(raw, "2024-07-01", "2025-06-30", warmup_days=180)
    lo = pd.Timestamp("2024-07-01") - pd.Timedelta(days=180)
    assert sub["date"].min() == pd.Timestamp("2024-01-03")  # 首个交易日 ≥ lo
    assert sub["date"].max() == pd.Timestamp("2025-06-30")
    assert pd.Timestamp(lo) <= sub["date"].min()
    # 预热段必须真的带进来（否则窗口开头的因子是空的）
    assert (sub["date"] < pd.Timestamp("2024-07-01")).any()


def test_coverage_flags_thin_codes_instead_of_padding():
    cov = qw.window_coverage(_raw(), ["000001", "000002", "999999"], "2024-07-01", "2025-06-30")
    assert cov["codes_requested"] == 3
    assert cov["codes_with_data"] == 2
    assert cov["codes_usable"] == 1
    assert cov["thin_codes"] == ["000002", "999999"]
    assert cov["bar_min"] > 0


def test_quarterly_rebalance_months_land_on_jul_oct_jan_apr():
    dates = list(pd.bdate_range("2024-07-01", "2025-06-30"))
    months = qw.rebalance_months(dates, 3)
    assert months == ["2024-07", "2024-10", "2025-01", "2025-04"]
    assert len(qw.rebalance_months(dates, 1)) == 12


def test_control_must_match_alpha_power(tmp_path, monkeypatch):
    base = {"cost": {"turnover_sum": 33.4192}, "alpha": {"alpha_annual": 0.032696}}
    path = tmp_path / "alpha_power.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    monkeypatch.setattr(qw, "ALPHA_POWER_JSON", path)

    ok_row = {"turnover_sum": 33.4192, "net_by_cost_bp": {"16": 0.032696}}
    assert qw.control_vs_alpha_power(ok_row)["ok"] is True

    bad_row = {"turnover_sum": 33.9, "net_by_cost_bp": {"16": 0.032696}}
    bad = qw.control_vs_alpha_power(bad_row)
    assert bad["ok"] is False and bad["turnover_diff"] > 0


def test_conclude_refuses_failed_control():
    out = qw.conclude([], [], {"ok": False, "turnover_got": 1.0,
                               "turnover_expected": 2.0, "alpha_diff": 1.0, "alpha_got": 0.0})
    assert "对照组未通过" in out[0]
    assert len(out) == 1


def _rows(gross_m: float, gross_q: float, net_m: float, net_q: float, t_m: float) -> list[dict]:
    return [
        {"period_months": 1, "turnover_sum": 21.0, "rebalances_per_year": 12.0,
         "alpha_gross_0bp": gross_m, "net_by_cost_bp": {"16": net_m, "26.1": net_m, "27.2": net_m},
         "t_by_cost_bp": {"16": t_m, "26.1": t_m, "27.2": t_m}, "breakeven_bp": 127.0,
         "rebalance_traded": 12, "rebalance_scheduled": 12, "n_months": 11},
        {"period_months": 3, "turnover_sum": 6.5, "rebalances_per_year": 4.0,
         "alpha_gross_0bp": gross_q, "net_by_cost_bp": {"16": net_q, "26.1": net_q, "27.2": net_q},
         "t_by_cost_bp": {"16": 0.6, "26.1": 0.6, "27.2": 0.6}, "breakeven_bp": 83.0,
         "rebalance_traded": 4, "rebalance_scheduled": 4, "n_months": 11},
    ]


def test_cross_window_reports_gross_retention_and_t_decay():
    under = _rows(0.2681, 0.0540, 0.2101, 0.0406, 3.06)
    ref = _rows(0.0676, 0.0659, 0.0107, 0.0518, 0.31)
    cr = qw.cross_window(under, ref)
    assert cr["gross_keep_quarterly"][0] == pytest.approx(0.0540 / 0.2681, rel=1e-6)
    assert cr["gross_keep_quarterly"][1] == pytest.approx(0.0659 / 0.0676, rel=1e-6)
    assert cr["t16_monthly"] == [3.06, 0.31]

    ok = {"ok": True, "turnover_got": 33.4192, "turnover_expected": 33.4192,
          "alpha_diff": 0.0, "alpha_got": 0.032696}
    text = " ".join(qw.conclude(under, ref, ok, cr))
    assert "毛超额保留率" in text
    assert "+4.06%" in text and "+5.18%" in text
    assert "样本内" in text and "不能当证据" in text
    # 不许出现实盘/盈利口径
    assert "实盘" not in text and "可盈利" not in text
