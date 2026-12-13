"""tests/test_alpha_significance_boot.py — q-434：分年份 bootstrap 的可核对性。

钉五件事：① 年化/所需月数公式与 `alpha_power` 同口径；② 三种重抽都给得出
概率与区间，且同 seed 可复现；③ 整年成块只使用原样本里的年份；④ 落盘 json
的 P(>0) 能用同一份 60 个月序列逐位重算；⑤ 与 q-411 逐年超额的加总对得上。
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "alpha_sig_boot_under_test", ROOT / "research" / "alpha_significance_boot.py")
asb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(asb)

REPORT_JSON = ROOT / "reports" / "alpha_significance_boot_2026.json"
REPORT_MD = ROOT / "reports" / "alpha_significance_boot_2026.md"


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 公式
def test_annualize_is_month_times_twelve():
    assert asb.annualize(0.0064) == pytest.approx(0.0768, rel=1e-12)


def test_months_for_t_inverts_to_t_crit():
    mean, sd = 0.0064, 0.0290
    n = asb.months_for_t(mean, sd)
    t = mean / (sd / math.sqrt(n))
    assert t == pytest.approx(asb.T_CRIT, rel=1e-12)


def test_months_for_power_matches_alpha_power():
    # alpha_power_2026 落盘：mean 0.002725、std 0.036339 → required_months 1396
    from scripts import alpha_power as ap
    mine = asb.months_for_power(0.002725, 0.036339)
    assert ap.required_months(0.002725, 0.036339) == 1396
    assert mine == pytest.approx(1396, abs=1.0)
    assert asb.months_for_power(0.002725, 0.036339) > asb.months_for_t(0.002725, 0.036339)


def test_required_months_undefined_for_non_positive_mean():
    assert asb.months_for_t(-0.01, 0.03) is None
    assert asb.months_for_t(0.01, 0.0) is None
    assert asb.months_for_power(None, 0.03) is None


# ---------------------------------------------------------------- 纯函数
def test_by_year_splits_and_sorts():
    rows = [{"year": 2023, "excess": 0.02}, {"year": 2022, "excess": -0.01},
            {"year": 2023, "excess": 0.03}]
    groups = asb.by_year(rows)
    assert list(groups) == [2022, 2023]
    assert groups[2023] == sorted([0.02, 0.03])


def test_boot_iid_constant_series_is_always_positive():
    vals = np.full(12, 0.01)
    r = asb.boot_iid(vals, n_boot=200, seed=1)
    assert r["p_positive"] == 1.0
    assert r["ci_low"] == pytest.approx(0.12, rel=1e-9)
    assert r["mean_annual"] == pytest.approx(0.12, rel=1e-9)


def test_boot_iid_symmetric_series_is_about_half():
    vals = np.array([0.02, -0.02] * 30)
    r = asb.boot_iid(vals, n_boot=4000, seed=7)
    assert 0.35 <= r["p_positive"] <= 0.65
    assert r["ci_low"] < 0 < r["ci_high"]


def test_boot_iid_is_reproducible_and_ci_ordered():
    vals = np.array([0.01, -0.02, 0.03, 0.0, -0.01, 0.02] * 10)
    a = asb.boot_iid(vals, n_boot=500, seed=99)
    b = asb.boot_iid(vals, n_boot=500, seed=99)
    assert a["p_positive"] == b["p_positive"]
    assert a["mean_annual"] == b["mean_annual"]
    assert a["ci_low"] < a["median_annual"] < a["ci_high"]


def test_boot_year_block_uses_only_original_years():
    groups = {2022: [0.01] * 12, 2023: [-0.02] * 12, 2024: [0.03] * 12}
    a = asb.boot_year_block(groups, (2022, 2023, 2024), n_boot=300, seed=5)
    b = asb.boot_year_block(groups, (2022, 2023, 2024), n_boot=300, seed=5)
    assert a["mean_annual"] == b["mean_annual"] and a["p_positive"] == b["p_positive"]
    assert 0.0 <= a["p_positive"] <= 1.0
    assert set(a["years"]) == {2022, 2023, 2024}
    # 只抽一年时，读数必须是三个年值之一（×12 年化），不会造出新数值
    c = asb.boot_year_block(groups, (2022, 2023, 2024), n_boot=50, seed=5, n_years=1)
    assert set(round(v, 6) for v in c["annuals"]) <= {0.12, -0.24, 0.36}


def test_dropping_bad_year_raises_positive_probability():
    groups = {2022: [0.01] * 12, 2023: [-0.02] * 12, 2024: [0.03] * 12}
    full = asb.boot_year_block(groups, (2022, 2023, 2024), n_boot=400, seed=11)
    excl = asb.boot_year_block(groups, (2022, 2024), n_boot=400, seed=11)
    assert excl["p_positive"] > full["p_positive"]


def test_horizon_table_is_monotone_in_years():
    rows = asb.horizon_table(0.0064, 0.0290)
    ts = [r["t_expected"] for r in rows]
    assert ts == sorted(ts)
    assert ts[0] < 1.96 < ts[-1]


def test_horizon_p_iid_rises_with_horizon():
    # 对称两点分布：均值 +0.64%/月、标准差 ≈2.90%/月，无偏度
    vals = np.array([0.0354] * 30 + [-0.0226] * 30)
    rows = asb.horizon_p_iid(vals, horizons=(1, 5), n_boot=600, seed=3)
    assert rows[0]["n_months"] == 12 and rows[1]["n_months"] == 60
    assert rows[1]["p_positive"] >= rows[0]["p_positive"]


# ---------------------------------------------------------------- 落盘产物
def test_payload_gate_reproduces_q411(payload):
    g = payload["gate"]
    assert g["ok"] is True and all(v for k, v in g["checks"].items() if k != "ok")
    assert g["got"]["alpha_16"] == pytest.approx(0.076921, abs=1e-6)
    assert g["got"]["t_16"] == pytest.approx(1.712, abs=5e-3)
    assert g["got"]["n_months"] == 60
    assert payload["meta"]["promotion_allowed"] is False


def test_payload_series_has_sixty_months(payload):
    rows = payload["series"]
    assert len(rows) == 60
    assert rows[0]["month"] == "2022-01"
    assert rows[-1]["month"] == "2026-12"
    assert all(isinstance(r["excess"], float) for r in rows)


def test_payload_p_positive_recomputes_from_series(payload):
    vals = np.array([r["excess"] for r in payload["series"]])
    b = payload["bootstrap"]["month_iid"]
    again = asb.boot_iid(vals, n_boot=b["n_boot"], seed=b["seed"])
    assert again["p_positive"] == pytest.approx(b["p_positive"], abs=1e-12)
    assert again["ci_low"] == pytest.approx(b["ci_low"], abs=1e-12)
    assert again["need_months_median"] == pytest.approx(b["need_months_median"], rel=1e-9)


def test_payload_three_schemes_and_sensitivity(payload):
    b = payload["bootstrap"]
    for key in ("month_iid", "year_block", "year_mean", "year_block_excl2024"):
        assert 0.0 <= b[key]["p_positive"] <= 1.0
        assert b[key]["ci_low"] < b[key]["ci_high"]
    # 剔掉最强的一年，整年口径的正概率必须下降
    assert b["year_block_excl2024"]["p_positive"] < b["year_block"]["p_positive"]
    assert b["year_block"]["years"] == [2022, 2023, 2024, 2025, 2026]


def test_payload_sample_length_two_criteria(payload):
    sl = payload["sample_length"]
    assert sl["months_for_t"] == pytest.approx(78.7, rel=0.02)
    assert sl["months_for_power"] > sl["months_for_t"]
    assert sl["years_for_t"] == pytest.approx(sl["months_for_t"] / 12, rel=1e-12)


def test_payload_reconcile_sums_match_q411(payload):
    rec = payload["reconcile"]
    q411 = json.loads((ROOT / "reports" / "yearly_stability_2026.json").read_text(encoding="utf-8"))
    expected = sum(r["excess_pp"] for r in q411["years"])
    assert rec["q411_sum_pp"] == pytest.approx(expected, abs=1e-6)
    month_sum = sum(r["monthly_sum_pp"] for r in rec["rows"] if r["monthly_sum_pp"] is not None)
    assert rec["monthly_sum_pp"] == pytest.approx(month_sum, abs=1e-6)
    # 2021 只有 12 月一个月、没有上月基准 → 月数为 0，但 q-411 的 1.46pp 要在总和里
    row2021 = next(r for r in rec["rows"] if r["year"] == 2021)
    assert row2021["n_months"] == 0 and row2021["monthly_sum_pp"] is None
    assert row2021["q411_excess_pp"] == pytest.approx(1.458, abs=1e-3)


def test_markdown_carries_required_sections(payload):
    md = REPORT_MD.read_text(encoding="utf-8")
    assert "分年份" in md and "95% 区间" in md
    assert "P(年化>0)" in md and "t>1.96" in md
    assert "与 q-411 逐年超额对账" in md
    for y in (2021, 2022, 2023, 2024, 2025, 2026):
        assert f"| {y} |" in md
    assert "promotion_allowed=false" in md
    assert payload["verdict"]["code"] in {"robust_positive", "weak_positive",
                                          "year_dependent", "uncertain"}
