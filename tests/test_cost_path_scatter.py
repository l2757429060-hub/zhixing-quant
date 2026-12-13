"""tests/test_cost_path_scatter.py — 逐期 (换手, 净超额) 散点与去极值的方法学（q-247）。

守六件事：

1. 逐日 turns 必须按自然月落账；日期与换手不等长要抛错，不能截断对齐；
2. 季度/月度逐月超额必须逐月配对，缺一边要抛错；季度非调仓月换手如实为 0；
3. 去极值是「按 |统计量| 最大取 n 期」，绝对值相同按月份升序，结果可复现；
4. 去极值不能整窗删空（分段复核需要每窗至少 1 期）；
5. 16bp 对账容差 1e-6：缺月、超差都要判 FAIL，不许静默通过；
6. 对账不过时结论必须写「作废」，不许拿未对账的数字下判断。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import cost_path_scatter as cps  # noqa: E402


def _rows():
    """两窗各 3 期，季度净超额与月度净超额人工给定。"""
    months = ["2024-08", "2024-09", "2024-10", "2025-08", "2025-09", "2025-10"]
    windows = ["independent"] * 3 + ["reference"] * 3
    q = [0.02, -0.01, 0.03, 0.05, -0.03, 0.01]
    m = [0.00, 0.01, -0.02, 0.00, 0.01, -0.01]
    return [{"month": mo, "window": w, "q_turn": 0.0 if i % 3 else 1.5,
             "m_turn": 2.0, "q_net": qq, "m_net": mm, "diff": qq - mm}
            for i, (mo, w, qq, mm) in enumerate(zip(months, windows, q, m))]


# ── 逐期换手 ────────────────────────────────────────────────────────────────


def test_monthly_turnover_sums_by_calendar_month():
    dates = [pd.Timestamp("2024-08-01"), pd.Timestamp("2024-08-02"),
             pd.Timestamp("2024-09-02"), pd.Timestamp("2024-09-30")]
    turns = [0.5, 0.25, 1.0, 0.0]
    got = cps.monthly_turnover(dates, turns)
    assert got == {"2024-08": 0.75, "2024-09": 1.0}
    assert sum(got.values()) == pytest.approx(sum(turns))


def test_monthly_turnover_rejects_length_mismatch():
    with pytest.raises(ValueError):
        cps.monthly_turnover([pd.Timestamp("2024-08-01")], [0.5, 0.5])


def test_month_label_zero_pads():
    assert cps.month_label(pd.Timestamp("2024-09-30")) == "2024-09"


# ── 散点行 ──────────────────────────────────────────────────────────────────


def test_assemble_rows_pairs_by_month_and_defaults_zero_turn():
    q = [("2024-08", 0.01), ("2024-09", 0.02)]
    m = [("2024-08", 0.00), ("2024-09", 0.01)]
    rows = cps.assemble_rows(q, m, {"2024-08": 1.0}, {"2024-08": 2.0, "2024-09": 2.0}, "w")
    assert len(rows) == 2
    assert rows[0]["diff"] == pytest.approx(0.01)
    assert rows[0]["q_turn"] == 1.0 and rows[0]["m_turn"] == 2.0
    assert rows[1]["q_turn"] == 0.0          # 季度非调仓月如实为 0
    assert rows[1]["m_turn"] == 2.0


def test_assemble_rows_rejects_unpaired_month():
    with pytest.raises(ValueError):
        cps.assemble_rows([("2024-08", 0.01)], [("2024-09", 0.02)], {}, {}, "w")


def test_pooled_rows_sorts_and_rejects_duplicate():
    rows = cps.pooled_rows({"reference": [{"month": "2025-08"}],
                            "independent": [{"month": "2024-10"}, {"month": "2024-08"}]})
    assert [r["month"] for r in rows] == ["2024-08", "2024-10", "2025-08"]
    with pytest.raises(ValueError):
        cps.pooled_rows({"independent": [{"month": "2024-08"}],
                         "reference": [{"month": "2024-08"}]})


def test_diff_annual_is_equal_weight_month_mean():
    rows = _rows()
    expected = sum(r["diff"] for r in rows) / len(rows) * 12.0
    assert cps.diff_annual(rows) == pytest.approx(expected, abs=1e-12)


# ── 去极值 ──────────────────────────────────────────────────────────────────


def test_top_abs_months_orders_by_abs_then_month():
    rows = _rows()
    got = cps.top_abs_months(rows, "diff", 2)
    assert got == ["2024-10", "2025-08"]      # 两期同为 |0.05|，按月份升序
    tied = [{"month": "2024-09", "diff": 0.02}, {"month": "2024-08", "diff": -0.02}]
    assert cps.top_abs_months(tied, "diff", 1) == ["2024-08"]


def test_drop_months_keeps_order():
    rows = cps.drop_months(_rows(), ["2024-09", "2025-10"])
    assert [r["month"] for r in rows] == ["2024-08", "2024-10", "2025-08", "2025-09"]


def test_segment_lengths_counts_per_window_and_rejects_empty():
    assert cps.segment_lengths_of(_rows()) == [3, 3]
    only_ref = [r for r in _rows() if r["window"] == "reference"]
    with pytest.raises(ValueError):
        cps.segment_lengths_of(only_ref)


# ── bootstrap ────────────────────────────────────────────────────────────


def test_boot_diff_point_and_crossing_flag():
    rows = _rows()
    got = cps.boot_diff(rows, n_boot=300, block=3, seed=20261207)
    assert got["n_obs"] == 6
    assert got["diff_annual"] == pytest.approx(cps.diff_annual(rows), abs=1e-12)
    assert got["crosses_zero"] == (got["ci_low"] <= 0 <= got["ci_high"])
    again = cps.boot_diff(rows, n_boot=300, block=3, seed=20261207)
    assert got["ci_low"] == again["ci_low"] and got["ci_high"] == again["ci_high"]


# ── 对账闸门 ────────────────────────────────────────────────────────────


def test_compare_detail_tolerance_and_missing():
    got = [("2024-08", 0.0123456), ("2024-09", -0.0100)]
    expected = {"2024-08": 0.0123450, "2024-09": -0.0100}
    ok = cps.compare_detail(got, expected, tol=1e-6)
    assert ok["ok"] and ok["max_abs_diff"] == pytest.approx(6e-7)
    bad = cps.compare_detail([("2024-08", 0.0)], expected, tol=1e-6)
    assert not bad["ok"] and bad["missing_months"] == ["2024-09"]


def test_compare_scalar_reports_diff():
    got = cps.compare_scalar(-0.0584, -0.0584001, tol=1e-6)
    assert got["ok"] and got["abs_diff"] == pytest.approx(1e-7, rel=0, abs=1e-12)


# ── 结论与报告 ────────────────────────────────────────────────────────────


def test_conclude_refuses_when_gate_fails():
    rows = _rows()
    bad_gate = {"ok": False, "checks": {}}
    out = cps.conclude(bad_gate, {}, {}, rows, {"ok": False})
    assert len(out) == 1 and "作废" in out[0]


def test_conclude_reports_main_trim_shrink():
    rows = _rows()
    full = {"n_obs": 6, "diff_annual": -0.0624, "ci_low": -0.208, "ci_high": 0.0742,
            "p_diff_positive": 0.20, "crosses_zero": True,
            "segmented": {"ci_low": -0.2011, "ci_high": 0.0665}}
    trims = {}
    for key, label, point in (("diff", "季度−月度差", -0.0181),
                              ("q_net", "季度净超额", -0.0637),
                              ("m_net", "月度净超额", -0.0018)):
        trims[key] = {"label": label, "dropped": ["2026-08", "2025-05", "2025-08"],
                      "n_kept": 25, "diff_annual": point, "ci_low": -0.11,
                      "ci_high": 0.065, "p_diff_positive": 0.35, "crosses_zero": True,
                      "segmented": {"ci_low": -0.0943, "ci_high": 0.0433}}
    out = cps.conclude({"ok": True}, full, trims, rows,
                       {"ok": True, "got": -0.0584, "abs_diff": 1e-7})
    text = "".join(out)
    assert "-6.24pp" in text and "收缩到 -1.81pp" in text
    assert "跨 0" in text and "不改判决" in text


def test_render_produces_required_sections():
    rows = _rows()
    full = {"n_obs": 6, "diff_annual": -0.0624, "ci_low": -0.208, "ci_high": 0.0742,
            "p_diff_positive": 0.20, "crosses_zero": True,
            "segmented": {"ci_low": -0.2011, "ci_high": 0.0665}}
    checks = {
        "independent:monthly:alpha": {"got": 0.1, "expected": 0.1, "abs_diff": 0.0, "ok": True},
        "reference:monthly:turnover": {"got": 33.4, "expected": 33.4, "abs_diff": 0.0, "ok": True},
        "pooled:quarterly_detail": {"ok": True, "max_abs_diff": 4e-7, "worst_month": "2024-11",
                                    "n_compared": 28},
    }
    trims = {k: {"label": k, "dropped": ["2026-08", "2025-05", "2025-08"], "n_kept": 25,
                 "diff_annual": -0.0181, "ci_low": -0.11, "ci_high": 0.065,
                 "p_diff_positive": 0.35, "crosses_zero": True,
                 "segmented": {"ci_low": -0.09, "ci_high": 0.04}}
             for k in ("diff", "q_net", "m_net")}
    payload = {
        "meta": {"run_at": "2026-12-07T07:00:00+08:00", "top_n": 30,
                 "n_codes": {"independent": 293, "reference": 300},
                 "windows": {"independent": ["2024-07-01", "2025-06-30"],
                             "reference": ["2025-07-01", "2026-12-04"]},
                 "n_boot": 1000, "seed": 20261207, "block": 3},
        "gate": {"ok": True, "checks": checks},
        "gate_pooled_16": {"got": -0.0584, "expected": -0.0584, "abs_diff": 1e-7, "ok": True},
        "rows": rows, "full": full, "trim": trims,
        "correlation": {"quarterly": 0.25, "monthly": 0.05},
        "conclusion": ["测试结论：跨 0，不可判。"],
    }
    text = cps.render(payload)
    for token in ("逐期散点表", "去极值重算", "对账闸门", "口径与局限", "跨 0"):
        assert token in text
