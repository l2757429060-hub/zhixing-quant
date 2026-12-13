"""tests/test_quarter_phase_bootstrap.py — 三相位两两差的配对 bootstrap（q-348）

只测纯函数与报告口径，不跑回测（回测是 6 次 nav，单测里太贵）：
1. 配对差必须逐月对齐、长度不一致要抛错（不许静默截断）；
2. CI 跨 0 的判读与报告首行同源；
3. 固定种子可复现、n_boot 至少 2000（工单要求）。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qp = _load("quarter_phase_bootstrap_under_test", "research/quarter_phase_bootstrap.py")


def _pairs(vals, prefix="2025-01"):
    return [(f"{prefix}-{i:02d}", float(v)) for i, v in enumerate(vals, 1)]


def test_diff_annual_is_paired_monthly_mean_difference_annualized():
    a = _pairs([0.01, 0.02, 0.03])
    b = _pairs([0.00, 0.01, 0.02])
    row = qp.diff_row(a, b, 16.0, n_boot=200, block=1)
    assert row["boot"]["diff_annual"] == pytest.approx(0.01 * 12)
    assert row["stats"]["mean_monthly_diff"] == pytest.approx(0.01)


def test_alignment_is_strict_not_truncating():
    a = _pairs([0.01, 0.02], "2025-01")
    b = _pairs([0.01], "2025-02")
    with pytest.raises(ValueError):
        qp.diff_row(a, b, 16.0)


def test_fixed_seed_is_reproducible():
    a = _pairs([0.05, -0.02, 0.03, 0.01, -0.01, 0.04, 0.02, -0.03])
    b = _pairs([0.01, 0.00, -0.01, 0.02, 0.01, 0.00, 0.01, -0.02])
    r1 = qp.diff_row(a, b, 16.0, n_boot=200, seed=7)
    r2 = qp.diff_row(a, b, 16.0, n_boot=200, seed=7)
    assert (r1["boot"]["ci_low"], r1["boot"]["ci_high"]) == (r2["boot"]["ci_low"], r2["boot"]["ci_high"])


def test_default_resample_count_meets_work_order_floor():
    assert qp.N_BOOT >= 2000
    a = _pairs([0.01] * 17)
    b = _pairs([0.00] * 17)
    row = qp.diff_row(a, b, 16.0)
    assert row["boot"]["n_boot"] == qp.N_BOOT


def test_zero_variance_diff_has_degenerate_interval_and_never_crosses_zero():
    """逐期差恒定 → 重采样差值恒定，区间宽度 0；但 t 必须是 0 而不是除零炸掉。"""
    a = _pairs([0.02] * 6)
    b = _pairs([0.00] * 6)
    row = qp.diff_row(a, b, 16.0, n_boot=200, block=1)
    assert row["boot"]["ci_low"] == pytest.approx(row["boot"]["ci_high"])
    assert row["crosses_zero"] is False
    assert row["stats"]["t_stat"] == 0.0


def test_noisy_diff_crosses_zero_and_first_line_says_indistinguishable():
    a = _pairs([0.03, -0.02, 0.01, 0.00, 0.02, -0.03, 0.01, 0.00])
    b = _pairs([0.00, 0.01, -0.01, 0.01, -0.02, 0.02, 0.00, -0.01])
    row = qp.diff_row(a, b, 16.0, n_boot=1000, seed=11)
    assert qp.indistinguishable([row]) is True
    assert "不可区分" in qp.first_line([row])


def test_first_line_flags_distinguishable_only_when_no_ci_crosses_zero():
    a = _pairs([0.05] * 8)
    b = _pairs([0.00] * 8)
    row = qp.diff_row(a, b, 16.0, n_boot=200, block=1)
    assert row["crosses_zero"] is False
    assert "可区分" in qp.first_line([row])
    assert "不可区分" not in qp.first_line([row])


def test_render_puts_verdict_on_top_and_marks_sample_in():
    a = _pairs([0.03, -0.02, 0.01, 0.00])
    b = _pairs([0.00, 0.01, -0.01, 0.01])
    pairs = [qp.diff_row(a, b, 16.0, n_boot=200, seed=3)]
    pairs[0].update({"a": -1, "b": 0})
    payload = {
        "meta": {"run_at": "2026-12-07T08:00:00+08:00", "window": ["2025-07-01", "2026-12-04"],
                 "top_n": 30, "n_codes": 300, "n_boot": 200, "block": 3, "seed": 3,
                 "costs_bp": [16.0, 13.615], "promotion_allowed": False},
        "control": {"alpha_got": 0.0573, "alpha_expected": 0.0573, "turnover_got": 10.4273,
                    "turnover_expected": 10.4270, "ok": True},
        "phases": [], "pairs": pairs,
    }
    text = qp.render(payload)
    head_lines = text.splitlines()[:6]
    assert head_lines[0].startswith("# ")
    assert any("相位差不可区分" in ln or "相位差可区分" in ln for ln in head_lines)
    assert "样本内、非前瞻" in text and "promotion_allowed=false" in text


def test_render_aborts_when_control_fails():
    payload = {"meta": {"run_at": "x", "window": ["a", "b"], "top_n": 30, "n_codes": 300,
                        "n_boot": 200, "block": 3, "seed": 1, "costs_bp": [16.0],
                        "promotion_allowed": False},
               "control": {"alpha_got": 0.0, "alpha_expected": 0.0573, "turnover_got": 1.0,
                           "turnover_expected": 10.427, "ok": False},
               "phases": [], "pairs": []}
    text = qp.render(payload)
    assert "对照组未通过" in text
    assert "两两配对差" not in text
