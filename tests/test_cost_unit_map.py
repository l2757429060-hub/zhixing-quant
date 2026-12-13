"""单位换算表的口径守门（q-209）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_unit_map as cum  # noqa: E402


def test_full_turn_is_twice_unit():
    assert cum.FULL_TURN == 2.0
    r = cum.Row("r", "t", "c", 16.0, 16.0, "per_unit", None, None)
    assert r.full_turn_bp == 32.0
    r2 = cum.Row("r", "t", "c", 27.2, 27.2, "legacy_double", None, None)
    assert r2.full_turn_bp == pytest.approx(54.4)


def test_legacy_label_is_flagged_not_silently_doubled():
    assert cum.classify(27.2, 27.2) == "legacy_double"
    assert cum.classify(16.0, 16.0) == "per_unit"
    assert cum.classify(13.615, 13.615) == "per_unit"
    # 26.1 是 cost_grid 的归零边界，按每单位读，不是轮买卖
    assert cum.classify(26.1, 26.1) == "per_unit"


def test_sign_audit_counts_flips():
    pairs = [{"old_27_2": 0.0083, "new_13_615": 0.0379, "flipped": False},
             {"old_27_2": -0.0071, "new_13_615": 0.0004, "flipped": True}]
    rows = [cum.Row("r", "t", "27.2bp 后（旧乘子）", 27.2, 27.2, "legacy_double", 0.0083, 0.08)]
    out = cum.conclude(rows, pairs)
    assert any("1 个「单位读错就把结论读反」" in x for x in out)


def test_conclude_refuses_without_pairs():
    rows = [cum.Row("r", "t", "16bp 后", 16.0, 16.0, "per_unit", 0.03, 0.31)]
    out = cum.conclude(rows, [])
    assert any("无法判定符号翻转" in x for x in out)


def test_render_contains_unit_columns():
    rows = [cum.Row("alpha_power_2026.json", "月度基线", "16bp 后", 16.0, 16.0,
                    "per_unit", 0.032696, 0.309)]
    md = cum.render(rows, [], ["结论一"], "2026-12-07T03:00:00+08:00")
    assert "满仓对倒实收 bp" in md
    assert "| 32 |" in md
    assert "+3.27%" in md


def test_build_rows_reads_landed_reports():
    rows = cum.build_rows()
    assert rows, "至少应读到 alpha_power 的成本列"
    reports = {r.report for r in rows}
    assert "alpha_power_2026.json" in reports
    assert any(r.status == "legacy_double" for r in rows)
