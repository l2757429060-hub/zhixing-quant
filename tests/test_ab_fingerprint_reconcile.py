"""ab_fingerprint_reconcile 的抽取与判定（纯函数，不碰面板）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import ab_fingerprint_reconcile as afr  # noqa: E402


def test_literal_value_strips_signs_and_percent():
    assert afr.literal_value("+3.27%", "pct") == pytest.approx(3.27)
    assert afr.literal_value("t=0.309", "raw") == pytest.approx(0.309)
    assert afr.literal_value("113.7548", "raw") == pytest.approx(113.7548)


def test_decimals_of_uses_fraction_digits():
    assert afr.decimals_of("+3.27%") == 2
    assert afr.decimals_of("t=0.309") == 3
    assert afr.decimals_of("33.4192") == 4


def test_compare_matches_within_display_precision():
    # +3.27% 对 0.032696 必须算一致（半个末位容差）
    r = afr.compare("+3.27%", 0.032696, "pct")
    assert r["ok"] and r["recomputed"] == pytest.approx(3.2696)


def test_compare_flags_off_by_more_than_last_digit():
    r = afr.compare("+3.29%", 0.032696, "pct")
    assert not r["ok"]


def test_compare_t_stat_two_digits():
    assert afr.compare("t=0.31", 0.309, "raw")["ok"]
    assert not afr.compare("t=0.32", 0.309, "raw")["ok"]


def test_select_non_overlapping_prefers_longest_literal():
    plain = "换手 113.7548（期望 113.7548）"
    spans = afr._spans(plain, afr.CITATIONS)
    picked = afr.select_non_overlapping(spans, plain)
    # 113.754 是 113.7548 的子串，不能算两次引用
    assert {c["literal"] for _, _, c in picked} == {"113.7548"}
    assert len(picked) == 2


def test_scan_text_skips_code_spans_and_keeps_line_numbers():
    text = "第一行\n第二行 `33.4192` 是常量\n第三行 换手 33.4192 落盘\n"
    hits = afr.scan_text(text, afr.CITATIONS)
    assert [h["lineno"] for h in hits] == [3]
    assert hits[0]["literal"] == "33.4192"


def test_status_marks_registered_capability_diff_not_as_error():
    anchors = {k: v for k, v in afr.ANCHORS.items()}
    hit = {"literal": "+3.22%", "anchor": "ref17", "metric": "alpha_16", "unit": "pct",
           "note": "口径差", "lineno": 1, "context": "x"}
    assert afr.status_of(hit, anchors)["verdict"] == "口径差"
    hit2 = {**hit, "literal": "+3.30%", "note": None}
    assert afr.status_of(hit2, anchors)["verdict"] == "不一致"


def test_gate_lines_only_keeps_digit_and_keyword_lines():
    text = "## 守门\n守门复现 33.4192 / +3.27%\n正文没有数字\n段落里有数字 17 个月但没关键词\n"
    out = afr.gate_lines(text)
    assert [g["lineno"] for g in out] == [2]
