"""q-629：权重分母标注 lint 的单测（合成文本，不碰真实 reports）。

三例是验收口径：同一行同时有 weight/权重 与数字时，
- 写 1/30（成本篮）→ OK
- 写 1/132（打分篮）→ OK
- 无分母 → FLAG，并给出建议补法
另外钉住：只有 weight 没有数字（提到概念）不报；有数字但不含 weight 不报；
CLI 有 FLAG 时 rc=1、干净时 rc=0。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import weight_denominator_lint as wdl


def test_cost_denominator_1_30_is_ok():
    line = "- 成本篮 weight=0.033（1/30 等权，30 只）"
    assert wdl.scan_text(line) == []


def test_score_denominator_1_132_is_ok():
    line = "- 打分篮权重 0.0076（1/132 槽位）"
    assert wdl.scan_text(line) == []


def test_missing_denominator_flags_with_suggestion():
    line = "- 换手成本 weight=0.033，按 30 只等权"
    flags = wdl.scan_text(line)
    assert len(flags) == 1
    assert "1/30" in flags[0].suggestion
    assert "VERDICT FLAG" in wdl.render(flags, 1)


def test_no_digit_or_no_weight_is_ignored():
    assert wdl.scan_text("- 这里聊 weight 的语义，但没有数字") == []
    assert wdl.scan_text("- 组合口径待补，数字 30 只池") == []


def test_scan_directory_collects_flags_and_skips_clean(tmp_path):
    (tmp_path / "a.md").write_text("权重 0.5 没有分母\n结论 PASS\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("weight=0.1（1/30）\n", encoding="utf-8")
    flags = wdl.scan_reports(str(tmp_path))
    assert len(flags) == 1 and flags[0].path.endswith("a.md") and flags[0].line_no == 1


def test_cli_exit_codes(tmp_path, capsys):
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "ok.md").write_text("权重 0.1（1/132）\n", encoding="utf-8")
    assert wdl.main(["--reports-dir", str(clean)]) == 0
    capsys.readouterr()
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "bad.md").write_text("weight 0.4\n", encoding="utf-8")
    assert wdl.main(["--reports-dir", str(bad), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["count"] == 1 and out["flags"][0]["line_no"] == 1


def test_clean_render_has_no_flag_verdict():
    text = wdl.render([], 3)
    assert "VERDICT PASS" in text and "FLAG：" in text
