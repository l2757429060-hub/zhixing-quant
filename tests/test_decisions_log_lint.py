"""q-616：decisions_log 行格式 lint 的单测（合成文本，不碰真实 reports）。

验收口径来自 AUTONOMY §1.4「时间｜决策｜依据｜影响范围｜回滚方式」+ v2 的归属要求：
每条记录必须能答出四件事——什么时候、谁干的（tick）、做了什么、怎么回滚。
这里钉住四件事的正反例，另外钉住几个真实日志里踩过的格式坑：
半角竖线表格行、全角半角混用、硬换行续行、只到日的时刻、占位符当决策。
"""
from __future__ import annotations

import json

import pytest

from scripts import decisions_log_lint as dl


CLEAN = (
    "- 2026-12-07T10:00+08:00｜tick:q-100｜新增只读脚本 scripts/foo.py 扫 3 份报告"
    "｜依据：单测 5 passed｜影响：只读不改正文｜回滚：删除该脚本\n"
)


def _one(text: str):
    checks, _ = dl.lint_text(text)
    assert len(checks) == 1
    return checks[0]


def test_full_line_has_no_missing():
    chk = _one(CLEAN)
    assert chk.missing == []


def test_five_field_positional_rollback_counts_without_word():
    # AUTONOMY §1.4 的位次：时间｜决策｜依据｜影响范围｜回滚方式，第 5 段不必再写「回滚」二字
    text = "- 2026-12-05 22:55｜tick:q-9 改 A｜依据：实测 PASS｜生产路径｜git revert 本次提交\n"
    assert _one(text).missing == []


def test_missing_tick_flags():
    text = "- 2026-12-07T10:00+08:00｜新增只读脚本，扫 3 份报告｜依据：5 passed｜只读｜删脚本\n"
    assert _one(text).missing == ["tick"]


def test_rollback_word_with_empty_tail_flags():
    text = "- 2026-12-07T10:00+08:00｜tick:q-100｜改 A｜依据：实测｜影响：无｜回滚：\n"
    chk = _one(text)
    assert "rollback" in chk.missing


def test_no_rollback_segment_at_all_flags():
    text = "- 2026-12-07T10:00+08:00｜tick:q-100｜收尾：三件都 done｜依据：见上一条\n"
    assert "rollback" in _one(text).missing


def test_placeholder_decision_flags_what():
    text = "- 2026-12-07T10:00+08:00｜tick:q-100｜-｜依据：无｜影响：无｜无需回滚\n"
    assert "what" in _one(text).missing


def test_date_only_without_clock_flags_time():
    text = "- 2026-12-07｜tick:q-100｜改 A｜依据：实测｜影响：只读｜无需回滚\n"
    assert "time" in _one(text).missing


def test_masked_clock_is_not_a_time():
    text = "- 2026-12-07T01:1x+08:00｜tick:q-100｜改 A｜依据：实测｜影响：只读｜无需回滚\n"
    assert "time" in _one(text).missing


def test_half_width_table_row_is_parsed():
    text = (
        "| 2026-12-06 05:25 | tick:q-7 | 调窗口到 06:10 | 4h 日预算 | 改参数重注册 |\n"
    )
    assert _one(text).missing == []


def test_mixed_separators_use_dominant_one():
    # 真实日志里出现过：前半段半角表格竖线，结尾一句全角「｜回滚：…」
    text = (
        "|2026-12-07T13:22+08:00|tick:q-506|名单指纹落盘（42ef2e5）|影响：只读"
        "｜回滚：git revert 42ef2e5\n"
    )
    chk = _one(text)
    assert chk.missing == [], chk.missing


def test_wrapped_continuation_counts_as_same_entry():
    text = (
        "- 2026-12-07T10:00+08:00｜tick:q-100｜改 A，证据在 scripts/foo.py\n"
        "｜影响：只读｜回滚：删脚本\n"
    )
    checks, total = dl.lint_text(text)
    assert total == 1
    assert checks[0].missing == []
    assert checks[0].entry.lines == [1, 2]


def test_header_and_separator_lines_are_skipped():
    text = "# 标题\n\n> 格式说明\n\n| 时间 | 决策 |\n| --- | --- |\n" + CLEAN
    checks, total = dl.lint_text(text)
    assert total == 1
    assert checks[0].missing == []


def test_since_filters_old_entries():
    text = (
        "- 2026-12-05 22:55｜老格式没有 tick｜依据：无\n"
        + CLEAN
    )
    checks, total = dl.lint_text(text, since="2026-12-07")
    assert total == 2
    assert len(checks) == 1 and checks[0].missing == []


def test_render_lists_line_numbers():
    text = "- 2026-12-07T10:00+08:00｜改 A｜依据：实测\n"
    checks, total = dl.lint_text(text)
    out = dl.render(checks, total, None, "x.md")
    assert "VERDICT FLAG" in out
    assert "L1" in out
    assert "缺 tick/归属/回滚" in out


def test_cli_report_mode_rc0_and_strict_rc1(tmp_path):
    p = tmp_path / "log.md"
    p.write_text("- 2026-12-07T10:00+08:00｜改 A｜依据：实测\n", encoding="utf-8")
    assert dl.main(["--path", str(p)]) == 0
    assert dl.main(["--path", str(p), "--strict"]) == 1


def test_cli_clean_strict_rc0(tmp_path):
    p = tmp_path / "log.md"
    p.write_text(CLEAN, encoding="utf-8")
    assert dl.main(["--path", str(p), "--strict"]) == 0


def test_cli_json_payload(tmp_path, capsys):
    p = tmp_path / "log.md"
    p.write_text("- 2026-12-07T10:00+08:00｜改 A｜依据：实测\n", encoding="utf-8")
    assert dl.main(["--path", str(p), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["entries_total"] == 1
    assert out["findings"][0]["missing"] == ["tick", "rollback"]
