"""ai_selector.system_log 的可见性单测（q-262）。

守三件事：
1. 写入失败不再静默——返回 ``written=False`` + ``error``，并打 warning；
2. 目标不可写 / 文件损坏时不抛异常、不覆盖历史，但状态可判定；
3. 文件缺失时自愈：自动建头 + 建当日小节 + 落第一行。
"""
from __future__ import annotations

import logging
from datetime import datetime

import pytest

from ai_selector import system_log as sl

TODAY = datetime.now().strftime("%Y-%m-%d")


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    """把 LOG_PATH 指到临时目录，不碰真实 data/system_log.md。"""
    path = tmp_path / "data" / "system_log.md"
    monkeypatch.setattr(sl, "LOG_PATH", path)
    return path


def test_missing_file_self_heals_header_and_today_section(log_file):
    entry = sl.log_event("selection", "全量选股完成", status="ok",
                         detail={"total": 5518}, module="sel")
    assert entry["written"] is True
    assert entry["error"] is None
    assert log_file.exists()

    text = log_file.read_text(encoding="utf-8")
    assert text.startswith("# 系统更新日志")
    assert f"## {TODAY}" in text
    assert "| 时间 | 类型 | 状态 | 摘要 | 耗时 |" in text
    assert "全量选股完成" in text
    assert "total=5518" in text          # detail 仍写进备注列
    # 回读函数用的是同一个 LOG_PATH，能解析出刚写的那条
    recent = sl.get_recent_logs(5)
    assert [e["summary"] for e in recent] == ["全量选股完成"]


def test_entry_keeps_legacy_keys_and_adds_status(log_file):
    entry = sl.log_event("config", "改参数", status="warn", duration_sec=1.234)
    for key in ("timestamp", "date", "type", "status", "summary"):
        assert key in entry
    assert entry["type"] == "config" and entry["status"] == "warn"
    assert entry["duration_sec"] == pytest.approx(1.2)
    assert entry["written"] is True and entry["error"] is None


def test_second_event_same_day_appends_without_new_section(log_file):
    sl.log_event("selection", "第一次")
    sl.log_event("backtest", "第二次")
    text = log_file.read_text(encoding="utf-8")
    assert text.count(f"## {TODAY}") == 1
    assert text.count("第一次") == 1 and text.count("第二次") == 1


def test_unwritable_target_reports_error_without_raising(tmp_path, monkeypatch, caplog):
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file", encoding="utf-8")   # 父路径是文件 → mkdir 失败
    monkeypatch.setattr(sl, "LOG_PATH", blocker / "system_log.md")

    with caplog.at_level(logging.WARNING, logger=sl.__name__):
        entry = sl.log_event("selection", "写不进去")

    assert entry["written"] is False
    # Windows 下父路径是文件时 mkdir 抛 FileExistsError(183)，POSIX 抛 NotADirectoryError
    assert entry["error"] and (
        "NotADirectoryError" in entry["error"] or "FileExistsError" in entry["error"])
    assert any("system_log 写入失败" in r.getMessage() for r in caplog.records)


def test_damaged_file_is_not_overwritten(tmp_path, monkeypatch, caplog):
    path = tmp_path / "data" / "system_log.md"
    path.parent.mkdir(parents=True)
    bad = b"\xff\xfe# \x00broken"                        # 非法 UTF-8
    path.write_bytes(bad)
    monkeypatch.setattr(sl, "LOG_PATH", path)

    with caplog.at_level(logging.WARNING, logger=sl.__name__):
        entry = sl.log_event("error", "损坏时不许抹掉历史")

    assert entry["written"] is False
    assert entry["error"] and "RuntimeError" in entry["error"]
    assert path.read_bytes() == bad                      # 原文件一个字节没动
    assert any("system_log 写入失败" in r.getMessage() for r in caplog.records)


def test_success_emits_no_warning(log_file, caplog):
    with caplog.at_level(logging.WARNING, logger=sl.__name__):
        sl.log_event("data_update", "正常写入")
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_roundtrip_parse_keeps_fields(log_file):
    sl.log_event("ai_analysis", "分析完成", status="ok", duration_sec=12.0)
    recent = sl.get_recent_logs(1)
    assert recent and recent[0]["type"] == "ai_analysis"
    assert recent[0]["status"] == "ok"
    assert recent[0]["duration_sec"] == pytest.approx(12.0)
