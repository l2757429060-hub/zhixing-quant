"""统一日志 / 事件系统的回归测试。

覆盖三件事：
  1. ``logger.info`` 旧用法照常工作（文本通道）；
  2. ``logger.event`` 落 JSONL，字段/run_id/级别完整；
  3. ``timed`` / ``traced`` / ``run_scope`` 的起止、耗时与异常语义。
"""
import json
import logging
import logging.handlers
import threading
import time

import pytest

from utils import logger as logmod
from utils.logger import (
    event_file,
    get_logger,
    log_context,
    new_run_id,
    run_scope,
    timed,
    traced,
)


def _read_events(run_id: str) -> list[dict]:
    path = event_file()
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)  # 每行必须是合法 JSON
        if entry.get("run_id") == run_id:
            out.append(entry)
    return out


def _names(events):
    return [e.get("event") for e in events]


def test_plain_text_logging_still_works():
    log = get_logger("tests.logger.plain")
    marker = f"plain-{time.time_ns()}"
    log.info("普通文本 %s", marker)
    text = (logmod.log_dir() / "app.log").read_text(encoding="utf-8-sig")
    assert marker in text
    assert " | INFO  | tests.logger.plain | " in text  # 旧格式保持兼容


def test_event_lands_in_jsonl_with_fields():
    log = get_logger("tests.logger.event")
    rid = new_run_id("t")
    with log_context(run=rid):
        with run_scope("test", case="jsonl", run_id=rid):
            log.event("unit.case", code="600000", score=88.5, tags=["a", "b"])

    events = _read_events(rid)
    names = _names(events)
    assert "unit.case" in names
    entry = next(e for e in events if e["event"] == "unit.case")
    assert entry["fields"] == {"run": rid, "code": "600000", "score": 88.5,
                               "tags": ["a", "b"]}
    assert entry["level"] == "INFO"
    assert entry["thread"] == threading.current_thread().name
    assert json.loads(json.dumps(entry, ensure_ascii=False))  # 可再次序列化


def test_run_scope_nested_reuses_run_id():
    outer = new_run_id("outer")
    with run_scope("outer", run_id=outer):
        with run_scope("inner"):
            assert logmod.current_run_id() == outer
    events = _read_events(outer)
    assert "outer.run.start" in _names(events)
    assert "inner.run.start" in _names(events)
    inner_start = next(e for e in events if e["event"] == "inner.run.start")
    assert inner_start["fields"]["nested"] is True


def test_timed_records_duration_and_extra_fields():
    rid = new_run_id("timed")
    log = get_logger("tests.logger.timed")
    with run_scope("timed", run_id=rid):
        with timed("fetch.daily", logger=log, stocks=10) as box:
            time.sleep(0.01)
            box["updated"] = 8

    events = _read_events(rid)
    end = next(e for e in events if e["event"] == "fetch.daily.end")
    assert end["fields"]["status"] == "ok"
    assert end["fields"]["updated"] == 8
    assert end["fields"]["stocks"] == 10
    assert end["fields"]["duration_ms"] >= 5


def test_timed_logs_error_event_and_reraises():
    rid = new_run_id("boom")
    log = get_logger("tests.logger.timed")
    with run_scope("boom", run_id=rid):
        with pytest.raises(ValueError):
            with timed("explode", logger=log):
                raise ValueError("炸了")

    events = _read_events(rid)
    err = next(e for e in events if e["event"] == "explode.error")
    assert err["level"] == "ERROR"
    assert "ValueError" in err["fields"]["error"]
    assert err["exc"]["type"] == "ValueError"


def test_traced_wraps_function_boundaries():
    rid = new_run_id("traced")

    @traced
    def add(a, b):
        return a + b

    with run_scope("traced", run_id=rid):
        assert add(1, 2) == 3

    names = _names(_read_events(rid))
    assert any(n and n.endswith("add.start") for n in names)
    assert any(n and n.endswith("add.end") for n in names)


def test_worker_decoupling_removes_file_handlers():
    root = logging.getLogger()
    snapshot = list(root.handlers)
    try:
        logmod.decouple_worker_logging()
        remaining = list(root.handlers)
        assert len(remaining) < len(snapshot)
        assert not any(isinstance(h, logging.handlers.TimedRotatingFileHandler)
                       for h in remaining)
    finally:
        root.handlers[:] = snapshot
