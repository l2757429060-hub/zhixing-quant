"""utils/run_report 的聚合逻辑与命令行测试。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from utils.run_report import (
    compare_summaries,
    format_comparison,
    format_summary,
    group_runs,
    main,
    percentile,
    read_events,
    summarize,
    summarize_file,
)

RUN_A = "selection-20261204-213000-aaa111"
RUN_B = "run-20261204-214500-bbb222"


def _event(ts: str, name: str | None = None, *, run_id: str = RUN_A,
           level: str = "INFO", logger: str = "test", message: str = "",
           fields: dict | None = None) -> str:
    payload = {"ts": ts, "level": level, "logger": logger, "run_id": run_id,
               "thread": "MainThread", "message": message or (f"[event] {name}" if name else "msg")}
    if name:
        payload["event"] = name
    if fields is not None:
        payload["fields"] = fields
    return json.dumps(payload, ensure_ascii=False)


@pytest.fixture()
def events_file(tmp_path: Path) -> Path:
    lines = [
        _event("2026-12-04T21:30:00.000+08:00", "selection.run.start",
               fields={"kind": "selection", "category": "all"}),
        _event("2026-12-04T21:30:01.000+08:00", "stage.end",
               fields={"stage": "DataLoad", "duration_ms": 1200.0, "status": "ok"}),
        _event("2026-12-04T21:30:02.000+08:00", "stage.end",
               fields={"stage": "Indicator", "duration_ms": 800.0, "status": "ok"}),
        _event("2026-12-04T21:30:03.000+08:00", "stage.end",
               fields={"stage": "Strategy", "duration_ms": 2500.0, "status": "error"}),
        _event("2026-12-04T21:30:03.500+08:00", "stage.error", level="ERROR",
               fields={"stage": "Strategy", "error": "ValueError: boom"}),
        _event("2026-12-04T21:30:04.000+08:00", "llm.request",
               fields={"provider": "local", "model": "qwen4"}),
        _event("2026-12-04T21:30:05.000+08:00", "llm.response",
               fields={"provider": "local", "duration_ms": 1000.0,
                       "prompt_tokens": 100, "completion_tokens": 40,
                       "finish_reason": "stop"}),
        _event("2026-12-04T21:30:06.000+08:00", "llm.response",
               fields={"provider": "deepseek", "status": "failed", "duration_ms": 3000.0}),
        _event("2026-12-04T21:30:07.000+08:00", "data.archive",
               fields={"status": "ok", "ok": 5171, "fail": 0}),
        _event("2026-12-04T21:30:08.000+08:00", "dataload.cap_coverage_low",
               level="WARNING", fields={"caps": 0, "codes": 50}),
        _event("2026-12-04T21:30:09.000+08:00", "notify.sent",
               fields={"channel": "dingtalk", "ok": True}),
        _event("2026-12-04T21:30:10.000+08:00", "notify.push",
               fields={"channel": "wechat", "ok": False}),
        _event("2026-12-04T21:30:11.000+08:00", "pipeline.end",
               fields={"duration_ms": 4500.0, "timings": {"DataLoad": 1.2},
                       "categories": {"bowl_center": 3}, "market_regime": "unknown"}),
        "not a json line",
        _event("2026-12-04T21:45:00.000+08:00", "run.run.start", run_id=RUN_B,
               fields={"kind": "run", "category": "all"}),
        _event("2026-12-04T21:45:03.000+08:00", "pipeline.end", run_id=RUN_B,
               fields={"duration_ms": 2000.0}),
        _event("2026-12-04T21:45:04.000+08:00", "selection.aborted", run_id=RUN_B,
               level="WARNING", fields={"reason": "data_quality_not_ready"}),
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_read_events_counts_bad_lines(events_file: Path):
    events, dropped = read_events(events_file)
    assert len(events) == 16
    assert dropped == 1


def test_read_events_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_events(tmp_path / "missing.jsonl")


def test_group_runs_keeps_order(events_file: Path):
    events, _ = read_events(events_file)
    groups = group_runs(events)
    assert list(groups) == [RUN_A, RUN_B]
    assert len(groups[RUN_A]) == 13


def test_percentile_interpolates():
    assert percentile([], 50) == 0.0
    assert percentile([100.0], 95) == 100.0
    assert percentile([0.0, 100.0], 50) == 50.0
    assert percentile([0.0, 100.0], 95) == pytest.approx(95.0)


def test_summarize_core_fields(events_file: Path):
    events, _ = read_events(events_file)
    summary = summarize(group_runs(events)[RUN_A], RUN_A)

    assert summary["kind"] == "selection"
    assert summary["status"] == "error"
    assert [s["stage"] for s in summary["stages"]] == ["DataLoad", "Indicator", "Strategy"]
    assert summary["stage_total_ms"] == pytest.approx(4500.0)
    assert summary["pipeline_duration_ms"] == pytest.approx(4500.0)
    assert summary["llm"]["calls"] == 2
    assert summary["llm"]["ok"] == 1
    assert summary["llm"]["failed"] == 1
    assert summary["llm"]["p50_ms"] == pytest.approx(1000.0)
    assert summary["llm"]["prompt_tokens"] == 100
    assert summary["llm"]["completion_tokens"] == 40
    assert summary["data"]["archive"] == "ok"
    assert summary["data"]["cap_coverage_low"] is True
    assert summary["notify"] == {"ok": 1, "failed": 1}
    assert len(summary["errors"]) == 1
    assert summary["errors"][0]["event"] == "stage.error"


def test_summarize_marks_blocked_run(events_file: Path):
    events, _ = read_events(events_file)
    summary = summarize(group_runs(events)[RUN_B], RUN_B)
    assert summary["kind"] == "run"
    assert summary["status"] == "blocked"
    assert summary["data"]["aborted"] == "data_quality_not_ready"


def test_format_summary_mentions_key_parts(events_file: Path):
    events, _ = read_events(events_file)
    text = format_summary(summarize(group_runs(events)[RUN_A], RUN_A))
    assert "selection-20261204-213000-aaa111" in text
    assert "Strategy" in text
    assert "P50" in text
    assert "市值覆盖率低" in text
    assert "stage.error" in text


def test_format_summary_limits_errors():
    summary = {
        "run_id": "r", "kind": "run", "status": "error", "events": 3,
        "started_at": None, "ended_at": None, "stage_total_ms": 0.0,
        "pipeline_duration_ms": None, "stages": [], "pipeline": {},
        "llm": {"calls": 0, "ok": 0, "failed": 0, "p50_ms": 0.0, "p95_ms": 0.0,
                "prompt_tokens": 0, "completion_tokens": 0},
        "data": {}, "notify": {"ok": 0, "failed": 0},
        "errors": [{"event": f"e{i}", "message": "", "error": "x"} for i in range(7)],
        "event_counts": {},
    }
    text = format_summary(summary, max_errors=2)
    assert "错误：7 条" in text
    assert "另有 5 条" in text


def test_summarize_file_last_and_run_id(events_file: Path):
    recent = summarize_file(events_file, last=1)
    assert [s["run_id"] for s in recent] == [RUN_B]
    picked = summarize_file(events_file, last=5, run_id=RUN_A)
    assert [s["run_id"] for s in picked] == [RUN_A]
    assert picked[0]["dropped_lines"] == 1


def test_cli_json_and_missing_file(events_file: Path, tmp_path: Path, capsys):
    assert main(["--file", str(events_file), "--json", "--last", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["run_id"] for item in payload] == [RUN_A, RUN_B]

    assert main(["--file", str(tmp_path / "nope.jsonl")]) == 1
    assert "事件文件不存在" in capsys.readouterr().err


def test_cli_text_output(events_file: Path, capsys):
    assert main(["--file", str(events_file), "--last", "1"]) == 0
    out = capsys.readouterr().out
    assert "运行 run-20261204-214500-bbb222" in out
    assert "事件文件:" in out


def test_compare_summaries_stage_delta():
    prev = {
        "run_id": "a", "status": "ok", "stage_total_ms": 3000.0, "errors": [],
        "llm": {"calls": 1},
        "stages": [{"stage": "DataLoad", "duration_ms": 1000.0, "status": "ok"},
                   {"stage": "Strategy", "duration_ms": 2000.0, "status": "ok"}],
    }
    cur = {
        "run_id": "b", "status": "blocked", "stage_total_ms": 2500.0, "errors": [{"event": "x"}],
        "llm": {"calls": 3},
        "stages": [{"stage": "DataLoad", "duration_ms": 1500.0, "status": "ok"},
                   {"stage": "Pattern", "duration_ms": 1000.0, "status": "ok"}],
    }
    cmp = compare_summaries(prev, cur)
    assert cmp["stage_total_delta_ms"] == pytest.approx(-500.0)
    assert cmp["stages"] == [{"stage": "DataLoad", "delta_ms": 500.0}]
    assert cmp["added_stages"] == ["Pattern"]
    assert cmp["removed_stages"] == ["Strategy"]
    assert cmp["llm_calls_delta"] == 2
    assert cmp["errors_delta"] == 1
    assert cmp["status_changed"] is True


def test_format_comparison_marks_direction():
    prev = {"run_id": "a", "status": "ok", "stage_total_ms": 2000.0, "errors": [],
            "llm": {"calls": 0},
            "stages": [{"stage": "Strategy", "duration_ms": 2000.0, "status": "ok"}]}
    cur = {"run_id": "b", "status": "ok", "stage_total_ms": 1000.0, "errors": [],
           "llm": {"calls": 0},
           "stages": [{"stage": "Strategy", "duration_ms": 1000.0, "status": "ok"},
                      {"stage": "Output", "duration_ms": 300.0, "status": "ok"}]}
    text = format_comparison(compare_summaries(prev, cur))
    assert "对比 a → b" in text
    assert "-1.0s" in text          # 阶段合计变快
    assert "新增阶段：Output" in text
    assert "模型调用" not in text    # 无变化不输出噪音


def test_cli_compare_needs_two_runs(events_file: Path, capsys):
    assert main(["--file", str(events_file), "--last", "2", "--compare"]) == 0
    out = capsys.readouterr().out
    assert "对比 selection-20261204-213000-aaa111 → run-20261204-214500-bbb222" in out

    assert main(["--file", str(events_file), "--last", "1", "--compare"]) == 0
    assert "对比" not in capsys.readouterr().out
