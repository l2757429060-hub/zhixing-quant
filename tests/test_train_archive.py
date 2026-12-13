"""训练报告存档的单元测试：不依赖真实 run、不跑 pandas 评分。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_tuning import train_archive, train_report


def _prepare_run(tmp_path: Path) -> Path:
    run = tmp_path / "run_test"
    run.mkdir()
    rounds = [{
        "round": 1,
        "started_at": "2026-12-05T10:00:00+08:00",
        "teacher_samples": 12,
        "eval": {"schema_rate": 0.9, "json_rate": 1.0, "factor_schema_rate": 0.9},
        "quality": {"eval_rate": 1.0, "nonconstant_rate": 0.9, "coverage_mean": 0.8,
                    "struct_novelty_rate": 0.7, "quality_mean": 0.8},
        "score": {"score": 0.85, "schema": 0.9, "quality": 0.8, "overall": 0.9},
        "baseline_score": 0.8,
        "promoted": True,
        "elapsed_s": 600,
    }]
    (run / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rounds) + "\n", encoding="utf-8"
    )
    row = {
        "task": "factor_expr",
        "messages": [
            {"role": "user", "content": "研究想法：反转"},
            {"role": "assistant", "content": json.dumps(
                {"name": "rev5_test", "expression": "-pct_change(close,5)",
                 "direction": 1, "hypothesis": "五日反转"}, ensure_ascii=False)},
        ],
    }
    (run / "train_round_01.jsonl").write_text(
        json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run / "eval_round_01.json").write_text(json.dumps({
        "schema_rate": 0.9, "json_rate": 1.0, "n": 10, "failures": [],
    }), encoding="utf-8")
    return run


def test_write_and_list_report(tmp_path, monkeypatch):
    monkeypatch.setattr(train_report, "_annotate_quality", lambda rounds: None)
    run = _prepare_run(tmp_path)

    path = train_archive.write_round_report(1, run)
    text = path.read_text(encoding="utf-8")
    assert path.name == "round_01.md"
    assert "# 第 1 轮训练报告" in text
    assert "0.85" in text
    assert "rev5_test" in text
    assert "已晋升" in text
    assert "epochs=" in text

    listed = train_archive.list_reports(run, limit=5)
    assert listed[0]["round"] == 1
    assert listed[0]["exists"] is True
    assert listed[0]["score"] == 0.85


def test_backfill_skips_existing(tmp_path, monkeypatch):
    monkeypatch.setattr(train_report, "_annotate_quality", lambda rounds: None)
    run = _prepare_run(tmp_path)
    train_archive.write_round_report(1, run)
    assert train_archive.backfill(3, run) == []
    assert len(train_archive.backfill(3, run, overwrite=True)) == 1


def test_missing_round_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(train_report, "_annotate_quality", lambda rounds: None)
    run = _prepare_run(tmp_path)
    with pytest.raises(ValueError):
        train_archive.build_report(99, run)


def test_ensure_report_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(train_report, "_annotate_quality", lambda rounds: None)
    run = _prepare_run(tmp_path)
    p1 = train_archive.ensure_round_report(1, run)
    p2 = train_archive.ensure_round_report(1, run)
    assert p1 == p2
    assert p1.exists()
    # 重复 backfill 不重复产出、不报错
    assert train_archive.backfill(3, run) == []
    assert train_archive.backfill(3, run, overwrite=True)  # 覆盖重写也幂等


def test_ensure_report_stub_when_record_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(train_report, "_annotate_quality", lambda rounds: None)
    run = _prepare_run(tmp_path)
    path = train_archive.ensure_round_report(99, run)
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "# 第 99 轮训练报告" in text
    assert "兜底" in text


def test_backfill_tolerates_build_failure_and_writes_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(train_report, "_annotate_quality", lambda rounds: None)
    run = _prepare_run(tmp_path)

    def boom(round_no, run_dir=None):
        raise RuntimeError("build exploded")

    monkeypatch.setattr(train_archive, "build_report", boom)
    written = train_archive.backfill(3, run)
    assert written and written[0].exists()
    assert "build exploded" in written[0].read_text(encoding="utf-8")


def test_stub_report_contains_required_fields(tmp_path, monkeypatch):
    """降级报告必含：轮次、开始/结束时间、退出码、异常栈、关键指标占位、结论。"""
    monkeypatch.setattr(train_report, "_annotate_quality", lambda rounds: None)
    run = _prepare_run(tmp_path)
    record = {
        "round": 7,
        "started_at": "2026-12-05T10:00:00+08:00",
        "finished_at": "2026-12-05T10:05:00+08:00",
        "interrupted": True,
        "exit_code": 130,
        "error": "KeyboardInterrupt：手动中断",
        "traceback": "Traceback (most recent call last):\n  boom",
        "teacher_samples": None,
        "score": {"score": None},
        "baseline_score": None,
        "eval": {},
        "quality": {},
        "promoted": False,
    }

    def boom(round_no, run_dir=None):
        raise RuntimeError("build exploded")

    monkeypatch.setattr(train_archive, "build_report", boom)
    path = train_archive.ensure_round_report(7, run, record=record)
    text = path.read_text(encoding="utf-8")
    assert "# 第 7 轮训练报告" in text
    assert "2026-12-05T10:00:00+08:00" in text  # 开始时间
    assert "2026-12-05T10:05:00+08:00" in text  # 结束时间
    assert "130" in text  # 退出码
    assert "boom" in text  # 异常栈
    assert "未产出" in text  # 拿不到的指标写占位，不省略
    assert "## 关键指标" in text
    assert "## 异常栈" in text
    assert "## 结论" in text


def test_record_error_appends_and_never_raises(tmp_path):
    """异常登记进 archive_errors.jsonl；坏目录也不能抛。"""
    run = tmp_path / "run"
    train_archive.record_error(5, RuntimeError("x"), run_dir=run, context="eval")
    train_archive.record_error(-1, "plain string", run_dir=run)
    rows = [json.loads(ln) for ln in
            (run / "archive_errors.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["round"] == 5
    assert "RuntimeError" in rows[0]["error"]
    assert rows[0]["context"] == "eval"
    assert rows[1]["error"] == "plain string"
    train_archive.record_error(1, "x", run_dir="Z:\\nonexistent\\bad dir")  # 不抛


def test_reconcile_writes_report_for_stale_pending_marker(tmp_path, monkeypatch):
    """硬杀残留 pending 标记：对账落中断降级报告，并清掉标记；重复对账幂等。"""
    monkeypatch.setattr(train_report, "_annotate_quality", lambda rounds: None)
    run = tmp_path / "run"
    run.mkdir()
    train_archive.write_pending_marker(12, run, started_at="2026-12-05T10:00:00+08:00", stage="train")

    written = train_archive.reconcile_missing_reports(run_dir=run)
    assert written and written[0].name == "round_12.md"
    text = written[0].read_text(encoding="utf-8")
    assert "中断" in text
    assert "2026-12-05T10:00:00+08:00" in text
    assert not (run / train_archive.PENDING_FILE).exists()

    again = train_archive.reconcile_missing_reports(run_dir=run)
    assert again == []
