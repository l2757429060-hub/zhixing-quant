"""train_control 冻结接口：默认值、范围校验、pause/resume 往返。"""
from __future__ import annotations

import json

import pytest

from qwen_tuning import train_control


def test_load_fills_defaults(tmp_path):
    state = train_control.load(tmp_path)
    assert state["paused"] is False
    assert state["epochs"] == 2
    assert state["lr"] == 0.0001
    assert state["grad_accum"] == 4
    assert state["min_gain"] == 0.02
    assert state["samples"] == 12


def test_pause_resume_roundtrip(tmp_path):
    train_control.apply({"action": "pause"}, by="test", run_dir=tmp_path)
    assert train_control.load(tmp_path)["paused"] is True
    train_control.apply({"action": "resume"}, by="test", run_dir=tmp_path)
    assert train_control.load(tmp_path)["paused"] is False


def test_pause_resume_by_boolean(tmp_path):
    train_control.apply({"paused": True}, by="test", run_dir=tmp_path)
    assert train_control.load(tmp_path)["paused"] is True
    train_control.apply({"paused": False}, by="test", run_dir=tmp_path)
    assert train_control.load(tmp_path)["paused"] is False


@pytest.mark.parametrize(
    "field,bad",
    [
        ("epochs", 9), ("epochs", 0),
        ("lr", 2e-3), ("lr", 0.0),
        ("grad_accum", 33), ("grad_accum", 0),
        ("min_gain", 0.6), ("min_gain", -0.1),
        ("samples", 3), ("samples", 65),
    ],
)
def test_out_of_range_rejected(tmp_path, field, bad):
    with pytest.raises(ValueError):
        train_control.apply({field: bad}, run_dir=tmp_path)


@pytest.mark.parametrize("bad_value", ["nope", "maybe"])
def test_paused_bad_string_rejected(tmp_path, bad_value):
    with pytest.raises(ValueError):
        train_control.apply({"paused": bad_value}, run_dir=tmp_path)


def test_unknown_field_rejected(tmp_path):
    with pytest.raises(ValueError):
        train_control.apply({"foobar": 1}, run_dir=tmp_path)


def test_unknown_action_rejected(tmp_path):
    with pytest.raises(ValueError):
        train_control.apply({"action": "rewind"}, run_dir=tmp_path)


def test_apply_records_change_and_log(tmp_path):
    res = train_control.apply({"lr": 5e-5}, by="test", reason="单元测试", run_dir=tmp_path)
    assert res["ok"] is True
    assert res["changed"]["lr"]["to"] == 5e-5
    state = train_control.load(tmp_path)
    assert state["lr"] == 5e-5
    assert state["updated_by"] == "test"
    log_path = tmp_path / "control_log.jsonl"
    assert log_path.exists()
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows and rows[-1]["changed"]["lr"]["to"] == 5e-5


def test_apply_no_change_is_idempotent(tmp_path):
    train_control.apply({"epochs": 2}, by="test", run_dir=tmp_path)
    res = train_control.apply({"epochs": 2}, by="test", run_dir=tmp_path)
    assert res["ok"] is True
    assert res["changed"] == {}
