"""qwen_tuning.batch_train 的单测：不加载模型、不联网、不训练。

覆盖：三项指标门禁（过线/跌幅/缺字段）、dry-run 计划落盘、切分快照哈希。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import qwen_tuning.batch_train as bt


def _report(json_rate: float, tool_rate: float, f1: float) -> dict:
    return {"json": {"json_valid_rate": json_rate},
            "tool": {"ok_rate": tool_rate},
            "extract": {"f1": f1}}


def test_gate_passes_when_above_floors_and_no_drop() -> None:
    gate = bt.evaluate_gate(_report(1.0, 1.0, 0.95), _report(1.0, 1.0, 0.95))
    assert gate["pass"] is True
    assert len(gate["checks"]) == 3


def test_gate_fails_on_drop_beyond_threshold() -> None:
    # 仍高于达标线，但比训前掉 0.055 > 0.05，也要判不通过（防遗忘）
    gate = bt.evaluate_gate(_report(1.0, 1.0, 0.96), _report(1.0, 1.0, 0.905))
    assert gate["pass"] is False
    check = next(c for c in gate["checks"] if c["metric"] == "f1")
    assert check["drop"] > bt.MAX_DROP
    assert check["after"] >= check["floor"]  # 过线但掉太多


def test_gate_fails_below_floor_even_without_drop() -> None:
    gate = bt.evaluate_gate(_report(0.97, 0.97, 0.85), _report(0.97, 0.97, 0.85))
    assert gate["pass"] is False


def test_gate_treats_missing_metrics_as_zero() -> None:
    gate = bt.evaluate_gate({}, _report(1.0, 1.0, 0.95))
    assert gate["pass"] is False
    assert [c["before"] for c in gate["checks"]] == [0.0, 0.0, 0.0]
    assert all(c["baseline"] is False for c in gate["checks"])


def test_dry_run_writes_plan_without_training(tmp_path: Path) -> None:
    code = bt.main(["--report-root", str(tmp_path)])
    assert code == 0

    run_dirs = list(tmp_path.glob("run_*"))
    assert len(run_dirs) == 1
    plan = json.loads((run_dirs[0] / "plan.json").read_text(encoding="utf-8"))

    assert plan["mode"] == "dry-run"
    assert len(plan["snapshot_sha256"]) == 64
    assert plan["counts"]["train"] > 0
    assert [step["step"] for step in plan["commands"]] == [
        "probe_before", "train", "probe_after"]
    assert "--epochs" in plan["commands"][1]["cmd"]
    # dry-run 的切分只落在 run 目录里，不碰线上 split
    assert (run_dirs[0] / "split_preview" / "train.jsonl").exists()
    assert plan["split_dir"].startswith(str(run_dirs[0]))
    # 时长预算随计划落盘：train 条数 × 实测单样本秒数
    assert plan["train_budget"]["samples"] == plan["counts"]["train"]


def test_commands_use_qwen_venv_python(tmp_path: Path, monkeypatch) -> None:
    """主 .venv 没有 torch：默认必须切到 .venv-qwen 的解释器。"""
    fake = tmp_path / "python.exe"
    fake.write_text("", encoding="utf-8")
    monkeypatch.setattr(bt, "QWEN_PYTHON", fake)

    commands = bt.build_commands(split_dir=tmp_path, base="m", adapter_out=tmp_path / "a",
                                 probe_before=tmp_path / "b.json",
                                 probe_after=tmp_path / "c.json",
                                 epochs=1.0, lr=5e-5, grad_accum=4, max_length=1024)
    assert [c["cmd"][0] for c in commands] == [str(fake)] * 3


def test_commands_honor_explicit_python(tmp_path: Path) -> None:
    commands = bt.build_commands(split_dir=tmp_path, base="m", adapter_out=tmp_path / "a",
                                 probe_before=tmp_path / "b.json",
                                 probe_after=tmp_path / "c.json",
                                 epochs=1.0, lr=5e-5, grad_accum=4, max_length=1024,
                                 python="C:/custom/python.exe")
    assert all(c["cmd"][0] == "C:/custom/python.exe" for c in commands)


def test_estimate_train_seconds_uses_measured_rate() -> None:
    # 2026-12-06 两次 smoke：8 条 206.3s / 200.1s，取 25.0s/条；1228 条约 8.5h
    assert bt.estimate_train_seconds(8) == pytest.approx(200.0, abs=0.2)
    assert bt.estimate_train_seconds(1228) == pytest.approx(30700.0, abs=1.0)
    assert bt.estimate_train_seconds(0) == 0.0


def test_train_budget_gate_boundaries() -> None:
    ok = bt.check_train_budget(100, per_sample_s=25.8, max_seconds=7200)
    assert ok["ok"] and ok["hours"] == pytest.approx(0.72, abs=0.01)
    over = bt.check_train_budget(1228, per_sample_s=25.8, max_seconds=7200)
    assert not over["ok"] and over["hours"] == pytest.approx(8.8, abs=0.05)
    exact = bt.check_train_budget(10, per_sample_s=1.0, max_seconds=10)
    assert exact["ok"]  # 恰好等于上限算通过


def test_execute_refuses_when_train_budget_exceeded(tmp_path: Path) -> None:
    """超预算时 --execute 必须在加载模型前退出（退出码 2），不允许把窗口跑到第二天。"""
    code = bt.main(["--execute", "--report-root", str(tmp_path),
                    "--split-dir", str(tmp_path / "split"),
                    "--per-sample-seconds", "1.0", "--max-train-seconds", "10"])
    assert code == 2
    run_dirs = list(tmp_path.glob("run_*"))
    assert len(run_dirs) == 1
    plan = json.loads((run_dirs[0] / "plan.json").read_text(encoding="utf-8"))
    assert plan["train_budget"]["ok"] is False


def test_plan_train_slices_covers_every_sample_exactly_once() -> None:
    schedule = bt.plan_train_slices(1228, per_sample_s=25.8, max_seconds=7200,
                                    samples_per_step=8)
    assert schedule["steps_per_night"] == 34  # floor(7200 / (25.8*8))
    assert schedule["per_night_samples"] == 272
    assert schedule["nights"] == 5
    slices = schedule["slices"]
    assert [s["skip"] for s in slices] == [0, 272, 544, 816, 1088]
    assert sum(s["samples"] for s in slices) == 1228
    for prev, nxt in zip(slices, slices[1:]):
        assert prev["skip"] + prev["samples"] == nxt["skip"]  # 不重叠、不遗漏
    assert all(s["estimate_s"] <= 7200 for s in slices)
    assert slices[-1]["samples"] == 140 and slices[-1]["steps"] == 18


def test_plan_train_slices_handles_exact_multiple_and_empty() -> None:
    exact = bt.plan_train_slices(544, per_sample_s=25.8, max_seconds=7200,
                                 samples_per_step=8)
    assert exact["nights"] == 2 and [s["samples"] for s in exact["slices"]] == [272, 272]
    empty = bt.plan_train_slices(0)
    assert empty["nights"] == 0 and empty["slices"] == [] and empty["one_night_enough"]


def test_runtime_error_threshold() -> None:
    ok = bt.measure_runtime_error(206.4, 210.0)
    assert ok["within_20pct"] and ok["error_pct"] < 2
    bad = bt.measure_runtime_error(206.4, 300.0)
    assert not bad["within_20pct"] and bad["error_pct"] > 20
    assert not bt.measure_runtime_error(0, 10)["within_20pct"]


def test_commands_carry_slice_and_init_adapter(tmp_path: Path) -> None:
    commands = bt.build_commands(
        split_dir=tmp_path, base="m", adapter_out=tmp_path / "a",
        probe_before=tmp_path / "b.json", probe_after=tmp_path / "c.json",
        epochs=1.0, lr=5e-5, grad_accum=4, max_length=1024,
        skip_samples=272, max_steps=34, init_adapter=str(tmp_path / "a"))
    train_cmd = commands[1]["cmd"]
    assert train_cmd[train_cmd.index("--skip-samples") + 1] == "272"
    assert train_cmd[train_cmd.index("--max-steps") + 1] == "34"
    assert train_cmd[train_cmd.index("--init-adapter") + 1] == str(tmp_path / "a")
    # 默认不切片时，旧命令形状保持不变
    plain = bt.build_commands(split_dir=tmp_path, base="m", adapter_out=tmp_path / "a",
                              probe_before=tmp_path / "b.json",
                              probe_after=tmp_path / "c.json",
                              epochs=1.0, lr=5e-5, grad_accum=4, max_length=1024)
    assert "--skip-samples" not in plain[1]["cmd"]
    assert "--max-steps" not in plain[1]["cmd"]


def test_dry_run_plan_includes_schedule(tmp_path: Path) -> None:
    assert bt.main(["--report-root", str(tmp_path)]) == 0
    run_dir = next(tmp_path.glob("run_*"))
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["night_index"] is None
    assert plan["train_schedule"]["nights"] >= 1
    assert plan["train_schedule"]["samples"] == plan["counts"]["train"]


def test_invalid_night_index_refuses(tmp_path: Path) -> None:
    code = bt.main(["--execute", "--report-root", str(tmp_path),
                    "--split-dir", str(tmp_path / "split"),
                    "--per-sample-seconds", "1.0", "--max-train-seconds", "10",
                    "--night-index", "99999"])
    assert code == 2


def test_resume_skip_uses_consumed_when_truncated(tmp_path: Path) -> None:
    # 晚 1 计划 288 条但只训了 200 条；晚 2 必须从 200 开始，不能从 288
    (tmp_path / "night_1.json").write_text(json.dumps(
        {"slice": {"samples": 288}, "consumed_samples": 200}), encoding="utf-8")
    assert bt.resume_skip(tmp_path, 2, planned_skip=288) == 200


def test_resume_skip_full_nights_matches_plan(tmp_path: Path) -> None:
    (tmp_path / "night_1.json").write_text(json.dumps(
        {"slice": {"samples": 288}, "consumed_samples": 288}), encoding="utf-8")
    (tmp_path / "night_2.json").write_text(json.dumps(
        {"slice": {"samples": 288}}), encoding="utf-8")  # 旧格式没有 consumed 时按 samples
    assert bt.resume_skip(tmp_path, 3, planned_skip=576) == 576
    assert bt.resume_skip(tmp_path, 1, planned_skip=0) == 0


def test_resume_skip_missing_file_falls_back(tmp_path: Path) -> None:
    assert bt.resume_skip(tmp_path, 3, planned_skip=576) == 576


def test_commands_carry_wall_clock_deadline(tmp_path: Path) -> None:
    commands = bt.build_commands(
        split_dir=tmp_path, base="m", adapter_out=tmp_path / "a",
        probe_before=tmp_path / "b.json", probe_after=tmp_path / "c.json",
        epochs=1.0, lr=5e-5, grad_accum=4, max_length=1024,
        skip_samples=288, max_steps=72, max_train_seconds=6600)
    train_cmd = commands[1]["cmd"]
    assert train_cmd[train_cmd.index("--max-train-seconds") + 1] == "6600.0"
