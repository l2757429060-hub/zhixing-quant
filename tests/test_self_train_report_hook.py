"""自训练循环「每轮报告自动钩子」的兜底测试。

不跑真实训练 / 不占 GPU：teacher、采样、训练、评测、晋升全部打桩；
只验证任何收尾路径（正常完成、KeyboardInterrupt 中断、退出兜底）下，
reports/round_NN.md 都必须存在，归档入口幂等可重复调用。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from qwen_tuning import self_train_loop, train_archive, train_report


def _args(**over: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "hours": 8.0, "until": None, "max_rounds": 3, "samples": 2,
        "baseline": False, "rebaseline": False, "min_gain": 0.02,
        "max_new_tokens": 144, "resume": False, "run_dir": None,
    }
    base.update(over)
    return argparse.Namespace(**base)


def _write_train_file(run_dir: Path, round_no: int) -> Path:
    path = run_dir / f"train_round_{round_no:02d}.jsonl"
    row = {
        "task": "factor_expr",
        "messages": [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": json.dumps(
                {"name": "x", "expression": "pct_change(close,5)", "direction": 1})},
        ],
    }
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _make_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **over: object) -> self_train_loop.SelfTrainLoop:
    # PID_FILE 落到临时目录，绝不写真实 RUN_ROOT / loop.pid
    monkeypatch.setattr(self_train_loop, "PID_FILE", tmp_path / "loop.pid")
    monkeypatch.setattr(train_report, "_annotate_quality", lambda rounds: None)
    monkeypatch.setattr(self_train_loop.time, "sleep", lambda *_a, **_k: None)
    run_dir = tmp_path / "run_test"
    args = _args(run_dir=str(run_dir), **over)
    loop = self_train_loop.SelfTrainLoop(args)

    # 打桩所有重活：不拉起老师、不训练、不评测、不晋升
    loop.teacher_up = lambda: True  # type: ignore[method-assign]
    loop.teacher_samples = lambda n: (  # type: ignore[method-assign]
        [{"task": "factor_expr", "user": "u",
          "assistant": json.dumps({"name": "x", "expression": "pct_change(close,5)", "direction": 1})}],
        0,
    )
    loop.build_dataset = lambda round_no, rows: _write_train_file(loop.run_dir, round_no)  # type: ignore[method-assign]
    loop.train = lambda round_no, train_path: Path(train_path).parent / "adapter"  # type: ignore[method-assign]
    loop.evaluate = lambda adapter, tag, seen_path=None: {  # type: ignore[method-assign]
        "schema_rate": 0.9, "json_rate": 1.0,
        "by_task": {"factor_expr": {"schema_rate": 0.9}},
        "quality": {"quality_mean": 0.8},
    }
    loop.promote = lambda adapter, report: False  # type: ignore[method-assign]
    return loop


def _report_names(run_dir: Path) -> list[str]:
    reports_dir = run_dir / "reports"
    if not reports_dir.exists():
        return []
    return sorted(p.name for p in reports_dir.glob("round_*.md"))


def test_three_normal_rounds_each_have_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """连续 3 轮正常完成：round_01/02/03.md 都存在，首行是标准标题。"""
    loop = _make_loop(tmp_path, monkeypatch, max_rounds=3)
    loop.run()

    assert _report_names(loop.run_dir) == ["round_01.md", "round_02.md", "round_03.md"]
    for path in sorted((loop.run_dir / "reports").glob("round_*.md")):
        round_no = int(path.stem.split("_")[1])
        first = path.read_text(encoding="utf-8").splitlines()[0]
        assert first == f"# 第 {round_no} 轮训练报告"


def test_interrupted_round_still_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """第 2 轮评测时模拟 Ctrl-C：中断轮次的 round_02.md 也必须落地。"""
    loop = _make_loop(tmp_path, monkeypatch, max_rounds=3)
    calls = {"n": 0}

    def boom(adapter: object, tag: str, seen_path: object = None) -> dict:
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("simulated Ctrl-C")
        return {"schema_rate": 0.9, "json_rate": 1.0,
                "by_task": {"factor_expr": {"schema_rate": 0.9}},
                "quality": {"quality_mean": 0.8}}

    loop.evaluate = boom  # type: ignore[method-assign]

    with pytest.raises(KeyboardInterrupt):
        loop.run()

    # 第 1 轮正常归档 + 第 2 轮中断归档，两份报告都在
    assert _report_names(loop.run_dir) == ["round_01.md", "round_02.md"]
    text2 = (loop.run_dir / "reports" / "round_02.md").read_text(encoding="utf-8")
    assert "中断" in text2


def test_round_exception_still_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """轮次内普通异常（非中断）：record 落盘，报告兜底生成，循环继续下一轮。"""
    loop = _make_loop(tmp_path, monkeypatch, max_rounds=2)
    calls = {"n": 0}

    def flaky(adapter: object, tag: str, seen_path: object = None) -> dict:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated eval failure")
        return {"schema_rate": 0.9, "json_rate": 1.0,
                "by_task": {"factor_expr": {"schema_rate": 0.9}},
                "quality": {"quality_mean": 0.8}}

    loop.evaluate = flaky  # type: ignore[method-assign]
    loop.run()

    assert _report_names(loop.run_dir) == ["round_01.md", "round_02.md"]
    text1 = (loop.run_dir / "reports" / "round_01.md").read_text(encoding="utf-8")
    assert "simulated eval failure" in text1


def test_shutdown_reconciles_missing_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """进程退出兜底（atexit / 重启续跑）：记录已在、报告缺失的轮次被补齐。"""
    loop = _make_loop(tmp_path, monkeypatch, max_rounds=1)
    # 模拟上次进程被硬杀：手工写一条 rounds.jsonl，不写报告
    record = {"round": 9, "started_at": "2026-12-05T10:00:00+08:00",
              "teacher_samples": 3, "score": {"score": 0.7}, "elapsed_s": 12.0}
    (loop.run_dir / "rounds.jsonl").write_text(
        json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    loop._shutdown_reports()

    assert (loop.run_dir / "reports" / "round_09.md").exists()


def test_deadline_in_past_runs_zero_rounds_no_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--until / 时限已过：循环零轮次直接退出，不报错、不残留半截记录。"""
    loop = _make_loop(tmp_path, monkeypatch, max_rounds=3)
    loop.args.hours = -1  # deadline 落在过去

    loop.run()

    assert _report_names(loop.run_dir) == []
    assert not (loop.run_dir / "rounds.jsonl").exists()


def test_three_normal_then_fourth_interrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验收场景：3 轮正常 + 第 4 轮人为中断，四份报告全部存在且可读，第 4 份能看出中断。"""
    loop = _make_loop(tmp_path, monkeypatch, max_rounds=4)
    calls = {"n": 0}

    def interrupted_eval(adapter: object, tag: str, seen_path: object = None) -> dict:
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt("simulated Ctrl-C on round 4")
        return {"schema_rate": 0.9, "json_rate": 1.0,
                "by_task": {"factor_expr": {"schema_rate": 0.9}},
                "quality": {"quality_mean": 0.8}}

    loop.evaluate = interrupted_eval  # type: ignore[method-assign]

    with pytest.raises(KeyboardInterrupt):
        loop.run()

    names = _report_names(loop.run_dir)
    assert names == ["round_01.md", "round_02.md", "round_03.md", "round_04.md"]
    for name in names:
        text = (loop.run_dir / "reports" / name).read_text(encoding="utf-8")
        assert text.splitlines()[0].startswith("# 第 ")
    text4 = (loop.run_dir / "reports" / "round_04.md").read_text(encoding="utf-8")
    assert "中断" in text4
    assert "开始时间" in text4 and "结束时间" in text4
    assert "## 结论" in text4
    # 收尾后 pending 标记必须清掉
    assert not (loop.run_dir / "pending_round.json").exists()


def test_archive_failure_falls_back_with_degraded_report(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """归档入口整体抛异常：报告仍由本地兜底落地，异常登记进 archive_errors，降级报告可读。"""
    loop = _make_loop(tmp_path, monkeypatch, max_rounds=1)

    def boom(*_a: object, **_k: object) -> Path:
        raise RuntimeError("archive exploded")

    monkeypatch.setattr(train_archive, "ensure_round_report", boom)
    loop.run()

    names = _report_names(loop.run_dir)
    assert names == ["round_01.md"]
    text = (loop.run_dir / "reports" / "round_01.md").read_text(encoding="utf-8")
    assert "归档" in text
    assert "未产出" in text  # 拿不到的指标写占位，不省略
    assert "## 关键指标" in text
    assert "## 异常栈" in text
    assert "## 结论" in text
    err = (loop.run_dir / "archive_errors.jsonl").read_text(encoding="utf-8")
    assert "archive exploded" in err


def test_exception_records_subprocess_exit_code(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """子进程非零退出：退出码随记录落盘，并出现在报告里；循环继续下一轮。"""
    import subprocess

    loop = _make_loop(tmp_path, monkeypatch, max_rounds=2)
    calls = {"n": 0}

    def failed_eval(adapter: object, tag: str, seen_path: object = None) -> dict:
        calls["n"] += 1
        if calls["n"] == 1:
            raise subprocess.CalledProcessError(returncode=2, cmd=["qwen_tuning.train_lora"])
        return {"schema_rate": 0.9, "json_rate": 1.0,
                "by_task": {"factor_expr": {"schema_rate": 0.9}},
                "quality": {"quality_mean": 0.8}}

    loop.evaluate = failed_eval  # type: ignore[method-assign]
    loop.run()

    assert _report_names(loop.run_dir) == ["round_01.md", "round_02.md"]
    text1 = (loop.run_dir / "reports" / "round_01.md").read_text(encoding="utf-8")
    assert "2" in text1  # 退出码 returncode=2
    assert "CalledProcessError" in text1
