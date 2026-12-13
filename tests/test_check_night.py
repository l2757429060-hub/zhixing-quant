"""ops/check_night.py 单测：找 run、轮数上限、paused 写回、退出时刻、报告缺轮。"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from ops.check_night import evaluate, find_run_for_date, main, score_progress


def _mk_run(root: Path, name: str, rounds: int, paused: bool = True,
            reports: int | None = None, mtime: datetime | None = None,
            started_at: datetime | None = None, first_round: int = 1) -> Path:
    run = root / name
    (run / "reports").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(rounds):
        if started_at is None:
            rows.append(json.dumps({"round": first_round + i}))
        else:
            ts = started_at + timedelta(minutes=10 * i)
            rows.append(json.dumps({"round": first_round + i,
                                    "started_at": ts.isoformat(timespec="seconds")}))
    (run / "rounds.jsonl").write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    (run / "control.json").write_text(json.dumps({"paused": paused}), encoding="utf-8")
    (run / "heartbeat.json").write_text(json.dumps({"round": rounds}), encoding="utf-8")
    count = rounds if reports is None else reports
    for i in range(count):
        (run / "reports" / f"round_{first_round + i:02d}.md").write_text("x", encoding="utf-8")
    if mtime:
        ts = mtime.timestamp()
        for path in run.rglob("*"):
            if path.is_file():
                os.utime(path, (ts, ts))
    return run


def test_find_window_run_only(tmp_path: Path) -> None:
    root = tmp_path / "self_train"
    _mk_run(root, "run_20261206_0848", rounds=3)   # 白天，不算夜间窗口
    night = _mk_run(root, "run_20261206_0201", rounds=3)
    assert find_run_for_date(root, datetime(2026, 12, 6).date()) == night


def test_no_run(tmp_path: Path) -> None:
    root = tmp_path / "self_train"
    root.mkdir()
    assert find_run_for_date(root, datetime(2026, 12, 6).date()) is None
    assert main(["--date", "2026-12-06", "--runs-root", str(root)]) == 2


def test_clean_night(tmp_path: Path) -> None:
    root = tmp_path / "self_train"
    run = _mk_run(root, "run_20261206_0201", rounds=8,
                  mtime=datetime(2026, 12, 6, 3, 55))
    r = evaluate(run, max_rounds=8, deadline=datetime(2026, 12, 6, 4, 10))
    assert r.ok and r.rounds_done == 8 and r.report_files == 8 and r.paused is True


def test_too_many_rounds(tmp_path: Path) -> None:
    run = _mk_run(tmp_path, "run_20261206_0201", rounds=9)
    r = evaluate(run, max_rounds=8)
    assert not r.ok and any("轮数超限" in f for f in r.failures)


def test_paused_not_written_back(tmp_path: Path) -> None:
    run = _mk_run(tmp_path, "run_20261206_0201", rounds=4, paused=False)
    r = evaluate(run, max_rounds=8)
    assert not r.ok and any("paused 未写回" in f for f in r.failures)


def test_exit_after_deadline(tmp_path: Path) -> None:
    run = _mk_run(tmp_path, "run_20261206_0201", rounds=8,
                  mtime=datetime(2026, 12, 6, 4, 40))
    r = evaluate(run, max_rounds=8, deadline=datetime(2026, 12, 6, 4, 10))
    assert not r.ok and any("退出超时" in f for f in r.failures)


def test_missing_reports(tmp_path: Path) -> None:
    run = _mk_run(tmp_path, "run_20261206_0201", rounds=6, reports=4)
    r = evaluate(run, max_rounds=8)
    assert not r.ok and any("报告缺轮" in f for f in r.failures)


def test_cli_pass_and_fail(tmp_path: Path, capsys) -> None:
    root = tmp_path / "self_train"
    _mk_run(root, "run_20261206_0201", rounds=8, mtime=datetime(2026, 12, 6, 3, 50))
    assert main(["--date", "2026-12-06", "--runs-root", str(root)]) == 0
    assert "OK" in capsys.readouterr().out

    _mk_run(root, "run_20261207_0201", rounds=10, mtime=datetime(2026, 12, 7, 3, 50))
    assert main(["--date", "2026-12-07", "--runs-root", str(root)]) == 1
    assert "轮数超限" in capsys.readouterr().out


# ---------------------------------------------------------------- 续跑场景
def test_resumed_run_is_found_by_round_timestamps(tmp_path: Path) -> None:
    """续跑沿用旧 run 目录名（前一天 08:48），不能因此判成「窗口没启动」。"""
    root = tmp_path / "self_train"
    resumed = _mk_run(
        root, "run_20261205_0848", rounds=8, first_round=46,
        started_at=datetime(2026, 12, 6, 2, 5).astimezone(),
        mtime=datetime(2026, 12, 6, 3, 50),
    )
    history = "".join(
        json.dumps({"round": i,
                    "started_at": datetime(2026, 12, 5, 9, 0).astimezone().isoformat()}) + "\n"
        for i in range(1, 46)
    )
    with (resumed / "rounds.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(history)

    found = find_run_for_date(root, datetime(2026, 12, 6).date())
    assert found == resumed


def test_window_scoped_round_count_ignores_history(tmp_path: Path) -> None:
    """同一个 rounds.jsonl 里 45 轮历史 + 8 轮本窗口，只应算 8 轮。"""
    root = tmp_path / "self_train"
    run = _mk_run(root, "run_20261205_0848", rounds=8, first_round=46,
                  started_at=datetime(2026, 12, 6, 2, 5).astimezone())
    # 手工补 45 条前一天的历史轮次
    history = "".join(
        json.dumps({"round": i, "started_at": datetime(2026, 12, 5, 9, 0).astimezone().isoformat()}) + "\n"
        for i in range(1, 46)
    )
    with (run / "rounds.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(history)

    r = evaluate(run, max_rounds=8,
                 window_start=datetime(2026, 12, 6, 2, 0).astimezone())
    assert r.rounds_total == 53
    assert r.rounds_done == 8
    assert r.first_round_no == 46
    assert r.report_files == 8
    assert not any("轮数超限" in f for f in r.failures)
    assert not any("报告缺轮" in f for f in r.failures)


# ---------------------------------------------------------------- 训练进度摘要
def test_score_progress_mixed_formats() -> None:
    rows = [
        {"round": 1, "promoted": True},                                   # 老格式无 score
        {"round": 2, "score": {"score": 0.8383}, "baseline_score": 0.8383},
        {"round": 3, "score": {"score": 0.9042}, "baseline_score": 0.9042},
        {"round": 4, "score": {"score": 0.9042}, "baseline_score": 0.9042},
        {"round": 5, "score": {"score": 0.6042}, "baseline_score": 0.9042},
    ]
    p = score_progress(rows)
    assert p["scored"] == 4 and p["unscored"] == 1
    assert p["distinct"] == [0.6042, 0.8383, 0.9042]
    assert p["latest"] == 0.6042 and p["latest_round"] == 5
    assert p["best"] == 0.9042
    assert p["collapses"] == 1
    assert p["promoted"] == 0  # 老格式那条没有 score，不算晋升


def test_score_progress_plateau_streak_trailing_only() -> None:
    rows = [{"round": i, "score": {"score": s}} for i, s in
            enumerate([0.85, 0.90, 0.9042, 0.9042, 0.9042], start=1)]
    assert score_progress(rows)["plateau_streak"] == 3
    rows.append({"round": 6, "score": {"score": 0.80}})
    assert score_progress(rows)["plateau_streak"] == 1


def test_score_progress_promoted_requires_score() -> None:
    rows = [
        {"round": 1, "promoted": True},                                   # 早期 schema-only
        {"round": 2, "score": {"score": 0.95}, "promoted": True},
        {"round": 3, "score": {"score": 0.96}, "promoted": False},
    ]
    assert score_progress(rows)["promoted"] == 1


def test_score_progress_empty() -> None:
    p = score_progress([{"round": 1}, {"round": 2}])
    assert p == {"scored": 0, "unscored": 2, "promoted": 0, "distinct": [],
                 "latest": None, "latest_round": None, "best": None,
                 "plateau_streak": 0, "collapses": 0}


def test_format_report_includes_progress(tmp_path: Path) -> None:
    run = _mk_run(tmp_path, "run_20261206_0201", rounds=3, paused=True)
    rows = [{"round": 1, "score": {"score": 0.9042}, "baseline_score": 0.9042},
            {"round": 2, "score": {"score": 0.9042}, "baseline_score": 0.9042},
            {"round": 3, "score": {"score": 0.6042}, "baseline_score": 0.9042}]
    (run / "rounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    r = evaluate(run, max_rounds=8)
    assert r.progress["scored"] == 3 and r.progress["collapses"] == 1
    from ops.check_night import format_report
    text = format_report(r)
    assert "进度 有分 3 轮" in text and "暴跌 1 次" in text and "晋升 0" in text


def test_format_report_without_score_has_no_progress(tmp_path: Path) -> None:
    run = _mk_run(tmp_path, "run_20261206_0201", rounds=2)
    r = evaluate(run, max_rounds=8)
    from ops.check_night import format_report
    assert "进度" not in format_report(r)


def test_cli_json_includes_progress(tmp_path: Path, capsys) -> None:
    root = tmp_path / "self_train"
    run = _mk_run(root, "run_20261206_0201", rounds=2, mtime=datetime(2026, 12, 6, 3, 50))
    rows = [{"round": 1, "score": {"score": 0.9}, "baseline_score": 0.9},
            {"round": 2, "score": {"score": 0.9}, "baseline_score": 0.9}]
    (run / "rounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # 重写 rounds.jsonl 会把 mtime 刷成现在，必须补回窗口内时间，否则会判退出超时
    ts = datetime(2026, 12, 6, 3, 50).timestamp()
    os.utime(run / "rounds.jsonl", (ts, ts))
    assert main(["--date", "2026-12-06", "--runs-root", str(root), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["progress"]["scored"] == 2
    assert payload["progress"]["plateau_streak"] == 2


def test_warning_zero_promotion_after_many_scored(tmp_path: Path) -> None:
    run = _mk_run(tmp_path, "run_20261206_0201", rounds=12, paused=True)
    rows = [{"round": i, "score": {"score": 0.9042}, "baseline_score": 0.9042}
            for i in range(1, 13)]
    (run / "rounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    r = evaluate(run, max_rounds=12)
    assert r.ok  # 提示不升级成失败
    assert any("0 晋升" in w for w in r.warnings)
    assert any("12 轮同分" in w for w in r.warnings)
    from ops.check_night import format_report
    assert "提示：" in format_report(r)


def test_no_warning_when_few_rounds(tmp_path: Path) -> None:
    run = _mk_run(tmp_path, "run_20261206_0201", rounds=2, paused=True)
    rows = [{"round": i, "score": {"score": 0.9}, "baseline_score": 0.9}
            for i in range(1, 3)]
    (run / "rounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    r = evaluate(run, max_rounds=8)
    assert r.ok and r.warnings == []
