"""scripts/regression_sentinel.py 单测：存档回放口径、越线判定、日志落盘。

只测「不占 GPU」的两条路（dry-run / archive-replay）；真实评分需要模型，不在单测里跑。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import regression_sentinel as rs


def _mk_run(root: Path, name: str, rounds: list[dict]) -> Path:
    run = root / name
    run.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(r) + "\n" for r in rounds)
    (run / "rounds.jsonl").write_text(lines, encoding="utf-8")
    return run


def _round(n: int, score: float) -> dict:
    return {"round": n, "score": {"score": score, "schema": score, "quality": score}}


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    run_root = tmp_path / "self_train"
    run_root.mkdir()
    baseline = tmp_path / "sentinel_baseline.md"
    baseline.write_text("# 基线\n\n- **基线综合分：0.9042**\n", encoding="utf-8")
    monkeypatch.setattr(rs, "RUN_ROOT", run_root)
    monkeypatch.setattr(rs, "BASELINE_FILE", baseline)
    monkeypatch.setattr(rs, "SENTINEL_LOG", tmp_path / "logs" / "sentinel.log")
    monkeypatch.setattr(rs, "WATCH_EVENTS", tmp_path / "events.jsonl")
    monkeypatch.setattr(rs, "ALERT_DIR", tmp_path / "alerts")
    return tmp_path


def test_read_rounds_keeps_last_n_and_skips_bad_rows(tmp_path: Path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "rounds.jsonl").write_text(
        json.dumps(_round(1, 0.90)) + "\n"
        + "{broken json\n"
        + json.dumps({"round": 2, "score": None}) + "\n"
        + json.dumps(_round(3, 0.91)) + "\n",
        encoding="utf-8",
    )
    rows = rs.read_rounds(run, 5)
    assert [r["round"] for r in rows] == [1, 3]
    assert rows[-1]["composite"] == 0.91
    assert rs.read_rounds(run, 1)[-1]["round"] == 3


def test_archive_replay_flags_historical_but_latest_ok(env: Path):
    run = _mk_run(env / "self_train", "run_a",
                  [_round(1, 0.60), _round(2, 0.9042), _round(3, 0.9042)])
    res = rs.archive_replay(run, 12, 0.05, 0.9042)
    assert res["ok"] is True
    assert res["alert"] is False
    assert res["dropped_rounds"] == [1]
    assert res["latest"]["composite"] == 0.9042
    assert res["worst"]["round"] == 1


def test_main_archive_replay_ok_writes_log(env: Path, capsys):
    _mk_run(env / "self_train", "run_b", [_round(1, 0.95), _round(2, 0.9042)])
    rc = rs.main(["--archive-replay", "2", "--reason", "weekly_archive_replay"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "run=run_b" in out and "[OK]" in out
    log = (env / "logs" / "sentinel.log").read_text(encoding="utf-8")
    assert "mode=archive-replay" in log and "reason=weekly_archive_replay" in log


def test_main_archive_replay_alert_on_latest(env: Path, capsys):
    _mk_run(env / "self_train", "run_c", [_round(1, 0.9042), _round(2, 0.80)])
    rc = rs.main(["--archive-replay", "2"])
    assert rc == 2
    assert "[ALERT]" in capsys.readouterr().out
    events = (env / "events.jsonl").read_text(encoding="utf-8")
    assert "regression_alert" in events and "archive-replay" in events
    assert list((env / "alerts").glob("alerts_*.log"))


def test_main_archive_replay_without_rounds(env: Path, capsys):
    _mk_run(env / "self_train", "run_d", [])
    rc = rs.main(["--archive-replay"])
    assert rc == 1
    assert "[NO_ROUNDS]" in capsys.readouterr().out
