"""蒸馏 ETA/停滞视图单测：唯一 hash 计数、近 3 轮加权速率、会话切分、停滞阈值可配。

口径来源：``hashes.jsonl`` 每条样本的 ``at``（唯一 hash 即累计条数）、
``manifest.json`` 的 target/per_sample_s、``distill_session_last.log`` 的 progress 行。
不构造真实蒸馏，只用夹具复现「窗口轮次」的形态。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ops.check_night import distill_sessions, distill_state, format_distill, main

TZ = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 7, 9, 0, tzinfo=TZ)


def _iso(ts: datetime) -> str:
    return ts.astimezone(TZ).isoformat(timespec="seconds")


def _mk_batch(tmp_path: Path, samples: list[tuple[str, datetime]],
              *, target: int = 2000, per_sample: float | None = None,
              stop_reason: str = "budget") -> Path:
    batch = tmp_path / "data" / "reports" / "qwen_tuning" / "distill_batch"
    batch.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"hash": h, "task": "kb_qa", "at": _iso(ts)}, ensure_ascii=False)
             for h, ts in samples]
    (batch / "hashes.jsonl").write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
    manifest = {"target": target, "done": len(samples), "per_sample_s": per_sample,
                "stop_reason": stop_reason, "completed": len(samples) >= target}
    (batch / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False),
                                        encoding="utf-8")
    return batch


def _mk_log(tmp_path: Path, lines: list[str]) -> None:
    logs = tmp_path / "data" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "distill_session_last.log").write_text("".join(l + "\n" for l in lines),
                                                  encoding="utf-8")


def _session(prefix: str, count: int, start: datetime, step_s: int) -> list[tuple[str, datetime]]:
    return [(f"{prefix}-{i}", start + timedelta(seconds=step_s * i)) for i in range(count)]


def test_counts_unique_hashes_not_lines(tmp_path: Path) -> None:
    base = NOW - timedelta(minutes=5)
    samples = _session("a", 4, base, 20)
    # 同一个 hash 重复登记 2 次：累计仍是 4 条，不虚增
    lines = samples + [samples[0], samples[2]]
    batch = tmp_path / "data" / "reports" / "qwen_tuning" / "distill_batch"
    batch.mkdir(parents=True)
    (batch / "hashes.jsonl").write_text(
        "".join(json.dumps({"hash": h, "at": _iso(ts)}) + "\n" for h, ts in lines),
        encoding="utf-8")
    (batch / "manifest.json").write_text(json.dumps({"target": 2000, "done": 4}),
                                        encoding="utf-8")
    st = distill_state(tmp_path, now=NOW)
    assert st["done"] == 4 and st["remaining"] == 1996


def test_recent_three_sessions_only(tmp_path: Path) -> None:
    """更早的 6.8 秒/条那一轮不能算进「最近 3 轮」。"""
    old = _session("old", 30, NOW - timedelta(hours=8), 7)
    s1 = _session("s1", 10, NOW - timedelta(hours=3), 20)
    s2 = _session("s2", 10, NOW - timedelta(hours=2), 25)
    s3 = _session("s3", 10, NOW - timedelta(minutes=4), 20)
    _mk_batch(tmp_path, old + s1 + s2 + s3)
    st = distill_state(tmp_path, now=NOW)
    assert len(st["sessions"]) == 3
    assert [s["added"] for s in st["sessions"]] == [10, 10, 10]
    # 加权：span 之和 / 条间隔之和 = (180+225+180)/(9+9+9) = 585/27 ≈ 21.7
    assert st["rate_s_per_sample"] == 21.7
    assert st["latest_rate_s_per_sample"] == 20.0
    # ETA 用加权速率：(2000-60)*585/27 ≈ 42033s
    assert st["eta_s"] == 42033.0


def test_session_gap_splits_runs(tmp_path: Path) -> None:
    times = [NOW - timedelta(hours=2, minutes=i * 2) for i in range(3)]  # 2 分钟一条
    times += [NOW - timedelta(minutes=5, seconds=-i * 20) for i in range(3)]
    sessions = distill_sessions(times, gap_minutes=30)
    assert len(sessions) == 2
    assert [s["added"] for s in sessions] == [3, 3]


def test_stall_when_idle_over_threshold(tmp_path: Path) -> None:
    samples = _session("a", 5, NOW - timedelta(minutes=180), 20)
    _mk_batch(tmp_path, samples)
    st = distill_state(tmp_path, now=NOW, stall_minutes=90)
    assert st["stalled"] is True and st["status"] == "stalled"
    assert 178 <= st["idle_minutes"] <= 180
    assert "疑似停滞" in format_distill(st)


def test_stall_threshold_is_configurable(tmp_path: Path, monkeypatch, capsys) -> None:
    import ops.check_night as mod

    real_now = datetime.now(TZ)
    samples = _session("a", 5, real_now - timedelta(minutes=30), 20)
    _mk_batch(tmp_path, samples)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    assert main(["--distill", "--stall-minutes", "20"]) == 1
    assert "STALL" in capsys.readouterr().out
    assert main(["--distill", "--stall-minutes", "60"]) == 0
    assert "OK" in capsys.readouterr().out


def test_completed_is_never_stalled(tmp_path: Path) -> None:
    samples = _session("a", 10, NOW - timedelta(hours=5), 20)
    _mk_batch(tmp_path, samples, target=10)
    st = distill_state(tmp_path, now=NOW, stall_minutes=5)
    assert st["completed"] is True and st["stalled"] is False and st["status"] == "done"
    assert st["remaining"] == 0


def test_progress_line_counts_as_activity(tmp_path: Path) -> None:
    """hashes 停在 3 小时前，但会话日志里刚落了成功样本 → 不算停滞。"""
    samples = _session("a", 5, NOW - timedelta(hours=3), 20)
    _mk_batch(tmp_path, samples)
    _mk_log(tmp_path, [
        f"[{_iso(NOW - timedelta(minutes=2))}] progress 5/2000 task=kb_qa attempt=5 this=19.4s dup=0 fail=0",
        "  \"valid_rate\": 0.758,",  # 收尾 JSON 不能被当成活动
    ])
    st = distill_state(tmp_path, now=NOW, stall_minutes=90)
    assert st["last_activity"] == _iso(NOW - timedelta(minutes=2))
    assert st["idle_minutes"] == 2.0
    assert st["stalled"] is False


def test_missing_data_exit_2(tmp_path: Path, monkeypatch, capsys) -> None:
    """没有 manifest/hashes：不算停滞（读不到 ≠ 死了），退出码 2 让人知道没数据。"""
    import ops.check_night as mod

    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    assert main(["--distill"]) == 2
    assert "NONE" in capsys.readouterr().out
    st = distill_state(tmp_path, now=NOW)
    assert st["status"] == "unknown" and st["stalled"] is False
    assert "无成功时刻" in format_distill(st)


def test_cli_json_has_watchdog_keys(tmp_path: Path, monkeypatch, capsys) -> None:
    import ops.check_night as mod

    samples = _session("a", 6, datetime.now(TZ) - timedelta(minutes=10), 20)
    _mk_batch(tmp_path, samples)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    assert main(["--distill", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    for key in ("done", "target", "remaining", "rate_s_per_sample", "eta_s",
                "stalled", "status", "idle_minutes"):
        assert key in payload
