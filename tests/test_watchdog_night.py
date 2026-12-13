"""tests/test_watchdog_night.py — q-325：watchdog 的夜训（02:00）心跳检测。

背景：12-07 凌晨 02:00 计划任务没触发，LastRunTime 停在 12-06，但当晚看板全绿——
没有任何一段在问「计划任务本身跑没跑」。这里钉住 night_train_safe 的六种状态，
尤其是「今天没跑」必须报 warn；同时钉住 pause 哨兵与任务实际状态不一致时的 mismatch。
全部用假 schtasks 输出与 tmp 目录，不读真实计划任务。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TZ8 = timezone(timedelta(hours=8))


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_watchdog_night_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()


def _info(*, probed: bool = True, status: str = "Ready",
          last_run: str = "2026/12/6 2:00:01", last_result: str = "1") -> dict:
    return {"task": wd.NIGHT_TASK, "probed": probed, "rc": 0, "status": status,
            "last_run": last_run, "last_result": last_result,
            "next_run": "2026/12/8 2:00:00"}


def _run(at: datetime, info: dict, tmp_path: Path, *, paused: bool = False) -> dict:
    runs = tmp_path / "self_train"
    runs.mkdir(exist_ok=True)
    pause = tmp_path / ".modeltrain_paused"
    if paused:
        pause.write_text("人工停线\n", encoding="utf-8")
    elif pause.exists():
        pause.unlink()
    return wd.night_train_safe(at=at, query=lambda: info,
                               runs_root=runs, pause_path=pause)


def test_missing_today_reports_warn(tmp_path):
    """12-07 08:10：今天没有 run 目录、LastRunTime 停在 12-06 → missing + warn。"""
    block = _run(datetime(2026, 12, 7, 8, 10), _info(), tmp_path)
    assert block["state"] == "missing"
    assert block["warn"] is True
    assert "今日 2026-12-07 无 run 目录" in block["why"]
    assert "LastRunTime=2026/12/6 2:00:01" in block["why"]
    assert block["last_run_today"] is False


def test_ok_when_today_run_dir_exists(tmp_path):
    """有 run_20261207_0200 目录就算跑过，哪怕 LastRunTime 还没刷新。"""
    runs = tmp_path / "self_train"
    runs.mkdir()
    (runs / "run_20261207_0200").mkdir()
    block = wd.night_train_safe(at=datetime(2026, 12, 7, 8, 10), query=lambda: _info(),
                                runs_root=runs, pause_path=tmp_path / ".none")
    assert block["state"] == "ok" and block["warn"] is False
    assert block["today_runs"] == 1


def test_ok_when_last_run_is_today(tmp_path):
    block = _run(datetime(2026, 12, 7, 8, 10),
                 _info(last_run="2026/12/7 2:00:01"), tmp_path)
    assert block["state"] == "ok" and block["warn"] is False


def test_pending_before_grace_point(tmp_path):
    """02:10 还没到宽限点，不能因为 LastRunTime 没刷新就判缺。"""
    block = _run(datetime(2026, 12, 7, 2, 10), _info(), tmp_path)
    assert block["state"] == "pending" and block["warn"] is False
    assert "宽限点" in block["why"]


def test_paused_and_disabled_is_expected(tmp_path):
    """哨兵存在且任务确实 Disabled：人工停线，属预期，不 warn。"""
    block = _run(datetime(2026, 12, 7, 8, 10),
                 _info(status="Disabled", last_run="2026/12/6 2:00:01"),
                 tmp_path, paused=True)
    assert block["state"] == "paused" and block["warn"] is False
    assert block["paused"] is True and block["disabled"] is True


def test_paused_but_task_enabled_is_mismatch(tmp_path):
    """哨兵说停线、任务却还是 Ready：下个 02:00 会自己起，必须 warn。"""
    block = _run(datetime(2026, 12, 7, 8, 10), _info(status="Ready"), tmp_path, paused=True)
    assert block["state"] == "mismatch" and block["warn"] is True
    assert "下个 02:00 会自己起" in block["why"]
    assert "LastRunTime=2026/12/6 2:00:01" in block["why"]


def test_unknown_when_schtasks_unreachable(tmp_path):
    block = _run(datetime(2026, 12, 7, 8, 10),
                 {"task": wd.NIGHT_TASK, "probed": False, "error": "OSError: schtasks"},
                 tmp_path)
    assert block["state"] == "unknown" and block["warn"] is False
    assert "schtasks" in block["why"]


def test_probe_exception_does_not_break_watchdog(tmp_path):
    """query 自己抛异常也要落成 unknown，不能让整轮巡检崩掉。"""
    def boom():
        raise RuntimeError("schtasks 挂了")

    block = wd.night_train_safe(at=datetime(2026, 12, 7, 8, 10), query=boom,
                                runs_root=tmp_path, pause_path=tmp_path / ".none")
    assert block["state"] == "unknown" and block["warn"] is False
    assert "RuntimeError" in block["why"]


def test_task_date_accepts_slash_and_dash():
    assert wd._task_date("2026/12/6 2:00:01").isoformat() == "2026-12-06"
    assert wd._task_date("2026-12-07 02:00:01").isoformat() == "2026-12-07"
    assert wd._task_date("1999/11/30 0:00:00").isoformat() == "1999-11-30"
    assert wd._task_date("") is None


def test_log_line_carries_evidence(tmp_path):
    block = _run(datetime(2026, 12, 7, 8, 10), _info(), tmp_path)
    line = wd.night_train_log_line(block, datetime(2026, 12, 7, 8, 10, 3))
    assert "[2026-12-07 08:10:03] WARNING night_train missing" in line
    for piece in ("last=2026/12/6 2:00:01", "result=1", "status=Ready",
                  "paused=False", "runs_today=0"):
        assert piece in line


# ---- q-345：蒸馏停滞只读快照复用 check_night.distill_state，三态不许混 ----

def _distill_root(tmp_path: Path, *, hashes: list[tuple[str, str]],
                  target: int = 100, done: int = 10) -> Path:
    batch = tmp_path / "data" / "reports" / "qwen_tuning" / "distill_batch"
    batch.mkdir(parents=True)
    (batch / "manifest.json").write_text(
        json.dumps({"target": target, "done": done}), encoding="utf-8")
    if hashes:
        (batch / "hashes.jsonl").write_text(
            "\n".join(json.dumps({"hash": h, "at": at}) for h, at in hashes) + "\n",
            encoding="utf-8")
    return tmp_path


def test_distill_stalled_when_idle_over_threshold(tmp_path):
    root = _distill_root(tmp_path, hashes=[("h1", "2026-12-07T07:00:00+08:00")],
                         target=100, done=1)
    st = wd.distill_state(stall_minutes=30, root=root,
                          now_dt=datetime(2026, 12, 7, 8, 0, tzinfo=TZ8))
    assert st["status"] == "stalled" and st["stalled"] is True
    assert st["idle_minutes"] == 60.0 and st["stale_h"] == 1.0
    assert st["stall_minutes"] == 30.0


def test_distill_running_when_recent_activity(tmp_path):
    root = _distill_root(tmp_path, hashes=[("h1", "2026-12-07T07:55:00+08:00")],
                         target=100, done=1)
    st = wd.distill_state(stall_minutes=30, root=root,
                          now_dt=datetime(2026, 12, 7, 8, 0, tzinfo=TZ8))
    assert st["status"] == "running" and st["stalled"] is False
    assert st["idle_minutes"] == 5.0


def test_distill_unknown_without_any_timestamp(tmp_path):
    root = _distill_root(tmp_path, hashes=[], target=100, done=0)
    st = wd.distill_state(stall_minutes=30, root=root,
                          now_dt=datetime(2026, 12, 7, 8, 0, tzinfo=TZ8))
    assert st["status"] == "unknown" and st["stalled"] is False
    assert st["idle_minutes"] is None and st["stale_h"] is None


def test_distill_warn_line_carries_evidence():
    st = {"done": 1157, "target": 2000, "idle_minutes": 128.5,
          "stall_minutes": 90.0, "eta_s": 3600}
    line = wd.distill_log_line(st, datetime(2026, 12, 7, 8, 10, 3))
    assert line.startswith("[2026-12-07 08:10:03] WARNING distill stalled")
    for piece in ("1157/2000", "128.5 分钟", "阈值 90.0 分钟", "ETA 3600s", "8081"):
        assert piece in line

