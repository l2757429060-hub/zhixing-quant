"""进程守护单元测试"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from datetime import datetime, timedelta

from utils.process_guard import (
    ProcessGuard, list_all_processes, LOCK_DIR, MAX_CONSECUTIVE_FAILURES,
)


@pytest.fixture(autouse=True)
def clean_lock_dir(tmp_path, monkeypatch):
    """每个测试使用独立锁目录"""
    lock_dir = tmp_path / "process_guard"
    monkeypatch.setattr("utils.process_guard.LOCK_DIR", lock_dir)
    yield
    # 清理所有锁文件
    import glob
    for f in lock_dir.glob("*.lock"):
        f.unlink(missing_ok=True)


class TestProcessGuardContext:

    def test_enter_exit_success(self):
        guard = ProcessGuard("test_success")
        with guard:
            assert guard._acquired is True
            assert guard._lock_file.exists()
        assert guard._acquired is False
        assert not guard._lock_file.exists()

    def test_heartbeat_writes_file(self):
        guard = ProcessGuard("test_hb")
        with guard:
            guard.heartbeat("step1")
            assert guard._heartbeat_file.exists()
            data = json.loads(guard._heartbeat_file.read_text(encoding="utf-8"))
            assert data["message"] == "step1"

    def test_double_run_prevented(self):
        guard1 = ProcessGuard("test_double")
        guard2 = ProcessGuard("test_double")
        with guard1:
            with pytest.raises(RuntimeError, match="已有实例"):
                with guard2:
                    pass

    def test_lock_released_after_success(self):
        guard = ProcessGuard("test_release")
        with guard:
            pass
        # 锁应已释放，可以再次获取
        with guard:
            pass

    def test_status_records_success(self):
        guard = ProcessGuard("test_status_success")
        with guard:
            pass
        status = guard.get_status()
        assert status["status"] == "completed"
        assert status["total_successes"] >= 1
        assert status["consecutive_failures"] == 0

    def test_status_records_failure(self):
        guard = ProcessGuard("test_status_fail")
        try:
            with guard:
                raise ValueError("模拟失败")
        except ValueError:
            pass
        status = guard.get_status()
        assert status["status"] == "failed"
        assert status["total_failures"] >= 1
        assert status["consecutive_failures"] >= 1

    def test_consecutive_failures_trigger_alert(self, monkeypatch):
        # 预设失败状态
        guard = ProcessGuard("test_alert")
        guard._ensure_lock_dir()
        guard._status_file.write_text(json.dumps({
            "status": "failed",
            "consecutive_failures": MAX_CONSECUTIVE_FAILURES,
            "last_failure": datetime.now().isoformat(),
            "last_error": "test error",
            "total_runs": 5,
            "total_successes": 2,
            "total_failures": 3,
        }, ensure_ascii=False), encoding="utf-8")

        msg = guard.check_alert()
        assert msg is not None
        assert str(MAX_CONSECUTIVE_FAILURES) in msg

    def test_metrics(self):
        guard = ProcessGuard("test_metrics")
        with guard:
            pass
        metrics = guard.get_metrics()
        assert metrics["process"] == "test_metrics"
        assert "total_runs" in metrics
        assert "is_running" in metrics

    def test_list_all_processes(self):
        guard = ProcessGuard("test_list")
        with guard:
            processes = list_all_processes()
            assert len(processes) >= 1
            names = [p.get("_file", "") for p in processes]
            assert "test_list" in names

    def test_lock_timeout(self, monkeypatch):
        """超时锁可被新进程获取"""
        guard = ProcessGuard("test_timeout", lock_timeout_sec=0)
        guard._ensure_lock_dir()
        # 创建一个"旧"锁文件
        old_time = datetime.now() - timedelta(hours=2)
        guard._lock_file.write_text("stale lock", encoding="utf-8")
        guard._lock_file.touch()
        # 模拟旧时间戳
        import os
        os.utime(str(guard._lock_file),
                 (old_time.timestamp(), old_time.timestamp()))
        # lock_timeout=0，任何旧锁都应被清除
        guard2 = ProcessGuard("test_timeout", lock_timeout_sec=0)
        with guard2:
            assert guard2._acquired is True


class TestStaleHeartbeatAlert:
    """心跳超时告警语义：仅「运行中且心跳过期」（僵死）才告警。

    定时任务两次运行之间心跳过期属正常间隔，不应触发告警
    （否则每日管线每次首跑都会误报）。2026-09-05 巡检第6轮修复。
    """

    def _write_stale_heartbeat(self, guard):
        old = datetime.now() - timedelta(hours=3)  # > HEARTBEAT_TIMEOUT_SEC
        guard._ensure_lock_dir()
        guard._heartbeat_file.write_text(
            json.dumps({"timestamp": old.isoformat(), "message": ""}),
            encoding="utf-8")

    def test_stale_heartbeat_while_running_alerts(self):
        guard = ProcessGuard("test_stale_running")
        self._write_stale_heartbeat(guard)
        guard._status_file.write_text(json.dumps(
            {"status": "running", "consecutive_failures": 0}),
            encoding="utf-8")
        msg = guard.check_alert()
        assert msg is not None
        assert "僵死" in msg

    def test_stale_heartbeat_after_completed_no_alert(self):
        """上次运行正常结束后心跳过期 = 正常运行间隔，不告警"""
        guard = ProcessGuard("test_stale_completed")
        self._write_stale_heartbeat(guard)
        guard._status_file.write_text(json.dumps(
            {"status": "completed", "consecutive_failures": 0}),
            encoding="utf-8")
        assert guard.check_alert() is None

    def test_stale_heartbeat_after_failed_no_alert(self):
        guard = ProcessGuard("test_stale_failed")
        self._write_stale_heartbeat(guard)
        guard._status_file.write_text(json.dumps(
            {"status": "failed", "consecutive_failures": 1}),
            encoding="utf-8")
        assert guard.check_alert() is None

    def test_fresh_heartbeat_while_running_no_alert(self):
        guard = ProcessGuard("test_fresh_running")
        guard._ensure_lock_dir()
        guard._heartbeat_file.write_text(
            json.dumps({"timestamp": datetime.now().isoformat(), "message": ""}),
            encoding="utf-8")
        guard._status_file.write_text(json.dumps(
            {"status": "running", "consecutive_failures": 0}),
            encoding="utf-8")
        assert guard.check_alert() is None
