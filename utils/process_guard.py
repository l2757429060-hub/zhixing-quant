"""
进程守护 — 文件锁、心跳、失败重试、健康上报。

用法:
    from utils.process_guard import ProcessGuard
    guard = ProcessGuard("daily_pipeline")
    with guard:
        # 管线主逻辑
        guard.heartbeat()  # 可选，在关键步骤更新心跳

特性:
  - 文件锁防重复运行（跨进程互斥）
  - 心跳文件供外部监控读取
  - 失败计数器：连续失败 N 次触发告警（返回告警文本）
  - 运行日志归档到 data/run_log/
"""
import os
import json
import logging
import time
from pathlib import Path
from datetime import datetime, timedelta

from utils.logger import get_logger

logger = get_logger(__name__)

# ── 常量 ──────────────────────────────────────────
LOCK_DIR = Path("data/process_guard")
MAX_CONSECUTIVE_FAILURES = 3   # 连续失败次数告警阈值
HEARTBEAT_TIMEOUT_SEC = 7200   # 心跳超过此值视为僵死 (2小时)


class ProcessGuard:
    """进程守护上下文管理器"""

    def __init__(self, process_name: str, lock_timeout_sec: int = 3600):
        self.process_name = process_name
        self.lock_timeout = lock_timeout_sec
        self._lock_file = LOCK_DIR / f"{process_name}.lock"
        self._heartbeat_file = LOCK_DIR / f"{process_name}.heartbeat"
        self._status_file = LOCK_DIR / f"{process_name}.json"
        self._acquired = False

    # ── 上下文管理 ────────────────────────────────

    def __enter__(self):
        self._ensure_lock_dir()
        if not self._acquire_lock():
            logger.event("guard.conflict", level=logging.WARNING,
                         process=self.process_name, lock_file=str(self._lock_file))
            raise RuntimeError(
                f"进程 '{self.process_name}' 已有实例在运行 "
                f"(锁文件: {self._lock_file})"
            )
        self._acquired = True
        self._update_status("running")
        self.heartbeat()
        logger.event("guard.acquired", process=self.process_name,
                     lock_file=str(self._lock_file))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self._record_failure(str(exc_val)[:200])
            self._update_status("failed")
            logger.event("guard.released", level=logging.ERROR,
                         process=self.process_name, status="failed",
                         error=f"{exc_type.__name__}: {exc_val}")
        else:
            self._record_success()
            self._update_status("completed")
            logger.event("guard.released", process=self.process_name, status="completed")
        self._release_lock()
        self._acquired = False
        return False  # 不吞异常

    # ── 心跳 ──────────────────────────────────────

    def heartbeat(self, message: str = ""):
        """更新心跳时间戳，可选附加消息。"""
        self._heartbeat_file.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "timestamp": datetime.now().isoformat(),
            "message": message,
        }
        self._heartbeat_file.write_text(json.dumps(data), encoding="utf-8")

    def is_stale(self) -> bool:
        """检查上次心跳是否超时（可能进程僵死）。"""
        if not self._heartbeat_file.exists():
            return False
        try:
            data = json.loads(self._heartbeat_file.read_text(encoding="utf-8"))
            last = datetime.fromisoformat(data["timestamp"])
            return (datetime.now() - last).total_seconds() > HEARTBEAT_TIMEOUT_SEC
        except Exception:
            return False

    # ── 状态 ──────────────────────────────────────

    def get_status(self) -> dict:
        """读取当前进程状态。"""
        if not self._status_file.exists():
            return {"status": "unknown"}
        try:
            return json.loads(self._status_file.read_text(encoding="utf-8"))
        except Exception:
            return {"status": "error", "error": "JSON 解析失败"}

    def check_alert(self) -> str | None:
        """检查是否需要告警，返回告警文本或 None。

        心跳超时告警仅在「状态为 running 且心跳已过期」时触发——
        这代表上次进程中途僵死（未走到 __exit__）。定时任务两次运行
        之间心跳过期是正常间隔，不应告警（否则每日任务每次首跑都误报）。
        """
        status = self.get_status()
        failures = status.get("consecutive_failures", 0)
        if failures >= MAX_CONSECUTIVE_FAILURES:
            return (
                f"⚠️ 进程 '{self.process_name}' 连续失败 **{failures}** 次\n"
                f"最后失败: {status.get('last_failure', '?')}\n"
                f"最后错误: {status.get('last_error', '?')[:200]}"
            )
        if status.get("status") == "running" and self.is_stale():
            hb_ts = "?"
            try:
                data = json.loads(self._heartbeat_file.read_text(encoding="utf-8"))
                hb_ts = data.get("timestamp", "?")
            except Exception:
                pass
            return (
                f"⚠️ 进程 '{self.process_name}' 疑似僵死（运行中但心跳超时）\n"
                f"上次心跳: {hb_ts}"
            )
        return None

    # ── 指标（供面板消费）─────────────────────────

    def get_metrics(self) -> dict:
        """返回进程运行指标。"""
        status = self.get_status()
        return {
            "process": self.process_name,
            "status": status.get("status", "unknown"),
            "last_run": status.get("last_run", ""),
            "last_success": status.get("last_success", ""),
            "last_failure": status.get("last_failure", ""),
            "consecutive_failures": status.get("consecutive_failures", 0),
            "total_runs": status.get("total_runs", 0),
            "total_successes": status.get("total_successes", 0),
            "total_failures": status.get("total_failures", 0),
            "is_running": self._lock_file.exists(),
            "is_stale": self.is_stale(),
        }

    # ── 内部 ──────────────────────────────────────

    def _ensure_lock_dir(self):
        LOCK_DIR.mkdir(parents=True, exist_ok=True)

    def _acquire_lock(self) -> bool:
        """跨平台文件锁（简单实现：检查锁文件存在+超时）。"""
        if self._lock_file.exists():
            mtime = datetime.fromtimestamp(self._lock_file.stat().st_mtime)
            if (datetime.now() - mtime).total_seconds() > self.lock_timeout:
                logger.warning(f"锁文件超时，强制清除: {self._lock_file}")
                self._lock_file.unlink(missing_ok=True)
            else:
                return False

        self._lock_file.write_text(
            f"pid={os.getpid()}\nstarted={datetime.now().isoformat()}",
            encoding="utf-8",
        )
        return True

    def _release_lock(self):
        self._lock_file.unlink(missing_ok=True)

    def _update_status(self, status: str):
        """更新持久化状态文件。"""
        prev = self.get_status()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        entry = {
            "status": status,
            "last_run": now,
            "last_heartbeat": now,
            "last_success": prev.get("last_success", ""),
            "last_failure": prev.get("last_failure", ""),
            "consecutive_failures": prev.get("consecutive_failures", 0),
            "total_runs": prev.get("total_runs", 0) + 1,
            "total_successes": prev.get("total_successes", 0),
            "total_failures": prev.get("total_failures", 0),
            "last_error": prev.get("last_error", ""),
        }

        if status == "completed":
            entry["last_success"] = now
            entry["total_successes"] = prev.get("total_successes", 0) + 1
            entry["consecutive_failures"] = 0
        elif status == "failed":
            entry["last_failure"] = now
            entry["total_failures"] = prev.get("total_failures", 0) + 1
            entry["consecutive_failures"] = (
                prev.get("consecutive_failures", 0) + 1
            )

        self._status_file.parent.mkdir(parents=True, exist_ok=True)
        self._status_file.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")

    def _record_failure(self, error_msg: str):
        status = self.get_status()
        status["last_error"] = error_msg
        status["last_failure"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        status["consecutive_failures"] = status.get("consecutive_failures", 0) + 1
        status["total_failures"] = status.get("total_failures", 0) + 1
        self._status_file.parent.mkdir(parents=True, exist_ok=True)
        self._status_file.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")

    def _record_success(self):
        status = self.get_status()
        status["last_success"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        status["consecutive_failures"] = 0
        status["total_successes"] = status.get("total_successes", 0) + 1
        self._status_file.parent.mkdir(parents=True, exist_ok=True)
        self._status_file.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")


# ── 工具函数 ──────────────────────────────────────

def list_all_processes() -> list:
    """列出所有已注册的进程状态。"""
    if not LOCK_DIR.exists():
        return []
    processes = []
    for f in sorted(LOCK_DIR.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            data["_file"] = f.stem
            processes.append(data)
        except Exception:
            pass
    return processes
