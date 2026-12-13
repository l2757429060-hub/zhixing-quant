"""自训练循环的监视模块（watchdog）。

只做三件事：看着、判断、必要时代为拉起。

判断依据：
- `data/reports/qwen_tuning/self_train/loop.pid` 里的进程是否还活着；
- 最新 `run_*/heartbeat.json` 的心跳有多久没更新；
- `rounds.jsonl` 最近几轮是不是连续报错。

处理方式：进程死了或心跳超时 -> 重读控制面（control.json），未暂停才杀掉残留
进程树、释放 8081/8082、按原参数重启循环；人工 paused 期间只记 skip_paused，
绝不补跑。状态落盘到 `data/reports/qwen_tuning/self_train/watchdog/status.json`，
事件追加到同目录 `events.jsonl`，方便随时 `--once` 看一次。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from qwen_tuning import train_control

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
PID_FILE = RUN_ROOT / "loop.pid"
WATCH_ROOT = RUN_ROOT / "watchdog"
STATUS = WATCH_ROOT / "status.json"
EVENTS = WATCH_ROOT / "events.jsonl"
OUT_LOG = PROJECT_ROOT / "data" / "logs" / "self_train.out.log"
ERR_LOG = PROJECT_ROOT / "data" / "logs" / "self_train.err.log"
MAIN_PY = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
#: 子进程入口模块（测试可换成 stub 脚本，严禁在测试里拉起真实 self_train_loop）
CHILD_MODULE = "qwen_tuning.self_train_loop"


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def kill_tree(pid: int) -> None:
    if pid_alive(pid):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True, timeout=30)


def stop_port(port: int) -> None:
    cmd = (
        f"$p=(Get-NetTCPConnection -LocalPort {port} -State Listen "
        "-ErrorAction SilentlyContinue).OwningProcess | Select-Object -First 1; "
        "if ($p) { $p }"
    )
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd],
                                      text=True, timeout=20).strip()
        pid = int(out.splitlines()[-1]) if out else 0
    except Exception:  # noqa: BLE001
        pid = 0
    if pid:
        kill_tree(pid)


def latest_run_dir(run_root: Path | None = None) -> Path | None:
    if run_root is None:
        run_root = RUN_ROOT
    if not run_root.exists():
        return None
    dirs = [p for p in run_root.glob("run_*") if p.is_dir()]
    return max(dirs, key=lambda p: p.stat().st_mtime) if dirs else None


def discover_loop_pid() -> int:
    """没有 pid 文件时（手起的老循环）按命令行找一下。"""
    cmd = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Where-Object { $_.CommandLine -like '*qwen_tuning.self_train_loop*' } | "
        "Select-Object -First 1 -ExpandProperty ProcessId"
    )
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd],
                                      text=True, timeout=25).strip()
        return int(out.splitlines()[-1]) if out else 0
    except Exception:  # noqa: BLE001
        return 0


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=15,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def tail_rounds(run_dir: Path | None, limit: int = 5) -> list[dict[str, Any]]:
    if not run_dir:
        return []
    path = run_dir / "rounds.jsonl"
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return rows


class Watchdog:
    def __init__(self, args: argparse.Namespace,
                 run_root: str | Path | None = None,
                 watch_root: str | Path | None = None,
                 pid_file: str | Path | None = None,
                 out_log: str | Path | None = None,
                 err_log: str | Path | None = None,
                 main_py: str | Path | None = None,
                 child_module: str | None = None,
                 child_script: str | Path | None = None):
        self.args = args
        self.restarts = 0
        self.last_restart = 0.0
        self.run_root = Path(run_root) if run_root else RUN_ROOT
        self.watch_root = Path(watch_root) if watch_root else WATCH_ROOT
        self.pid_file = Path(pid_file) if pid_file else PID_FILE
        self.status_file = self.watch_root / "status.json"
        self.events_file = self.watch_root / "events.jsonl"
        self.out_log = Path(out_log) if out_log else OUT_LOG
        self.err_log = Path(err_log) if err_log else ERR_LOG
        self.main_py = Path(main_py) if main_py else MAIN_PY
        self.child_module = child_module or CHILD_MODULE
        self.child_script = Path(child_script) if child_script else None
        self.watch_root.mkdir(parents=True, exist_ok=True)

    # ---------- 观测 ----------
    def latest_run_dir(self) -> Path | None:
        return latest_run_dir(self.run_root)

    def inspect(self) -> dict[str, Any]:
        pid_info = read_json(self.pid_file) or {}
        pid = int(pid_info.get("pid") or 0)
        if pid and not pid_alive(pid):
            pid = 0
        if not pid:
            pid = discover_loop_pid()
        run_dir = self.latest_run_dir()
        heartbeat = read_json(run_dir / "heartbeat.json") if run_dir else None

        alive = pid_alive(pid)
        status: dict[str, Any] = {
            "checked_at": now(),
            "pid": pid,
            "pid_alive": alive,
            "run_dir": str(run_dir) if run_dir else None,
            "round": None,
            "stage": None,
            "heartbeat_age_s": None,
            "rounds": 0,
            "gpu_used_mib": gpu_used_mib(),
        }
        if heartbeat:
            status["round"] = heartbeat.get("round")
            status["stage"] = heartbeat.get("stage")
            try:
                stamp = datetime.fromisoformat(heartbeat["updated_at"])
                status["heartbeat_age_s"] = round((datetime.now().astimezone() - stamp).total_seconds(), 1)
            except Exception:  # noqa: BLE001
                pass
        rounds_path = (run_dir / "rounds.jsonl") if run_dir else None
        if status["heartbeat_age_s"] is None and rounds_path and rounds_path.exists():
            # 老循环没有心跳，用 rounds.jsonl 的写入时间兜底
            status["stage"] = status["stage"] or "legacy"
            status["heartbeat_age_s"] = round(time.time() - rounds_path.stat().st_mtime, 1)
        rounds = tail_rounds(run_dir, 5)
        status["rounds"] = (
            len([ln for ln in rounds_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
            if rounds_path and rounds_path.exists() else 0
        )
        status["recent"] = [
            {"round": r.get("round"), "promoted": r.get("promoted"), "error": r.get("error")}
            for r in rounds
        ]
        status["consecutive_errors"] = 0
        for row in reversed(rounds):
            if row.get("error"):
                status["consecutive_errors"] += 1
            else:
                break
        return status

    # ---------- 判断 ----------
    def verdict(self, st: dict[str, Any]) -> str:
        if st["stage"] == "done" and not st["pid_alive"]:
            return "finished"
        if st["pid_alive"]:
            age = st["heartbeat_age_s"]
            if age is not None and age > self.args.stall_timeout:
                return "stalled"
            if st["consecutive_errors"] >= 3:
                return "error_loop"
            return "running"
        # 进程没了
        if st["stage"] == "done":
            return "finished"
        return "dead"

    # ---------- 处置 ----------
    def build_command(self) -> list[str]:
        """组装拉起子进程的命令行；默认入口是真实训练循环，测试可换成 stub 脚本。"""
        if self.child_script:
            entry: list[str] = [str(self.main_py), str(self.child_script)]
        else:
            entry = [str(self.main_py), "-m", self.child_module]
        cmd = entry + [
            "--samples", str(self.args.samples),
            # 重启后接着上一个 run 跑：轮次编号与已产出因子都不丢，避免反复重学同一批因子
            "--resume",
            "--max-rounds", str(self.args.max_rounds),
        ]
        if self.args.until:
            cmd += ["--until", self.args.until]
        else:
            cmd += ["--hours", str(self.args.hours)]
        if self.args.baseline:
            cmd += ["--baseline"]
        return cmd

    def restart(self, reason: str) -> None:
        if self.args.no_restart:
            return

        # 所有重启分支（stalled / dead / error_loop）都汇聚到这里；暂停是最高优先级
        # 门控，先于冷却与次数上限判断：control.json 的 paused=true 时绝不拉起、不
        # 清理端口，只记一条 skip_paused（带触发原因）继续观察，避免暂停期间把积压
        # 轮次一次性补跑，也避免被冷却窗口静默吞掉跳过记录。
        run_dir = self.latest_run_dir()
        control = train_control.load(run_dir)
        if control.get("paused"):
            self.event({"action": "skip_paused", "reason": reason, "paused": True})
            return

        if self.restarts >= self.args.max_restarts:
            self.event({"action": "give_up", "reason": reason, "restarts": self.restarts})
            return
        if time.monotonic() - self.last_restart < self.args.cooldown:
            return

        self.event({"action": "restart_requested", "reason": reason})
        pid_info = read_json(self.pid_file) or {}
        kill_tree(int(pid_info.get("pid") or 0))
        stop_port(8081)
        stop_port(8082)
        time.sleep(self.args.cooldown)

        cmd = self.build_command()
        self.out_log.parent.mkdir(parents=True, exist_ok=True)
        with self.out_log.open("a", encoding="utf-8") as out, self.err_log.open("a", encoding="utf-8") as err:
            out.write(f"\n===== watchdog restart {now()} reason={reason} =====\n")
            subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=out, stderr=err,
                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        self.restarts += 1
        self.last_restart = time.monotonic()
        self.event({"action": "restarted", "reason": reason, "restarts": self.restarts,
                    "cmd": " ".join(cmd)})

    def event(self, payload: dict[str, Any]) -> None:
        payload = {"at": now(), **payload}
        with self.events_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    # ---------- 主循环 ----------
    def deadline(self) -> datetime:
        if self.args.until:
            h, m = (int(x) for x in self.args.until.split(":"))
            target = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
            if target <= datetime.now():
                target += timedelta(days=1)
            return target
        return datetime.now() + timedelta(hours=self.args.hours)

    def loop(self) -> int:
        end = self.deadline()
        print(f"watchdog until {end.isoformat()}", flush=True)
        while datetime.now() < end:
            st = self.inspect()
            state = self.verdict(st)
            st["state"] = state
            st["restarts"] = self.restarts
            write_json(self.status_file, st)
            if state in {"stalled", "dead", "error_loop"}:
                self.restart(f"{state} pid={st['pid']} stage={st['stage']} age={st['heartbeat_age_s']}")
            elif state == "finished":
                self.event({"action": "finished", "rounds": st["rounds"]})
                return 0
            time.sleep(self.args.interval)
        write_json(self.status_file, {**self.inspect(), "state": "watchdog_timeout", "restarts": self.restarts})
        return 0

    def once(self) -> int:
        st = self.inspect()
        state = self.verdict(st)
        st["state"] = state
        write_json(self.status_file, {**st, "restarts": self.restarts})
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return 0 if state in {"running", "finished"} else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="自训练循环监视器")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--stall-timeout", type=int, default=900, help="心跳超过这么多秒没更新算卡死")
    parser.add_argument("--cooldown", type=int, default=60, help="重启前等待秒数")
    parser.add_argument("--max-restarts", type=int, default=8)
    parser.add_argument("--until", default="07:00")
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--samples", type=int, default=12)
    # 有界轮次：默认只跑 20 轮，避免 watchdog 重启时把暂停期间积压的轮次一次性补跑
    parser.add_argument("--max-rounds", type=int, default=20)
    parser.add_argument("--baseline", action="store_true", default=True)
    parser.add_argument("--no-restart", action="store_true", help="只监视不拉起")
    parser.add_argument("--once", action="store_true", help="只检查一次，异常时退出码 1")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    dog = Watchdog(args)
    return dog.once() if args.once else dog.loop()


if __name__ == "__main__":
    raise SystemExit(main())
