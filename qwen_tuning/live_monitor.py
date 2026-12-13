r"""自训练实时看板：只读，不干扰训练。

用法：
    .\.venv\Scripts\python.exe -m qwen_tuning.live_monitor
    .\.venv\Scripts\python.exe -m qwen_tuning.live_monitor --interval 2
    .\.venv\Scripts\python.exe -m qwen_tuning.live_monitor --once
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
WATCH_STATUS = RUN_ROOT / "watchdog" / "status.json"
PID_FILE = RUN_ROOT / "loop.pid"
OUT_LOG = PROJECT_ROOT / "data" / "logs" / "self_train.out.log"
ERR_LOG = PROJECT_ROOT / "data" / "logs" / "self_train.err.log"


def now() -> datetime:
    return datetime.now().astimezone()


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def latest_run() -> Path | None:
    if not RUN_ROOT.exists():
        return None
    dirs = [p for p in RUN_ROOT.glob("run_*") if p.is_dir()]
    return max(dirs, key=lambda p: p.stat().st_mtime) if dirs else None


def read_rounds(run_dir: Path | None, limit: int = 8) -> list[dict[str, Any]]:
    if not run_dir:
        return []
    path = run_dir / "rounds.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return rows[-limit:]


def gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip()
        used, total, util = [x.strip() for x in out.split(",")]
        return f"{used}/{total} MiB · {util}%"
    except Exception:  # noqa: BLE001
        return "不可用"


def port_up(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
            return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


def pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
    finally:
        kernel32.CloseHandle(handle)


def tail(path: Path, limit: int = 4) -> list[str]:
    if not path.exists():
        return []
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    return lines[-limit:]


def age_text(stamp: str | None) -> str:
    if not stamp:
        return "未知"
    try:
        delta = (now() - datetime.fromisoformat(stamp)).total_seconds()
    except Exception:  # noqa: BLE001
        return "未知"
    if delta < 0:
        return "0s"
    if delta < 120:
        return f"{delta:.0f}s"
    return f"{delta / 60:.1f}min"


def render() -> str:
    run_dir = latest_run()
    beat = read_json(run_dir / "heartbeat.json") if run_dir else None
    watchdog = read_json(WATCH_STATUS) or {}
    pid_info = read_json(PID_FILE) or {}
    pid = int(beat.get("pid") if beat else pid_info.get("pid") or 0)
    rows = read_rounds(run_dir)

    line = "─" * 76
    out = [line]
    out.append(f"Qwen 分时自训练 · 实时看板    {now():%Y-%m-%d %H:%M:%S}")
    out.append(line)
    if run_dir:
        out.append(f"运行目录  {run_dir.name}")
    else:
        out.append("运行目录  未找到，可能还没启动")
    out.append(
        f"进程      PID {pid or '—'} · {'存活' if pid and pid_alive(pid) else '不在'}   "
        f"看门狗  {watchdog.get('state', '未知')}"
    )
    if beat:
        out.append(
            f"当前      第 {beat.get('round', 0)} 轮 · 阶段 {beat.get('stage', '未知')} · "
            f"心跳 {age_text(beat.get('updated_at'))}前"
        )
        if beat.get("deadline"):
            out.append(f"截止      {beat['deadline']}")
    out.append(
        f"资源      GPU {gpu()}   "
        f"教师8081 {'UP' if port_up(8081) else 'DOWN'}   "
        f"学生8082 {'UP' if port_up(8082) else 'DOWN'}"
    )
    out.append(line)
    out.append(f"{'轮':>3}  {'老师样本':>8}  {'因子schema':>10}  {'晋升':>4}  {'耗时':>8}  备注")
    for row in rows:
        ev = (row.get("eval") or {})
        schema = ev.get("factor_schema_rate")
        out.append(
            f"{str(row.get('round', '?')):>3}  "
            f"{str(row.get('teacher_samples', '—')):>8}  "
            f"{(f'{schema:.2f}' if isinstance(schema, (int, float)) else '—'):>10}  "
            f"{('✓' if row.get('promoted') else '✗'):>4}  "
            f"{str(row.get('elapsed_s', '—')):>8}  "
            f"{row.get('error') or ''}"
        )
    if not rows:
        out.append("  还没有完成的轮次")
    out.append(line)
    out.append("训练日志尾部：")
    for text in tail(OUT_LOG, 3):
        out.append(f"  {text[:150]}")
    err = tail(ERR_LOG, 1)
    if err:
        out.append(f"运行日志：{err[0][:150]}")
    out.append(line)
    out.append("Ctrl+C 退出。只读看板，不会影响训练。")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description="自训练实时看板")
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    if args.once:
        print(render())
        return 0
    try:
        while True:
            text = render()
            if sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(text, flush=True)
            time.sleep(max(1.0, args.interval))
    except KeyboardInterrupt:
        print("\n已退出看板，训练仍在后台继续。")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
