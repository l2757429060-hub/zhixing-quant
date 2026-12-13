#!/usr/bin/env python3
"""额度探针：在固定时点打一发最小会话，判断账号限流是否恢复。

背景（2026-12-07）：18:17 起派工子进程集体秒退，日志一律
`Error: Too many requests. Please try again later. (error code 710022004)`。
事后实测：把并发降到 1 路、一分钟只派 1 次，仍然 100% 被拒 ——
说明不是"派得太快"，而是账号侧额度被吃干。这条只能靠"等"，等多久必须实测。

本脚本只做一件事：花**一次**会话，用最短提示词问一句话，按四档归类：
  ok               —— 额度已恢复（顺带记下耗时，作为响应速度基线）
  rate_limited     —— 命中 710022004 / Too many requests
  invalid_arguments—— 命中"所选权限模式不可用"（这是另一类故障，别混进限流统计）
  timeout / other  —— 超时或其他异常（附返回码与片段）

自门禁（默认）：派工器还活着、且最近 15 分钟内有过唤起 → 直接 SKIP，
不花额度。只有"派工器停着 / 长时间没动"时才真去打这一发。
--force 可绕过门禁（人工排查时用）。

留痕：data/logs/quota_probe.jsonl 一行一条；同时写 journal(quota_probe)。
退出码：0 = ok 或 skip；3 = 限流；4 = 其他失败（定时任务可按码分支）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "ops" / ".dispatcher_state.json"
OUT = ROOT / "data" / "logs" / "quota_probe.jsonl"
PROMPT = "只回复两个字：正常"
SKIP_WINDOW_SEC = 900          # 派工器 15 分钟内有动作就不重复探
DEFAULT_TIMEOUT = 240


def _now() -> datetime:
    return datetime.now()


def _load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 —— 状态文件坏了不该拦住探针
        return {}


def _skip_reason(state: dict, now: datetime) -> str | None:
    """只有在"派工器确实在出活"时才跳过，省这一发额度。

    判据三条一起看（2026-12-07 踩过的坑：只看 phase=running 会被陈旧状态骗到，
    派工器明明被限流打死、每条 launch 都是 429，却因为"刚唤起过"而跳过探针）：
      1. phase == running；
      2. 心跳 updated_at 在 120s 内（防陈旧状态）；
      3. 近 20 分钟的 launch 日志里存在**不含 429** 的那条（证明真的唤起成功过）。
    """
    if str(state.get("phase") or "") != "running":
        return None
    upd = state.get("updated_at")
    try:
        if upd and (now - datetime.fromisoformat(str(upd))).total_seconds() > 120:
            return None
    except ValueError:
        return None
    logs = sorted((ROOT / "data" / "logs").glob("dispatcher_launch_*.log"),
                  key=lambda p: p.stat().st_mtime, reverse=True)[:6]
    good = 0
    for p in logs:
        age = now.timestamp() - p.stat().st_mtime
        if not (0 <= age <= 1200):
            continue
        try:
            head = p.read_text(encoding="utf-8", errors="replace")[:400]
        except OSError:
            continue
        if "710022004" not in head and "Too many requests" not in head:
            good += 1
    if good:
        return f"派工器在出活（近 20 分钟 {good} 次成功唤起），无需重复探"
    return None


def _find_cli(explicit: str | None) -> str:
    if explicit:
        return explicit
    found = shutil.which("doubao")
    if found:
        return found
    # 兜底：本机 doubao.cmd 的固定落点（PATH 里有时只有 .ps1 包装）
    cand = Path.home() / "AppData" / "Local" / "Programs" / "nodejs" / "doubao.cmd"
    if cand.exists():
        return str(cand)
    raise SystemExit("找不到 doubao CLI，请用 --cli 指定")


def _classify(rc: int | None, text: str, elapsed: float) -> str:
    t = (text or "")
    if "710022004" in t or "Too many requests" in t:
        return "rate_limited"
    if "invalid_arguments" in t or "所选权限模式不可用" in t:
        return "invalid_arguments"
    if rc == 0 and t.strip():
        return "ok"
    if rc is None:
        return "timeout"
    return "other"


def _journal(detail: str) -> None:
    """复用现成的 journal 命令行，避免在这里重造一套写入协议。"""
    try:
        subprocess.run(
            [sys.executable, "ops/journal.py", "log", "--action", "quota_probe",
             "--detail", detail],
            cwd=str(ROOT), timeout=60,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
    except Exception:  # noqa: BLE001 —— 留痕失败不许影响结论
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description="账号额度/限流探针")
    ap.add_argument("--force", action="store_true", help="跳过门禁，强制探一次")
    ap.add_argument("--cli", default=None, help="doubao CLI 路径")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="单次会话硬超时秒")
    ap.add_argument("--permission-mode", default="always_allow")
    args = ap.parse_args()

    now = _now()
    state = _load_state()
    if not args.force:
        why = _skip_reason(state, now)
        if why:
            print(f"SKIP｜{why}（要用 --force 才真打）")
            return 0

    cli = _find_cli(args.cli)
    # 关键：必须和派工器用同一条调用路径 —— `-p -` + stdin 喂提示词。
    # 2026-12-07 实测 `-p "文本"` 这条路会在建会话时静默挂死 120s 不出一个字，
    # 而 `-p -` 是生产在用的形态，429 会在一秒内打到 stderr。
    cmd = ["cmd", "/c", cli, "-C", str(ROOT),
           "--permission-mode", args.permission_mode,
           "--output-format", "text", "-p", "-"]
    t0 = time.time()
    rc: int | None
    text = ""
    # 不用 subprocess.run(timeout=)：Windows 上涨孙进程会攥着管道不放，
    # kill 之后 communicate() 仍会无限等待（2026-12-07 实测把探针卡死 5 分钟）。
    # 改成：Popen + 后台线程逐行读；一旦看到 429 特征串立刻整树收掉，
    # 既省时间也省额度（不陪它挂到超时）。
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    try:
        proc.stdin.write(PROMPT + "\n")
        proc.stdin.flush()
        proc.stdin.close()
    except Exception:  # noqa: BLE001 —— 写不进去就让超时兜底
        pass
    lines: list[str] = []
    done = threading.Event()

    def _pump() -> None:
        try:
            for ln in proc.stdout or []:
                lines.append(ln)
        except Exception:  # noqa: BLE001
            pass
        finally:
            done.set()

    th = threading.Thread(target=_pump, daemon=True)
    th.start()
    deadline = t0 + args.timeout
    hit_429 = False
    while not done.is_set() and time.time() < deadline:
        if any(("710022004" in x) or ("Too many requests" in x) for x in lines[-3:]):
            hit_429 = True
            break
        done.wait(0.2)
    if hit_429 or not done.is_set():
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       capture_output=True, check=False)
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
    text = "".join(lines)
    rc = None if (hit_429 or not done.is_set()) else proc.returncode
    elapsed = time.time() - t0
    verdict = _classify(rc, text, elapsed)

    snippet = " ".join((text or "").split())[:160]
    rec = {
        "ts": now.isoformat(timespec="seconds"),
        "verdict": verdict,
        "rc": rc,
        "elapsed_sec": round(elapsed, 1),
        "cli": cli,
        "snippet": snippet,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 回写 state，让派工器/巡检能直接看到最新探针结论（不覆盖业务字段）
    try:
        st = _load_state()
        st["quota_probe"] = {"at": rec["ts"], "verdict": verdict,
                             "elapsed_sec": rec["elapsed_sec"]}
        STATE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    print(f"PROBE｜{verdict}｜rc={rc}｜{elapsed:.1f}s｜{snippet[:100]}")
    _journal(f"额度探针 {verdict}（rc={rc}，{elapsed:.0f}s）：{snippet[:80]}")

    if verdict == "ok":
        return 0
    if verdict == "rate_limited":
        return 3
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
