"""scripts/service_down_audit.py — 8090/8091/8081 掉线只读归因（进程 / 端口 / 日志三处核对）

为什么需要它（q-524）：
    `data/logs/system_health.json` 里 `ports` 三项任一 false，日报就报「服务掉线」。
    但 false 的含义至少四种，处置完全不同：

      ① 端口在听        → 健康，快照只是慢了一拍
      ② 进程在、端口闭  → 启动失败 / 绑定失败 / 被别的进程占了端口 —— 重启前要先看是谁
      ③ 进程和端口都没  → 没启动，或启动后静默退出 —— 要看日志最后一行为什么断
      ④ 按设计停机      → 8081 老师只在蒸馏窗口里存在，target 达成后主动停 —— 不是故障

    只报 false 不区分，就等于把「设计停机」和「真掉线」混成同一个告警：
    8090 真的死了 13 小时没人管，8081 每天被误报十几次，两边都不再被当回事。

判据（只读，绝不拉起任何服务）：
    - 端口：socket connect + `netstat -ano` 的 LISTENING 记录（拿到占用 pid）
    - 进程：Win32_Process 的 CommandLine 正则匹配（python.exe 是多路共用的，不能按映像名判）
    - 日志：每个服务既定的日志 glob 取最新一份，看最后一行与错误指纹
    - 交叉：把 system_health.ports 的旧判定和实测放一起，不一致就显式标 stale

退出码：0 全部可解释（健康 or 设计停机）｜2 有无法解释的掉线（需要人看）
用法：
    python scripts/service_down_audit.py
    python scripts/service_down_audit.py --json
    python scripts/service_down_audit.py --health data/logs/system_health.json
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from fnmatch import fnmatch
from pathlib import Path
from typing import Callable, Iterable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "data" / "logs"
HEALTH_DEFAULT = LOGS / "system_health.json"
MANIFEST_DEFAULT = ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch" / "manifest.json"

# 错误指纹：只用来解释「为什么断」，不参与判定「是否在跑」——判定只看端口与进程。
ERROR_FINGERPRINTS = (
    "PermissionError",
    "WinError 32",
    "Address already in use",
    "cannot bind",
    "Traceback (most recent call last)",
    "CUDA",
    "out of memory",
    "bind failed",
)
FATAL_FINGERPRINTS = ("Address already in use", "cannot bind", "bind failed", "out of memory")

IDLE_MARKERS = ("老师已停止", "已达 target", "distill exit=0")


@dataclass(frozen=True)
class Spec:
    """一个被观测服务的静态定义。全部字段只用于只读核对与人工恢复提示。"""

    key: str                     # system_health.ports 里的键
    label: str                   # 人读的名字
    port: int
    pattern: str                 # 正则，匹配进程命令行
    log_globs: tuple[str, ...]   # 相对仓库根的日志 glob，按 mtime 取最新一份
    supervisor: str              # watchdog｜none｜on_demand —— 决定「掉线能不能自愈」
    restart: str                 # 人工恢复命令，只打印，绝不执行


SPECS: tuple[Spec, ...] = (
    Spec(
        key="dashboard_8091",
        label="训练看板",
        port=8091,
        pattern=r"qwen_tuning[./\\]web_dashboard",
        log_globs=("data/logs/web_dashboard_*.err", "data/logs/web_dashboard.err.log"),
        supervisor="watchdog",
        restart=r'python -m qwen_tuning.web_dashboard --host 127.0.0.1 --port 8091 --trust-proxy'
                r'（AStock-Watchdog 每 29 分钟会自动拉起，一般不用手起）',
    ),
    Spec(
        key="legacy_8090",
        label="对话网关",
        port=8090,
        pattern=r"webui[\\/]gateway\.py",
        log_globs=("webui/gateway.log", "data/logs/gateway.err.log", "data/logs/gateway.out.log"),
        supervisor="none",
        restart=r'powershell -NoProfile -ExecutionPolicy Bypass -File qwen_tuning\start_dashboard.ps1'
                r'（幂等，会顺带检查 8091 与隧道；也可只起网关：'
                r' .venv\Scripts\python.exe webui\gateway.py --port 8090）',
    ),
    Spec(
        key="teacher_8081",
        label="蒸馏老师",
        port=8081,
        pattern=r"llama-server",
        log_globs=("data/logs/teacher_8081_*.err", "data/logs/distill_window.log"),
        supervisor="on_demand",
        restart=r"只在蒸馏窗口需要：powershell -NoProfile -ExecutionPolicy Bypass -File scripts\distill_window.ps1"
                r"（窗口会自己起/停老师，不要手工常驻）",
    ),
)


# ── 采集层（全部可注入，方便单测不碰真实系统） ─────────────────────────

@dataclass
class Proc:
    pid: int
    cmdline: str


@dataclass
class LogEvidence:
    path: str = ""
    last_line: str = ""
    mtime: str = ""
    error_hits: list[str] = field(default_factory=list)
    fatal_hits: list[str] = field(default_factory=list)
    idle_hit: bool = False
    scanned: int = 0


def port_is_open(port: int, timeout: float = 0.6) -> bool:
    """connect 测试：比读快照诚实，比 netstat 宽容（TIME_WAIT 不会误判在听）。"""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def listen_owner_pid(port: int) -> int | None:
    """从 netstat -ano 的 LISTENING 行取占用 pid；拿不到返回 None（不代表没在听）。"""
    try:
        out = subprocess.run(
            ["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True,
            timeout=15, encoding="utf-8", errors="replace",
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(f":{port}"):
            try:
                return int(parts[4])
            except ValueError:
                return None
    return None


def scan_processes() -> list[Proc]:
    """Win32_Process 全表（只读）。失败返回空表，由 classify 判成「进程表不可读」。"""
    ps = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.Name -match 'python|llama' } | "
        "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace",
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    procs: list[Proc] = []
    for line in out.splitlines():
        line = line.strip()
        if not line or "\t" not in line:
            continue
        pid_s, _, cmd = line.partition("\t")
        try:
            procs.append(Proc(pid=int(pid_s), cmdline=cmd))
        except ValueError:
            continue
    return procs


def _newest(patterns: Iterable[str], root: Path) -> Path | None:
    best: tuple[float, Path] | None = None
    for pat in patterns:
        base = root / Path(pat).parent
        name = Path(pat).name
        if not base.is_dir():
            continue
        for p in base.iterdir():
            if p.is_file() and fnmatch(p.name, name):
                mt = p.stat().st_mtime
                if best is None or mt > best[0]:
                    best = (mt, p)
    return best[1] if best else None


def read_log_evidence(patterns: Iterable[str], root: Path, tail: int = 40) -> LogEvidence:
    """取最新一份日志的最后 tail 行，抽出错误指纹与「设计停机」标记。"""
    path = _newest(patterns, root)
    if path is None:
        return LogEvidence()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return LogEvidence(path=str(path), last_line=f"<不可读: {type(exc).__name__}>")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    window = lines[-tail:]
    blob = "\n".join(window)
    ev = LogEvidence(
        path=str(path),
        last_line=window[-1] if window else "",
        mtime=datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        error_hits=[fp for fp in ERROR_FINGERPRINTS if fp in blob],
        fatal_hits=[fp for fp in FATAL_FINGERPRINTS if fp in blob],
        idle_hit=any(m in blob for m in IDLE_MARKERS),
        scanned=len(window),
    )
    return ev


def read_health(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_manifest(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# ── 判定层 ─────────────────────────────────────────────

@dataclass
class Result:
    key: str
    label: str
    port: int
    listening: bool
    owner_pid: int | None
    expected_pids: list[int]
    health_says: bool | None
    verdict: str
    attribution: str
    evidence: list[str]
    recovery: str
    mismatch: bool

    @property
    def ok(self) -> bool:
        return self.verdict in ("up", "up_unverified", "idle_by_design")

    def to_dict(self) -> dict:
        return {
            "key": self.key, "label": self.label, "port": self.port,
            "listening": self.listening, "owner_pid": self.owner_pid,
            "expected_pids": self.expected_pids, "health_says": self.health_says,
            "verdict": self.verdict, "ok": self.ok,
            "attribution": self.attribution, "evidence": self.evidence,
            "recovery": self.recovery, "mismatch": self.mismatch,
        }


def match_pids(spec: Spec, procs: Iterable[Proc]) -> list[Proc]:
    rx = re.compile(spec.pattern, re.IGNORECASE)
    return [p for p in procs if rx.search(p.cmdline or "")]


def classify(spec: Spec, *, listening: bool, owner_pid: int | None,
             procs: list[Proc], logs: LogEvidence, health_says: bool | None,
             manifest: dict) -> Result:
    """把「端口 / 进程 / 日志」三处证据拼成一句可执行的归因。"""
    hits = match_pids(spec, procs)
    expected = [p.pid for p in hits]
    owner_proc = next((p for p in procs if p.pid == owner_pid), None) if owner_pid else None
    owner_is_ours = bool(re.search(spec.pattern, owner_proc.cmdline or "")) if owner_proc else None
    evidence: list[str] = [f"端口 {spec.port}: {'LISTEN' if listening else '未监听'}"
                           + (f" pid={owner_pid}" if owner_pid else "")]
    evidence.append(f"进程: 命令行匹配 {spec.pattern} 的 {len(expected)} 个"
                    + (f" pid={expected}" if expected else ""))
    if owner_proc is not None:
        evidence.append(f"端口占用者 pid={owner_pid} 命令行匹配={owner_is_ours}"
                        f"「{(owner_proc.cmdline or '')[:90]}」")
    if logs.path:
        evidence.append(f"日志 {Path(logs.path).name}: 最后一行「{logs.last_line[:110]}」"
                        f"（mtime {logs.mtime}，扫了末 {logs.scanned} 行）")
    if logs.error_hits:
        evidence.append("日志错误指纹: " + "、".join(logs.error_hits)
                        + ("（含致命类）" if logs.fatal_hits else "（均非致命）"))
    else:
        evidence.append("日志错误指纹: 末段没有异常关键字")

    mismatch = health_says is not None and bool(health_says) != listening

    # ① 端口在听：还要看是不是"自己人"在听（按 pid 取命令行，不靠全局匹配数量）
    if listening:
        if owner_is_ours is False:
            verdict = "port_conflict_foreign"
            attribution = (f"端口 {spec.port} 被 pid={owner_pid} 占着，但命令行不是 {spec.label}"
                           f"（期望匹配 {spec.pattern}）——典型端口冲突/别的实例，重启前先确认占用者是谁")
        elif owner_is_ours is True or (owner_pid is None and expected):
            verdict = "up"
            attribution = f"{spec.label}在听，端口占用者与进程命令行对得上"
        else:
            verdict = "up_unverified"
            attribution = (f"端口在听，但进程表里查不到占用者 pid={owner_pid} 的命令行"
                           f"（可能权限不足），按「在听」记为可用但证据不闭合")
        if verdict == "up" and len(expected) > 1:
            attribution += f"；同命令行实例有 {len(expected)} 个 {expected}，疑似多开（多出的那份没绑上端口）"

    # ② 端口闭、进程在：启动过但没绑上（绑定失败/启动中崩了）
    elif expected:
        verdict = "process_alive_port_closed"
        why = "日志末段有绑定/致命类错误" if logs.fatal_hits else "日志末段无致命类错误（可能是启动未完成或被外部挂起）"
        attribution = (f"进程在（pid={expected}）但 {spec.port} 没在听：{why}；"
                       f"先看日志是否 start-up 未完成，再决定重启（本脚本不重启）")

    # ③ 端口闭、进程不在
    else:
        if spec.key == "teacher_8081" and (manifest.get("completed") or logs.idle_hit):
            verdict = "idle_by_design"
            done = manifest.get("done")
            target = manifest.get("target")
            finished = manifest.get("finished_at", "?")
            attribution = (f"按设计停机：蒸馏 {done}/{target} 已达成（finished_at={finished}），"
                           f"窗口日志有「老师已停止」——8081 是按需服务，空闲时不在听是正常态，不是故障")
        elif spec.supervisor == "watchdog":
            verdict = "process_missing"
            attribution = f"进程没了（watchdog 应在下一轮 29 分钟内拉起；若持续不在，看 web_dashboard.err）"
        elif spec.supervisor == "none":
            verdict = "down_unsupervised"
            why = "日志最后一行停在启动行，之后无结束记录" if logs.path else "没有任何日志可读"
            attribution = (f"进程不存在、端口也闭：{spec.label}已退出且无人拉回（watchdog 只管 8091，"
                           f"8090 没有守护）；{why}")
        else:
            verdict = "process_missing"
            attribution = f"进程不存在（按需服务，非窗口期为正常）"

    return Result(
        key=spec.key, label=spec.label, port=spec.port, listening=listening,
        owner_pid=owner_pid, expected_pids=expected, health_says=health_says,
        verdict=verdict, attribution=attribution, evidence=evidence,
        recovery=spec.restart if not listening else "",
        mismatch=mismatch,
    )


def audit(specs: Iterable[Spec] = SPECS, *,
          port_probe: Callable[[int], bool] = port_is_open,
          pid_probe: Callable[[int], int | None] = listen_owner_pid,
          process_scan: Callable[[], list[Proc]] = scan_processes,
          log_read: Callable[[Iterable[str], Path, int], LogEvidence] = read_log_evidence,
          health_path: Path = HEALTH_DEFAULT,
          manifest_path: Path = MANIFEST_DEFAULT,
          root: Path = ROOT) -> list[Result]:
    health = read_health(health_path)
    ports = health.get("ports") or {}
    manifest = read_manifest(manifest_path)
    procs = process_scan()
    results: list[Result] = []
    for spec in specs:
        listening = port_probe(spec.port)
        owner = pid_probe(spec.port) if listening else None
        logs = log_read(spec.log_globs, root, 40)
        results.append(classify(
            spec, listening=listening, owner_pid=owner, procs=procs, logs=logs,
            health_says=ports.get(spec.key), manifest=manifest,
        ))
    return results


# ── 输出 ───────────────────────────────────────────────

def render(results: list[Result], health_ts: str = "") -> str:
    head = f"服务掉线只读归因（{datetime.now():%Y-%m-%d %H:%M:%S}）"
    if health_ts:
        head += f"｜快照 ts={health_ts}"
    lines = [head, ""]
    for r in results:
        lines.append(f"[{r.verdict}] {r.label} :{r.port}")
        lines.append(f"    快照={r.health_says} 实测在听={r.listening}"
                     + ("（快照与实际不一致，快照是旧的）" if r.mismatch else ""))
        for ev in r.evidence:
            lines.append(f"    - {ev}")
        lines.append(f"    => {r.attribution}")
        if r.recovery:
            lines.append(f"    恢复命令（未执行）: {r.recovery}")
        lines.append("")
    bad = [r for r in results if not r.ok]
    lines.append(f"结论: {len(results) - len(bad)}/{len(results)} 可解释"
                 + ("" if not bad else "；需人看: " + "、".join(r.key for r in bad)))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="8090/8091/8081 掉线只读归因（进程/端口/日志）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--health", default=str(HEALTH_DEFAULT), help="system_health.json 路径")
    ap.add_argument("--manifest", default=str(MANIFEST_DEFAULT), help="蒸馏 manifest 路径")
    args = ap.parse_args(argv)

    health_path = Path(args.health)
    results = audit(health_path=health_path, manifest_path=Path(args.manifest))
    health_ts = str(read_health(health_path).get("ts") or "")

    if args.json:
        print(json.dumps({
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "health_ts": health_ts,
            "services": [r.to_dict() for r in results],
            "unexplained": [r.key for r in results if not r.ok],
        }, ensure_ascii=False, indent=2))
    else:
        print(render(results, health_ts))
    return 0 if all(r.ok for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
