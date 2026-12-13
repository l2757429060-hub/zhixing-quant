#!/usr/bin/env python3
"""scripts/distill_window_preflight.py — 04:10 蒸馏窗口到点预检（q-545 / backlog b-430）

到点前一条命令回答「今晚这窗能不能开」，**只读**：不启用/修改计划任务、不起老师、
不跑蒸馏、不写任何生产数据。四查，逐项 PASS / WARN / FAIL：

1. **窗口启用**：``AStock-Distill-Window`` 的 State、触发器（每日 04:10）、上次运行与结果码。
   只看 Enabled 会骗人：2026-12-07 实测 State=Ready、触发器每日 04:10 都对，但
   ``LastTaskResult=0x00041303``（任务从未运行）、``LastRunTime`` 还是 1999 年的哨兵——
   两次 04:10 都没真起来，样本全是白天手动跑的。所以「从未运行」必须单独报出来。
2. **最近轮次**：``data/logs/distill_window_runs.jsonl`` 最后一条的 ts/exit/added（窗口
   自己写的台账），附 ``rounds.jsonl``（self_train/sidechain）最近一轮时间与成功标记。
   台账缺失 = 这窗从没跑成过，判 FAIL；超过 36h 没新轮次判 WARN。
3. **磁盘余量**：输出目录所在卷剩余 ≥ 预估 2000 条产物体积。预估按**实测**每条约数：
   ``(samples.jsonl + failures.jsonl) / done`` × target × 1.5，再加 25MB 老师日志余量，
   下限 100MB。余量不到半需判 FAIL，介于半需与需之间判 WARN。
4. **模块导入**：用窗口真会用的解释器（``.venv\\Scripts\\python.exe``，缺失才退回当前
   ``sys.executable``）跑 ``python -c "import qwen_tuning.distill_batch"``，只 import
   不训练；另核 llama-server 与 GGUF 在位（缺了窗口起不来，但 import 仍能过，所以只 WARN）。

退出码::

    0  四项全 PASS/WARN，可以到点开窗
    1  至少一项 FAIL（逐条打原因）

用法（到点后一条命令）::

    .venv\\Scripts\\python.exe scripts\\distill_window_preflight.py
    .venv\\Scripts\\python.exe scripts\\distill_window_preflight.py --json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TASK_NAME = "AStock-Distill-Window"
EXPECTED_START = "04:10"
LEDGER_REL = Path("data") / "logs" / "distill_window_runs.jsonl"
OUT_DIR_REL = Path("data") / "reports" / "qwen_tuning" / "distill_batch"
ROUNDS_GLOBS = (
    "data/reports/qwen_tuning/self_train/*/rounds.jsonl",
    "data/reports/sidechain/rounds.jsonl",
)
TEACHER_SERVER = Path(r"D:\Tools\llama-b12977\llama-server.exe")
TEACHER_MODEL = Path(
    r"D:\Models\Qwen4-35B-A3B-GGUF\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
)
TEACHER_MODULE = "qwen_tuning.distill_batch"
VENV_PYTHON = Path(".venv") / "Scripts" / "python.exe"

CST = timezone(timedelta(hours=8))
STATE_OK = {"ready", "running"}
EXIT_OK = {0, 1, 5}          # 0 达标 / 1 预算用完可续跑 / 5 内存见底轮换
EXIT_BLOCKED = {3}           # 02:00-04:10 训练窗口或别的 GPU 作业占着
EXIT_TEACHER = {2, 4}        # 老师不在线 / 起不来
NEVER_RUN_RESULT = 0x00041303  # schtasks: 任务尚未运行
NEVER_RUN_BEFORE = datetime(2000, 1, 1, tzinfo=timezone.utc)
STALE_HOURS = 36
SAMPLE_BYTES_FALLBACK = 4096
LOG_RESERVE_BYTES = 25 * 1024 * 1024
SAFETY = 1.5
MIN_FREE_BYTES = 100 * 1024 * 1024
DEFAULT_TARGET = 2000

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


# ── 数据契约 ─────────────────────────────────────────────────────────────

@dataclass
class WindowProbe:
    state: str | None = None
    trigger_start: str | None = None
    trigger_enabled: bool | None = None
    days_interval: int | None = None
    last_run: str | None = None
    last_result: int | None = None
    next_run: str | None = None
    missed_runs: int | None = None
    wake_to_run: bool | None = None
    start_when_available: bool | None = None
    disallow_on_batteries: bool | None = None


@dataclass
class Context:
    """四查的全部事实。测试直接构造它，gather() 才去碰操作系统。"""

    window: WindowProbe | None = None
    window_error: str | None = None
    ledger_entries: Sequence[dict[str, Any]] = ()
    ledger_error: str | None = None
    rounds_last: dict[str, Any] | None = None
    rounds_path: str | None = None
    out_dir: str = str(OUT_DIR_REL)
    free_bytes: int | None = None
    need_bytes: int = MIN_FREE_BYTES
    target: int = DEFAULT_TARGET
    done: int = 0
    bytes_per_sample: float = SAMPLE_BYTES_FALLBACK
    import_ok: bool | None = None
    import_error: str | None = None
    import_seconds: float | None = None
    teacher_server: bool = False
    teacher_model: bool = False
    now: datetime | None = None


@dataclass
class Check:
    step: int
    name: str
    status: str
    detail: str


# ── 小工具 ───────────────────────────────────────────────────────────────

_DATE_RE = re.compile(r"/Date\((-?\d+)(?:[+-]\d{4})?\)/")


def parse_ts(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        m = _DATE_RE.fullmatch(text)
        if m:
            return datetime.fromtimestamp(int(m.group(1)) / 1000, CST)
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=CST)
    return dt


def human_age(ts: datetime | None, now: datetime) -> str:
    if ts is None:
        return "时间未知"
    hours = (now - ts).total_seconds() / 3600
    if hours < 0:
        return f"未来 {-hours:.1f}h"
    if hours < 1:
        return f"{hours * 60:.0f} 分钟前"
    return f"{hours:.1f}h 前"


def mb(n: float | None) -> str:
    if n is None:
        return "未知"
    if abs(n) >= 1024**3:
        return f"{n / 2**30:.1f}GB"
    if abs(n) >= 1024**2:
        return f"{n / 2**20:.1f}MB"
    return f"{n / 1024:.0f}KB"


# ── 四项检查（纯函数，测试只喂 Context） ─────────────────────────────────

def check_window(ctx: Context) -> Check:
    w = ctx.window
    if w is None:
        return Check(1, "窗口启用", FAIL, f"读不到计划任务 {TASK_NAME}：{ctx.window_error or 'unknown'}")
    state = (w.state or "").lower()
    if state not in STATE_OK:
        return Check(1, "窗口启用", FAIL, f"计划任务未启用（State={w.state}）→ 04:10 不会起跑")
    if not w.trigger_start:
        return Check(1, "窗口启用", FAIL, "没有触发器：到点不会起跑")
    if w.trigger_enabled is False:
        return Check(1, "窗口启用", FAIL, f"触发器被禁用（Start={w.trigger_start}）")
    start_dt = parse_ts(w.trigger_start)
    if start_dt is not None and start_dt.strftime("%H:%M") != EXPECTED_START:
        return Check(1, "窗口启用", WARN,
                     f"触发器时间 {start_dt.strftime('%H:%M')} ≠ 预期 {EXPECTED_START}")
    if w.days_interval is not None and int(w.days_interval) != 1:
        return Check(1, "窗口启用", WARN, f"不是每日触发（每 {w.days_interval} 天）")
    last_run = parse_ts(w.last_run)
    parts = [f"State={w.state}", f"触发器 每日 {EXPECTED_START}"]
    if last_run is not None and last_run >= NEVER_RUN_BEFORE:
        parts.append(f"上次 {last_run.astimezone(CST).strftime('%m-%d %H:%M')}")
    if w.next_run:
        nr = parse_ts(w.next_run)
        if nr:
            parts.append(f"下次 {nr.astimezone(CST).strftime('%m-%d %H:%M')}")
    never_run = (w.last_result == NEVER_RUN_RESULT) or (
        last_run is not None and last_run < NEVER_RUN_BEFORE
    )
    if never_run:
        hints = []
        if w.start_when_available is False:
            hints.append("StartWhenAvailable=禁用")
        if w.wake_to_run is False:
            hints.append("WakeToRun=禁用")
        tail = ("；" + "、".join(hints)) if hints else ""
        return Check(1, "窗口启用", WARN,
                     "；".join(parts) + f"｜计划任务从未运行过（LastTaskResult=0x{w.last_result:08X}"
                     f"，LastRunTime=哨兵）→ 04:10 到点会不会真起没有证据{tail}")
    if w.last_result not in (0, None):
        return Check(1, "窗口启用", WARN,
                     "；".join(parts) + f"｜上次结果码 0x{w.last_result:08X}（非 0）")
    return Check(1, "窗口启用", PASS, "；".join(parts) + "｜上次结果 0")


def check_rounds(ctx: Context) -> Check:
    now = ctx.now or datetime.now(CST)
    if ctx.ledger_error:
        return Check(2, "最近轮次", FAIL, f"运行台账读不懂：{ctx.ledger_error}")
    if not ctx.ledger_entries:
        return Check(2, "最近轮次", FAIL,
                     f"没有窗口运行台账（{LEDGER_REL.as_posix()} 不存在或为空）→ 这窗从没跑成过")
    last = ctx.ledger_entries[-1]
    ts = parse_ts(last.get("ts"))
    if ts is None:
        return Check(2, "最近轮次", FAIL, "台账最后一条没有可解析的 ts")
    code = last.get("exit")
    added = last.get("added")
    after = last.get("done_after")
    stamp = ts.astimezone(CST).strftime("%m-%d %H:%M")
    core = f"末轮 {stamp}（{human_age(ts, now)}）exit={code}，新增 {added}"
    if after is not None:
        core += f"，累计 {after}"
    extra = ""
    if ctx.rounds_last:
        rts = parse_ts(ctx.rounds_last.get("at") or ctx.rounds_last.get("started_at"))
        ok = ctx.rounds_last.get("promoted", ctx.rounds_last.get("failed"))
        extra = f"｜rounds.jsonl 末轮 round={ctx.rounds_last.get('round')} {human_age(rts, now)}"
        if ctx.rounds_last.get("failed") is not None:
            extra += f"、failed={ctx.rounds_last.get('failed')}"
        elif ok is not None:
            extra += f"、promoted={ok}"
    if code in EXIT_OK or code is None:
        if (now - ts).total_seconds() > STALE_HOURS * 3600:
            return Check(2, "最近轮次", WARN, core + f"｜超过 {STALE_HOURS}h 没有新轮次，窗口可能没在 04:10 触发" + extra)
        if ctx.done and ctx.done >= ctx.target:
            core += f"｜注意：manifest 已 {ctx.done}/{ctx.target} 达标，按现参数到点会立即 exit=0 空转"
        return Check(2, "最近轮次", PASS, core + extra)
    if code in EXIT_BLOCKED:
        return Check(2, "最近轮次", WARN, core + "｜上次被 02:00-04:10 训练窗口/GPU 占用拒绝（闸门有效，好事）" + extra)
    if code in EXIT_TEACHER:
        return Check(2, "最近轮次", WARN, core + "｜上次老师侧失败（2=不在线 / 4=起不来）" + extra)
    return Check(2, "最近轮次", WARN, core + f"｜未知退出码 {code}" + extra)


def check_disk(ctx: Context) -> Check:
    if ctx.free_bytes is None:
        return Check(3, "磁盘余量", FAIL, f"查不到 {ctx.out_dir} 所在卷的剩余空间")
    need, free = ctx.need_bytes, ctx.free_bytes
    detail = (f"余 {mb(free)} vs 需 ≈{mb(need)}"
              f"（{ctx.target} 条 × {ctx.bytes_per_sample:.0f}B × {SAFETY} + 25MB 日志余量）")
    if free < need / 2:
        return Check(3, "磁盘余量", FAIL, detail + "｜不到半需，先清盘再开窗")
    if free < need:
        return Check(3, "磁盘余量", WARN, detail + "｜低于预估，跑满 2000 条可能写不动")
    return Check(3, "磁盘余量", PASS, detail)


def check_import(ctx: Context) -> Check:
    if ctx.import_ok is None:
        return Check(4, "模块导入", FAIL, f"没跑成 import 自检：{ctx.import_error or 'unknown'}")
    if not ctx.import_ok:
        return Check(4, "模块导入", FAIL, f"import {TEACHER_MODULE} 失败：{ctx.import_error}")
    detail = f"import {TEACHER_MODULE} ok"
    if ctx.import_seconds is not None:
        detail += f"（{ctx.import_seconds:.2f}s）"
    missing = [p.name for p, ok in ((TEACHER_SERVER, ctx.teacher_server), (TEACHER_MODEL, ctx.teacher_model)) if not ok]
    if missing:
        return Check(4, "模块导入", WARN, detail + f"｜老师侧文件缺失：{'、'.join(missing)}（老师起不来）")
    return Check(4, "模块导入", PASS, detail + "；llama-server 与 GGUF 在位")


def run_checks(ctx: Context) -> list[Check]:
    return [check_window(ctx), check_rounds(ctx), check_disk(ctx), check_import(ctx)]


def exit_code(checks: Iterable[Check]) -> int:
    return 1 if any(c.status == FAIL for c in checks) else 0


# ── 真实取数（只读；不发网络请求） ────────────────────────────────────────

_PS_SCRIPT = """
$ErrorActionPreference = 'SilentlyContinue'
$t = Get-ScheduledTask -TaskName '{task}'
if (-not $t) {{ '{{"found":false}}'; exit 0 }}
$i = Get-ScheduledTaskInfo -TaskName '{task}'
$tr = @($t.Triggers)[0]
$o = [ordered]@{{
  found = $true
  state = [string]$t.State
  trigger_start = if ($tr.StartBoundary) {{ [string]$tr.StartBoundary }} else {{ $null }}
  trigger_enabled = [bool]$tr.Enabled
  days_interval = $tr.DaysInterval
  last_run = if ($i.LastRunTime) {{ $i.LastRunTime.ToString('o') }} else {{ $null }}
  last_result = $i.LastTaskResult
  next_run = if ($i.NextRunTime) {{ $i.NextRunTime.ToString('o') }} else {{ $null }}
  missed_runs = $i.NumberOfMissedRuns
  wake_to_run = [bool]$t.Settings.WakeToRun
  start_when_available = [bool]$t.Settings.StartWhenAvailable
  disallow_on_batteries = [bool]$t.Settings.DisallowStartIfOnBatteries
}}
$o | ConvertTo-Json -Compress
"""


def probe_window(task_name: str = TASK_NAME, timeout: int = 30) -> tuple[WindowProbe | None, str | None]:
    script = _PS_SCRIPT.format(task=task_name)
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, cwd=str(ROOT),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    lines = [ln.strip() for ln in (out.stdout or "").splitlines() if ln.strip()]
    if not lines:
        err = (out.stderr or "").strip().splitlines()[-1:] or ["stdout 为空"]
        return None, f"powershell 无输出（{err[0][:120]}）"
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return None, f"powershell 输出不是 JSON：{exc}"
    if not payload.get("found"):
        return None, f"计划任务 {task_name} 不存在"
    return WindowProbe(
        state=payload.get("state"),
        trigger_start=payload.get("trigger_start"),
        trigger_enabled=payload.get("trigger_enabled"),
        days_interval=payload.get("days_interval"),
        last_run=payload.get("last_run"),
        last_result=payload.get("last_result"),
        next_run=payload.get("next_run"),
        missed_runs=payload.get("missed_runs"),
        wake_to_run=payload.get("wake_to_run"),
        start_when_available=payload.get("start_when_available"),
        disallow_on_batteries=payload.get("disallow_on_batteries"),
    ), None


def read_ledger(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not path.exists():
        return [], None
    entries: list[dict[str, Any]] = []
    # ps1 用 Add-Content -Encoding UTF8 写，首行带 BOM：utf-8-sig + 逐行剥 \ufeff
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        line = line.lstrip("\ufeff").strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            return entries, f"{path.name} 第 {lineno} 行不是 JSON"
    return entries, None


def latest_rounds(globs: Sequence[str] = ROUNDS_GLOBS) -> tuple[dict[str, Any] | None, str | None]:
    best: tuple[datetime, dict[str, Any], str] | None = None
    for pattern in globs:
        for path in ROOT.glob(pattern):
            try:
                lines = [ln.lstrip("\ufeff").strip() for ln in
                         path.read_text(encoding="utf-8-sig", errors="replace").splitlines()]
                lines = [ln for ln in lines if ln]
            except OSError:
                continue
            if not lines:
                continue
            try:
                row = json.loads(lines[-1])
            except json.JSONDecodeError:
                continue
            ts = parse_ts(row.get("at") or row.get("started_at"))
            if ts is None:
                continue
            if best is None or ts > best[0]:
                best = (ts, row, str(path.relative_to(ROOT)))
    if best is None:
        return None, None
    return best[1], best[2]


def product_estimate(out_dir: Path, target: int | None) -> tuple[int, int, float, int]:
    """返回 (target, need_bytes, bytes_per_sample)。按实测每条约数，不拍脑袋。"""
    tgt = target or DEFAULT_TARGET
    done = 0
    manifest = out_dir / "manifest.json"
    if manifest.exists():
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
            tgt = int(target or meta.get("target") or DEFAULT_TARGET)
            done = int(meta.get("done") or 0)
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    total = 0
    for name in ("samples.jsonl", "failures.jsonl"):
        p = out_dir / name
        if p.exists():
            total += p.stat().st_size
    bps = (total / done) if done > 0 and total > 0 else float(SAMPLE_BYTES_FALLBACK)
    need = int(bps * tgt * SAFETY) + LOG_RESERVE_BYTES
    return tgt, max(need, MIN_FREE_BYTES), bps, done


def free_bytes_of(path: Path) -> int | None:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def import_probe(timeout: int = 120) -> tuple[bool | None, str | None, float | None]:
    exe = ROOT / VENV_PYTHON
    if not exe.exists():
        exe = Path(sys.executable)
    started = datetime.now()
    try:
        out = subprocess.run([str(exe), "-c", f"import {TEACHER_MODULE}"],
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout, cwd=str(ROOT))
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"{exe.name}: {type(exc).__name__}: {exc}", None
    seconds = (datetime.now() - started).total_seconds()
    if out.returncode != 0:
        tail = (out.stderr or out.stdout or "").strip().splitlines()
        return False, (tail[-1][:200] if tail else f"rc={out.returncode}"), seconds
    return True, None, seconds


def gather(args: argparse.Namespace) -> Context:
    now = datetime.now(CST)
    out_dir = Path(args.out_dir)
    target, need, bps, done = product_estimate(out_dir, args.target)
    window, window_error = probe_window(args.task_name)
    entries, ledger_error = read_ledger(Path(args.ledger))
    rounds_last, rounds_path = latest_rounds()
    if args.skip_import:
        import_ok, import_error, import_seconds = None, "--skip-import", None
    else:
        import_ok, import_error, import_seconds = import_probe()
    return Context(
        window=window, window_error=window_error,
        ledger_entries=entries, ledger_error=ledger_error,
        rounds_last=rounds_last, rounds_path=rounds_path,
        out_dir=str(args.out_dir), free_bytes=free_bytes_of(out_dir),
        need_bytes=need, target=target, done=done, bytes_per_sample=bps,
        import_ok=import_ok, import_error=import_error, import_seconds=import_seconds,
        teacher_server=TEACHER_SERVER.exists(), teacher_model=TEACHER_MODEL.exists(),
        now=now,
    )


def render(checks: Sequence[Check], now: datetime) -> str:
    head = f"蒸馏窗口预检 {TASK_NAME} @{now.astimezone(CST).strftime('%Y-%m-%d %H:%M')}"
    lines = [head]
    for c in checks:
        lines.append(f"[{c.status}] {c.step}/4 {c.name}  {c.detail}")
    bad = [c for c in checks if c.status == FAIL]
    if bad:
        lines.append(f"结论：FAIL {len(bad)} 项（{'、'.join(c.name for c in bad)}）→ 先修再开窗（rc=1）")
    else:
        warns = sum(1 for c in checks if c.status == WARN)
        lines.append(f"结论：无 FAIL（WARN {warns} 项），可以到点开窗（rc=0）")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, ctx: Context | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task-name", default=TASK_NAME)
    parser.add_argument("--ledger", default=str(LEDGER_REL))
    parser.add_argument("--out-dir", default=str(OUT_DIR_REL))
    parser.add_argument("--target", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="额外输出机器可读 JSON")
    parser.add_argument("--skip-import", action="store_true", help="跳过 import 自检（排障用）")
    args = parser.parse_args(argv)

    context = ctx if ctx is not None else gather(args)
    checks = run_checks(context)
    now = context.now or datetime.now(CST)
    print(render(checks, now))
    if args.json:
        print(json.dumps(
            {"now": now.isoformat(), "rc": exit_code(checks),
             "checks": [c.__dict__ for c in checks]},
            ensure_ascii=False,
        ))
    return exit_code(checks)


if __name__ == "__main__":
    raise SystemExit(main())
