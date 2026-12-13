#!/usr/bin/env python3
"""scripts/slot_queue_reconcile.py — 派工器槽位账 × 队列 in_progress 账逐分对账（只读）

为什么单独造这一件
==================
「谁在跑」有两本账，各自独立写盘：

* 槽位账 ``ops/.dispatcher_slots.json``：派工器派出 tick 时记 pid / task / ts_start；
* 队列账 ``ops/queue.json``：tick 自己 claim 后写 status=in_progress / claimed_by / holder_pid。

两本账在时间上本来就错开（派出→claim 有 10~30s 延迟），多实例交错时还会各写各的。
仓库里已有两件对账器，口径不同、本脚本不重复它们：

* ``scripts/check_slot_truth.py``（q-392）：slots × queue × journal claim 三方，按任务号
  铺开「虚拟槽 / 缺槽 / 串号 / 幽灵 claim」，面向人读的截面体检；
* ``scripts/claim_reconcile.py``（q-382）：queue × 黑板 × slots 三方，抓「只在一处出现」。

本脚本只回答四件事，且**按分钟连续采样**（前两件都是单帧，差异是秒级瞬态，
单帧容易把「刚派出还没 claim」和「真丢账」混在一起）：

1. 槽位有任务、队列无 in_progress（``SLOT_ONLY``，虚拟槽：白占并发位）；
2. 队列有 in_progress、槽位无（``QUEUE_ONLY``，缺槽：pid 无从探活，只能等 120 分钟硬线）；
3. 同一条槽位派出的任务号 ≠ 实际认领的任务号（``TASK_MISMATCH``，2026-12-07 实测
   q-175 被 tick:q-176 认领、q-183 被 tick:q-168 认领）；
4. 槽位 pid 存活、但命令行不是派工器拉起的 tick（``PID_ALIEN``，pid 被系统回收复用：
   旧 pid 死了以后同一号码落到 chrome.exe 之类，槽位账会拿「活人」当自己那一棒）。

第 4 类的判据来自实测（2026-12-08 03:56）：正常槽位 pid 的命令行形如
``C:\\WINDOWS\\system32\\cmd.exe /c ...\\doubao.cmd -C D:\\Projects\\a-share-quant-selector
--permission-mode always_allow --output-format text -p -``，父进程是派工器 pid。
因此判据不绑定厂商 CLI 名字：**命令行里带仓库根路径（``-C <root>``）才算派工器拉起的 tick**，
再拿父进程是否派工器 pid 作补充证据。多后端路由壳（``ops/win/doubao_multi.cmd``）同样带
``-C <root>``，不会误报。

只读承诺
========
不写 slots / queue / journal、不杀进程、不 touch ``data/``。``--watch`` 的采样序列只在
显式给 ``--series`` 时写到调用方指定的路径（报告目录），默认只打屏。

退出码：0 无硬差异（宽限期内待认领算软差异）；1 有硬差异；2 槽位/队列/进程表读不出。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
SLOTS_DEFAULT = ROOT / "ops" / ".dispatcher_slots.json"
QUEUE_DEFAULT = ROOT / "ops" / "queue.json"
LOCK_DEFAULT = ROOT / "ops" / ".dispatcher.lock"

# 与 ops/dispatcher.py 的 CLAIM_GRACE_SEC 对齐：派出后等 tick claim 的宽限。
CLAIM_GRACE_SEC = 240
PROC_ENUM_TIMEOUT_SEC = 30
READ_RETRY = 3
READ_RETRY_SLEEP = 0.05

KIND_ORDER = {
    "SLOT_ONLY": 0,
    "QUEUE_ONLY": 1,
    "TASK_MISMATCH": 2,
    "PID_ALIEN": 3,
}
KIND_LABEL = {
    "SLOT_ONLY": "槽位有任务、队列无 in_progress（虚拟槽）",
    "QUEUE_ONLY": "队列 in_progress、槽位无（缺槽）",
    "TASK_MISMATCH": "同槽任务号不同（认领串号）",
    "PID_ALIEN": "pid 存活但命令行不是派工器拉起的 tick",
}


# --------------------------------------------------------------------------- 读盘
def read_text_tolerant(path: Path, retries: int = READ_RETRY) -> tuple[str, str]:
    """读文本；并发写盘时 Windows 会短暂占用，重试几次而不是瘫。"""
    err = ""
    for _ in range(max(1, retries)):
        try:
            return path.read_text(encoding="utf-8", errors="replace"), ""
        except FileNotFoundError:
            return "", "文件不存在"
        except OSError as exc:
            err = f"{type(exc).__name__}: {exc}"
            time.sleep(READ_RETRY_SLEEP)
    return "", err


def read_json_tolerant(path: Path, retries: int = READ_RETRY) -> tuple[Any, str]:
    """读 JSON；slots 是临时文件+原子替换，理论安全，但曾出现半截写，仍重试。"""
    err = ""
    for _ in range(max(1, retries)):
        text, rerr = read_text_tolerant(path, retries=1)
        if rerr:
            return None, rerr
        try:
            return json.loads(text), ""
        except ValueError as exc:
            err = f"JSON 解析失败: {exc}"
            time.sleep(READ_RETRY_SLEEP)
    return None, err


def pick_slots_file(pattern: str | Path) -> tuple[Path | None, list[Path]]:
    """在 ``ops/.dispatcher_slots*.json`` 里选**唯一**一份当账本，其余备份只报不并。

    不能把 ``.bak_*`` 一起并进来：那是别的时刻的快照，混在一起会把「历史槽位」
    当成现状差异。优先正式文件名，否则取 mtime 最新的一份；返回 (选中, 被忽略)。
    """
    p = Path(pattern)
    if p.is_file():
        return p, []
    if any(ch in str(pattern) for ch in "*?["):
        base = p.parent if str(p.parent) not in ("", ".") else ROOT / "ops"
        matches = sorted(base.glob(p.name), key=lambda x: x.stat().st_mtime)
        exact = [m for m in matches if m.name == ".dispatcher_slots.json"]
        if exact:
            return exact[-1], [m for m in matches if m != exact[-1]]
        if matches:
            return matches[-1], matches[:-1]
    return None, []


def load_slots(path: Path) -> tuple[list[dict], str]:
    data, err = read_json_tolerant(path)
    if err:
        return [], err
    if not isinstance(data, list):
        return [], f"顶层不是 list（是 {type(data).__name__}）"
    return [s for s in data if isinstance(s, dict)], ""


def load_queue_in_progress(path: Path) -> tuple[list[dict], list[dict], str]:
    """返回 (全部条目, in_progress 条目, 错误)。兼容 list 与 {'items': [...]}。"""
    data, err = read_json_tolerant(path)
    if err:
        return [], [], err
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return [], [], f"items 不是 list（是 {type(items).__name__}）"
    all_items = [i for i in items if isinstance(i, dict)]
    in_prog = [i for i in all_items if str(i.get("status") or "") == "in_progress"]
    return all_items, in_prog, ""


def read_pid(path: Path) -> int:
    """读锁文件里的 pid（兼容纯数字与 JSON）。读不出返回 0。"""
    text, _ = read_text_tolerant(path, retries=2)
    if not text.strip():
        return 0
    try:
        return int(text.strip().split()[0])
    except (TypeError, ValueError):
        pass
    try:
        data = json.loads(text)
    except ValueError:
        return 0
    if isinstance(data, dict):
        try:
            return int(data.get("pid") or 0)
        except (TypeError, ValueError):
            return 0
    return 0


# ------------------------------------------------------------------ 进程归属判据
def _norm(text: str) -> str:
    return str(text or "").strip().strip('"').replace("/", "\\").lower()


def is_dispatched_tick(cmdline: str, root: Path | str) -> bool:
    """槽位 pid 的命令行是不是派工器拉起的 tick：带 ``-C <仓库根>`` 才算。

    判据刻意不绑厂商 CLI 名（doubao / claude / qwen 都可能是壳），只认两点：
    1. 仓根路径出现在命令行里（``-C D:\\Projects\\a-share-quant-selector``）；
    2. 不像「别的程序的参数里恰好裹着这个路径」——要求路径前是 ``-c``/``--cwd``
       之类的工作目录开关，或位于最早三个 token 之内（cmd.exe /c <cli> -C <root>）。
    """
    line = _norm(cmdline)
    if not line:
        return False
    norm_root = _norm(root)
    if norm_root not in line:
        return False
    # 路径前一个 token 是 -C / --cwd：最强证据。
    if re.search(r"(^|\s)(-c|--cwd|-d|--cwd=)(\s+|=)" + re.escape(norm_root), line):
        return True
    # 否则要求出现在前三个 token 里（token 边界按空白粗切，路径本身不含空格）。
    head = line.split()[:3]
    return any(norm_root in tok for tok in head)


def process_table() -> tuple[list[dict] | None, str]:
    """一次拿全表 [{pid, ppid, cmdline}]；拿不到返回 (None, 原因)，不猜 0。

    与 ops/incident.py / ops/dispatcher_guard.py 同一条 PowerShell CIM 口径；
    不装 psutil（仓里没这个依赖），也不调 wmic（会拉可见控制台）。
    """
    ps = ("Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,"
          "CommandLine | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                             capture_output=True, text=True, timeout=PROC_ENUM_TIMEOUT_SEC,
                             check=False)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return None, f"进程表读取失败: {type(exc).__name__}: {exc}"
    text = (out.stdout or "").strip()
    if not text:
        return None, "进程表为空（PowerShell 无输出）"
    try:
        data = json.loads(text.splitlines()[-1])
    except (ValueError, IndexError) as exc:
        return None, f"进程表 JSON 解析失败: {exc}"
    if isinstance(data, dict):
        data = [data]
    rows: list[dict] = []
    for r in data if isinstance(data, list) else []:
        try:
            rows.append({"pid": int(r.get("ProcessId") or 0),
                         "ppid": int(r.get("ParentProcessId") or 0),
                         "cmdline": str(r.get("CommandLine") or "")})
        except (TypeError, ValueError):
            continue
    if not rows:
        return None, "进程表无可解析行"
    return rows, ""


# ------------------------------------------------------------------------ 对账
@dataclass
class Diff:
    kind: str
    task: str
    detail: str
    pid: int | None = None
    hard: bool = True


@dataclass
class Report:
    at: str
    slots_file: str = ""
    slots_ignored: list[str] = field(default_factory=list)
    slots_count: int = 0
    queue_in_progress: int = 0
    diffs: list[Diff] = field(default_factory=list)
    soft: list[Diff] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    proc_ok: bool = True
    errors: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out = {k: 0 for k in KIND_ORDER}
        for d in self.diffs:
            out[d.kind] = out.get(d.kind, 0) + 1
        return out

    def hard_count(self) -> int:
        return sum(1 for d in self.diffs if d.hard)

    def rc(self) -> int:
        if self.errors:
            return 2
        return 1 if self.hard_count() else 0

    def signature(self) -> str:
        """一行签名：给逐分采样判断「这一分钟和上一分钟有没有变」。"""
        c = self.counts()
        return " ".join(f"{k}={c[k]}" for k in KIND_ORDER) + f" soft={len(self.soft)}"


def _alnum(text: Any) -> str:
    return re.sub(r"[^0-9a-z]", "", str(text or "").lower())


def _references(claimed_by: Any, task: str) -> bool:
    """claimed_by 引用的是不是这条任务（兼容 tick:q-A / tick-qA / q-A 写法）。"""
    key = _alnum(task)
    return bool(key) and key in _alnum(claimed_by)


def _parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt


def reconcile(
    slots: Sequence[dict],
    items: Sequence[dict],
    procs: Sequence[dict] | None,
    *,
    now: datetime | None = None,
    root: Path | str = ROOT,
    grace_sec: int = CLAIM_GRACE_SEC,
    dispatcher_pid: int = 0,
) -> Report:
    """纯函数：四类差异分类。``procs`` 为 None 时第 4 类标「无法判定」。"""
    now = now or datetime.now()
    report = Report(at=now.isoformat(timespec="seconds"))
    in_prog = [i for i in items if str(i.get("status") or "") == "in_progress"]
    report.slots_count = len(slots)
    report.queue_in_progress = len(in_prog)

    proc_by_pid: dict[int, dict] = {}
    if procs is not None:
        for row in procs:
            try:
                proc_by_pid[int(row.get("pid") or 0)] = row
            except (TypeError, ValueError):
                continue
    else:
        report.proc_ok = False

    by_task: dict[str, dict] = {}
    in_prog_ids = {str(i.get("id") or ""): i for i in in_prog}
    all_by_id = {str(i.get("id") or ""): i for i in items}
    closed_states = {"done", "failed", "dropped"}

    for idx, slot in enumerate(slots):
        task = str(slot.get("task") or "").strip()
        try:
            pid = int(slot.get("pid")) if slot.get("pid") not in (None, "") else None
        except (TypeError, ValueError):
            pid = None
        if not task:
            report.notes.append(f"槽位[{idx}] 缺 task 字段（pid={pid}）")
            continue
        if task in by_task:
            report.notes.append(f"重复槽位：{task} 出现多次（本帧只按第一条判）")
            continue
        by_task[task] = slot

        item = in_prog_ids.get(task)

        # 第 3 类（a）：槽位派出 q-A，但 q-A 现由别人的 tick 拿着。
        if item is not None and not _references(item.get("claimed_by"), task):
            report.diffs.append(Diff(
                "TASK_MISMATCH", task,
                f"槽位派出 {task}，实际由 {item.get('claimed_by') or '无'} 认领（holder_pid={item.get('holder_pid')}）",
                pid=pid))
        # 第 3 类（b）：槽位派出 q-A，但 q-A 不在队列，别的 in_progress 条目的 claimed_by 是 tick:q-A。
        cross = None
        if item is None:
            cross = next((i for i in in_prog
                          if str(i.get("id")) != task
                          and _references(i.get("claimed_by"), task)), None)
        if cross is not None:
            report.diffs.append(Diff(
                "TASK_MISMATCH", task,
                f"槽位派出 {task}，tick:{task} 实际认领 {cross.get('id')}（holder_pid={cross.get('holder_pid')}）",
                pid=pid))

        # 第 1 类：槽位有任务、队列无 in_progress。宽限期内且壳还活着 → 软差异（待认领）；
        # 队列已 done/failed/dropped → 陈旧槽（等 dispatcher reconcile 下一轮摘除），也是软差异。
        if item is None and cross is None:
            closed = all_by_id.get(task)
            qstatus = str((closed or {}).get("status") or "")
            if qstatus in closed_states:
                report.soft.append(Diff(
                    "SLOT_ONLY", task,
                    f"队列已 {qstatus}，槽位仍挂着（pid={pid}），等 reconcile 摘除（外壳存活不算在跑）",
                    pid=pid, hard=False))
                continue
            started = _parse_ts(slot.get("ts_start"))
            age = (now - started).total_seconds() if started else None
            alive = pid is not None and pid in proc_by_pid
            in_grace = (age is not None and 0 <= age <= grace_sec and alive)
            detail = (f"队列无 {task} in_progress；槽位 pid={pid} ts_start={slot.get('ts_start')}"
                      + (f"（派出 {int(age)}s，宽限 {grace_sec}s 内）" if age is not None else "（无 ts_start）"))
            if in_grace:
                report.soft.append(Diff("SLOT_ONLY", task, detail, pid=pid, hard=False))
            else:
                report.diffs.append(Diff("SLOT_ONLY", task, detail, pid=pid))

        # 第 4 类：pid 活着但命令行不是派工器拉起的 tick。
        if pid is None:
            if slot.get("source") == "queue":
                report.notes.append(f"{task} 槽位无 pid（source=queue 补登），无法探活")
            continue
        row = proc_by_pid.get(pid)
        if row is None:
            if procs is not None:
                report.notes.append(f"{task} 槽位 pid {pid} 已不在进程表（死租约，等 queue 回收）")
            continue
        if report.proc_ok and not is_dispatched_tick(str(row.get("cmdline") or ""), root):
            extra = ""
            if dispatcher_pid and row.get("ppid"):
                extra = f"，ppid={row.get('ppid')}（派工器 pid={dispatcher_pid}）"
            report.diffs.append(Diff(
                "PID_ALIEN", task,
                f"槽位 pid {pid} 存活但不是派工器拉起的 tick{extra}："
                f"{(row.get('cmdline') or '')[:120]}", pid=pid))

    # 第 2 类：队列 in_progress 没有对应槽位（串号已在上面的 cross 里报过，不重复）。
    cross_owners = {str(d.task) for d in report.diffs if d.kind == "TASK_MISMATCH"}
    for item in in_prog:
        tid = str(item.get("id") or "").strip()
        if not tid or tid in by_task:
            continue
        if any(_references(item.get("claimed_by"), a) for a in cross_owners):
            continue
        report.diffs.append(Diff(
            "QUEUE_ONLY", tid,
            f"队列 in_progress 无对应槽位：claimed_by={item.get('claimed_by')} "
            f"holder_pid={item.get('holder_pid')} claimed_at={item.get('claimed_at')}"))

    report.diffs.sort(key=lambda d: (KIND_ORDER.get(d.kind, 9), d.task))
    return report


# ------------------------------------------------------------------------ 输出
def render_text(report: Report) -> str:
    c = report.counts()
    lines = [f"# 槽位×队列 in_progress 对账 @{report.at}"]
    src = report.slots_file or "(未找到)"
    lines.append(f"槽位源 {src}｜槽位 {report.slots_count} 条｜队列 in_progress {report.queue_in_progress} 条")
    if report.slots_ignored:
        lines.append("未参与对账的备份槽位文件：" + "、".join(
            Path(p).name for p in report.slots_ignored))
    if not report.proc_ok:
        lines.append("进程表：读不出 → 第 4 类（pid 归属）本帧无法判定")
    lines.append("")
    for kind in KIND_ORDER:
        lines.append(f"[{KIND_ORDER[kind] + 1}] {KIND_LABEL[kind]}：{c[kind]} 条")
        for d in report.diffs:
            if d.kind == kind:
                lines.append(f"    - {d.task}｜{d.detail}")
    if report.soft:
        lines.append(f"[软] 宽限期内待认领（派出 <{CLAIM_GRACE_SEC}s，壳还活着）：{len(report.soft)} 条")
        for d in report.soft:
            lines.append(f"    - {d.task}｜{d.detail}")
    if report.notes:
        lines.append("[备注]")
        for n in report.notes:
            lines.append(f"    - {n}")
    if report.errors:
        lines.append("[错误]")
        for e in report.errors:
            lines.append(f"    - {e}")
    lines.append("")
    lines.append(f"rc={report.rc()}（0 无硬差异 / 1 有硬差异 / 2 输入读不出）")
    return "\n".join(lines)


def render_json(report: Report) -> str:
    payload = asdict(report)
    payload["counts"] = report.counts()
    payload["hard_count"] = report.hard_count()
    payload["rc"] = report.rc()
    payload["signature"] = report.signature()
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ------------------------------------------------------------------------ 采样
def snapshot(*, slots_path: Path, queue_path: Path, grace_sec: int,
             dispatcher_pid: int, with_proc: bool = True) -> Report:
    """取一帧：读两本账 + 进程表，然后对账。"""
    slots, serr = load_slots(slots_path)
    items, in_prog, qerr = load_queue_in_progress(queue_path)
    errors = [f"槽位读不出: {serr}"] if serr else []
    errors += [f"队列读不出: {qerr}"] if qerr else []
    procs: list[dict] | None = None
    if with_proc:
        procs, perr = process_table()
        if perr:
            errors.append(perr)
    else:
        procs = None
    report = reconcile(slots, items, procs, grace_sec=grace_sec,
                       dispatcher_pid=dispatcher_pid)
    report.slots_file = str(slots_path)
    if not with_proc:
        report.notes.append("--no-proc：第 4 类（pid 归属）本帧未判定")
    report.errors = errors + report.errors
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="派工器槽位账 × 队列 in_progress 账逐分对账（只读）")
    ap.add_argument("--slots", default=str(SLOTS_DEFAULT),
                    help="槽位文件或通配（默认 ops/.dispatcher_slots.json）")
    ap.add_argument("--queue", default=str(QUEUE_DEFAULT), help="队列文件（默认 ops/queue.json）")
    ap.add_argument("--lock", default=str(LOCK_DEFAULT), help="派工器锁（取 pid 作归属补充证据）")
    ap.add_argument("--grace", type=int, default=CLAIM_GRACE_SEC,
                    help=f"派出→claim 宽限秒（默认 {CLAIM_GRACE_SEC}，与 dispatcher 对齐）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--no-proc", action="store_true", help="跳过进程表（离线复算用，第 4 类不判）")
    ap.add_argument("--watch", type=int, metavar="MINUTES", default=0,
                    help="逐分采样 N 分钟（默认间隔 60s，只打印状态变化的行）")
    ap.add_argument("--interval", type=float, default=60.0, help="采样间隔秒（--watch 用）")
    ap.add_argument("--series", default="", help="把每帧摘要写成 JSONL 到这个路径（默认只打屏）")
    args = ap.parse_args(argv)

    slots_path, ignored = pick_slots_file(args.slots)
    if slots_path is None:
        print(f"槽位文件缺失：{args.slots}", file=sys.stderr)
        if args.json:
            print(json.dumps({"rc": 2, "errors": [f"槽位文件缺失: {args.slots}"]},
                             ensure_ascii=False))
        return 2
    if not Path(args.queue).is_file():
        print(f"队列文件缺失：{args.queue}", file=sys.stderr)
        if args.json:
            print(json.dumps({"rc": 2, "errors": [f"队列文件缺失: {args.queue}"]},
                             ensure_ascii=False))
        return 2

    dispatcher_pid = read_pid(Path(args.lock))
    frames = int(args.watch * 60 // max(1.0, args.interval)) if args.watch else 0
    total_frames = frames + 1

    series_fh = None
    if args.series:
        series_fh = Path(args.series).open("a", encoding="utf-8")
    last_sig: str | None = None
    changes = 0
    rc_final = 0
    try:
        for i in range(total_frames):
            report = snapshot(slots_path=slots_path, queue_path=Path(args.queue),
                              grace_sec=args.grace, dispatcher_pid=dispatcher_pid,
                              with_proc=not args.no_proc)
            report.slots_ignored = [str(p) for p in ignored]
            rc_final = max(rc_final, report.rc())
            if args.json and not args.watch:
                print(render_json(report))
                break
            if args.watch:
                sig = report.signature()
                print(f"[{report.at}] 槽位 {report.slots_count} / 队列 {report.queue_in_progress}｜{sig}")
                if sig != last_sig:
                    changes += 1
                    for d in report.diffs:
                        print(f"    {d.kind} {d.task}：{d.detail[:110]}")
                    last_sig = sig
                if series_fh is not None:
                    series_fh.write(json.dumps({
                        "at": report.at, "slots": report.slots_count,
                        "in_progress": report.queue_in_progress,
                        "counts": report.counts(), "soft": len(report.soft),
                        "rc": report.rc(),
                    }, ensure_ascii=False) + "\n")
                    series_fh.flush()
            else:
                print(render_text(report))
                break
            if i < total_frames - 1:
                time.sleep(max(1.0, args.interval))
            else:
                if args.watch:
                    print(f"# 采样 {total_frames} 帧（间隔 {args.interval:g}s）｜状态变化 {changes} 次｜rc={rc_final}")
    finally:
        if series_fh is not None:
            series_fh.close()
    return rc_final


if __name__ == "__main__":
    raise SystemExit(main())
