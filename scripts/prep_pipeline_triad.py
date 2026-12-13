#!/usr/bin/env python
r"""scripts/prep_pipeline_triad.py — 17:35 盘后管线「三处 + 两处」对账（q-122 到点前预演）

为什么单独做一个脚本：q-324 已经把「gate/归档/选股日志」的**仓库内侧**固化成
`ops/rerun_postclose.py --check`，但它读不到**仓库外侧**那三处证据——闸门 ps1 写的
`D:\Tools\logs\pipeline_gate.log`、cmd 重定向写的 `logs\pipeline_scheduled.log`、
计划任务自身的 `LastTaskResult`。17:35 人工核对（`reports/pipeline_chain_2026.md` §5.3）
靠的就是这三处；本脚本把它们和落盘两处（`data/archive`、`data/reports`）收成一张判据表，
给一个 rc，q-122 到点后只需要跑一条命令 + 读结论。

rc 口径（四个码全钉住，单测覆盖）：
  0  齐         已确证今天触发，五处全部当日命中
  1  落了但不全  已确证触发，但有任一处缺失/未完成/带异常 → 按 §5.4 21:30 前补跑
  2  未触发      没有任何今天的触发证据（任务 LastRunTime 停在旧日期、两处日志都没动）
  3  取不到证据  任务信息查不到、日志侧也给不出触发证据，判断不了（不许猜成「未触发」）

用法：
  python scripts/prep_pipeline_triad.py --date 2026-12-07            # 现采现判
  python scripts/prep_pipeline_triad.py --date 2026-12-07 --json     # 机器可读
  python scripts/prep_pipeline_triad.py --date 2026-12-07 --snapshot s.json   # 只判不采
  python scripts/prep_pipeline_triad.py --date 2026-12-07 --collect s.json    # 采了存档

--snapshot 走纯判据路径，不碰生产文件：单测靠它把 4 个 rc 钉死。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, date as _date
from pathlib import Path

DEFAULT_TASK = "AShare-DailyPipeline"
DEFAULT_GATE_LOG = r"D:\Tools\logs\pipeline_gate.log"

RC_ALL = 0
RC_PARTIAL = 1
RC_NOT_TRIGGERED = 2
RC_NO_EVIDENCE = 3

# 状态码 → 中文标签（表里给眼睛看，json 里给机器看）
LABEL = {
    "ok": "齐",
    "partial": "未完成",
    "stale": "旧证据",
    "missing": "缺失",
    "failed": "失败",
    "not_run": "未跑过",
    "unknown": "取不到",
}

TRIGGERED_STATES = {"ok", "partial", "failed"}


# ---------------------------------------------------------------- 读取与解码
def _decode(raw: bytes) -> str:
    """按字节头猜编码：UTF-8 带/不带 BOM → UTF-16LE → GBK。PS5.1 Add-Content 是 UTF-8，
    cmd 的 >> 重定向默认 ANSI(936)，两种都会遇到。"""
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16-le", "replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", "replace")
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def read_tail(path: Path, limit: int = 8192) -> dict:
    """读文件尾 limit 字节。返回 {exists,size,mtime,tail_lines,error}。不吞异常。"""
    info = {"path": str(path), "exists": False, "size": 0, "mtime": None,
            "tail_lines": [], "error": None}
    try:
        if not path.is_file():
            return info
        size = path.stat().st_size
        with path.open("rb") as fh:
            fh.seek(max(0, size - limit))
            raw = fh.read()
        info.update(exists=True, size=size,
                    mtime=datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S"),
                    tail_lines=_decode(raw).splitlines()[-8:])
    except OSError as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _parse_ps_date(value):
    """PowerShell 5.1 的 ConvertTo-Json 把 DateTime 写成 /Date(<epoch_ms>)/，
    PS7 写成 ISO 字符串。两种都认。"""
    if value in (None, ""):
        return None
    if isinstance(value, str):
        m = re.match(r"/Date\((-?\d+)\)/", value.strip())
        if m:
            return datetime.fromtimestamp(int(m.group(1)) / 1000)
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().replace(tzinfo=None)
        except ValueError:
            return None
    return None


def probe_task(task_name: str) -> dict:
    """查计划任务自身证据。失败不抛，返回 ok=False + error，由判据判成 rc=3/2。"""
    out = {"name": task_name, "ok": False, "last_run_time": None,
           "last_task_result": None, "next_run_time": None, "error": None}
    ps = ("$i = Get-ScheduledTaskInfo -TaskName '{0}' -ErrorAction Stop; "
          "$i | Select-Object LastRunTime,LastTaskResult,NextRunTime | ConvertTo-Json -Compress"
          ).format(task_name)
    try:
        cp = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace")
        if cp.returncode != 0 or not cp.stdout.strip():
            out["error"] = (cp.stderr or cp.stdout or "empty output").strip()[:300]
            return out
        data = json.loads(cp.stdout.strip())
        out.update(ok=True,
                   last_run_time=_parse_ps_date(data.get("LastRunTime")),
                   last_task_result=data.get("LastTaskResult"),
                   next_run_time=_parse_ps_date(data.get("NextRunTime")))
        out["last_run_time"] = out["last_run_time"] and out["last_run_time"].strftime("%Y-%m-%dT%H:%M:%S")
        out["next_run_time"] = out["next_run_time"] and out["next_run_time"].strftime("%Y-%m-%dT%H:%M:%S")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _dir_entries(base: Path, prefix: str) -> list:
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix))


def probe_archive(root: Path, day: str) -> dict:
    base = root / "data" / "archive"
    out = {"path": str(base), "error": None, "matches": []}
    try:
        out["matches"] = sorted(p.name for p in base.iterdir()
                                if p.is_file() and p.name.startswith(day) and p.name.endswith(".json"))
    except OSError as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def probe_reports(root: Path, day: str) -> dict:
    """选股目录两种历史结构都认（daily_pipeline._find_selection_dirs 同口径）：
    data/reports/selections/<day>* 与 data/reports/<day>*。"""
    out = {"path": str(root / "data" / "reports"), "error": None,
           "selections_dirs": [], "date_dirs": [], "with_selection_json": []}
    try:
        sel = _dir_entries(root / "data" / "reports" / "selections", day)
        out["selections_dirs"] = sel
        out["with_selection_json"] = [d for d in sel
                                      if (root / "data" / "reports" / "selections" / d / "selection.json").exists()]
        out["date_dirs"] = _dir_entries(root / "data" / "reports", day)
    except OSError as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def collect(root: Path, day: str, gate_log: str = DEFAULT_GATE_LOG,
            scheduled_log: str = None, task_name: str = DEFAULT_TASK) -> dict:
    sched = Path(scheduled_log) if scheduled_log else root / "logs" / "pipeline_scheduled.log"
    return {
        "date": day,
        "collected_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "gate_log": read_tail(Path(gate_log)),
        "scheduled_log": read_tail(sched),
        "task": probe_task(task_name),
        "archive": probe_archive(root, day),
        "reports": probe_reports(root, day),
    }


# ---------------------------------------------------------------- 判据
def _date_of(ts):
    return ts.split("T")[0] if ts else None


def _judge_gate_log(info, day) -> dict:
    """闸门日志有两条正常出口：真启动（启动 daily_pipeline + 退出码=）与主动跳过
    （init 在跑 / CSV<4500 时 `跳过选股` 后 exit 0）。跳过算「闸门跑过、管线没跑」——
    属于触发但落盘必然不全，交给 rc=1，不算未触发。"""
    row = {"point": "gate_log", "path": info.get("path"), "status": "missing", "detail": ""}
    if info.get("error"):
        row.update(status="unknown", detail=f"读不了：{info['error']}")
        return row
    if not info.get("exists"):
        row["detail"] = "文件不存在"
        return row
    if _date_of(info.get("mtime")) != day:
        row.update(status="stale", detail=f"最后写入 {info.get('mtime')}，不是 {day}")
        return row
    text = "\n".join(info.get("tail_lines") or [])
    if not text.strip():
        row.update(status="partial", detail="当日有写入但尾段为空")
    elif "启动 daily_pipeline" in text and "退出码=" in text:
        row.update(status="ok", detail="启动与退出码都在（闸门跑完一轮）")
    elif "启动 daily_pipeline" in text:
        row.update(status="partial", detail="已启动但还没有退出码（可能仍在跑）")
    elif "跳过" in text:
        row.update(status="ok", detail="闸门跳过分支（管线未启动，落盘必然不全）")
    else:
        row.update(status="partial", detail="当日有写入但认不出闸门标记")
    return row


def _judge_log(snap_key_label, info, day, wanted_marks) -> dict:
    """日志类证据：存在 → 当日 → 认得出标记。wanted_marks=(启动标记集合, 完成标记集合)。"""
    row = {"point": snap_key_label, "path": info.get("path"), "status": "missing", "detail": ""}
    if info.get("error"):
        row.update(status="unknown", detail=f"读不了：{info['error']}")
        return row
    if not info.get("exists"):
        row["detail"] = "文件不存在"
        return row
    if _date_of(info.get("mtime")) != day:
        row.update(status="stale", detail=f"最后写入 {info.get('mtime')}，不是 {day}")
        return row
    text = "\n".join(info.get("tail_lines") or [])
    if not text.strip():
        row.update(status="partial", detail="当日有写入但尾段为空")
        return row
    miss = [m for m in wanted_marks if m not in text]
    if miss:
        row.update(status="partial", detail="当日有写入，尾段缺标记：" + " / ".join(miss))
        return row
    row.update(status="ok", detail=f"当日命中标记 {len(wanted_marks)} 个")
    return row


def _judge_task(info, day) -> dict:
    row = {"point": "task", "path": f"TaskScheduler:{info.get('name')}", "status": "unknown", "detail": ""}
    if not info.get("ok"):
        row["detail"] = f"查询失败：{info.get('error') or '无输出'}"
        return row
    res = info.get("last_task_result")
    lrt_day = _date_of(info.get("last_run_time"))
    if res == 0x41303:  # SCHED_S_TASK_HAS_NOT_RUN
        row.update(status="not_run", detail="LastTaskResult=0x41303（从未运行过）")
        return row
    if lrt_day is None:
        row.update(status="not_run", detail="LastRunTime 不可解析")
        return row
    if lrt_day != day:
        row.update(status="stale",
                   detail=f"最后一次运行 {info.get('last_run_time')}（不是 {day}），LastTaskResult={res}")
        return row
    if res == 0:
        row.update(status="ok", detail=f"当日运行过，LastTaskResult=0")
    elif res == 0x41301:  # 正在运行
        row.update(status="partial", detail="LastTaskResult=0x41301（仍在运行）")
    else:
        row.update(status="failed", detail=f"当日运行过但 LastTaskResult={res}（非 0）")
    return row


def _judge_archive(info, day) -> dict:
    row = {"point": "archive", "path": info.get("path"), "status": "missing", "detail": ""}
    if info.get("error"):
        row.update(status="unknown", detail=f"读不了：{info['error']}")
    elif info.get("matches"):
        row.update(status="ok", detail=f"{len(info['matches'])} 份当日归档：" + ", ".join(info["matches"][:3]))
    else:
        row["detail"] = f"data/archive 下没有 {day}*.json"
    return row


def _judge_reports(info, day) -> dict:
    row = {"point": "reports", "path": info.get("path"), "status": "missing", "detail": ""}
    if info.get("error"):
        row.update(status="unknown", detail=f"读不了：{info['error']}")
        return row
    sel_dirs, date_dirs = info.get("selections_dirs") or [], info.get("date_dirs") or []
    with_json = info.get("with_selection_json") or []
    if not sel_dirs and not date_dirs:
        row["detail"] = f"没有 {day}* 选股/报告目录"
        return row
    if sel_dirs and not with_json:
        row.update(status="partial",
                   detail=f"{len(sel_dirs)} 个当日选股目录但都没有 selection.json")
        return row
    row.update(status="ok",
               detail=f"选股目录 {len(sel_dirs)} 个（含 selection.json {len(with_json)}）、日期目录 {len(date_dirs)} 个")
    return row


def judge(snapshot: dict, day: str = None) -> dict:
    """纯判据：只读 snapshot，不碰文件系统。返回 {rc, triggered, rows, reason}。"""
    day = day or snapshot.get("date")
    if not day:
        raise ValueError("snapshot 缺 date")
    rows = [
        _judge_gate_log(snapshot.get("gate_log") or {}, day),
        _judge_log("scheduled_log", snapshot.get("scheduled_log") or {}, day, ["阶段 1/5", "阶段 5/5"]),
        _judge_task(snapshot.get("task") or {}, day),
        _judge_archive(snapshot.get("archive") or {}, day),
        _judge_reports(snapshot.get("reports") or {}, day),
    ]
    states = {r["point"]: r["status"] for r in rows}
    triggered = any(states[p] in TRIGGERED_STATES for p in ("gate_log", "scheduled_log", "task"))
    if not triggered and "unknown" in states.values():
        rc, reason = RC_NO_EVIDENCE, "任务信息取不到，日志侧也没有当日触发证据——判断不了，别猜成未触发"
    elif not triggered:
        rc, reason = RC_NOT_TRIGGERED, "没有任何当日触发证据（任务停在旧日期、两处日志未动）"
    elif all(r["status"] == "ok" for r in rows):
        rc, reason = RC_ALL, "五处全部当日命中"
    else:
        bad = [f"{r['point']}={r['status']}" for r in rows if r["status"] != "ok"]
        rc, reason = RC_PARTIAL, "已触发但不全：" + ", ".join(bad)
    return {"date": day, "rc": rc, "triggered": triggered, "rows": rows, "reason": reason,
            "snapshot": snapshot}


def render(result: dict) -> str:
    lines = [f"# 盘后管线对账 {result['date']}   rc={result['rc']}  {result['reason']}", ""]
    lines.append(f"{'处':<16}{'状态':<8}证据 / 明细")
    lines.append("-" * 96)
    for row in result["rows"]:
        ev = (row.get("path") or "")
        lines.append(f"{row['point']:<16}{LABEL.get(row['status'], row['status']):<8}{ev} — {row['detail']}")
    lines.append("")
    lines.append({
        RC_ALL: "→ 齐活：不需要补跑，q-122 可直接按本表记账。",
        RC_PARTIAL: "→ 已触发但不全：按 reports/pipeline_chain_2026.md §5.4 在 21:30 前补跑，并写清是补跑。",
        RC_NOT_TRIGGERED: "→ 未触发：到点后仍未触发才按 §5.4 补跑；现在是预演/提前查，属正常。",
        RC_NO_EVIDENCE: "→ 取不到证据：先修取证路径（任务名/权限/日志路径），不要按「未触发」记账。",
    }[result["rc"]])
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="17:35 盘后管线三处+两处对账")
    ap.add_argument("--date", default=None, help="对账日期，默认今天；--snapshot 时默认取快照里的 date")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--gate-log", default=DEFAULT_GATE_LOG)
    ap.add_argument("--scheduled-log", default=None)
    ap.add_argument("--task-name", default=DEFAULT_TASK)
    ap.add_argument("--snapshot", default=None, help="只判不采：读这个 json 当证据")
    ap.add_argument("--collect", default=None, help="采完把 snapshot 存到这个路径再判")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args(argv)

    if args.snapshot:
        snap = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
        day = args.date or snap.get("date") or datetime.now().strftime("%Y-%m-%d")
        result = judge(snap, day)
    else:
        day = args.date or datetime.now().strftime("%Y-%m-%d")
        snap = collect(Path(args.root), day, args.gate_log, args.scheduled_log, args.task_name)
        if args.collect:
            Path(args.collect).write_text(json.dumps(snap, ensure_ascii=False, indent=2,
                                                     default=str), encoding="utf-8")
        result = judge(snap)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(render(result))
    return result["rc"]


if __name__ == "__main__":
    sys.exit(main())
