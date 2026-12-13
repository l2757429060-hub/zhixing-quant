#!/usr/bin/env python
"""scripts/audit_postclose.py — 盘后管线三处对账（q-244，只读）。

盘后链路有三处落盘证据，缺一处就无法证明「17:30 的定时任务真的跑到了选股」：

  1 gate 日志   D:\\Tools\\logs\\pipeline_gate.log
                每行 `yyyy-MM-dd HH:mm:ss <消息>`；关键字段：CSV 覆盖=N、
                启动 daily_pipeline.bat / 跳过 / 退出码=N。
  2 归档文件    data/archive/*.json（不含 index.json）
                每份含 archive_id / created_at / reference_date / stats / extra.path。
  3 选股日志    data/system_log.md（ai_selector.system_log 写入）
                加上 data/reports/selections/<date>_* 选股产物目录。

本脚本只读：不改任何文件、不建目录、不发网络请求。给定日期后输出三处各自的
条数 / 时间戳 / 关键字段，并把对不上的地方列成 findings。

用法::

    .venv\\Scripts\\python.exe scripts/audit_postclose.py --date 2026-12-06
    .venv\\Scripts\\python.exe scripts/audit_postclose.py --date 2026-12-04 --json
    .venv\\Scripts\\python.exe scripts/audit_postclose.py --date 2026-12-06 --no-fallback

退出码：0 三处无 error（可有 warning）；1 存在 error；2 参数错误。
「该日三处全空」记 info，不当成通过；默认再拿最近有产物的日期做一次诊断，
否则非交易日的空跑会假装健康（2026-12-06 是周日，真实断点在 12-04）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date as date_cls
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_GATE_LOG = Path(r"D:\Tools\logs\pipeline_gate.log")
DEFAULT_ARCHIVE_DIR = ROOT / "data" / "archive"
DEFAULT_SELECTION_LOG = ROOT / "data" / "system_log.md"
DEFAULT_SELECTIONS_DIR = ROOT / "data" / "reports" / "selections"

GATE_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})\s+(.*)$")
GATE_CSV = re.compile(r"CSV 覆盖=(\d+)")
GATE_EXIT = re.compile(r"退出码=(-?\d+)")
ARCHIVE_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})(\d{2})(?:_(\d{2}))?\.json$")
SELECTION_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})(\d{2})(?:_(\d{6}))?$")
LOG_ROW = re.compile(r"^\|\s*(\d{2}:\d{2}:\d{2})\s*\|")
SELECTION_ROW = re.compile(r"^\|\s*\d{2}:\d{2}:\d{2}\s*\|\s*选股\s*\|")


def _finding(code: str, severity: str, detail: str) -> dict:
    return {"code": code, "severity": severity, "detail": detail}


def is_trading_day(day: str) -> bool | None:
    """该日是否交易日（q-281）。

    非交易日闸门也会记一行「启动」然后被 daily_pipeline 自己跳过，那种日子本来
    就不该有选股行，不能算缺。日历取不到该年时退回工作日启发式，宁可按工作日判，
    也不让判定失败把对账带崩。
    """
    try:
        from utils.trading_calendar import is_trading_day as _calendar_day
        return bool(_calendar_day(day))
    except Exception:
        try:
            return date_cls.fromisoformat(day).weekday() < 5
        except ValueError:
            return None


def _iso(value) -> str:
    """把 created_at 收敛成 'YYYY-MM-DDTHH:MM:SS'，解析失败返回空串。"""
    try:
        return datetime.fromisoformat(str(value)).replace(tzinfo=None).isoformat(timespec="seconds")
    except (TypeError, ValueError):
        return ""


# ── 1. gate 日志 ──────────────────────────────────────────────

def read_gate_log(path: Path, day: str) -> dict:
    result = {
        "path": str(path), "exists": path.is_file(), "lines": 0,
        "started": 0, "skipped": 0, "csv_coverage": [], "exit_codes": [],
        "first_ts": None, "last_ts": None,
    }
    if not result["exists"]:
        return result
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    for raw in text.splitlines():
        m = GATE_LINE.match(raw.strip())
        if not m or m.group(1) != day:
            continue
        result["lines"] += 1
        ts = f"{m.group(1)}T{m.group(2)}"
        result["first_ts"] = result["first_ts"] or ts
        result["last_ts"] = ts
        msg = m.group(3)
        csv = GATE_CSV.search(msg)
        if csv:
            result["csv_coverage"].append(int(csv.group(1)))
        if "启动 daily_pipeline.bat" in msg:
            result["started"] += 1
        if "跳过" in msg:
            result["skipped"] += 1
        code = GATE_EXIT.search(msg)
        if code:
            result["exit_codes"].append(int(code.group(1)))
    return result


# ── 2. 归档文件 ──────────────────────────────────────────────

def read_archives(archive_dir: Path, day: str) -> dict:
    result = {"dir": str(archive_dir), "exists": archive_dir.is_dir(),
              "count": 0, "items": [], "unreadable": [],
              "index": {"exists": False, "current": None, "listed": 0, "linked": 0}}
    if not result["exists"]:
        return result
    index_path = archive_dir / "index.json"
    if index_path.is_file():
        result["index"]["exists"] = True
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            result["index"]["current"] = index.get("current")
            result["index"]["listed"] = len(index.get("archives", []) or [])
            result["index"]["linked"] = sum(
                len(v or []) for v in (index.get("linked_selections", {}) or {}).values())
        except (json.JSONDecodeError, OSError) as exc:
            result["unreadable"].append({"file": "index.json", "error": f"{type(exc).__name__}: {exc}"})

    for path in sorted(archive_dir.glob("*.json")):
        if path.name == "index.json":
            continue
        m = ARCHIVE_NAME.match(path.name)
        payload = None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            result["unreadable"].append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if not isinstance(payload, dict):
            result["unreadable"].append({"file": path.name, "error": "顶层不是对象"})
            continue
        created = _iso(payload.get("created_at"))
        file_date = m.group(1) if m else ""
        ref_date = str(payload.get("reference_date") or "")
        if day not in {file_date, ref_date, created[:10]}:
            continue
        stats = payload.get("stats") or {}
        extra = payload.get("extra") or {}
        declared_path = str(extra.get("path") or "")
        result["items"].append({
            "file": path.name,
            "archive_id": payload.get("archive_id") or path.stem,
            "created_at": created,
            "reference_date": ref_date,
            "file_date": file_date,
            "source": payload.get("source"),
            "total_stocks": stats.get("total_stocks"),
            "updated": stats.get("updated"),
            "failed": stats.get("failed"),
            "declared_path": declared_path,
            "declared_path_exists": (Path(declared_path).exists() if declared_path else None),
        })
    result["count"] = len(result["items"])
    return result


# ── 3. 选股日志与选股产物 ───────────────────────────────────

def read_selection(selections_dir: Path, log_path: Path, day: str) -> dict:
    result = {"dir": str(selections_dir), "exists": selections_dir.is_dir(),
              "dirs": 0, "items": [], "log_path": str(log_path),
              "log_exists": log_path.is_file(), "log_rows": 0,
              "log_selection_rows": 0,
              "log_section_exists": False,
              "naming_with_microseconds": 0, "naming_without_microseconds": 0}
    if result["exists"]:
        for path in sorted(p for p in selections_dir.iterdir() if p.is_dir()):
            m = SELECTION_NAME.match(path.name)
            if not m or m.group(1) != day:
                continue
            result["dirs"] += 1
            if m.group(5):
                result["naming_with_microseconds"] += 1
            else:
                result["naming_without_microseconds"] += 1
            result["items"].append({
                "name": path.name,
                "report_md": (path / "report.md").is_file(),
                "selection_json": (path / "selection.json").is_file(),
            })
    if result["log_exists"]:
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            result["log_error"] = f"{type(exc).__name__}: {exc}"
            return result
        in_section = False
        for line in lines:
            if line.startswith("## "):
                in_section = line.strip() == f"## {day}"
                if in_section:
                    result["log_section_exists"] = True
                continue
            if in_section and LOG_ROW.match(line):
                result["log_rows"] += 1
                if SELECTION_ROW.match(line):
                    result["log_selection_rows"] += 1
    return result


# ── 对账 ─────────────────────────────────────────────────────

def reconcile(day: str, gate: dict, archive: dict, selection: dict,
              trading_day: bool | None = None) -> list[dict]:
    findings: list[dict] = []
    counts = (gate["lines"], archive["count"], selection["dirs"])

    if not gate["exists"]:
        findings.append(_finding(
            "gate_log_missing", "error",
            f"{gate['path']} 不存在：无法证明定时闸门跑过，gate 侧条数按 0 计"))
    elif gate.get("error"):
        findings.append(_finding("gate_log_unreadable", "error", gate["error"]))

    if not archive["exists"]:
        findings.append(_finding("archive_dir_missing", "error", f"{archive['dir']} 不存在"))

    if not selection["log_exists"]:
        findings.append(_finding(
            "selection_log_missing", "warning",
            f"{selection['log_path']} 不存在（system_log.log_event 吞异常，缺文件即无历史）"))
    elif (selection.get("log_selection_rows") == 0 and gate.get("started")
          and trading_day is not False):
        # 文件在、闸门真的启动过、又是交易日，当天却一条「选股」行都没有：日志写了但没写今天（q-281）
        # 只数「选股」类行：配置/分析行不能顶替选股证据。
        findings.append(_finding(
            "selection_log_today_missing", "error",
            f"{selection['log_path']} 存在，但 ## {day} 小节 0 条选股行"
            f"（小节{'存在' if selection.get('log_section_exists') else '不存在'}，"
            f"当日其它日志行 {selection.get('log_rows', 0)} 条）；"
            f"当日 gate 记到 {gate['started']} 次启动"
            f"（CSV={gate['csv_coverage'] or '-'} 退出码={gate['exit_codes'] or '-'}）"))

    if all(n == 0 for n in counts):
        findings.append(_finding(
            "empty_day", "info",
            "该日 gate/归档/选股三处全为 0；空跑不等于通过，需确认是否非交易日或管线未触发"))
    else:
        if counts[0] != counts[1] or counts[1] != counts[2]:
            findings.append(_finding(
                "counts_differ", "warning",
                f"三处条数不等：gate={counts[0]} archive={counts[1]} selection={counts[2]}"))

    if gate["started"] and archive["count"] == 0:
        findings.append(_finding(
            "gate_started_without_archive", "error",
            f"gate 记到 {gate['started']} 次启动，但该日 0 份归档：管线中途失败或归档异常被吞"))
    if archive["count"] and selection["dirs"] == 0:
        findings.append(_finding(
            "archive_without_selection", "error",
            f"该日有 {archive['count']} 份归档但 0 个选股目录：归档后选股阶段缺失"))
    if selection["dirs"] and gate["started"] == 0:
        findings.append(_finding(
            "selection_without_gate_start", "error",
            f"该日有 {selection['dirs']} 个选股目录但 gate 无启动记录：产物无法归因到定时闸门"))

    for item in archive["items"]:
        if item["file_date"] and item["created_at"] and item["created_at"][:10] != item["file_date"]:
            findings.append(_finding(
                "timestamp_convention_mismatch", "warning",
                f"{item['file']} 文件名日期 {item['file_date']} ≠ created_at {item['created_at']}"))
        if item["reference_date"] and item["file_date"] and item["reference_date"] != item["file_date"]:
            findings.append(_finding(
                "reference_date_mismatch", "warning",
                f"{item['file']} 文件名 {item['file_date']} ≠ reference_date {item['reference_date']}"))
        if item["declared_path"] and not item["declared_path_exists"]:
            findings.append(_finding(
                "declared_path_missing", "error",
                f"{item['file']} 声明的 {item['declared_path']} 不存在"))

    if archive["index"]["listed"] and archive["index"]["current"]:
        if not (Path(archive["dir"]) / f"{archive['index']['current']}.json").is_file():
            findings.append(_finding(
                "index_current_missing", "error",
                f"index.current={archive['index']['current']} 但快照文件不存在"))

    if archive["count"] and selection["dirs"] and archive["index"]["linked"] == 0:
        findings.append(_finding(
            "selection_unlinked", "warning",
            f"该日 {archive['count']} 份归档 / {selection['dirs']} 个选股目录，index.linked_selections=0"))

    if selection["dirs"] and (selection["naming_with_microseconds"] and selection["naming_without_microseconds"]):
        findings.append(_finding(
            "selection_naming_mixed", "warning",
            "选股目录同时存在两种时间戳口径："
            f"带微秒 {selection['naming_with_microseconds']} 个 / 不带 {selection['naming_without_microseconds']} 个"))

    incomplete = [i["name"] for i in selection["items"]
                  if not i["report_md"] or not i["selection_json"]]
    if incomplete:
        findings.append(_finding(
            "selection_dir_incomplete", "warning",
            f"{len(incomplete)} 个选股目录缺 report.md/selection.json：{', '.join(incomplete[:5])}"))

    if archive["count"] and selection["dirs"]:
        last_archive = max((i["created_at"] for i in archive["items"] if i["created_at"]), default="")
        last_selection = max(i["name"] for i in selection["items"])
        if last_archive and last_archive < last_selection and last_archive[:10] == day:
            findings.append(_finding(
                "archive_older_than_selection", "warning",
                f"最后归档 {last_archive} 早于最后选股 {last_selection}：归档没覆盖后续选股"))

    return findings


def audit(day: str, *, root: Path = ROOT, gate_log: Path = DEFAULT_GATE_LOG,
          data_dir: Path | None = None, selections_dir: Path | None = None,
          with_fallback: bool = True) -> dict:
    data_dir = Path(data_dir) if data_dir else root / "data"
    selections_dir = Path(selections_dir) if selections_dir else data_dir / "reports" / "selections"
    selection_log = data_dir / "system_log.md"
    gate = read_gate_log(gate_log, day)
    archive = read_archives(data_dir / "archive", day)
    selection = read_selection(selections_dir, selection_log, day)
    findings = reconcile(day, gate, archive, selection, trading_day=is_trading_day(day))
    result = {
        "date": day,
        "gate_log": gate,
        "archive": archive,
        "selection": selection,
        "findings": findings,
        "errors": sum(1 for f in findings if f["severity"] == "error"),
        "warnings": sum(1 for f in findings if f["severity"] == "warning"),
    }

    if with_fallback and all(n == 0 for n in (gate["lines"], archive["count"], selection["dirs"])):
        latest = ""
        archive_dir = data_dir / "archive"
        if archive_dir.is_dir():
            for path in archive_dir.glob("*.json"):
                m = ARCHIVE_NAME.match(path.name)
                if m:
                    latest = max(latest, m.group(1))
        if selections_dir.is_dir():
            for path in selections_dir.iterdir():
                m = SELECTION_NAME.match(path.name)
                if path.is_dir() and m:
                    latest = max(latest, m.group(1))
        if latest and latest != day:
            result["fallback"] = audit(latest, root=root, gate_log=gate_log,
                                       data_dir=data_dir, selections_dir=selections_dir,
                                       with_fallback=False)
    return result


def format_text(result: dict) -> str:
    g, a, s = result["gate_log"], result["archive"], result["selection"]
    lines = [f"## 盘后管线对账 {result['date']}", "",
             "| 处 | 条数 | 时间戳 | 关键字段 |",
             "|---|---|---|---|"]
    lines.append(
        f"| gate 日志 | {g['lines']} | {g['first_ts'] or '-'} → {g['last_ts'] or '-'} | "
        f"启动={g['started']} 跳过={g['skipped']} CSV={g['csv_coverage']} 退出码={g['exit_codes']} |")
    lines.append(
        f"| 归档文件 | {a['count']} | "
        f"{a['items'][0]['created_at'] if a['items'] else '-'} → "
        f"{a['items'][-1]['created_at'] if a['items'] else '-'} | "
        f"index.current={a['index']['current']} linked={a['index']['linked']} |")
    lines.append(
        f"| 选股日志 | 目录 {s['dirs']} / 日志行 {s['log_rows']} / 选股行 {s.get('log_selection_rows', 0)} | "
        f"{s['items'][0]['name'] if s['items'] else '-'} → "
        f"{s['items'][-1]['name'] if s['items'] else '-'} | "
        f"报告={sum(1 for i in s['items'] if i['report_md'])} json={sum(1 for i in s['items'] if i['selection_json'])} |")
    if a["items"]:
        lines += ["", "归档明细："]
        for i in a["items"]:
            path_state = "-" if i["declared_path_exists"] is None else str(i["declared_path_exists"])
            lines.append(
                f"- {i['archive_id']} source={i['source']} reference_date={i['reference_date']} "
                f"total={i['total_stocks']} updated={i['updated']} path_exists={path_state}")
    if g["exists"]:
        lines += ["", f"gate 日志：{g['path']}"]
    lines += ["", f"findings（error={result['errors']} warning={result['warnings']}）："]
    if not result["findings"]:
        lines.append("- 无")
    for f in result["findings"]:
        lines.append(f"- [{f['severity']}] {f['code']}: {f['detail']}")
    if result.get("fallback"):
        sub = result["fallback"]
        lines += ["", f"### 回落诊断：{sub['date']}（该日全空，改用最近有产物的日期）", ""]
        lines += format_text(sub).splitlines()
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="盘后管线三处对账（只读）")
    ap.add_argument("--date", default="", help="对账日期 YYYY-MM-DD，默认昨天")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--gate-log", default=str(DEFAULT_GATE_LOG))
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--selections-dir", default="")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--no-fallback", action="store_true", help="该日全空时不回落诊断")
    args = ap.parse_args(argv)

    if args.date:
        try:
            day = date_cls.fromisoformat(args.date).isoformat()
        except ValueError:
            print(f"--date 非法：{args.date!r}，需要 YYYY-MM-DD", file=sys.stderr)
            return 2
    else:
        from utils.trading_calendar import shanghai_now
        day = (shanghai_now().date() - timedelta(days=1)).isoformat()

    root = Path(args.root).resolve()
    data_dir = Path(args.data_dir) if args.data_dir else None
    selections_dir = Path(args.selections_dir) if args.selections_dir else None
    result = audit(day, root=root, gate_log=Path(args.gate_log), data_dir=data_dir,
                   selections_dir=selections_dir, with_fallback=not args.no_fallback)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else format_text(result))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
