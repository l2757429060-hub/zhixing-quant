"""ops/forward_schema_guard.py — forward 台账逐记录 schema 守卫（q-732，只读）。

只回答一件事：``data/reports/forward_ledger/daily_snapshots.json`` 的每条记录，
在**必备字段 / 类型 / 枚举**上是否和写入端 schema 一致；不一致的行落在第几条的哪个字段。
不看新鲜度（``ops/check_ledger.py`` / ``ops/check_forward.py`` 负责断更），
也不判前瞻合格性（``scripts/autonomy_gate_check.py`` 的 forward_real_records 负责
backfill/predicted_at 的口径），只判「这一行结构是否可信、能否被下游按 schema 读取」。

字段真值不在本文件另造一份：
* 必备字段 = ``pipeline.forward_ledger.REQUIRED_FIELDS``
  ≡ ``scripts/autonomy_gate_check.py`` 的 ``FORWARD_REQUIRED_FIELDS``；
  本脚本用 ``ast`` 读这两份源码比对（不 import 包，避免为一次体检拉起 pandas）。
* ``record_type`` / ``schema_version`` / ``source_archive`` / ``content_hash`` /
  ``data_cutoff`` 取自 ``pipeline.forward_ledger.record_daily_snapshot`` 的落盘结构。
  显式 ``None`` 只在写入端明确允许降级的字段（factor_snapshot_version /
  model_fingerprint）按 WARN 记，其余按 ERROR。

用法：
    python ops/forward_schema_guard.py                 # 人读
    python ops/forward_schema_guard.py --json          # 机器读
    python ops/forward_schema_guard.py --path <file>   # 盘外副本
    python ops/forward_schema_guard.py --no-sync       # 跳过源码口径比对
退出码：0 合规；1 有 ERROR；2 文件缺失/整文件不可解析；3 空台账（0 条记录）。
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LEDGER_REL = Path("data") / "reports" / "forward_ledger" / "daily_snapshots.json"
WRITER_SRC = ROOT / "pipeline" / "forward_ledger.py"
GATE_SRC = ROOT / "scripts" / "autonomy_gate_check.py"

#: 与 pipeline.forward_ledger.REQUIRED_FIELDS / autonomy_gate_check.FORWARD_REQUIRED_FIELDS 同值。
CANONICAL_REQUIRED = (
    "trade_date",
    "predicted_at",
    "factor_snapshot_version",
    "model_fingerprint",
    "run_id",
    "backfill",
)
RECORD_TYPE_ENUM = ("daily_forecast_snapshot",)
SCHEMA_VERSION_ENUM = (1,)
BACKFILL_ENUM = (0, 1, False, True)
_HASH_RE = re.compile(r"[0-9a-f]{64}")

#: 缺字段即 ERROR 的路径：六个 canonical 必备字段 + 写入端结构性字段。
#: 其余（data_cutoff 子字段 / predictions_status）缺了记 WARN，不把旧行误判成损坏。
MISSING_ERROR_PATHS = frozenset(CANONICAL_REQUIRED + (
    "record_type", "schema_version", "source_archive", "content_hash", "data_cutoff",
))
#: 写入端明确允许显式 None 的降级字段：有键但为 null 只记 WARN。
NULL_TOLERANT = frozenset(("factor_snapshot_version", "model_fingerprint"))
#: 归档缺失（predictions_status 以 archive_ 开头）时写入端会写 null 的字段：
#: 这类行是「如实的空观测」，结构合法但证据链断了，判 WARN 交给 check_forward 判断更。
ARCHIVE_DEGRADED_NULL = frozenset(("source_archive", "data_cutoff.signal_date",
                                   "data_cutoff.archive_generated_at"))
_DEGRADED_PREFIX = "archive_"


def _severity(record: dict[str, Any], path: str, present: bool, value: Any) -> str:
    if not present:
        return "error" if path in MISSING_ERROR_PATHS else "warn"
    if value is None:
        if path in NULL_TOLERANT:
            return "warn"
        status = str(record.get("predictions_status") or "")
        if path in ARCHIVE_DEGRADED_NULL and status.startswith(_DEGRADED_PREFIX):
            return "warn"
    return "error"

#: (字段路径, 判定种类)。Nested 用点路径。
FIELD_SPECS: tuple[tuple[str, str], ...] = (
    ("record_type", "record_type"),
    ("schema_version", "schema_version"),
    ("trade_date", "date"),
    ("predicted_at", "dt"),
    ("factor_snapshot_version", "str_or_none"),
    ("model_fingerprint", "fingerprint"),
    ("run_id", "str"),
    ("backfill", "backfill"),
    ("source_archive", "str"),
    ("content_hash", "hash64"),
    ("data_cutoff", "object"),
    ("data_cutoff.signal_date", "date"),
    ("data_cutoff.archive_generated_at", "dt"),
    ("data_cutoff.data_as_of", "date"),
    ("predictions_status", "str"),
)
EXIT_OK, EXIT_FAIL, EXIT_UNREADABLE, EXIT_EMPTY = 0, 1, 2, 3


def _get(record: dict[str, Any], dotted: str) -> tuple[bool, Any]:
    cur: Any = record
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def _is_day(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 10:
        return False
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


def _is_aware_dt(value: Any) -> tuple[bool, str]:
    if not isinstance(value, str):
        return False, f"应为带时区 ISO 字符串，实为 {type(value).__name__}"
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False, "不是合法 ISO 时间"
    if parsed.tzinfo is None:
        return False, "缺少时区"
    return True, ""


def _judge(kind: str, value: Any) -> str:
    """返回空串 = 通过；否则返回人读原因（不含严重度）。"""
    if kind == "str":
        return "" if isinstance(value, str) and value.strip() else "应为非空字符串"
    if kind == "str_or_none":
        if value is None:
            return ""
        return "" if isinstance(value, str) and value.strip() else "应为非空字符串或 null"
    if kind == "date":
        return "" if _is_day(value) else "应为 YYYY-MM-DD 日期字符串"
    if kind == "dt":
        ok, why = _is_aware_dt(value)
        return "" if ok else why
    if kind == "int":
        return "" if isinstance(value, int) and not isinstance(value, bool) else "应为整数"
    if kind == "hash64":
        return "" if isinstance(value, str) and _HASH_RE.fullmatch(value) else "应为 64 位十六进制串"
    if kind == "object":
        return "" if isinstance(value, dict) else "应为 JSON 对象"
    if kind == "record_type":
        if not isinstance(value, str):
            return "应为字符串"
        return "" if value in RECORD_TYPE_ENUM else f"枚举外取值 {value!r}"
    if kind == "schema_version":
        if isinstance(value, bool) or not isinstance(value, int):
            return "应为整数"
        return "" if value in SCHEMA_VERSION_ENUM else f"枚举外取值 {value!r}（当前仅支持 {SCHEMA_VERSION_ENUM}）"
    if kind == "backfill":
        if value not in BACKFILL_ENUM:
            return f"应为 0/1（可接受 false/true），实为 {value!r}"
        return ""
    if kind == "fingerprint":
        if not isinstance(value, dict):
            return "应为对象（含 fingerprint 短指纹）"
        fp = value.get("fingerprint")
        return "" if isinstance(fp, str) and fp.strip() else "缺少非空 fingerprint 短指纹"
    raise AssertionError(f"未知判定种类: {kind}")


def check_records(data: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """逐记录检查。返回 (issues, ledger_level_errors)。空台账返回空 issues，不抛异常。"""
    issues: list[dict[str, Any]] = []
    ledger_errors: list[str] = []
    if not isinstance(data, dict):
        return issues, [f"台账根节点应为 JSON 对象，实为 {type(data).__name__}"]
    records = data.get("records")
    if not isinstance(records, list):
        return issues, ["台账缺少 records 数组"]
    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            issues.append({"index": idx, "field": "<record>", "severity": "error",
                           "detail": f"记录应为 JSON 对象，实为 {type(record).__name__}"})
            continue
        for path, kind in FIELD_SPECS:
            present, value = _get(record, path)
            if not present:
                issues.append({"index": idx, "field": path,
                               "severity": _severity(record, path, False, None),
                               "detail": "缺少必备字段"})
                continue
            reason = _judge(kind, value)
            if not reason:
                continue
            issues.append({"index": idx, "field": path, "severity": _severity(record, path, True, value),
                           "detail": reason})
    return issues, ledger_errors


def _tuple_constant(path: Path, name: str) -> tuple[Any, ...] | None:
    """用 ast 读模块级 tuple 常量（不执行被读文件）。读不到返回 None。"""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t for t in node.targets if isinstance(t, ast.Name) and t.id == name]
            if not targets:
                continue
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                return None
            return tuple(value) if isinstance(value, (tuple, list)) else None
    return None


def check_field_list_sync() -> list[dict[str, Any]]:
    """三条口径（本文件 / 写入端 / 体检脚本）的必备字段必须同值，漂移即 error。"""
    issues: list[dict[str, Any]] = []
    sources = (
        ("pipeline/forward_ledger.py::REQUIRED_FIELDS", WRITER_SRC, "REQUIRED_FIELDS"),
        ("scripts/autonomy_gate_check.py::FORWARD_REQUIRED_FIELDS", GATE_SRC, "FORWARD_REQUIRED_FIELDS"),
    )
    for label, path, const in sources:
        if not path.exists():
            issues.append({"index": -1, "field": label, "severity": "error",
                           "detail": "口径源文件不存在，无法比对"})
            continue
        found = _tuple_constant(path, const)
        if found is None:
            issues.append({"index": -1, "field": label, "severity": "error",
                           "detail": "读不到该常量（源码结构变了？）"})
            continue
        if tuple(found) != CANONICAL_REQUIRED:
            issues.append({"index": -1, "field": label, "severity": "error",
                           "detail": f"字段清单漂移：{tuple(found)!r} ≠ 本守卫 {CANONICAL_REQUIRED!r}"})
    return issues


def build_report(path: Path, skip_sync: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = {"path": str(path), "status": "OK", "records": 0,
                              "errors": [], "warnings": [], "exit_code": EXIT_OK}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        report.update(status="UNREADABLE", exit_code=EXIT_UNREADABLE, errors=[{"detail": "台账文件不存在"}])
        return report
    except (OSError, ValueError) as exc:
        report.update(status="UNREADABLE", exit_code=EXIT_UNREADABLE,
                      errors=[{"detail": f"整文件不可解析: {type(exc).__name__}: {exc}"}])
        return report
    issues, ledger_errors = check_records(data)
    record_count = len(data.get("records") or []) if isinstance(data, dict) else 0
    report["records"] = record_count
    if not skip_sync:
        issues = check_field_list_sync() + issues
    report["errors"] = [i for i in issues if i["severity"] == "error"] + [
        {"index": -1, "field": "<ledger>", "severity": "error", "detail": t} for t in ledger_errors]
    report["warnings"] = [i for i in issues if i["severity"] == "warn"]
    if report["errors"]:
        report.update(status="FAIL", exit_code=EXIT_FAIL)
    elif record_count == 0:
        report.update(status="EMPTY", exit_code=EXIT_EMPTY)
    return report


def render(report: dict[str, Any], max_show: int = 20) -> str:
    lines = ["forward 台账 schema 守卫（只读）",
             f"文件：{report['path']}",
             f"记录：{report['records']} 条｜ERROR {len(report['errors'])}｜WARN {len(report['warnings'])}"]
    for issue in report["errors"][:max_show]:
        idx, field_name = issue.get("index", -1), issue.get("field", "<ledger>")
        where = f"records[{idx}]" if idx >= 0 else field_name
        field = "" if idx < 0 else f".{field_name}"
        lines.append(f"  [ERROR] {where}{field}：{issue['detail']}")
    if len(report["errors"]) > max_show:
        lines.append(f"  …另有 {len(report['errors']) - max_show} 条 ERROR（--json 看全量）")
    for issue in report["warnings"][:max_show]:
        idx, field_name = issue.get("index", -1), issue.get("field", "<ledger>")
        where = f"records[{idx}]" if idx >= 0 else field_name
        lines.append(f"  [WARN ] {where}.{field_name}：{issue['detail']}")
    if len(report["warnings"]) > max_show:
        lines.append(f"  …另有 {len(report['warnings']) - max_show} 条 WARN")
    lines.append({"OK": "结论 OK：逐记录字段/类型/枚举与写入端 schema 一致",
                  "FAIL": "结论 FAIL：见上方 ERROR（行号从 0 起）",
                  "EMPTY": "结论 EMPTY：台账 0 条记录，schema 无从校验（不是健康）",
                  "UNREADABLE": "结论 UNREADABLE：文件缺失或整文件解析失败"}[report["status"]])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="forward 台账逐记录 schema 守卫（只读）")
    parser.add_argument("--path", default=str(ROOT / LEDGER_REL), help="台账路径")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    parser.add_argument("--no-sync", action="store_true", help="跳过三处字段清单比对")
    parser.add_argument("--max-show", type=int, default=20, help="人读模式最多打印多少条")
    args = parser.parse_args(argv)
    report = build_report(Path(args.path), skip_sync=args.no_sync)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render(report, max_show=args.max_show))
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
