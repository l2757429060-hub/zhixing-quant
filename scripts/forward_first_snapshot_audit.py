#!/usr/bin/env python3
"""scripts/forward_first_snapshot_audit.py — 首条真实 forward 快照的落盘/入账审计（q-751）

回答一个问题：**data/forward 与 reports 下落盘的 forward 快照里，有没有一条真的能入账
（A 级前瞻证据）？** 只读，不写台账、不改 data/、不跑引擎。

每条快照逐项核对（全部通过才判「可入账」）：
1. ``backfill == 0``（事后补录不算前瞻）；
2. ``predicted_at`` 可解析，且其日期 == ``trade_date``（隔日补跑不算当日）；
3. ``predicted_at`` 不早于数据可用时刻——当日日线收盘 16:00 之前落盘，说明用的还是旧数据；
   口径直接取 ``pipeline.forward_ledger.GATE_CLOSE_TIME``，不另写一份；
4. picks 的数据日同源：``input_summary.signal_date`` / ``data_cutoff.signal_date`` /
   ``data_cutoff.data_as_of`` / ``amv_timing.signal_date`` 中出现的每一个都等于
   ``trade_date``；一个都没有则判「数据日不可判定」，不可入账；
5. ``predictions.consensus`` 非空（零票快照不是证据）。

输出：每条快照的源指纹（文件相对路径 / sha256 / mtime / size）+ 「可入账/不可入账」判定；
没有任何快照时输出 ``NOT_FOUND``（rc=3），**不伪造**。

退出码::

    0 至少一条可入账
    1 有快照，但没有一条可入账
    2 输入不可读（根目录不存在等）
    3 NOT_FOUND（扫描范围内没有任何 forward 快照）

用法::

    .venv\\Scripts\\python.exe scripts\\forward_first_snapshot_audit.py
    .venv\\Scripts\\python.exe scripts\\forward_first_snapshot_audit.py --json
    .venv\\Scripts\\python.exe scripts\\forward_first_snapshot_audit.py --roots data/forward,reports
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Iterable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import GATE_CLOSE_TIME  # noqa: E402 — 唯一口径：16:00 收盘

RC_OK = 0
RC_UNBOOKABLE = 1
RC_UNREADABLE = 2
RC_NOT_FOUND = 3

DEFAULT_ROOTS = ("data/forward", "data/reports", "reports")

#: 判定「这是一条 forward 快照」的最小特征：有 trade_date，且带 predictions 或
#: record_type=daily_forecast_snapshot。
SNAPSHOT_RECORD_TYPE = "daily_forecast_snapshot"

#: picks 数据日的四个自报字段（见 pipeline.forward_ledger 的记录结构）。
PICKS_DATE_FIELDS = (
    "input_summary.signal_date",
    "data_cutoff.signal_date",
    "data_cutoff.data_as_of",
    "amv_timing.signal_date",
)

VERDICT_OK = "可入账"
VERDICT_BAD = "不可入账"


@dataclass
class SnapshotFinding:
    path: Path
    index: int | None
    record: dict[str, Any]
    sha256: str
    mtime: str
    size: int
    reasons: list[dict[str, Any]] = field(default_factory=list)

    @property
    def eligible(self) -> bool:
        return not self.reasons

    @property
    def verdict(self) -> str:
        return VERDICT_OK if self.eligible else VERDICT_BAD

    def as_dict(self) -> dict[str, Any]:
        return {
            "file": str(self.path),
            "record_index": self.index,
            "run_id": self.record.get("run_id"),
            "trade_date": self.record.get("trade_date"),
            "predicted_at": self.record.get("predicted_at"),
            "backfill": self.record.get("backfill"),
            "source": {"sha256": self.sha256, "mtime": self.mtime, "size": self.size},
            "verdict": self.verdict,
            "reasons": self.reasons,
        }


def _reason(kind: str, **extra: Any) -> dict[str, Any]:
    return {"kind": kind, **extra}


def _dotted(node: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _parse_day(value: Any) -> date | None:
    text = str(value or "").strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _parse_moment(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    # 只给日期（无时刻）：按 00:00 处理，必然早于收盘——宁可低估，不当成前瞻。
    return parsed


def _is_snapshot(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    if not str(record.get("trade_date") or "").strip():
        return False
    if record.get("record_type") == SNAPSHOT_RECORD_TYPE:
        return True
    return isinstance(record.get("predictions"), dict) and bool(record.get("predicted_at"))


def iter_snapshot_records(doc: Any) -> Iterable[tuple[int | None, dict[str, Any]]]:
    """从任意 JSON 文档里摘出快照记录：单条对象或 ``{"records": [...]}``。"""
    if isinstance(doc, dict):
        if _is_snapshot(doc):
            yield None, doc
        records = doc.get("records")
        if isinstance(records, list):
            for idx, item in enumerate(records):
                if _is_snapshot(item):
                    yield idx, item
    elif isinstance(doc, list):
        for idx, item in enumerate(doc):
            if _is_snapshot(item):
                yield idx, item


def fingerprint(path: Path) -> tuple[str, str, int]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    mtime = datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
    return digest, mtime, len(data)


def scan(roots: list[Path]) -> tuple[list[SnapshotFinding], list[str]]:
    """只读扫描 roots 下所有 ``*.json``；返回 (快照清单, 不可读告警)。"""
    findings: list[SnapshotFinding] = []
    warnings: list[str] = []
    for root in roots:
        if not root.exists():
            warnings.append(f"根目录不存在：{root}")
            continue
        for path in sorted(root.rglob("*.json")):
            if path.name.startswith("."):
                continue
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                warnings.append(f"跳过不可读 JSON：{path}（{exc.__class__.__name__}）")
                continue
            for idx, record in iter_snapshot_records(doc):
                try:
                    sha, mtime, size = fingerprint(path)
                except OSError as exc:
                    warnings.append(f"跳过不可指纹文件：{path}（{exc.__class__.__name__}）")
                    continue
                findings.append(
                    SnapshotFinding(path=path, index=idx, record=record,
                                    sha256=sha, mtime=mtime, size=size)
                )
    return findings, warnings


def classify(record: dict[str, Any],
             available_time: time = GATE_CLOSE_TIME) -> list[dict[str, Any]]:
    """五项核对；返回缺口清单（空 = 可入账）。"""
    reasons: list[dict[str, Any]] = []
    run_id = record.get("run_id")
    trade_date_text = str(record.get("trade_date") or "").strip()
    trade_day = _parse_day(trade_date_text)
    if trade_day is None:
        reasons.append(_reason("trade_date_invalid", run_id=run_id, value=trade_date_text))
        return reasons  # 日期都没有，后面几项无从谈起

    # 1. backfill
    backfill = record.get("backfill", 0)
    if backfill != 0 or isinstance(backfill, bool):
        reasons.append(_reason("backfill_nonzero", run_id=run_id, backfill=backfill))

    # 2/3. predicted_at：同日、且不早于收盘后的数据可用时刻
    predicted_raw = record.get("predicted_at")
    predicted = _parse_moment(predicted_raw)
    if predicted is None:
        reasons.append(_reason("predicted_at_missing_or_invalid", run_id=run_id,
                               value=predicted_raw))
    else:
        if predicted.date() != trade_day:
            reasons.append(_reason("predicted_at_not_same_day", run_id=run_id,
                                   trade_date=trade_date_text, value=predicted_raw))
        available_at = datetime.combine(trade_day, available_time)
        if predicted.tzinfo is not None:
            available_at = available_at.replace(tzinfo=predicted.tzinfo)
        if predicted < available_at:
            reasons.append(_reason("predicted_at_before_data_available", run_id=run_id,
                                   available_at=available_at.isoformat(timespec="seconds"),
                                   value=predicted_raw))

    # 4. picks 数据日同源
    declared: dict[str, str] = {}
    for dotted in PICKS_DATE_FIELDS:
        value = _dotted(record, dotted)
        if isinstance(value, str) and value.strip():
            declared[dotted] = value.strip()
    if not declared:
        reasons.append(_reason("picks_date_unknown", run_id=run_id,
                               checked=list(PICKS_DATE_FIELDS)))
    else:
        for dotted, value in declared.items():
            if _parse_day(value) != trade_day:
                reasons.append(_reason("picks_date_mismatch", run_id=run_id,
                                       field=dotted, value=value,
                                       trade_date=trade_date_text))

    # 5. 名单非空
    predictions = record.get("predictions") if isinstance(record.get("predictions"), dict) else {}
    consensus = predictions.get("consensus") if isinstance(predictions.get("consensus"), list) else []
    if not consensus:
        reasons.append(_reason("picks_empty", run_id=run_id, field="predictions.consensus"))

    return reasons


def run(roots: list[Path], available_time: time = GATE_CLOSE_TIME) -> dict[str, Any]:
    findings, warnings = scan(roots)
    for item in findings:
        item.reasons = classify(item.record, available_time)
    if not findings:
        state = "NOT_FOUND"
        rc = RC_NOT_FOUND
    elif any(item.eligible for item in findings):
        state = "BOOKABLE"
        rc = RC_OK
    else:
        state = "UNBOOKABLE"
        rc = RC_UNBOOKABLE
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "roots": [str(r) for r in roots],
        "state": state,
        "count": len(findings),
        "bookable": sum(1 for item in findings if item.eligible),
        "warnings": warnings,
        "snapshots": [item.as_dict() for item in findings],
        "rc": rc,
    }


def render_text(payload: dict[str, Any]) -> str:
    lines = [
        f"首条 forward 快照落盘审计｜state={payload['state']}｜"
        f"快照 {payload['count']} 条｜可入账 {payload['bookable']} 条"
    ]
    for item in payload["snapshots"]:
        loc = f"{item['file']}#{item['record_index']}" if item["record_index"] is not None \
            else item["file"]
        lines.append(
            f"SNAP {loc}｜run_id={item['run_id']}｜trade_date={item['trade_date']}｜"
            f"predicted_at={item['predicted_at']}｜backfill={item['backfill']}｜"
            f"{item['verdict']}｜sha256={item['source']['sha256'][:16]}…｜"
            f"mtime={item['source']['mtime']}"
        )
        for reason in item["reasons"]:
            extra = ", ".join(f"{k}={v}" for k, v in reason.items() if k != "kind")
            lines.append(f"  GAP {reason['kind']}（{extra}）" if extra else f"  GAP {reason['kind']}")
    for warning in payload["warnings"]:
        lines.append(f"WARN {warning}")
    if payload["state"] == "NOT_FOUND":
        lines.append(f"NOT_FOUND：扫描 {'、'.join(payload['roots'])} 下没有任何 forward 快照记录；"
                     f"不伪造首条。")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首条真实 forward 快照落盘/入账审计（只读）")
    parser.add_argument("--roots", default=",".join(DEFAULT_ROOTS),
                        help="逗号分隔的扫描根目录（相对仓库根）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args(argv)

    roots = [ROOT / part.strip() for part in args.roots.split(",") if part.strip()]
    payload = run(roots)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render_text(payload))
    return payload["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
