#!/usr/bin/env python3
"""scripts/forward_first_checklist.py — 首条真实快照落盘审计的可执行清单（q-826）

把 q-686 的人工核验四项写成一条只读命令，22:30 首条快照落盘后只需要跑它：

1. ``trade_date`` 与快照同源——记录自报的每一个数据日（``input_summary.signal_date`` /
   ``data_cutoff.signal_date`` / ``data_cutoff.data_as_of`` / ``amv_timing.signal_date``）、
   ``source_archive`` 日期前缀、以及归档 ``evaluation_metadata.signal_date`` 都必须等于
   ``trade_date``；一个自报字段都没有 = 字段契约不成立（rc2），不是「恰好全过」。
2. ``predicted_at`` 与落盘时刻同源——可解析且带时区；日期部分 == ``trade_date``；
   时刻不早于当日 22:30（口径取 ``pipeline.forward_ledger.GATE_OPEN_TIME``，不另写一份）；
   不早于归档生成时刻（``data_cutoff.archive_generated_at``），且不晚于落盘时刻
   （记录 ``captured_at``，缺省用台账文件 mtime）。
3. ``picks`` 与 ``selection.json`` 逐位一致——``predictions.consensus`` 的 code 清单与
   ``data/reports/selections/<source_archive>/selection.json`` 的 ``consensus`` 清单
   逐票比对（顺序不计），差异票要点名。
4. ``backfill == 0``——bool / 0.0 / 字符串都不算 0，缺字段即契约不成立。

只读：不写台账、不落盘、不联网、不跑引擎。

退出码::

    0  PASS      四项全过
    1  FAIL      至少一项没过（逐项点名：项名 + 期望 / 实际）
    2  CANNOT_CHECK  该日没有快照 / 台账读不懂 / 字段契约不成立（缺归档也算）
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import GATE_OPEN_TIME  # noqa: E402 — 22:30 唯一口径

RC_PASS = 0
RC_FAIL = 1
RC_CANNOT_CHECK = 2

DEFAULT_LEDGER = Path("data") / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTIONS = Path("data") / "reports" / "selections"

SHANGHAI = timezone(timedelta(hours=8))

CHECK_ORDER = ("trade_date", "predicted_at", "picks", "backfill")
CHECK_LABELS = {
    "trade_date": "trade_date 与快照同源",
    "predicted_at": "predicted_at 与落盘时刻同源",
    "picks": "picks 与 selection.json 逐位一致",
    "backfill": "backfill=0（真实前瞻，不是补录）",
}

#: 自报数据日字段（记录里出现几个就核几个）。
DATA_DATE_FIELDS = (
    "input_summary.signal_date",
    "data_cutoff.signal_date",
    "data_cutoff.data_as_of",
    "amv_timing.signal_date",
)

#: predicted_at 相对落盘时刻的宽容窗口（秒）：顺序写盘与时间戳取时会有秒级抖动。
CLOCK_TOLERANCE_SEC = 60


@dataclass
class CheckItem:
    name: str
    status: str  # pass / fail / blocked
    expected: Any = None
    actual: Any = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "pass"

    def as_dict(self) -> dict[str, Any]:
        return {
            "item": self.name,
            "label": CHECK_LABELS[self.name],
            "status": self.status,
            "expected": self.expected,
            "actual": self.actual,
            "detail": self.detail,
        }


@dataclass
class Report:
    ledger: Path
    ledger_mtime: datetime | None
    record_index: int | None
    record: dict[str, Any] | None
    items: list[CheckItem] = field(default_factory=list)
    rc: int = RC_CANNOT_CHECK
    note: str = ""

    @property
    def verdict(self) -> str:
        return {RC_PASS: "PASS", RC_FAIL: "FAIL", RC_CANNOT_CHECK: "CANNOT_CHECK"}[self.rc]

    def as_dict(self) -> dict[str, Any]:
        rec = self.record or {}
        return {
            "ledger": str(self.ledger),
            "ledger_mtime": _iso(self.ledger_mtime),
            "record_index": self.record_index,
            "trade_date": rec.get("trade_date"),
            "run_id": rec.get("run_id"),
            "verdict": self.verdict,
            "rc": self.rc,
            "note": self.note,
            "items": [i.as_dict() for i in self.items],
        }


def _iso(moment: datetime | None) -> str | None:
    if moment is None:
        return None
    return moment.isoformat(timespec="seconds")


def _dotted(node: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _parse_moment(value: Any) -> datetime | None:
    """ISO 时间戳；给不出可解析结果就 None（不猜）。"""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _parse_day(value: Any) -> date | None:
    text = str(value or "").strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _aware(moment: datetime | None) -> datetime | None:
    """无时区一律按上海本地时间补上（台账口径就是 +08:00）。"""
    if moment is None:
        return None
    if moment.tzinfo is None:
        return moment.replace(tzinfo=SHANGHAI)
    return moment


def _normalize_code(code: Any) -> str:
    text = str(code or "").strip()
    return text.zfill(6) if text.isdigit() else text


def _codes(node: Any) -> list[str]:
    if not isinstance(node, list):
        return []
    return sorted(_normalize_code(p.get("code") if isinstance(p, dict) else p) for p in node)


# ── 台账与归档读取（只读） ────────────────────────────────────────────────────


def load_ledger(path: Path) -> tuple[list[dict[str, Any]] | None, str]:
    """返回 (records, 错误说明)。读不懂一律 (None, 原因)，不当成空台账。"""
    if not path.is_file():
        return None, f"台账不存在：{path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"台账读不懂：{type(exc).__name__}: {exc}"
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return None, "台账结构不对：缺少 records 列表"
    return [r for r in records if isinstance(r, dict)], ""


def select_record(records: list[dict[str, Any]], want_date: str | None) -> tuple[int, dict[str, Any]] | None:
    """want_date 给了就取该日最后一条；没给就取台账最后一行（append-only 的最新写入）。"""
    if not records:
        return None
    if want_date is None:
        return len(records) - 1, records[-1]
    for index in range(len(records) - 1, -1, -1):
        if str(records[index].get("trade_date") or "") == want_date:
            return index, records[index]
    return None


def load_archive(selections_dir: Path, source_archive: Any) -> dict[str, Any] | None:
    name = str(source_archive or "").strip()
    if not name:
        return None
    path = selections_dir / name / "selection.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


# ── 四项 ─────────────────────────────────────────────────────────────────────


def check_trade_date(record: dict[str, Any], archive: dict[str, Any] | None) -> CheckItem:
    name = "trade_date"
    trade_date = _parse_day(record.get("trade_date"))
    if trade_date is None:
        return CheckItem(name, "blocked", "trade_date 是合法 YYYY-MM-DD",
                         record.get("trade_date"), "trade_date 缺失或不可解析")

    observations: list[tuple[str, Any]] = [
        (fld, _dotted(record, fld)) for fld in DATA_DATE_FIELDS
    ]
    source_archive = str(record.get("source_archive") or "").strip()
    if source_archive:
        observations.append(("source_archive[0:10]", source_archive[:10]))
    if archive is not None:
        observations.append(("archives:selection.json.signal_date",
                             _dotted(archive, "evaluation_metadata.signal_date")))

    seen = [(fld, val) for fld, val in observations if val not in (None, "", "")]
    if not seen:
        return CheckItem(name, "blocked",
                         "至少一个自报数据日字段（input_summary.signal_date 等）",
                         "全部缺失",
                         "字段契约不成立：记录没有任何可核的数据日自报")

    bad = [(fld, val) for fld, val in seen
           if _parse_day(val) != trade_date]
    expected = f"全部等于 trade_date={trade_date.isoformat()}"
    actual = {fld: val for fld, val in seen}
    if bad:
        return CheckItem(name, "fail", expected, actual,
                         "不同源：" + "、".join(f"{fld}={val}" for fld, val in bad))
    return CheckItem(name, "pass", expected, actual, f"核了 {len(seen)} 个自报数据日")


def check_predicted_at(record: dict[str, Any], ledger_mtime: datetime | None,
                       archive: dict[str, Any] | None) -> CheckItem:
    name = "predicted_at"
    raw = record.get("predicted_at")
    predicted = _parse_moment(raw)
    if predicted is None:
        return CheckItem(name, "blocked", "带时区的 ISO 时间戳", raw,
                         "predicted_at 缺失或不可解析")
    if predicted.tzinfo is None:
        return CheckItem(name, "blocked", "带时区（+08:00）的 ISO 时间戳", raw,
                         "predicted_at 没有时区，无法判定落在哪一刻")

    trade_date = _parse_day(record.get("trade_date"))
    if trade_date is None:
        return CheckItem(name, "blocked", "trade_date 可解析", record.get("trade_date"),
                         "先修 trade_date，否则无法判日期同源")

    landed = _aware(_parse_moment(record.get("captured_at"))) or _aware(ledger_mtime)
    gate = datetime.combine(trade_date, GATE_OPEN_TIME, tzinfo=SHANGHAI)
    archive_at = _aware(_parse_moment(_dotted(record, "data_cutoff.archive_generated_at")))

    failures: list[str] = []
    if predicted.date() != trade_date:
        failures.append(f"日期 {predicted.date()} ≠ trade_date {trade_date}")
    if predicted < gate:
        failures.append(f"时刻 {predicted.time().strftime('%H:%M')} 早于当日 "
                        f"{GATE_OPEN_TIME.strftime('%H:%M')}")
    if archive_at is not None and predicted < archive_at:
        failures.append(f"早于归档生成时刻 {_iso(archive_at)}（名单还未生成）")
    if landed is None:
        failures.append("落盘时刻不可得（无 captured_at、台账无 mtime）")
    elif predicted > landed + timedelta(seconds=CLOCK_TOLERANCE_SEC):
        failures.append(f"晚于落盘时刻 {_iso(landed)}（疑似补写/时钟前跳）")

    expected = {
        "日期": trade_date.isoformat(),
        "不早于": gate.isoformat(),
        "不早于归档": _iso(archive_at),
        "不晚于落盘": _iso(landed),
    }
    actual = {"predicted_at": _iso(predicted)}
    if failures:
        return CheckItem(name, "fail", expected, actual, "；".join(failures))
    return CheckItem(name, "pass", expected, actual, "日期/时刻/落盘顺序都对得上")


def check_picks(record: dict[str, Any], archive: dict[str, Any] | None) -> CheckItem:
    name = "picks"
    if archive is None:
        return CheckItem(name, "blocked",
                         "data/reports/selections/<source_archive>/selection.json 存在",
                         str(record.get("source_archive") or "（缺 source_archive）"),
                         "归档缺失或读不懂：picks 无从对账（字段契约不成立）")

    snapshot_codes = _codes(_dotted(record, "predictions.consensus"))
    archive_codes = _codes(archive.get("consensus"))
    if not snapshot_codes:
        return CheckItem(name, "blocked", "predictions.consensus 非空",
                         "空", "快照里没有 consensus 名单，不是可对账的记录")

    missing = sorted(set(archive_codes) - set(snapshot_codes))
    extra = sorted(set(snapshot_codes) - set(archive_codes))
    expected = {"count": len(archive_codes), "codes": archive_codes}
    actual = {"count": len(snapshot_codes), "codes": snapshot_codes}
    if missing or extra:
        detail = []
        if missing:
            detail.append("快照少了 " + "、".join(missing))
        if extra:
            detail.append("快照多了 " + "、".join(extra))
        return CheckItem(name, "fail", expected, actual, "；".join(detail))
    return CheckItem(name, "pass", expected, actual,
                     f"{len(snapshot_codes)} 只逐位一致（顺序不计）")


def check_backfill(record: dict[str, Any]) -> CheckItem:
    name = "backfill"
    if "backfill" not in record:
        return CheckItem(name, "blocked", "backfill=0（int）", "（缺字段）",
                         "字段契约不成立：记录没有 backfill")
    value = record.get("backfill")
    if isinstance(value, bool):
        flag = int(value)
    elif isinstance(value, int):
        flag = value
    else:
        return CheckItem(name, "blocked", "backfill=0（int）", value,
                         f"backfill 类型不对：{type(value).__name__}")
    if flag != 0:
        return CheckItem(name, "fail", "backfill=0", flag, f"backfill={flag} 是补录，不是前瞻")
    return CheckItem(name, "pass", "backfill=0", 0, "真实前瞻记录")


# ── 组装 ─────────────────────────────────────────────────────────────────────


def build_report(ledger: Path = DEFAULT_LEDGER,
                 selections_dir: Path = DEFAULT_SELECTIONS,
                 want_date: str | None = None,
                 ledger_mtime: datetime | None = None) -> Report:
    ledger = Path(ledger)
    records, error = load_ledger(ledger)
    if ledger_mtime is None:
        try:
            ledger_mtime = datetime.fromtimestamp(ledger.stat().st_mtime, SHANGHAI)
        except OSError:
            ledger_mtime = None

    if records is None:
        return Report(ledger, ledger_mtime, None, None, [], RC_CANNOT_CHECK, error)

    picked = select_record(records, want_date)
    if picked is None:
        scope = f"trade_date={want_date}" if want_date else "任意 trade_date"
        return Report(ledger, ledger_mtime, None, None, [],
                      RC_CANNOT_CHECK, f"该日没有快照：{scope} 在台账里找不到记录")

    index, record = picked
    archive = load_archive(Path(selections_dir), record.get("source_archive"))
    items = [
        check_trade_date(record, archive),
        check_predicted_at(record, ledger_mtime, archive),
        check_picks(record, archive),
        check_backfill(record),
    ]
    blocked = [i.name for i in items if i.status == "blocked"]
    failed = [i.name for i in items if i.status == "fail"]
    if blocked:
        rc = RC_CANNOT_CHECK
        note = "字段契约不成立：" + "、".join(blocked)
    elif failed:
        rc = RC_FAIL
        note = "未过：" + "、".join(failed)
    else:
        rc = RC_PASS
        note = "四项全过"
    return Report(ledger, ledger_mtime, index, record, items, rc, note)


def render(report: Report) -> str:
    lines = ["# 首条 forward 快照落盘审计清单（只读，q-826）", ""]
    lines.append(f"台账：{report.ledger}（mtime {_iso(report.ledger_mtime) or '不可得'}）")
    if report.record is None:
        lines.append("取行：—")
        lines.append("")
        lines.append(f"结论：{report.verdict} — {report.note}")
        return "\n".join(lines)

    lines.append(f"取行：index={report.record_index} run_id={report.record.get('run_id')} "
                 f"trade_date={report.record.get('trade_date')}")
    lines.append("")
    for item in report.items:
        mark = {"pass": "PASS", "fail": "FAIL", "blocked": "BLOCKED"}[item.status]
        lines.append(f"[{CHECK_ORDER.index(item.name) + 1}] {CHECK_LABELS[item.name]} … {mark}")
        lines.append(f"    期望：{_brief(item.expected)}")
        lines.append(f"    实际：{_brief(item.actual)}")
        if item.detail:
            lines.append(f"    说明：{item.detail}")
    passed = sum(1 for i in report.items if i.ok)
    lines.append("")
    lines.append(f"结论：{report.verdict} — {report.note}（{passed}/{len(report.items)} 项通过）")
    return "\n".join(lines)


def _brief(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text if len(text) <= 400 else text[:390] + "…（截断）"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首条 forward 快照落盘审计清单（只读）")
    parser.add_argument("--date", help="目标 trade_date（YYYY-MM-DD）；缺省取台账最后一行")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="台账路径")
    parser.add_argument("--selections-dir", default=str(DEFAULT_SELECTIONS), help="选股归档根目录")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args(argv)

    report = build_report(Path(args.ledger), Path(args.selections_dir), args.date)
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(render(report))
    return report.rc


if __name__ == "__main__":
    raise SystemExit(main())
