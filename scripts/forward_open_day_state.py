#!/usr/bin/env python3
"""scripts/forward_open_day_state.py — 落盘后「一条命令看三处」的当日状态聚合器（q-721）

为什么要有它：12-08 22:40 之后有三条任务（q-686 快照落盘审计 / q-688 首条前瞻记录核对 /
q-194 首批快照对账）都要先回答**同一组前置问题**：

1. forward ledger（``data/reports/forward_ledger/daily_snapshots.json``）里该交易日有几条记录，
   其中几条算**真实前瞻**（``pipeline.forward_ledger.forward_eligible``：backfill=0 且
   predicted_at/归档生成日都不晚于 trade_date）；
2. ``data/reports/selections`` 里该日有没有**生产可用**的 selection 归档
   （口径不另写，直接调 ``scripts.forward_archive_presence_gate.check``）；
3. paper 台账（``data/reports/paper_ledger/paper_ledger.json``）里该 ``signal_date`` 有几行；
4. 三处各自**最新的一条**自称是哪天——三处是不是同源。

以前这四件事要跑三、四条命令、核对三份退出码；现在一条命令、四行、一个 rc。

输出（恒四行，前缀 ``1/4`` … ``4/4``）::

    1/4 ledger: 2026-12-07 记录 0 条｜真实前瞻 0 条（末条 2026-12-04）
    2/4 selection 归档: 缺失（2026-12-07_* 无生产归档；末个 2026-12-04_215853_654238）
    3/4 paper 台账: 2026-12-07 signal_date 行 0 条（末条 2026-12-04）
    4/4 trade_date 同源: 是（三处末条均 2026-12-04）｜判定 3 判不了：目标日 2026-12-07 三处均无记录（还没到 22:30 落盘）

退出码（判据只这三档，与 accept 一致）::

    0 齐      三处都有该日、ledger 有真实前瞻、归档 PASS、paper 有行、三处末条同日
    1 有真差异 至少一处有该日，但缺一处 / ledger 只有补录 / 归档字段不合格 / 三处末条不同日
    3 判不了  缺件（ledger 或 paper 文件不存在/读不懂、selections 根目录不存在）
              或该日三处都没有记录（无物可核）

只读：不写台账、不改归档、不碰 paper。``--json`` 给机器读；``--target-date`` 供复盘某日，
``--as-of`` 供指定“现在”（默认上海时间 + ``latest_completed_trading_day``）。

口径出处（不在本文件复写）：
* 真实前瞻：``pipeline.forward_ledger.forward_eligible``
* 归档在位：``scripts.forward_archive_presence_gate.check``
* 交易日历：``utils.trading_calendar.latest_completed_trading_day``

用法::

    .venv\\Scripts\\python.exe scripts\\forward_open_day_state.py
    .venv\\Scripts\\python.exe scripts\\forward_open_day_state.py --json
    .venv\\Scripts\\python.exe scripts\\forward_open_day_state.py --target-date 2026-12-07
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 唯一口径
from scripts.forward_archive_presence_gate import check as archive_check  # noqa: E402
from utils.trading_calendar import (  # noqa: E402
    latest_completed_trading_day,
    shanghai_now,
)

DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"
DEFAULT_PAPER = ROOT / "data" / "reports" / "paper_ledger" / "paper_ledger.json"

RC_OK = 0
RC_DIFF = 1
RC_UNKNOWN = 3

VERDICT_LABEL = {RC_OK: "0 齐", RC_DIFF: "1 有真差异", RC_UNKNOWN: "3 判不了"}


def _parse_target_date(text: str) -> date:
    """``YYYY-MM-DD`` 或 ISO 时间戳 → date（时间戳只取日期，带时区也照取）。"""
    value = text.strip()
    if len(value) >= 11 and value[10] in ("T", " "):
        return datetime.fromisoformat(value.replace(" ", "T")).date()
    return date.fromisoformat(value)


def resolve_target(value: str | None) -> date:
    """目标交易日：显式给了就照用，否则取“已完成的最近交易日”。"""
    if value:
        return _parse_target_date(value)
    return latest_completed_trading_day(shanghai_now())


def _load_records(path: Path) -> tuple[list[dict] | None, str]:
    """读 ``{"records": [...]}``；返回 (records, 错误说明)。读不出时 records=None。"""
    if not path.exists():
        return None, f"文件不存在：{path}"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"读不懂：{exc.__class__.__name__}"
    if not isinstance(doc, dict):
        return None, "不是 JSON 对象"
    records = doc.get("records")
    if not isinstance(records, list):
        return None, "records 不是数组"
    return [r for r in records if isinstance(r, dict)], ""


def _latest_date(rows: list[dict], key: str) -> str | None:
    """该类记录里出现过的最大日期串；无记录 → None。"""
    values = [str(r.get(key) or "")[:10] for r in rows]
    values = [v for v in values if len(v) == 10]
    return max(values) if values else None


def _latest_archive(selections: Path) -> str | None:
    """selections 下带 selection.json 的目录里，目录名日期最大的那天。"""
    if not Path(selections).is_dir():
        return None
    latest: date | None = None
    for child in Path(selections).iterdir():
        if not child.is_dir() or not (child / "selection.json").is_file():
            continue
        try:
            stamp = date.fromisoformat(child.name[:10])
        except ValueError:
            continue
        if latest is None or stamp > latest:
            latest = stamp
    return latest.isoformat() if latest else None


def collect(
    target: date,
    *,
    ledger_path: Path = DEFAULT_LEDGER,
    selections: Path = DEFAULT_SELECTIONS,
    paper_path: Path = DEFAULT_PAPER,
) -> dict:
    """只读聚合：三处当日状态 + 三处末条 + 判定。不碰系统时间，便于假目录钉口径。"""
    target_iso = target.isoformat()

    ledger_records, ledger_error = _load_records(Path(ledger_path))
    ledger_rows: list[dict] = []
    real_rows: list[dict] = []
    ledger_latest: str | None = None
    if ledger_records is not None:
        ledger_rows = [r for r in ledger_records if str(r.get("trade_date") or "")[:10] == target_iso]
        real_rows = [r for r in ledger_rows if forward_eligible(r)]
        ledger_latest = _latest_date(ledger_records, "trade_date")

    paper_records, paper_error = _load_records(Path(paper_path))
    paper_rows: list[dict] = []
    paper_latest: str | None = None
    if paper_records is not None:
        paper_rows = [r for r in paper_records if str(r.get("signal_date") or "")[:10] == target_iso]
        paper_latest = _latest_date(paper_records, "signal_date")

    archive = archive_check(Path(selections), target)
    archive_latest = _latest_archive(Path(selections))

    missing: list[str] = []
    if ledger_records is None:
        missing.append(f"forward ledger {ledger_error}")
    if paper_records is None:
        missing.append(f"paper 台账 {paper_error}")
    if not Path(selections).is_dir():
        missing.append(f"selections 根目录不存在：{selections}")

    archive_status = str(archive.get("status") or "MISSING")
    archive_chosen = archive.get("chosen")
    archive_fields = archive.get("chosen_fields") or {}
    same_source = (
        ledger_latest is not None
        and archive_latest is not None
        and paper_latest is not None
        and ledger_latest == archive_latest == paper_latest
    )

    if missing:
        rc = RC_UNKNOWN
        reason = "缺件：" + "；".join(missing)
    elif not ledger_rows and not paper_rows and archive_status not in ("PASS", "BAD"):
        rc = RC_UNKNOWN
        reason = f"目标日 {target_iso} 三处均无记录（还没到 22:30 落盘，或无物可核）"
    else:
        problems: list[str] = []
        if not ledger_rows:
            problems.append("ledger 无该日记录")
        elif not real_rows:
            problems.append(f"ledger 该日 {len(ledger_rows)} 条均非真实前瞻（补录/标签异常）")
        if archive_status == "BAD":
            problems.append("selection 归档字段不合格：" + "；".join(archive.get("notes") or []))
        elif archive_status != "PASS":
            problems.append("selection 归档缺失/不可用")
        if not paper_rows:
            problems.append("paper 台账无该日行")
        if problems:
            rc = RC_DIFF
            reason = "；".join(problems)
        else:
            rc = RC_OK
            reason = "三处齐且末条同日"

    return {
        "target": target_iso,
        "ledger": {
            "path": str(ledger_path),
            "error": ledger_error,
            "records": len(ledger_rows),
            "real_forward": len(real_rows),
            "latest": ledger_latest,
        },
        "archive": {
            "status": archive_status,
            "rc": archive.get("rc"),
            "chosen": archive_chosen,
            "signal_date": archive_fields.get("signal_date"),
            "latest": archive_latest,
            "notes": list(archive.get("notes") or []),
        },
        "paper": {
            "path": str(paper_path),
            "error": paper_error,
            "records": len(paper_rows),
            "latest": paper_latest,
        },
        "same_source": same_source,
        "rc": rc,
        "verdict": VERDICT_LABEL[rc],
        "reason": reason,
    }


def render(result: dict) -> str:
    """恒四行；第一行 ledger，第二行归档，第三行 paper，第四行同源 + 判定。"""
    target = result["target"]
    led = result["ledger"]
    arc = result["archive"]
    pap = result["paper"]

    line1 = (
        f"1/4 ledger: {target} 记录 {led['records']} 条｜真实前瞻 {led['real_forward']} 条"
        f"（末条 {led['latest'] or '无记录'}）"
    )

    if arc["status"] == "PASS":
        line2 = (
            f"2/4 selection 归档: 存在（{arc['chosen']}，signal_date={arc['signal_date']}）"
        )
    elif arc["status"] == "BAD":
        line2 = f"2/4 selection 归档: 存在但字段不合格（{'；'.join(arc['notes']) or '见 --json'}）"
    else:
        line2 = (
            f"2/4 selection 归档: 缺失（{target}_* 无生产归档；末个 {arc['latest'] or '无'}）"
        )

    line3 = (
        f"3/4 paper 台账: {target} signal_date 行 {pap['records']} 条"
        f"（末条 {pap['latest'] or '无记录'}）"
    )

    same = "是" if result["same_source"] else "否"
    line4 = (
        f"4/4 trade_date 同源: {same}"
        f"（ledger {led['latest'] or '无'}｜archive {arc['latest'] or '无'}｜paper {pap['latest'] or '无'}）"
        f"｜判定 {result['verdict']}：{result['reason']}"
    )
    return "\n".join([line1, line2, line3, line4])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="三处当日同源状态聚合器（只读，q-721）：一条命令看 ledger/归档/paper")
    ap.add_argument("--target-date", default=None,
                    help="目标交易日 YYYY-MM-DD 或 ISO 时间戳；缺省=已完成的最近交易日")
    ap.add_argument("--as-of", default=None,
                    help="指定“现在”的日期/时间戳（仅用于推算缺省目标日）")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="forward ledger 路径")
    ap.add_argument("--selections", default=str(DEFAULT_SELECTIONS), help="selection 归档目录")
    ap.add_argument("--paper", default=str(DEFAULT_PAPER), help="paper 台账路径")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = ap.parse_args(argv)

    try:
        target = resolve_target(args.target_date or args.as_of)
    except ValueError as exc:
        print(f"目标日解析失败：{exc}（要 YYYY-MM-DD 或 ISO 时间戳）", file=sys.stderr)
        return 2

    result = collect(
        target,
        ledger_path=Path(args.ledger),
        selections=Path(args.selections),
        paper_path=Path(args.paper),
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result))
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
