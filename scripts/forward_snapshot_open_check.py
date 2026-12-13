#!/usr/bin/env python3
"""scripts/forward_snapshot_open_check.py — 首条 forward 快照开张体检（q-869，只读）

回答一个问题：**某个 trade_date 的 A 级前瞻快照，现在能不能签字？**

三件事，缺一不算开张：

1. ``backfill=0``（写死的标签也得是真 0）；
2. ``predicted_at`` 早于次日开盘——且不得晚于 ``trade_date``（隔日补跑即使标签写 0 也不算）；
   次日开盘用 ``scripts/forward_settle_calendar.next_trading_day`` 的日历，09:30 +08:00；
3. 名单同源：``predictions.consensus`` 与 ``source_archive`` 的 ``selection.json`` 逐位一致
   （code / name / composite_score / rank），且 ``predictions_status=ok``。

没有记录时先看归档在不在：``data/reports/selections/<date>_*`` 一个都没有 → 22:30 落盘会被
``archive_not_found`` 拦下（12-07 实况就是 23/5192 覆盖 + 无归档），直接判 NOT_READY。

**只读**：不写台账、不写归档、不改落盘器、不回填。判定口径复用
``pipeline.forward_ledger.forward_eligible`` 与 ``next_trading_day``，这里不另写一套日历。

退出码::

    0  READY      记录在位，三项全过
    1  BLOCKED    记录在位，但至少一项不过（逐项打证据）
    2  NOT_READY  尚未开张（无记录：归档缺=archive_not_found / 归档在位=snapshot_not_landed）
                  或输入读不懂（台账/参数非法）

用法::

    .venv\\Scripts\\python.exe scripts/forward_snapshot_open_check.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts/forward_snapshot_open_check.py --date 2026-12-08 --json
    .venv\\Scripts\\python.exe scripts/forward_snapshot_open_check.py \
        --ledger tmp/daily_snapshots.json --selections tmp/selections --date 2026-12-08
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 前瞻口径唯一来源

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"
SHANGHAI = timezone(timedelta(hours=8))
OPEN_BELL = time(9, 30)
CLOSE_BELL = time(15, 0)
ITEM_ORDER = ("backfill", "timing", "same_source")
ITEM_LABELS = {
    "backfill": "backfill=0",
    "timing": "predicted_at 早于次日开盘",
    "same_source": "名单同源（consensus 与归档逐位一致）",
}
RC_OK, RC_BLOCKED, RC_NOT_READY = 0, 1, 2


class OpenCheckError(Exception):
    """输入读不懂（台账/归档/参数）——rc=2，不猜。"""


def load_records(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise OpenCheckError(f"台账读不出：{path}（{type(exc).__name__}: {exc}）") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise OpenCheckError(f"台账结构不是 {{'records': [...]}}：{path}")
    rows = payload["records"]
    if not all(isinstance(r, dict) for r in rows):
        raise OpenCheckError(f"台账里有非对象记录：{path}")
    return rows


def archives_on_date(selections_dir: Path, day: str) -> list[Path]:
    """当日归档目录（名字以 ``<day>_`` 开头且带 selection.json），按名字排序。"""
    try:
        entries = sorted(p for p in Path(selections_dir).iterdir() if p.is_dir())
    except OSError:
        return []
    return [p for p in entries if p.name.startswith(f"{day}_") and (p / "selection.json").exists()]


def _parse_stamp(text: Any) -> datetime | None:
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        dt = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    if dt.tzinfo is None:          # 台账要求带时区；缺失按 +08:00 读，detail 里点出来
        return dt.replace(tzinfo=SHANGHAI)
    return dt.astimezone(SHANGHAI)


def next_open_after(trade_date: str) -> datetime:
    """trade_date 之后的下一个交易日 09:30（+08:00）。日历缺失时按工作日回退。"""
    try:
        from scripts.forward_settle_calendar import next_trading_day
    except ImportError:            # 脚本目录直跑时的兼容
        sys.path.insert(0, str(ROOT / "scripts"))
        from forward_settle_calendar import next_trading_day  # type: ignore
    day = date.fromisoformat(trade_date)
    nxt, _level = next_trading_day(day)
    return datetime.combine(nxt, OPEN_BELL, tzinfo=SHANGHAI)


def check_backfill(record: dict[str, Any]) -> dict[str, Any]:
    value = record.get("backfill", 0)
    ok = value == 0
    return {"name": "backfill", "label": ITEM_LABELS["backfill"], "ok": ok,
            "detail": f"backfill={value!r}"}


def check_timing(record: dict[str, Any]) -> dict[str, Any]:
    trade_date = str(record.get("trade_date") or "")
    pred = _parse_stamp(record.get("predicted_at"))
    problems: list[str] = []
    try:
        next_open = next_open_after(trade_date)
    except (ValueError, OSError) as exc:
        next_open = None
        problems.append(f"交易日历不可用：{type(exc).__name__}: {exc}")
    if pred is None:
        problems.append(f"predicted_at 不是带时区的 ISO 时间：{record.get('predicted_at')!r}")
    else:
        if pred.date().isoformat() != trade_date:
            problems.append(
                f"predicted_at 日期 {pred.date()} != trade_date {trade_date}（隔日补跑不算前瞻）")
        elif pred < datetime.combine(pred.date(), CLOSE_BELL, tzinfo=SHANGHAI):
            problems.append(f"predicted_at={pred.isoformat()} 早于当日收盘 15:00，不是收盘后前瞻")
        if next_open is not None and pred >= next_open:
            problems.append(f"predicted_at={pred.isoformat()} 不早于次日开盘 {next_open.isoformat()}")
    if not forward_eligible(record):
        problems.append("forward_eligible()=False（台账口径不认它为真实前瞻）")
    detail = "；".join(problems) if problems else (
        f"predicted_at={pred.isoformat()} < 次日开盘={next_open.isoformat()}，且不晚于 {trade_date}"
    )
    return {"name": "timing", "label": ITEM_LABELS["timing"], "ok": not problems, "detail": detail}


def check_same_source(record: dict[str, Any], selections_dir: Path) -> dict[str, Any]:
    consensus = (record.get("predictions") or {}).get("consensus") or []
    problems: list[str] = []
    if record.get("predictions_status") != "ok":
        problems.append(f"predictions_status={record.get('predictions_status')!r}")
    if not consensus:
        problems.append("consensus 为空：没有名单可对")
    source_name = str(record.get("source_archive") or "")
    payload: dict[str, Any] | None = None
    if not source_name:
        problems.append("source_archive 为空")
    else:
        path = Path(selections_dir) / source_name
        try:
            payload = json.loads((path / "selection.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, ValueError) as exc:
            problems.append(f"归档 {source_name} 读不出：{type(exc).__name__}: {exc}")
    if payload is not None and consensus:
        source = payload.get("consensus") or []
        if len(source) != len(consensus):
            problems.append(f"名单条数 记录={len(consensus)} != 归档={len(source)}")
        for i, (got, want) in enumerate(zip(consensus, source), start=1):
            if got.get("rank") != i:
                problems.append(f"第{i}票 rank={got.get('rank')!r} 不是 {i}")
            if str(got.get("code")) != str(want.get("code")):
                problems.append(f"第{i}票 code 记录={got.get('code')!r} != 归档={want.get('code')!r}")
            if str(got.get("name")) != str(want.get("name")):
                problems.append(f"第{i}票 name 记录={got.get('name')!r} != 归档={want.get('name')!r}")
            if got.get("composite_score") != want.get("composite_score"):
                problems.append(
                    f"第{i}票 score 记录={got.get('composite_score')!r} != 归档={want.get('composite_score')!r}")
    detail = "；".join(problems[:6]) if problems else (
        f"{len(consensus)} 票与归档 {source_name} 逐位一致（code/name/score/rank）")
    return {"name": "same_source", "label": ITEM_LABELS["same_source"],
            "ok": not problems, "detail": detail}


def evaluate(day: str, ledger: Path, selections_dir: Path) -> dict[str, Any]:
    """只读体检：没有记录先看归档；有记录则跑三项。"""
    records = load_records(ledger)
    rows = [r for r in records if str(r.get("trade_date") or "") == day]
    if not rows:
        archives = archives_on_date(selections_dir, day)
        if archives:
            reason = "snapshot_not_landed"
            detail = (f"当日归档在位（{len(archives)} 个，最新 {archives[-1].name}），"
                      "但台账没有该日记录：快照还没落盘")
        else:
            reason = "archive_not_found"
            detail = (f"当日无生产归档（{Path(selections_dir)} 下没有 {day}_*）："
                      "22:30 落盘会被 archive_not_found 拦下，不许写台账")
        return {"date": day, "status": "NOT_READY", "reason": reason, "detail": detail,
                "records_on_date": 0, "items": [], "ledger": str(ledger)}

    record = max(rows, key=lambda r: str(r.get("predicted_at") or ""))
    items = [
        check_backfill(record),
        check_timing(record),
        check_same_source(record, selections_dir),
    ]
    passed = all(it["ok"] for it in items)
    return {
        "date": day,
        "status": "READY" if passed else "BLOCKED",
        "reason": "" if passed else "item_failed",
        "detail": "三项全过" if passed else "至少一项不过",
        "records_on_date": len(rows),
        "run_id": record.get("run_id"),
        "predicted_at": record.get("predicted_at"),
        "items": items,
        "ledger": str(ledger),
    }


def format_text(result: dict[str, Any]) -> str:
    lines = [f"{result['status']} {result['date']}｜{result['detail']}"]
    if result.get("reason"):
        lines.append(f"reason={result['reason']}")
    for item in result["items"]:
        mark = "PASS" if item["ok"] else "FAIL"
        lines.append(f"  [{mark}] {item['label']}｜{item['detail']}")
    if result["items"]:
        lines.append(f"RUN {result.get('run_id')}｜predicted_at={result.get('predicted_at')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首条 forward 快照开张体检（只读）")
    parser.add_argument("--date", default=date.today().isoformat(), help="trade_date（YYYY-MM-DD）")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--selections", default=str(DEFAULT_SELECTIONS))
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)
    try:
        date.fromisoformat(args.date)
    except ValueError:
        print(f"ERROR 日期非法：{args.date!r}（要 YYYY-MM-DD）", file=sys.stderr)
        return RC_NOT_READY
    try:
        result = evaluate(args.date, Path(args.ledger), Path(args.selections))
    except OpenCheckError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return RC_NOT_READY
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_text(result))
    if result["status"] == "READY":
        return RC_OK
    if result["status"] == "BLOCKED":
        return RC_BLOCKED
    return RC_NOT_READY


if __name__ == "__main__":
    raise SystemExit(main())
