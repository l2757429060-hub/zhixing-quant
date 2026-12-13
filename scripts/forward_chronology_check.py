"""scripts/forward_chronology_check.py — 首条快照的时序证据（q-347）

只回答一件事：**台账说它在某个时刻预测，而它引用的归档是不是真的更早落盘？**

为什么要单独一个检查器：`check_ledger` 只比较 `predicted_at` 与 `trade_date`（日期级），
`check_forward --verify` 只认 `backfill` 标记与票面字段；两者都不看 **秒级先后的物理证据**。
归档 `data/reports/selections/<archive>/selection.json` 的 mtime 是链上唯一不可事后修饰的时间戳：
只要它晚于 `predicted_at`，就说明「先有预测、后补归档」，那份归档不能被当作预测的输入。

判定口径（三条，宁可判 FAIL 也不放过）：
    非补录记录，archive/selection.json 存在且 mtime ≤ predicted_at → PASS（delta 秒级打印）
    非补录记录，archive 缺失 / predicted_at 不可解析 / mtime 晚于 predicted_at → FAIL
    `backfill` 为真的历史补录行 → N/A（补录本来就不是当日观测，时序不适用）

退出码：0 全 PASS 或全 N/A；1 任一 FAIL；2 台账不可读或该日没有记录（无法判定，不当 PASS）。

只读：不写台账、不改归档、不碰 system_health。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"
SNAPSHOT_TYPE = "daily_forecast_snapshot"

PASS, FAIL, NA = "PASS", "FAIL", "N/A"


def _parse_dt(value: object) -> datetime | None:
    """ISO 时间戳 → 带时区的 datetime；纯日期按本地时区 00:00。"""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return parsed


def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone()


def load_records(path: Path) -> list[dict[str, Any]] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError):
        return None
    records = payload.get("records") if isinstance(payload, dict) else payload
    return records if isinstance(records, list) else None


def resolve_archive(rec: dict[str, Any], selections: Path, day: date) -> tuple[Path | None, str]:
    """台账 → 归档目录。优先 source_archive；没有就按 <trade_date>_* 找，多于一个判歧义。"""
    source = rec.get("source_archive")
    if source:
        p = Path(str(source))
        candidate = p if p.is_absolute() else selections / p
        return candidate, ""
    hits = sorted(d for d in selections.glob(f"{day.isoformat()}_*") if d.is_dir())
    if len(hits) == 1:
        return hits[0], ""
    if not hits:
        return None, f"source_archive 为空，且 {selections} 下没有 {day.isoformat()}_* 归档"
    return None, "source_archive 为空，且同日归档多于一个（" + "、".join(h.name for h in hits) + "）"


def check_record(rec: dict[str, Any], selections: Path, day: date) -> dict[str, Any]:
    base = {"trade_date": rec.get("trade_date"), "backfill": rec.get("backfill"),
            "predicted_at": rec.get("predicted_at"), "source_archive": rec.get("source_archive"),
            "archive": None, "archive_mtime": None, "delta_seconds": None}
    if rec.get("backfill"):
        return {**base, "status": NA, "reason": f"backfill={rec.get('backfill')!r}：历史补录，时序不适用"}

    predicted = _parse_dt(rec.get("predicted_at"))
    if predicted is None:
        return {**base, "status": FAIL, "reason": "predicted_at 缺失或不可解析，时序无法判定"}

    archive, why = resolve_archive(rec, selections, day)
    if archive is None:
        return {**base, "status": FAIL, "reason": why or "找不到归档目录"}
    selection = archive / "selection.json"
    if not selection.exists():
        return {**base, "archive": str(archive), "status": FAIL,
                "reason": f"{archive.name}/selection.json 缺失，链上无从复核"}
    mtime = _mtime(selection)
    delta = (predicted - mtime).total_seconds()
    status = PASS if delta >= 0 else FAIL
    reason = ("archive 早于 predicted_at %.3fs" % delta if delta >= 0
              else "archive 晚于 predicted_at %.3fs（先预测后补归档）" % abs(delta))
    if delta > 3600:
        # 顺序成立但差了一小时以上：说明归档不是当日实时输入，多半是隔天补跑复用旧归档。
        # 不改判定（时序本身没倒），但把「这不等于实时观测」写在脸上。
        reason += "；差值 >1h，archive 不是当日实时输入，应按补录复核"
    return {**base, "archive": str(archive), "archive_mtime": mtime.isoformat(timespec="seconds"),
            "delta_seconds": round(delta, 3), "status": status, "reason": reason}


def check_date(records: list[dict[str, Any]], day: date, selections: Path) -> dict[str, Any]:
    rows = [r for r in records
            if r.get("record_type") == SNAPSHOT_TYPE and _parse_day(r.get("trade_date")) == day]
    if not rows:
        return {"date": day.isoformat(), "rc": 2, "rows": [],
                "verdict": f"UNKNOWN 台账里没有 {day} 的 daily_forecast_snapshot 记录，无法判定时序"}
    results = [check_record(r, selections, day) for r in rows]
    rc = 1 if any(r["status"] == FAIL for r in results) else 0
    counts = {s: sum(1 for r in results if r["status"] == s) for s in (PASS, FAIL, NA)}
    verdict = (f"FAIL {counts[FAIL]} 条时序不成立" if rc else
               f"PASS（{counts[PASS]} 条正序 / {counts[NA]} 条不适用）")
    return {"date": day.isoformat(), "rc": rc, "rows": results, "verdict": verdict}


def _parse_day(value: object) -> date | None:
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except (TypeError, ValueError):
        return None


def render(payload: dict[str, Any]) -> str:
    lines = [f"{payload['verdict']}｜{payload['date']}"]
    for r in payload["rows"]:
        delta = "—" if r["delta_seconds"] is None else f"{r['delta_seconds']:+.3f}s"
        lines.append(f"  {r['status']:<4} backfill={str(r['backfill']):<5} "
                     f"predicted_at={r['predicted_at']} archive={r['archive'] or r['source_archive']} "
                     f"mtime={r['archive_mtime']} delta={delta}｜{r['reason']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="首条快照的 archive/台账时序证据（只读）")
    ap.add_argument("--date", default=None, help="trade_date，默认今天 YYYY-MM-DD")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--selections", default=str(DEFAULT_SELECTIONS))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    day = _parse_day(args.date) if args.date else date.today()
    if day is None:
        print(f"BAD_ARG --date 无法解析：{args.date}")
        return 2
    records = load_records(Path(args.ledger))
    if records is None:
        print(f"NOT_FOUND ledger={args.ledger}（台账缺失或不可解析）")
        return 2
    payload = check_date(records, day, Path(args.selections))
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else render(payload))
    return int(payload["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
