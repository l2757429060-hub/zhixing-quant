"""把指南针 Z_SK0AMV 日线（day.vdat）同步成系统可直接用的稳定快照。

用法：
  python scripts/sync_compass_0amv.py                 # 读默认路径，退出码 0/2
  python scripts/sync_compass_0amv.py --wait 600      # 等 10 分钟，等 WavMain 释放文件
  python scripts/sync_compass_0amv.py --source X.vdat # 从抓包副本导入

产物（data/compass/）：
  day.vdat         原始字节副本
  source.vdat      同一份字节，与 collect_compass_amv 的导出同名（verify_export 只认它）
  0AMV_daily.csv   date,open,high,low,close,volume_raw,amount_raw
  meta.json        校验信息与统计
  complete.json    导出清单（最后写；没有它这份导出不算完成）

为什么补 source.vdat + complete.json：
  在此之前 data/compass 只有 day.vdat/csv/meta.json，是旧的一套 schema；
  current_timing() 却把 export_directory 指向这里，下游 OriginalAmvTiming.from_export(dir)
  按新 schema 找 complete.json，必然 FileNotFoundError —— 状态显示 validated、实际用不了。
  现在两条导出链（page 解析与 vdat 解析）共用同一份清单契约，靠 report["parser"] 区分。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compass_vdat import (  # noqa: E402
    DEFAULT_SOURCE, parse_vdat, read_source, render_csv, row_date,
)
from scripts.extract_compass_amv import verify_anchors  # noqa: E402
from utils.trading_calendar import is_trading_day, latest_completed_trading_day, shanghai_now  # noqa: E402

STABLE_DIR = ROOT / "data" / "compass"
CALENDAR_START = date(2024, 1, 1)
STABLE_PARSER = "compass_vdat_r2"


def validate_series(rows: list[tuple], expected: date) -> list[date]:
    if not rows:
        raise ValueError("empty_amv_series")
    dates = [row_date(row) for row in rows]
    if dates != sorted(set(dates)):
        raise ValueError("unordered_or_duplicate_dates")
    if dates[-1] != expected:
        raise ValueError(f"cache_not_current: last={dates[-1]}, required={expected}")
    if expected < CALENDAR_START:
        raise ValueError("expected_date_before_validation_window")
    required = set()
    cursor = CALENDAR_START
    while cursor <= expected:
        if is_trading_day(cursor):
            required.add(cursor)
        cursor += timedelta(days=1)
    actual = {day for day in dates if day >= CALENDAR_START}
    missing = sorted(required - actual)
    extra = sorted(actual - required)
    if missing or extra:
        raise ValueError(f"calendar_mismatch: missing={missing[:5]} extra={extra[:5]}")
    return dates


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with open(fd, "wb") as handle:
            handle.write(payload)
        Path(tmp).replace(path)
    finally:
        if Path(tmp).exists():
            Path(tmp).unlink()


def sync(source: Path = DEFAULT_SOURCE, out_dir: Path = STABLE_DIR,
         wait_seconds: int = 0, as_of: date | None = None) -> dict:
    expected = latest_completed_trading_day(as_of)
    blob = read_source(Path(source), wait_seconds=wait_seconds)
    rows = parse_vdat(blob)
    dates = validate_series(rows, expected)
    csv_bytes = render_csv(rows)

    _atomic_write(out_dir / "day.vdat", blob)
    _atomic_write(out_dir / "0AMV_daily.csv", csv_bytes)
    _atomic_write(out_dir / "source.vdat", blob)
    meta = {
        "status": "ok",
        "parser": STABLE_PARSER,
        "source": str(Path(source)),
        "synced_at": shanghai_now().isoformat(),
        "last_date": dates[-1].isoformat(),
        "first_date": dates[0].isoformat(),
        "row_count": len(rows),
        "source_sha256": hashlib.sha256(blob).hexdigest(),
        "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "validated_calendar_start": CALENDAR_START.isoformat(),
        "trading_enabled": False,
        "last_close": rows[-1][4],
        "limitations": [
            "读取本机指南针缓存，不联网抓取；WavMain 运行时文件被独占，需先退出。",
            "盘中拿不到当天值，收盘后 day.vdat 才更新。",
        ],
    }
    _atomic_write(out_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))
    # 清单最后写：与 collect_compass_amv.collect 同一约定——没有 complete.json 的目录不是一份完成的导出。
    manifest = {
        "status": "fresh_original_cache",
        "parser": STABLE_PARSER,
        "source": meta["source"],
        "schema_version": 1,
        "collected_at": meta["synced_at"],
        "source_sha256": meta["source_sha256"],
        "csv_sha256": meta["csv_sha256"],
        "last_date": meta["last_date"],
        "row_count": meta["row_count"],
        "validated_calendar_start": meta["validated_calendar_start"],
        "ui_anchors": verify_anchors(rows),
        "trading_enabled": False,
        "limitations": meta["limitations"],
    }
    _atomic_write(out_dir / "complete.json",
                  json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"))
    return {"status": "ok", "last_date": meta["last_date"], "rows": len(rows),
            "directory": str(out_dir), "last_close": rows[-1][4]}


def load_stable(out_dir: Path = STABLE_DIR, as_of: date | None = None) -> tuple[list[tuple], dict]:
    expected = latest_completed_trading_day(as_of)
    csv_path = out_dir / "0AMV_daily.csv"
    if not csv_path.exists():
        raise ValueError("no_stable_snapshot: 先运行 scripts/sync_compass_0amv.py")
    from scripts.compass_vdat import read_stable_csv

    rows = read_stable_csv(csv_path)
    dates = validate_series(rows, expected)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    meta.update(last_date=dates[-1].isoformat(), row_count=len(rows))
    return rows, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=STABLE_DIR)
    parser.add_argument("--wait", type=int, default=0, help="等待 WavMain 释放文件的秒数")
    parser.add_argument("--as-of", type=str, default=None)
    args = parser.parse_args()
    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    try:
        result = sync(args.source, args.out, wait_seconds=args.wait, as_of=as_of)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc),
                          "at": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
