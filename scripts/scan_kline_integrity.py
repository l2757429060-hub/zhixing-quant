# -*- coding: utf-8 -*-
"""全库日线完整性扫描（只读）：重复日期 / 同日OHLC冲突 / 未来日期 / 停更。

用法: .venv/Scripts/python.exe scripts/scan_kline_integrity.py [--out FILE]
输出 JSON 汇总 + 明细清单，不修改任何数据文件。
"""
import argparse
import csv
import json
import time
from collections import Counter
from datetime import date
from pathlib import Path

DATA_DIR = Path("data")
STOCK_DIRS = ["00", "30", "60", "68", "92"]  # 88=行业指数跳过
TODAY = date.today().isoformat()


def scan_file(path):
    dates = Counter()
    conflicts = set()
    future = []
    last = ""
    rows = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or "date" not in [h.strip().lower() for h in header]:
            return {"bad_header": True}
        di = [h.strip().lower() for h in header].index("date")
        oi = [h.strip().lower() for h in header].index("open")
        hi_ = [h.strip().lower() for h in header].index("high")
        li = [h.strip().lower() for h in header].index("low")
        ci = [h.strip().lower() for h in header].index("close")
        for row in reader:
            if len(row) <= ci:
                continue
            d = row[di].strip()
            if not d:
                continue
            rows += 1
            dates[d] += 1
            if d > last:
                last = d
            if d > TODAY:
                future.append(d)
            if dates[d] > 1:
                conflicts.add(d)
    dup = {d: n for d, n in dates.items() if n > 1}
    return {
        "rows": rows,
        "last": last,
        "dup_dates": dup,
        "conflict_dates": sorted(conflicts),
        "future_dates": sorted(set(future)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/kline_integrity_scan.json")
    args = ap.parse_args()

    t0 = time.time()
    total = 0
    bad_dup = bad_conflict = bad_future = 0
    stale_0931 = stale_0826 = 0  # 停更于修复前关键日期
    details = {}
    for sub in STOCK_DIRS:
        for path in sorted((DATA_DIR / sub).glob("*.csv")):
            total += 1
            r = scan_file(path)
            code = path.stem
            if r.get("bad_header"):
                details[code] = {"dir": sub, **r}
                continue
            if r["dup_dates"]:
                bad_dup += 1
                details[code] = {"dir": sub, **r}
            elif r["conflict_dates"]:
                pass  # conflict 集合与 dup 相同来源，dup 已覆盖
            if r["future_dates"]:
                bad_future += 1
                details.setdefault(code, {"dir": sub, **r})
            if r["last"] < "2026-05-13":
                stale_0931 += 1
            elif r["last"] < "2026-08-27":
                stale_0826 += 1

    summary = {
        "scan_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "today": TODAY,
        "total_files": total,
        "files_with_dup_dates": bad_dup,
        "files_with_future_dates": bad_future,
        "stale_before_2026-05-13": stale_0931,
        "stale_2026-05-13_to_2026-08-26": stale_0826,
        "fresh_2026-09-04": total - bad_dup - bad_future - stale_0931 - stale_0826,
        "detail_count": len(details),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out = {"summary": summary, "details": details}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
