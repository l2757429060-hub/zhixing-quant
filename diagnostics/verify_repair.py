# -*- coding: utf-8 -*-
"""修复后全量数据校验：重复日期 / OHLC 冲突 / 未来日期 / 最新日期分布。

用法: .venv/Scripts/python.exe diagnostics/verify_repair.py [--dirs 00,30,60,68,92]
输出: 控制台摘要 + logs/repair_verify.json
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

DATA_DIR = Path("data")
OUT = Path("logs/repair_verify.json")


def scan_dir(sub: str, today: date):
    files = sorted((DATA_DIR / sub).glob("*.csv"))
    dup = conflict = future = empty = 0
    latest_dist = Counter()
    examples = {"dup": [], "conflict": [], "future": []}
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
        except Exception:
            empty += 1
            continue
        if len(rows) < 2:
            empty += 1
            continue
        header = rows[0]
        if "date" not in header or "close" not in header:
            empty += 1
            continue
        di, ci = header.index("date"), header.index("close")
        by_day = defaultdict(list)
        mx = ""
        for r in rows[1:]:
            if not r or len(r) <= max(di, ci):
                continue
            d = r[di][:10]
            mx = max(mx, d)
            by_day[d].append(r[ci])
        if not by_day:
            empty += 1
            continue
        has_dup = any(len(v) > 1 for v in by_day.values())
        has_conf = any(len(set(v)) > 1 for v in by_day.values())
        has_future = any(d > str(today) for d in by_day)
        dup += has_dup
        conflict += has_conf
        future += has_future
        if has_dup and len(examples["dup"]) < 5:
            examples["dup"].append(str(f))
        if has_conf and len(examples["conflict"]) < 5:
            examples["conflict"].append(str(f))
        if has_future and len(examples["future"]) < 5:
            examples["future"].append(str(f))
        latest_dist[mx] += 1
    return {
        "dir": sub, "files": len(files), "empty_or_bad": empty,
        "dup_files": dup, "conflict_files": conflict, "future_files": future,
        "latest_top": latest_dist.most_common(4),
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", type=str, default="00,30,60,68,92")
    args = parser.parse_args()

    today = date.today()
    results = [scan_dir(d, today) for d in args.dirs.split(",")]
    total_dup = sum(r["dup_files"] for r in results)
    total_conf = sum(r["conflict_files"] for r in results)
    total_future = sum(r["future_files"] for r in results)
    ok = total_dup == 0 and total_conf == 0 and total_future == 0

    summary = {
        "date": str(today),
        "ok": ok,
        "total_dup_files": total_dup,
        "total_conflict_files": total_conf,
        "total_future_files": total_future,
        "dirs": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "dirs"},
                     ensure_ascii=False))
    for r in results:
        print(f"  {r['dir']}: files={r['files']} dup={r['dup_files']} "
              f"conflict={r['conflict_files']} future={r['future_files']} "
              f"latest={r['latest_top'][:2]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
