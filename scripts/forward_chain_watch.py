#!/usr/bin/env python3
"""scripts/forward_chain_watch.py — 把 22:35 的 forward 链路验收判定落成机器可查的 jsonl。

为什么不在 `check_forward_chain.py` 里加：那个脚本是「只读（+ 可选 --record 到本机状态）」，
判定只活在终端——watchdog 与人都要靠翻日志才知道昨晚到底 FAIL 过没有。这里补的是留痕：
判定 → 一行 JSONL → FAIL 首行 `ALERT`（供 watchdog / 人 grep）。

口径一行都不复写：直接 `from scripts.check_forward_chain import judge`，PENDING/PASS/FAIL
与退出码仍由那一个实现说了算。本脚本只负责三件事：

1. 按 `--path` 落盘（默认 `data/logs/forward_chain_check.jsonl`，测试可注入 tmp）；
2. **同一天只留一行**：重复跑按 `date` 覆盖，不叠加——22:35 前的 PENDING 会被
   22:35 的 PASS/FAIL 顶掉，不会留下「今天到底判了什么」的两行矛盾；
3. FAIL 时首行打 `ALERT` 前缀。

不写台账、不改 `system_health.json`，这里只是留痕。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_chain_watch.py
    .venv\\Scripts\\python.exe scripts\\forward_chain_watch.py --date 2026-12-07 --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_forward_chain import judge  # noqa: E402 — 判定口径唯一来源

DEFAULT_PATH = "data/logs/forward_chain_check.jsonl"
FIELDS = ("state", "rc", "date", "archive", "forward", "forward_total", "rcs")


def entry(result: dict) -> dict:
    """判定 → 落盘行（字段固定，另带 reason/check_at 便于事后对账）。"""
    row = {k: result.get(k) for k in FIELDS}
    row["reason"] = result.get("reason")
    row["check_at"] = result.get("check_at")
    row["pid"] = os.getpid()
    return row


def write_record(row: dict, path: Path) -> int:
    """按 date 去重后原子重写；返回该文件里最终有几行。坏行原样保留。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    kept: list[str] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                kept.append(line)           # 坏行不吞掉，免得静默丢证据
                continue
            if isinstance(obj, dict) and str(obj.get("date")) == str(row["date"]):
                continue                    # 同一天：留最后一次
            kept.append(line)
    kept.append(json.dumps(row, ensure_ascii=False))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(kept) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return len(kept)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward 链路验收判定 → jsonl 留痕")
    ap.add_argument("--date", default=None, help="交易日 YYYY-MM-DD，默认最近已收盘交易日")
    ap.add_argument("--log", default="data/logs/forward_ledger_daily.log", help="22:30 链路日志")
    ap.add_argument("--selections", default="data/reports/selections", help="当日选股归档目录")
    ap.add_argument("--ledger", default="data/reports/forward_ledger/daily_snapshots.json",
                    help="forward 台账（只读）")
    ap.add_argument("--now", default=None, help="注入当前时间（测试用，ISO 格式）")
    ap.add_argument("--path", default=DEFAULT_PATH, help="jsonl 落盘路径")
    ap.add_argument("--json", action="store_true", help="把落盘行打到 stdout")
    args = ap.parse_args(argv)

    def resolve(raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else ROOT / p

    if args.date:
        date = args.date
    else:
        from utils.trading_calendar import latest_completed_trading_day
        date = latest_completed_trading_day().isoformat()
    now = datetime.fromisoformat(args.now) if args.now else datetime.now()

    result = judge(date, now, resolve(args.log), resolve(args.selections), resolve(args.ledger))
    row = entry(result)
    lines = write_record(row, resolve(args.path))

    if args.json:
        print(json.dumps(row, ensure_ascii=False))
    else:
        if result["state"] == "FAIL":
            print(f"ALERT {date} {result['reason']}")      # 首行必须是 ALERT，方便 grep
        print(f"{result['state']} {date}：{result['reason']}")
        print(f"  归档={result['archive']}｜当日 forward={result['forward']}"
              f"｜全台账={result['forward_total']}｜rcs={result['rcs']}｜jsonl {lines} 行")
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
