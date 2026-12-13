#!/usr/bin/env python
"""每个 tick 的决策快照（用户 2026-12-07 要求：每个 tick 需要做决策的内容必须统计记录）。

写 `data/decisions/ticks.jsonl`，一行一个 tick：
    {ts, open_a, decided_a_today, auto_b_today, unlogged, pending_rows:[{id,title,cls,why}]}

只读台账 + tick_triage 的当轮行，不写台账、不加锁、失败不抛（tick 不能因为记账崩）。
由 `ops/tick_triage.py` 每轮调用；也可手工 `python ops/decision_tick.py` 补一条。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

OPS = Path(__file__).resolve().parent
ROOT = OPS.parent
OUT = ROOT / "data" / "decisions" / "ticks.jsonl"


def _ledger():
    spec = importlib.util.spec_from_file_location("ops_dl_for_tick", OPS / "decision_ledger.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ops_dl_for_tick"] = mod
    spec.loader.exec_module(mod)
    return mod


def snapshot(rows: list[dict] | None = None, path: Path | None = None) -> dict:
    out = path or OUT
    rec: dict = {"ts": datetime.now().isoformat(timespec="seconds"), "source": "tick_triage"}
    try:
        dl = _ledger()
        t = dl.tally()
        rec.update({
            "open_a": int(t.get("open_a") or t.get("pending_a") or 0),
            "decided_a_today": int(t.get("decided_a_today") or 0),
            "auto_b_today": int(t.get("auto_b_today") or 0),
            "unlogged": int(t.get("unlogged") or 0),
            "tally_line": dl.tally_line(),
        })
    except Exception as exc:  # noqa: BLE001 —— 记账失败不许影响 tick
        rec["ledger_error"] = str(exc)[:200]
    if rows is not None:
        rec["pending_rows"] = [
            {"id": r.get("id"), "title": (r.get("title") or "")[:80],
             "cls": r.get("cls"), "why": (r.get("why") or "")[:120]}
            for r in rows
        ]
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as exc:
        rec["write_error"] = str(exc)[:200]
    return rec


def main() -> int:
    rec = snapshot()
    print(json.dumps(rec, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
