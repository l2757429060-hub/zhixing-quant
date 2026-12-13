#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A 级证据「开张」校验（q-684）：某个 trade_date 的 forward 快照到底有没有落盘。

闸门（``scripts/forward_first_record_gate.py``，q-520）回答「这条记录本身够不够格」；
断更器（``ops/check_ledger.py``）回答「距最新信号日几天」。两件都不直接回答开张问题：

* 该日有没有记录？（0 条时闸门只报 FAIL，断更器仍可能因 2 个交易日阈值内而 rc=0）
* 落下的记录是不是**真实前瞻**——``backfill=0`` 且 ``predicted_at`` 不晚于 ``trade_date``
  （口径只认 ``pipeline.forward_ledger.forward_eligible``，不在本脚本另写一份）？
* 没开张的话，日志里是哪一段拦下的（``BLOCKED`` / ``archive_not_found`` / ``FORWARD_*``）？
* 有一条了，下一个兑现日是哪天（5 日 / 20 日，复用 ``forward_settle_calendar``）？

只读：不写台账、不改落盘逻辑、不回填。退出码 0=已开张，1=未开张（含该日无记录），
2=跑不起来（台账缺失/参数非法）。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

DEFAULT_LEDGER = "data/reports/forward_ledger/daily_snapshots.json"
DEFAULT_LOG = "data/logs/forward_ledger_daily.log"
BLOCK_MARKERS = ("BLOCKED", "archive_not_found", "ABORT", "verify 失败", "verify_rc=2")
HORIZONS = (5, 20)


def load_records(path: Path) -> Optional[List[Dict[str, Any]]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    records = payload.get("records")
    return records if isinstance(records, list) else []


def _date_of(stamp: Any) -> Optional[str]:
    text = str(stamp or "")
    try:
        return date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        return None


def describe(record: Dict[str, Any]) -> Dict[str, Any]:
    from pipeline.forward_ledger import forward_eligible  # 口径唯一来源

    trade_date = str(record.get("trade_date") or "")
    predicted_at = record.get("predicted_at")
    return {
        "run_id": record.get("run_id"),
        "trade_date": trade_date,
        "predicted_at": predicted_at,
        "backfill": record.get("backfill"),
        "predictions_status": record.get("predictions_status"),
        "source_archive": record.get("source_archive"),
        "forward": bool(forward_eligible(record)),
        "predicted_after_trade_date": bool(
            _date_of(predicted_at) and trade_date and _date_of(predicted_at) > trade_date
        ),
        "consensus_count": (record.get("predictions") or {}).get("consensus_count"),
    }


def scan_log(path: Path, day: str, limit: int = 12) -> List[str]:
    """取该日 22:30 链路上拦下开张的日志行（只读，容忍历史编码坏行）。"""
    hits: List[str] = []
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, OSError):
        return hits
    for line in text.splitlines():
        if day not in line and "forward ledger" not in line.lower():
            continue
        if any(marker in line for marker in BLOCK_MARKERS):
            hits.append(line.strip())
    return hits[-limit:]


def settle_plan(trade_date: str,
                settle_fn: Optional[Callable[[date, int], Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """5 日/20 日兑现日；复用 forward_settle_calendar（只读日历，不写 settle_calendar.json）。"""
    try:
        if settle_fn is None:
            import forward_settle_calendar as calendar  # scripts/ 下
            settle_fn = calendar.settlement
        day = date.fromisoformat(trade_date)
        return {f"{h}日": settle_fn(day, h) for h in HORIZONS}
    except Exception as exc:  # 日历不可用不该让主体校验失败
        return {"error": f"{type(exc).__name__}: {exc}"}


def audit_day(day: str, ledger: Path, log: Path,
              settle_fn: Optional[Callable[[date, int], Dict[str, Any]]] = None,
              ledger_state_fn: Optional[Callable[..., Dict[str, Any]]] = None) -> Dict[str, Any]:
    records = load_records(ledger)
    if records is None:
        return {"date": day, "verdict": "UNREADABLE", "reason": "台账缺失或不可解析",
                "ledger": str(ledger)}

    rows = [r for r in records if str(r.get("trade_date") or "") == day]
    described = [describe(r) for r in rows]
    forward_rows = [d for d in described if d["forward"]]
    if not rows:
        verdict, reason = "NOT_OPENED", "该日无记录：22:30 链路未落盘"
    elif not forward_rows:
        verdict = "NOT_OPENED"
        reason = "有记录但不满足真实前瞻（backfill≠0 或 predicted_at 晚于 trade_date）"
    else:
        verdict, reason = "OPENED", f"真实前瞻 {len(forward_rows)} 条"

    latest = None
    if records:
        latest = describe(max(records, key=lambda r: (str(r.get("trade_date") or ""),
                                                      str(r.get("predicted_at") or ""))))

    if ledger_state_fn is None:
        try:
            import ops.check_ledger as check_ledger
            ledger_state_fn = check_ledger.ledger_state
        except Exception:
            ledger_state_fn = None
    if ledger_state_fn is None:
        state = {"error": "check_ledger 无法导入"}
    else:
        try:
            state = ledger_state_fn(ROOT, date.fromisoformat(day))
        except TypeError:  # 兼容 (root, today) 之外的签名
            state = ledger_state_fn()
        except Exception as exc:
            state = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "date": day,
        "verdict": verdict,
        "reason": reason,
        "records_total": len(records),
        "records_on_date": len(rows),
        "forward_on_date": len(forward_rows),
        "backfill0_on_date": sum(1 for d in described if d.get("backfill") == 0),
        "mislabelled_on_date": sum(1 for d in described if d.get("backfill") == 0 and not d["forward"]),
        "records": described,
        "latest_record": latest,
        "check_ledger": {k: state.get(k) for k in
                         ("status", "red", "forward_records", "records", "days_since",
                          "latest_trade_date", "predicted_after", "note", "error")},
        "log_evidence": scan_log(log, day),
        "settle": {"on_date": settle_plan(day, settle_fn),
                   "latest_record": settle_plan(latest["trade_date"], settle_fn) if latest else None},
    }


def render(result: Dict[str, Any]) -> str:
    lines = [f"FORWARD OPENING AUDIT {result['date']}：{result['verdict']}｜{result['reason']}",
             f"  台账 {result.get('records_total')} 条｜该日 {result.get('records_on_date')} 条"
             f"｜真实前瞻 {result.get('forward_on_date')} 条"
             f"｜backfill=0 该日 {result.get('backfill0_on_date')} 条"
             f"（标签异常 {result.get('mislabelled_on_date')} 条）"]
    latest = result.get("latest_record")
    if latest:
        lines.append(f"  最新记录：trade_date={latest['trade_date']}"
                     f"｜predicted_at={latest['predicted_at']}｜backfill={latest['backfill']}"
                     f"｜forward={latest['forward']}")
    state = result.get("check_ledger") or {}
    lines.append(f"  check_ledger：status={state.get('status')}｜red={state.get('red')}"
                 f"｜真实前瞻={state.get('forward_records')}/{state.get('records')}"
                 f"｜距今 {state.get('days_since')} 个交易日")
    settle = result.get("settle") or {}
    for label, plan in (("该日", settle.get("on_date")), ("最新记录", settle.get("latest_record"))):
        if not plan:
            continue
        parts = [f"{k}={v.get('settle_date')}" for k, v in plan.items() if isinstance(v, dict)]
        lines.append(f"  兑现日（{label}）：" + "｜".join(parts) if parts else f"  兑现日（{label}）：{plan}")
    evidence = result.get("log_evidence") or []
    if evidence:
        lines.append(f"  日志拦截 {len(evidence)} 行：")
        lines.extend(f"    {e}" for e in evidence)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="A 级证据开张校验")
    ap.add_argument("--date", default=date.today().isoformat(), help="trade_date YYYY-MM-DD")
    ap.add_argument("--ledger", default=str(ROOT / DEFAULT_LEDGER))
    ap.add_argument("--log", default=str(ROOT / DEFAULT_LOG))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        date.fromisoformat(args.date)
    except ValueError:
        print(f"非法日期：{args.date}")
        return 2
    result = audit_day(args.date, Path(args.ledger), Path(args.log))
    if result["verdict"] == "UNREADABLE":
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
    return 0 if result["verdict"] == "OPENED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
