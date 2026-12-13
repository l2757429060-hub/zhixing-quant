#!/usr/bin/env python3
"""scripts/selection_vs_snapshot_diff.py — selection.json ↔ 前瞻快照 逐位对账（q-625 / b-374 准备件）

为什么要有这一件：22:30 前瞻快照是 A 级证据的第一环，它的名单必须**逐位等于**当天
`selection.json` 的 consensus。只要快照里少一只、顺序错、或权重被悄悄换成等权，台账
照样能打分、照样出收益——错在源头却看不出来。所以要在「归档 → 台账」之间插一道机械比对。

比对口径（**逐位**，不比集合：rank 就是名单的一部分）：

| kind | 判据 | 级别 |
|---|---|---|
| PICK_MISSING | 归档第 i 位有、快照第 i 位没有 | FAIL（附死因：夹具/截断/未知） |
| CODE_MISMATCH | 同一位代码不同 | FAIL |
| ORDER_SWAPPED | 同一只票在两边都存在，但位次不同 | FAIL |
| LIST_LENGTH | 两边名单长度不同 | FAIL |
| WEIGHT_MISMATCH | 两边都有权重，相对差 > 1e-6 | FAIL |
| WEIGHT_MISSING | 只有一边有 `weight` 字段 | WARN（降级，**不判 PASS**） |
| WEIGHT_ABSENT | 两边都没有 `weight` 字段（当前台账真实状态，b-504） | WARN（降级，**不判 PASS**） |
| BACKFILL_NONZERO | 快照 `backfill` ≠ 0（事后补录不能当 A 级证据） | FAIL |
| SOURCE_ARCHIVE_MISMATCH | 快照 `source_archive` ≠ 本次比对的归档目录名 | FAIL |
| SIGNAL_DATE_MISMATCH | 快照 `data_cutoff.signal_date` ≠ `--date` | FAIL |
| CONTRACT_FIELD_ABSENT | `predicted_at` / `predictions` / `predicted_cost` 等契约字段缺 | WARN |

判定只有四种，**WARN 不许落成 PASS**：

    PASS    全部一致、无 WARN
    DEGRADED 只有 WARN（口径降级，例如 weight 两边都没写）
    FAIL    至少一条 FAIL
    NOT_READY  归档或快照还没落盘（22:40 之前属预期）→ rc=3

用法::

    python scripts/selection_vs_snapshot_diff.py                 # 今天，最新生产归档 ↔ 当日快照
    python scripts/selection_vs_snapshot_diff.py --date 2026-12-07 --json
    python scripts/selection_vs_snapshot_diff.py --archive <dir> --ledger <daily_snapshots.json>

退出码：0 PASS/DEGRADED｜1 FAIL｜3 NOT_READY｜2 读不懂文件。
只读：不写台账、不改归档。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

FAIL, WARN = "FAIL", "WARN"
WEIGHT_TOL = 1e-6
LEDGER_DEFAULT = "data/reports/forward_ledger/daily_snapshots.json"
CONTRACT_FIELDS = ("predicted_at", "predictions", "predicted_cost")


def _num(value: Any) -> float | None:
    """有限实数（bool 排掉），非数值返回 None。"""
    import math
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def _finding(kind: str, severity: str, detail: str, *, code: str = "",
             index: int | None = None) -> dict[str, Any]:
    return {"kind": kind, "severity": severity, "code": code, "index": index, "detail": detail}


def archive_skip_reason(archive: Path) -> str:
    """与 forward_ledger._archive_skip_reason 同口径；空串 = 生产归档。"""
    try:
        payload = json.loads((archive / "selection.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return f"unreadable:{type(exc).__name__}"
    stats = payload.get("stats") or {}
    if isinstance(stats, dict) and stats.get("guards_skipped") is True:
        return "guards_skipped"
    return "synthetic" if payload.get("synthetic_data") else ""


def find_archive(selections_dir: Path, trade_date: str) -> tuple[Path | None, list[tuple[str, str]]]:
    """当日最新生产归档；(None, 跳过清单) 表示还没落盘。"""
    if not Path(selections_dir).is_dir():
        return None, []
    dirs = sorted((p for p in Path(selections_dir).iterdir()
                   if p.is_dir() and p.name.startswith(f"{trade_date}_")
                   and (p / "selection.json").exists()), key=lambda p: p.name, reverse=True)
    skipped: list[tuple[str, str]] = []
    for d in dirs:
        reason = archive_skip_reason(d)
        if reason:
            skipped.append((d.name, reason))
            continue
        return d, skipped
    return None, skipped


def load_ledger(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"{Path(path).name} 没有 records 数组")
    return payload


def pick_record(ledger: dict, trade_date: str, archive_name: str = "") -> dict | None:
    """选当日快照：优先 source_archive 对得上、且 backfill=0；否则取 predicted_at 最新一条。"""
    recs = [r for r in ledger.get("records") or []
            if isinstance(r, dict) and str(r.get("trade_date") or "") == trade_date]
    if not recs:
        return None
    matched = [r for r in recs if archive_name and r.get("source_archive") == archive_name]
    pool = matched or recs
    clean = [r for r in pool if r.get("backfill") == 0] or pool
    return max(clean, key=lambda r: str(r.get("predicted_at") or ""))


def _weights(items: list[dict]) -> tuple[list[float | None], str]:
    """逐位取 weight；返回 (权重列表, 口径说明) —— 说明进报告，别让「缺字段」被读成「等权」。"""
    out = [ _num(it.get("weight")) for it in items ]
    present = sum(1 for w in out if w is not None)
    if present == 0:
        return out, "absent"
    if present == len(out):
        return out, "full"
    return out, "partial"


def _missing_cause(code: str, selection: dict, snapshot: dict, archive_reason: str,
                   archive_name: str = "") -> str:
    """快照缺一只的死因：按证据强弱排序，判不了就写「未知」不猜。"""
    if archive_reason:
        return f"归档是{archive_reason}（夹具池不是全市场）"
    src = snapshot.get("source_archive")
    if archive_name and src and src != archive_name:
        return f"快照 source_archive={src} 不是本次归档（先查那个归档是不是夹具/缩水名单）"
    stats = selection.get("stats") or {}
    sel_n = len(selection.get("consensus") or [])
    snap_n = len((snapshot.get("predictions") or {}).get("consensus") or [])
    if stats.get("guards_skipped") is True:
        return "归档 guards_skipped=True"
    if snap_n < sel_n:
        return f"快照只写了 {snap_n}/{sel_n} 只（截断，查 write_gate/top-N）"
    return "未知：两边都是生产口径但名单对不上，需人工"


def diff(selection: dict, record: dict, *, archive_name: str, trade_date: str,
         archive_reason: str = "") -> dict[str, Any]:
    """纯函数逐位对账。返回 {verdict, findings, stats}。"""
    findings: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"selection": 0, "snapshot": 0, "matched_positions": 0,
                             "weight_mode": "absent"}
    picks_sel = [p for p in (selection.get("consensus") or []) if isinstance(p, dict)]
    snap = record.get("predictions") or {}
    picks_snap = [p for p in (snap.get("consensus") or []) if isinstance(p, dict)]
    stats["selection"], stats["snapshot"] = len(picks_sel), len(picks_snap)

    if record.get("backfill") != 0:
        findings.append(_finding("BACKFILL_NONZERO", FAIL,
                                 f"快照 backfill={record.get('backfill')!r}，事后补录不能当 A 级证据"))
    if record.get("source_archive") != archive_name:
        findings.append(_finding("SOURCE_ARCHIVE_MISMATCH", FAIL,
                                 f"快照 source_archive={record.get('source_archive')!r} ≠ 归档 {archive_name}"))
    signal_date = (record.get("data_cutoff") or {}).get("signal_date")
    if signal_date != trade_date:
        findings.append(_finding("SIGNAL_DATE_MISMATCH", FAIL,
                                 f"快照 signal_date={signal_date!r} ≠ {trade_date}"))
    for field in CONTRACT_FIELDS:
        if not record.get(field):
            findings.append(_finding("CONTRACT_FIELD_ABSENT", WARN, f"快照缺契约字段 {field}"))

    if len(picks_sel) != len(picks_snap):
        findings.append(_finding("LIST_LENGTH", FAIL,
                                 f"名单长度 {len(picks_sel)} vs {len(picks_snap)}"))

    pos_snap = {str(p.get("code") or ""): i for i, p in enumerate(picks_snap)}
    for i, p in enumerate(picks_sel):
        code = str(p.get("code") or "")
        if i >= len(picks_snap):
            findings.append(_finding("PICK_MISSING", FAIL,
                                     f"第 {i + 1} 位 {code} 快照里没有这一位："
                                     + _missing_cause(code, selection, record, archive_reason,
                                                      archive_name),
                                     code=code, index=i))
            continue
        s = picks_snap[i]
        s_code = str(s.get("code") or "")
        if s_code != code:
            if code in pos_snap:
                findings.append(_finding("ORDER_SWAPPED", FAIL,
                                         f"{code} 归档第 {i + 1} 位 vs 快照第 {pos_snap[code] + 1} 位",
                                         code=code, index=i))
            else:
                findings.append(_finding("CODE_MISMATCH", FAIL,
                                         f"第 {i + 1} 位 归档 {code} vs 快照 {s_code}",
                                         code=code, index=i))
            continue
        stats["matched_positions"] += 1

    w_sel, mode_sel = _weights(picks_sel)
    w_snap, mode_snap = _weights(picks_snap)
    stats["weight_mode"] = f"selection={mode_sel}/snapshot={mode_snap}"
    if mode_sel == "absent" and mode_snap == "absent":
        findings.append(_finding("WEIGHT_ABSENT", WARN,
                                 "两边都没有 weight 字段：权重未落盘（b-504），"
                                 "本次只核名单，不核权重——不许当 PASS"))
    elif mode_sel != mode_snap:
        findings.append(_finding("WEIGHT_MISSING", WARN,
                                 f"weight 只在 {mode_sel != 'absent' and 'selection' or 'snapshot'} "
                                 f"一侧存在（selection={mode_sel}/snapshot={mode_snap}）"))
    else:
        for i, (a, b) in enumerate(zip(w_sel, w_snap)):
            if a is None or b is None:
                findings.append(_finding("WEIGHT_MISSING", WARN,
                                         f"第 {i + 1} 位权重有一侧缺失"
                                         f"（选址={a!r}/快照={b!r}）", index=i))
                continue
            denom = max(abs(a), abs(b), 1e-12)
            if abs(a - b) / denom > WEIGHT_TOL:
                findings.append(_finding("WEIGHT_MISMATCH", FAIL,
                                         f"第 {i + 1} 位权重 {a} vs {b}"
                                         f"（相对差 {abs(a - b) / denom:.3g} > {WEIGHT_TOL:g}）", index=i))

    fails = [f for f in findings if f["severity"] == FAIL]
    warns = [f for f in findings if f["severity"] == WARN]
    verdict = "FAIL" if fails else ("DEGRADED" if warns else "PASS")
    return {"verdict": verdict, "findings": findings, "stats": stats}


def _print_report(trade_date: str, archive: Path, record: dict, result: dict[str, Any]) -> None:
    stats = result["stats"]
    print(f"{result['verdict']} {trade_date}｜归档 {archive.name}｜快照 {record.get('run_id')}"
          f"（predicted_at {record.get('predicted_at')}，backfill {record.get('backfill')}）")
    print(f"  名单 归档 {stats['selection']} 只 vs 快照 {stats['snapshot']} 只"
          f"｜逐位一致 {stats['matched_positions']}｜权重 {stats['weight_mode']}")
    shown: dict[str, int] = {}
    for f in result["findings"]:
        shown[f["kind"]] = shown.get(f["kind"], 0) + 1
        if shown[f["kind"]] <= 8:
            print(f"  [{f['severity']}] {f['kind']}｜{f['detail']}")
        elif shown[f["kind"]] == 9:
            total = sum(1 for x in result["findings"] if x["kind"] == f["kind"])
            print(f"  [{f['severity']}] {f['kind']}｜…同类另有 {total - 8} 条（--json 看全）")
    print(f"  合计：FAIL {sum(1 for f in result['findings'] if f['severity'] == FAIL)}"
          f"｜WARN {sum(1 for f in result['findings'] if f['severity'] == WARN)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="selection.json ↔ 前瞻快照 逐位对账（只读）")
    ap.add_argument("--date", default=datetime.now().astimezone().strftime("%Y-%m-%d"))
    ap.add_argument("--archive", default="", help="归档目录（默认当日最新生产归档）")
    ap.add_argument("--selections-dir", default="data/reports/selections")
    ap.add_argument("--ledger", default=LEDGER_DEFAULT)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    reason = ""
    if args.archive:
        archive = Path(args.archive)
        if not (archive / "selection.json").exists():
            print(f"NOT_READY 归档没有 selection.json：{archive}", file=sys.stderr)
            return 3
        reason = archive_skip_reason(archive)
    else:
        archive, skipped = find_archive(Path(args.selections_dir), args.date)
        if archive is None:
            print(f"NOT_READY {args.date} 的生产归档还没落盘（22:30 之前属预期）"
                  + (f"｜已跳过夹具 {len(skipped)} 个" if skipped else ""), file=sys.stderr)
            return 3

    try:
        selection = json.loads((archive / "selection.json").read_text(encoding="utf-8"))
        ledger = load_ledger(Path(args.ledger))
    except (OSError, ValueError) as exc:
        print(f"ABORT 读不懂文件：{type(exc).__name__} {exc}", file=sys.stderr)
        return 2
    record = pick_record(ledger, args.date, archive.name)
    if not record:
        print(f"NOT_READY 台账里没有 {args.date} 的快照（22:30 落盘后才会有）", file=sys.stderr)
        return 3
    if reason:
        print(f"WARN 归档 {archive.name} 是非生产归档（{reason}）：比的是夹具，不能当 A 级证据")

    result = diff(selection, record, archive_name=archive.name, trade_date=args.date,
                  archive_reason=reason)
    _print_report(args.date, archive, record, result)
    if args.json:
        print(json.dumps({"date": args.date, "archive": str(archive), **result},
                         ensure_ascii=False, indent=2))
    return 1 if result["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
