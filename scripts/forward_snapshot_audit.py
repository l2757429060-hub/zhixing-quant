#!/usr/bin/env python3
"""scripts/forward_snapshot_audit.py — 首条真实快照的落盘结构审计（q-747，收口 q-686）

为什么要有它：q-686 要回答「首条真实快照到底落盘了没有、缺什么」，此前只有几种各答一半的
工具——``forward_open_day_state``（三处当日四行）、``forward_eligibility_audit``（逐条 A 级
判据）、``audit_forward_snapshot``（独立重算分数）。**都没有做「每只 pick 在当日日线里有没有
bar」这一格**，所以「缺档」只能靠人肉开 CSV。本脚本把四件事一次说完：

A. 记录字段：``REQUIRED_FIELDS`` 是否齐（缺哪个字段名，逐条给出）；
B. 同源：``input_summary.signal_date`` / ``data_cutoff.signal_date`` /
   ``data_cutoff.data_as_of`` / ``amv_timing.signal_date`` 是否都等于 ``trade_date``，
   ``predicted_at`` 的日期是否同日（隔日补跑 = 记录自称前瞻但时间戳不是）；
C. 行情归档覆盖：每只 pick 的 ``data/<代码前两位>/<代码>.csv`` 里有没有 ``trade_date``
   那一行，行在但字段缺/为 0 也逐条给出（哪只票 / 哪天 / 缺什么字段）；
D. 同日双写：同一个 ``trade_date`` 被写了不止一次时，名单是否一致、backfill 标记是否互斥。

口径出处（不在本文件复写）：
* 必备字段：``pipeline.forward_ledger.REQUIRED_FIELDS``
* 真实前瞻：``pipeline.forward_ledger.forward_eligible``（backfill=0 且时间戳不晚于 trade_date）
* 日线路径：``pipeline.forward_ledger._stock_amount_path``（含分片目录回退）

输出：四行摘要 + 逐条缺口明细（``GAP`` 行）。``--json`` 给机器读。

退出码（判据只这三档，与 accept 一致）::

    0 齐      目标日有记录、字段齐、同源、picks 当日 bar 齐、无同日双写
    1 缺      有具体缺口（含「目标日无记录」「同日双写」）
    2 输入不可读 台账不在位 / JSON 读不懂 / records 不是数组 / 日线根目录不存在

只读：不写台账、不改日线、不碰 paper/strategy。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_snapshot_audit.py
    .venv\\Scripts\\python.exe scripts\\forward_snapshot_audit.py --date 2026-12-04
    .venv\\Scripts\\python.exe scripts\\forward_snapshot_audit.py --date 2026-12-04 --json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import (  # noqa: E402 — 唯一口径
    REQUIRED_FIELDS,
    _stock_amount_path,
    forward_eligible,
)

RC_OK = 0
RC_GAP = 1
RC_UNREADABLE = 2

VERDICT_LABEL = {
    RC_OK: "0 齐",
    RC_GAP: "1 缺",
    RC_UNREADABLE: "2 输入不可读",
}

DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_DATA_DIR = ROOT / "data"

#: 同日双写判定：同 trade_date 的名单集合完全一致才算「同名单双写」。
BAR_FIELDS = ("open", "high", "low", "close", "volume", "amount")
#: 日线 CSV 按日期降序；最多往下翻这么多行还没命中就认定「当日无 bar」。
BAR_SCAN_LIMIT = 400


# ── 读入 ────────────────────────────────────────────────────────────────────
def load_ledger(path: str | Path) -> tuple[list[dict] | None, str]:
    """读 ``{"records": [...]}``；返回 (records, 不可读原因)。读不出时 records=None。"""
    p = Path(path)
    if not p.is_file():
        return None, f"台账不存在：{p}"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"台账读不懂：{exc.__class__.__name__}"
    if not isinstance(doc, dict):
        return None, "台账不是 JSON 对象"
    records = doc.get("records")
    if not isinstance(records, list):
        return None, "records 不是数组"
    return [r for r in records if isinstance(r, dict)], ""


def parse_day(value: Any) -> date | None:
    """ISO 日期或时间戳 → date（只取前 10 位）；非法返回 None。"""
    text = str(value or "").strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


# ── 单项检查 ────────────────────────────────────────────────────────────────
def _gap(kind: str, **fields: Any) -> dict[str, Any]:
    return {"kind": kind, **fields}


def _path_str(record: dict, dotted: str) -> Any:
    node: Any = record
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def audit_fields(record: dict, trade_date: str) -> list[dict]:
    """A：必备字段齐不齐（``REQUIRED_FIELDS`` 从 pipeline 取，不另写）。"""
    gaps: list[dict] = []
    run_id = record.get("run_id")
    for name in REQUIRED_FIELDS:
        value = record.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            gaps.append(_gap("record_field_missing", trade_date=trade_date,
                             run_id=run_id, field=name))
    if record.get("content_hash") in (None, ""):
        gaps.append(_gap("record_field_missing", trade_date=trade_date,
                         run_id=run_id, field="content_hash"))
    return gaps


def audit_same_source(record: dict, trade_date: str) -> list[dict]:
    """B：predicted_at 与三处 signal_date 是否都落在 trade_date。"""
    gaps: list[dict] = []
    run_id = record.get("run_id")
    predicted = parse_day(record.get("predicted_at"))
    if predicted is None:
        gaps.append(_gap("predicted_at_invalid", trade_date=trade_date, run_id=run_id,
                         field="predicted_at", value=record.get("predicted_at")))
    elif predicted != date.fromisoformat(trade_date):
        detail = "predicted_at 晚于 trade_date（隔日补跑却挂在当日）" if predicted > date.fromisoformat(
            trade_date) else "predicted_at 早于 trade_date"
        gaps.append(_gap("predicted_at_not_trade_date", trade_date=trade_date, run_id=run_id,
                         field="predicted_at", value=record.get("predicted_at"),
                         detail=detail))
    for dotted in ("input_summary.signal_date", "data_cutoff.signal_date",
                   "data_cutoff.data_as_of", "amv_timing.signal_date"):
        value = _path_str(record, dotted)
        if isinstance(value, str) and value.strip():
            if parse_day(value) != date.fromisoformat(trade_date):
                gaps.append(_gap("signal_date_mismatch", trade_date=trade_date, run_id=run_id,
                                 field=dotted, value=value))
    return gaps


def audit_picks_shape(record: dict, trade_date: str) -> list[dict]:
    """A'：名单本身是否成形状（空名单、计数自报不符、单只票缺字段）。"""
    gaps: list[dict] = []
    run_id = record.get("run_id")
    preds = record.get("predictions") if isinstance(record.get("predictions"), dict) else {}
    consensus = preds.get("consensus") if isinstance(preds.get("consensus"), list) else []
    matched = preds.get("matched") if isinstance(preds.get("matched"), list) else []
    if not consensus:
        gaps.append(_gap("picks_empty", trade_date=trade_date, run_id=run_id, field="predictions.consensus"))
    for idx, pick in enumerate(consensus, start=1):
        if not isinstance(pick, dict):
            gaps.append(_gap("pick_not_object", trade_date=trade_date, run_id=run_id,
                             field=f"predictions.consensus[{idx}]"))
            continue
        for name in ("code", "name", "composite_score"):
            if pick.get(name) in (None, ""):
                gaps.append(_gap("pick_field_missing", trade_date=trade_date, run_id=run_id,
                                 code=pick.get("code"), field=f"predictions.consensus.{name}"))
    for key, rows in (("consensus_count", consensus), ("matched_count", matched)):
        declared = preds.get(key)
        if isinstance(declared, int) and declared != len(rows):
            gaps.append(_gap("count_mismatch", trade_date=trade_date, run_id=run_id,
                             field=f"predictions.{key}", declared=declared, actual=len(rows)))
    return gaps


def find_bar(path: str | Path, trade_date: str) -> tuple[dict | None, str]:
    """在日线 CSV（按日期降序）里找 ``trade_date`` 行；返回 (bar, 原因)。"""
    p = Path(path)
    if not p.is_file():
        return None, "file_missing"
    try:
        with p.open("r", encoding="utf-8-sig", errors="replace") as handle:
            header = handle.readline().strip().split(",")
            for _ in range(BAR_SCAN_LIMIT):
                line = handle.readline()
                if not line:
                    break
                parts = line.strip().split(",")
                if not parts or len(parts[0]) != 10:
                    continue
                if parts[0] == trade_date:
                    bar = {"date": parts[0]}
                    for name, value in zip(header[1:], parts[1:]):
                        bar[name.strip()] = value.strip()
                    return bar, ""
                if parts[0] < trade_date:
                    break  # 降序，已经越过当日 → 当日无 bar
    except OSError as exc:
        return None, f"unreadable:{exc.__class__.__name__}"
    return None, "row_missing"


def audit_pick_archive(picks: Sequence[dict], trade_date: str,
                       data_dir: str | Path) -> list[dict]:
    """C：每只 pick 在 ``trade_date`` 的日线覆盖（逐只票给出缺口）。"""
    gaps: list[dict] = []
    for pick in picks:
        if not isinstance(pick, dict):
            continue
        code = str(pick.get("code") or "").strip()
        name = pick.get("name")
        if not code:
            continue
        path = _stock_amount_path(code, Path(data_dir))
        if path is None:
            gaps.append(_gap("pick_bar_file_missing", trade_date=trade_date, code=code,
                             name=name, field="file",
                             detail="data/<前两位>/<code>.csv 不在位（含分片目录回退）"))
            continue
        bar, reason = find_bar(path, trade_date)
        if bar is None:
            detail = "该票 CSV 无当日行（停牌/未更新/未上市）" if reason == "row_missing" else f"读不出：{reason}"
            gaps.append(_gap("pick_bar_row_missing", trade_date=trade_date, code=code,
                             name=name, field="date", detail=detail, path=str(path)))
            continue
        for name_key in BAR_FIELDS:
            if bar.get(name_key) in (None, ""):
                gaps.append(_gap("pick_bar_field_missing", trade_date=trade_date, code=code,
                                 name=name, field=name_key, path=str(path)))
                continue
            try:
                value = float(bar[name_key])
            except (TypeError, ValueError):
                gaps.append(_gap("pick_bar_field_invalid", trade_date=trade_date, code=code,
                                 name=name, field=name_key, value=bar[name_key]))
                continue
            if name_key in ("close", "open", "high", "low") and value <= 0:
                gaps.append(_gap("pick_bar_field_invalid", trade_date=trade_date, code=code,
                                 name=name, field=name_key, value=bar[name_key],
                                 detail="价格 <=0"))
            if name_key == "volume" and value <= 0:
                gaps.append(_gap("pick_bar_field_invalid", trade_date=trade_date, code=code,
                                 name=name, field=name_key, value=bar[name_key],
                                 detail="当日成交量为 0（不可成交）"))
    return gaps


def _codes(record: dict) -> set[str]:
    preds = record.get("predictions") if isinstance(record.get("predictions"), dict) else {}
    rows = preds.get("consensus") if isinstance(preds.get("consensus"), list) else []
    return {str(p.get("code") or "") for p in rows if isinstance(p, dict)}


def audit_duplicates(records: Sequence[dict], trade_date: str) -> list[dict]:
    """D：同一 trade_date 被写多次（含「一条补录 + 一条自称前瞻」这种互斥写法）。"""
    same = [r for r in records if str(r.get("trade_date") or "")[:10] == trade_date]
    if len(same) <= 1:
        return []
    codes = [_codes(r) for r in same]
    identical = all(c == codes[0] for c in codes)
    gap = _gap("duplicate_same_day", trade_date=trade_date, count=len(same),
               run_ids=[r.get("run_id") for r in same],
               backfill=[r.get("backfill") for r in same],
               picks_identical=identical)
    if not identical:
        gap = dict(gap, kind="duplicate_picks_conflict")
    return [gap]


# ── 汇总 ────────────────────────────────────────────────────────────────────
def audit(ledger: str | Path = DEFAULT_LEDGER, data_dir: str | Path = DEFAULT_DATA_DIR,
          target_date: str | None = None) -> dict[str, Any]:
    """跑完全部检查；返回结果字典（含 rc 与逐条 gaps）。"""
    records, err = load_ledger(ledger)
    if records is None:
        return {"target": target_date, "records": 0, "forward": 0, "gaps": [],
                "rc": RC_UNREADABLE, "error": err}
    data_root = Path(data_dir)
    if not data_root.is_dir():
        return {"target": target_date, "records": len(records), "forward": 0, "gaps": [],
                "rc": RC_UNREADABLE, "error": f"日线根目录不存在：{data_root}"}

    dates = sorted({str(r.get("trade_date") or "")[:10] for r in records})
    dates = [d for d in dates if parse_day(d)]
    target = target_date or (dates[-1] if dates else None)
    if target is None:
        return {"target": None, "records": len(records), "forward": 0, "gaps": [],
                "rc": RC_GAP, "error": "台账没有任何可解析的 trade_date"}

    target = str(parse_day(target))
    same = [r for r in records if str(r.get("trade_date") or "")[:10] == target]
    forward = [r for r in same if forward_eligible(r)]

    gaps: list[dict] = []
    if not same:
        gaps.append(_gap("no_record_for_date", trade_date=target,
                         detail=f"台账里没有 {target} 的记录（末条 {dates[-1]}）" if dates else "台账无记录"))
    for record in same:
        gaps.extend(audit_fields(record, target))
        gaps.extend(audit_same_source(record, target))
        gaps.extend(audit_picks_shape(record, target))
        preds = record.get("predictions") if isinstance(record.get("predictions"), dict) else {}
        picks = [p for p in (preds.get("consensus") or []) if isinstance(p, dict)]
        gaps.extend(audit_pick_archive(picks, target, data_root))
    gaps.extend(audit_duplicates(records, target))

    return {
        "target": target,
        "records": len(same),
        "forward": len(forward),
        "run_ids": [r.get("run_id") for r in same],
        "picks": sorted({c for r in same for c in _codes(r)}),
        "gaps": gaps,
        "rc": RC_OK if not gaps else RC_GAP,
        "error": "",
    }


def render(result: dict[str, Any]) -> list[str]:
    """四行摘要 + 逐条缺口明细。"""
    if result["rc"] == RC_UNREADABLE:
        return [f"0/4 输入: 不可读——{result.get('error')}", f"4/4 判定: 2 输入不可读"]

    target = result["target"]
    same_n = result["records"]
    fwd = result["forward"]
    gaps = result["gaps"]
    kinds: dict[str, int] = {}
    for gap in gaps:
        kinds[gap["kind"]] = kinds.get(gap["kind"], 0) + 1
    dup = [g for g in gaps if g["kind"].startswith("duplicate")]
    archive_gaps = [g for g in gaps if g["kind"].startswith("pick_bar")]

    lines = [
        f"1/4 快照记录: {target} 记录 {same_n} 条｜真实前瞻 {fwd} 条"
        f"（forward_eligible：backfill=0 且时间戳不晚于 trade_date）｜run_id {len(result.get('run_ids') or [])} 个",
        f"2/4 记录字段与同源: 字段缺口 {kinds.get('record_field_missing', 0)} 条，"
        f"同源缺口 {sum(v for k, v in kinds.items() if k.startswith('predicted_at') or k.startswith('signal_date'))} 条，"
        f"名单形状缺口 {sum(v for k, v in kinds.items() if k in ('picks_empty', 'pick_field_missing', 'count_mismatch', 'pick_not_object'))} 条",
        f"3/4 行情归档覆盖: picks {len(result.get('picks') or [])} 只｜缺档/字段瑕疵 {len(archive_gaps)} 条",
        f"4/4 判定: {VERDICT_LABEL[result['rc']]}——共 {len(gaps)} 条缺口"
        + ("（其中同日双写/冲突 %d 条）" % len(dup) if dup else "")
        + ("；" + result["error"] if result.get("error") else ""),
    ]
    for gap in gaps:
        parts = [gap["kind"]]
        for key in ("trade_date", "run_id", "code", "name", "field", "value", "detail"):
            if gap.get(key) not in (None, ""):
                parts.append(f"{key}={gap[key]}")
        if gap.get("count"):
            parts.append(f"count={gap['count']}")
        if gap.get("run_ids"):
            parts.append(f"run_ids={gap['run_ids']}")
        if gap.get("picks_identical") is not None:
            parts.append(f"picks_identical={gap['picks_identical']}")
        lines.append("GAP " + "｜".join(parts))
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="forward 快照落盘结构审计（只读）")
    parser.add_argument("--date", dest="target_date", default=None,
                        help="目标 trade_date（YYYY-MM-DD）；默认取台账里最大的那一天")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="台账路径")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="日线根目录")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    result = audit(args.ledger, args.data_dir, args.target_date)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        for line in render(result):
            print(line)
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
