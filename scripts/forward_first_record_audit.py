#!/usr/bin/env python3
"""scripts/forward_first_record_audit.py — forward 首条记录体检（准备件，q-500 / b-374）

为什么要有这件准备件：12-07 22:30 落下的第一条**真实**前瞻记录，是整条 A 级证据链的
第一块砖。这块砖歪了，后面 `forward_score` 结算的兑现率就全是错的，而这类错**不进哈希**
（记录自身怎么错都自洽）。所以必须在「记录 vs 当日 selection 归档原件」之间对一次账，
而不是等到周末复盘才发现「首条就拿夹具当生产」。

本脚本只判三件事（全部只读：不写台账、不写归档、不落状态文件）：

1. **backfill=0**：首条必须是当日事前落盘。``backfill=1``（登记者自己标了补录）、
   非 0/1 的非法值、键缺失，三种都判红——补录行不能当首条 A 级证据。
   （时序、哈希链由 ``scripts/forward_audit_chain.py`` 负责，这里不重复判。）
2. **必填字段**：台账信封与记录正文的字段是否齐全且非空（见 ``FIELD_REQUIRED`` /
   ``FIELD_NON_EMPTY``），结构（``predictions.consensus`` 是 list、``consensus_count``
   自洽等）也一并查。
3. **与 selection 归档对账**：``source_archive`` 目录存在、``selection.json`` 可读、
   目录名以 ``trade_date`` 开头、来源不是 ``guards_skipped`` 夹具；
   ``predictions.consensus`` 的**票数与代码序列**必须与归档 ``consensus`` 逐位一致；
   ``matched`` 票数同理；``predicted_cost.basket.codes``（若写了）必须是
   consensus 前 30 名，``consensus_count`` 也必须是全量票数。

台账位置：生产口径是 ``data/reports/forward_ledger/daily_snapshots.json``
（``pipeline.forward_ledger.ledger_path()`` 是唯一来源，任务书里的 ``data/forward/*.json``
指的是这份台账；``--ledger`` 也可直接传目录，按 ``*.json`` 逐个当台账读）。

退出码（验收口径）：

    0  PASS     三件事全过（可以有 WARN，比如 predicted_cost 可选字段缺席）
    1  FAIL     至少一处硬伤；或 MISSING（台账里没有该日记录 / 没有 selection 归档）
    2  CANNOT_RUN  台账文件不存在、读不懂、参数非法（不是「没数据」，是「跑不起来」）

用法::

    .venv\\Scripts\\python.exe scripts\\forward_first_record_audit.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts\\forward_first_record_audit.py --date 2026-12-07 --json
    .venv\\Scripts\\python.exe scripts\\forward_first_record_audit.py --index 2   # 直接点条数
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HARD, WARN = "hard", "warn"
PASS, FAIL, MISSING = "PASS", "FAIL", "MISSING"

#: 台账信封 + 记录正文必备键（与 ``pipeline.forward_ledger.REQUIRED_FIELDS`` 同步，
#: 由 ``tests/test_forward_first_record_audit.py`` 断言，不靠口头约定）。
FIELD_REQUIRED: tuple[str, ...] = (
    # pipeline 冻结接口（损坏行校验口径）
    "trade_date", "predicted_at", "factor_snapshot_version", "model_fingerprint",
    "run_id", "backfill",
    # 首条 A 级证据额外要件
    "record_type", "schema_version", "source_archive", "predictions_status",
    "predictions", "input_summary", "content_hash",
)
#: 其中必须「非空」的键。``backfill`` 的值 0 是合法值，只能查键在不在，不能按真假判空。
FIELD_NON_EMPTY: tuple[str, ...] = tuple(k for k in FIELD_REQUIRED if k != "backfill")

#: 成本篮子上限，与 ``pipeline.forward_ledger.COST_BASKET_MAX`` 同步（测试里断言）。
COST_BASKET_MAX = 30
COST_BASKET_SOURCE = "predictions.consensus"

DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"


def ledger_default() -> Path:
    """生产台账路径：优先走 pipeline 的唯一口径，导入失败（缺依赖）退回常量。"""
    try:
        from pipeline.forward_ledger import ledger_path
        return Path(ledger_path())
    except Exception:  # noqa: BLE001 —— 只读脚本不该因为 import 不到 pandas 就跑不起来
        return DEFAULT_LEDGER


def _is_blank(value: Any) -> bool:
    return value is None or value == "" or value == {} or value == []


# ── 台账读取 ──────────────────────────────────────────────────────────────────
def _records_from_file(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return [r for r in payload["records"] if isinstance(r, dict)]
    if isinstance(payload, dict) and payload.get("record_type"):
        return [payload]                      # 单条记录直接存一个文件（data/forward/*.json 形态）
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    raise ValueError(f"{path.name} 里既没有 records 数组，也不是一条记录")


def load_records(path: Path) -> list[dict[str, Any]]:
    """读台账：文件按 records 解析，目录按 ``*.json`` 顺序合并（同序不保证跨文件优先）。"""
    if path.is_dir():
        records: list[dict[str, Any]] = []
        for item in sorted(path.glob("*.json")):
            records.extend(_records_from_file(item))
        return records
    return _records_from_file(path)


def pick_record(records: Sequence[dict[str, Any]], day: str | None = None,
                index: int | None = None) -> tuple[dict[str, Any] | None, str]:
    """选中要体检的那一条：默认是（该日）**第一条**落盘记录。

    不做「自动跳过补录行」：首条就是 backfill=1 时，那本身就是结论（首条 A 级证据不存在），
    跳过它去检第二条等于替记录方掩错。
    """
    pool = [r for r in records if day is None or str(r.get("trade_date")) == day]
    if index is not None:
        if index < 0 or index >= len(pool):
            return None, f"index {index} 越界（可选 0..{len(pool) - 1}）"
        return pool[index], ""
    if not pool:
        return None, f"台账里没有 {day or '任何'} 记录"
    return pool[0], ""


# ── 三件事 ────────────────────────────────────────────────────────────────────
def check_backfill(record: dict[str, Any]) -> list[dict[str, Any]]:
    if "backfill" not in record:
        return [{"field": "backfill", "kind": "MISSING", "severity": HARD,
                 "detail": "backfill 键缺失：无法区分事前前瞻还是事后补录"}]
    value = record.get("backfill")
    if value in (0, False):
        return []
    if value in (1, True):
        return [{"field": "backfill", "kind": "BACKFILL", "severity": HARD,
                 "detail": "backfill=1：首条是已标记的补录行，不计 A 级证据"}]
    return [{"field": "backfill", "kind": "BAD_BACKFILL", "severity": HARD,
             "detail": f"backfill 取值非法：{value!r}（只认 0/1）"}]


def check_fields(record: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for field in FIELD_REQUIRED:
        if field not in record:
            findings.append({"field": field, "kind": "MISSING", "severity": HARD,
                             "detail": f"必填键缺失：{field}"})
        elif field in FIELD_NON_EMPTY and _is_blank(record.get(field)):
            findings.append({"field": field, "kind": "BLANK", "severity": HARD,
                             "detail": f"必填键为空：{field}={record.get(field)!r}"})
    if record.get("record_type") not in (None, "daily_forecast_snapshot"):
        findings.append({"field": "record_type", "kind": "MISMATCH", "severity": HARD,
                         "detail": f"record_type={record.get('record_type')!r}，"
                                   f"应为 daily_forecast_snapshot"})

    predictions = record.get("predictions")
    if not isinstance(predictions, dict):
        findings.append({"field": "predictions", "kind": "MISSING", "severity": HARD,
                         "detail": "predictions 不是对象，无法对账票数"})
        return findings
    consensus = predictions.get("consensus")
    matched = predictions.get("matched")
    for name, value in (("consensus", consensus), ("matched", matched)):
        if not isinstance(value, list):
            findings.append({"field": f"predictions.{name}", "kind": "MISSING",
                             "severity": HARD, "detail": f"predictions.{name} 不是数组"})
    for name, value, count_key in (("consensus", consensus, "consensus_count"),
                                   ("matched", matched, "matched_count")):
        if isinstance(value, list) and predictions.get(count_key) != len(value):
            findings.append({"field": f"predictions.{count_key}", "kind": "MISMATCH",
                             "severity": HARD,
                             "detail": f"{count_key}={predictions.get(count_key)!r} "
                                       f"与 {name} 实际 {len(value)} 条不符"})
    summary = record.get("input_summary")
    if not isinstance(summary, dict):
        findings.append({"field": "input_summary", "kind": "MISSING", "severity": HARD,
                         "detail": "input_summary 不是对象"})
    fingerprint = record.get("model_fingerprint")
    if not isinstance(fingerprint, dict) or not fingerprint.get("fingerprint"):
        findings.append({"field": "model_fingerprint.fingerprint", "kind": "MISSING",
                         "severity": HARD, "detail": "model_fingerprint 里没有 fingerprint"})
    return findings


def load_archive(record: dict[str, Any],
                 selections_dir: Path) -> tuple[dict[str, Any] | None, Path | None, str]:
    """定位并读当日归档原件；返回 (payload, path, 问题描述)。"""
    name = record.get("source_archive")
    if not isinstance(name, str) or not name:
        return None, None, "source_archive 为空"
    path = selections_dir / name / "selection.json"
    if not path.is_file():
        return None, path, f"归档不存在：{path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, path, f"归档读不懂：{type(exc).__name__}: {exc}"
    if not isinstance(payload, dict):
        return None, path, "归档顶层不是对象"
    return payload, path, ""


def check_archive(record: dict[str, Any], payload: dict[str, Any] | None,
                  archive_path: Path | None, problem: str) -> list[dict[str, Any]]:
    if payload is None:
        return [{"field": "source_archive", "kind": "MISSING", "severity": HARD,
                 "detail": problem or "归档不可读"}]
    findings: list[dict[str, Any]] = []
    trade_date = str(record.get("trade_date") or "")
    name = archive_path.parent.name if archive_path else ""
    if trade_date and not name.startswith(f"{trade_date}_"):
        findings.append({"field": "source_archive", "kind": "MISMATCH", "severity": HARD,
                         "detail": f"归档目录 {name!r} 不以交易日 {trade_date} 开头"})
    if (payload.get("stats") or {}).get("guards_skipped"):
        findings.append({"field": "source_archive", "kind": "FIXTURE", "severity": HARD,
                         "detail": "来源归档 guards_skipped=True（夹具/离线运行），不能当首条生产证据"})
    status = record.get("predictions_status")
    if status != "ok":
        findings.append({"field": "predictions_status", "kind": "MISMATCH", "severity": HARD,
                         "detail": f"predictions_status={status!r}，首条记录应为 ok"})
    return findings


def _codes(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    return [str(item.get("code")) if isinstance(item, dict) else str(item) for item in items]


def check_basket(record: dict[str, Any], payload: dict[str, Any]) -> list[dict[str, Any]]:
    """票数与归档对账：consensus / matched / 成本篮子。"""
    findings: list[dict[str, Any]] = []
    predictions = record.get("predictions")
    predictions = predictions if isinstance(predictions, dict) else {}
    rec_codes = _codes(predictions.get("consensus"))
    arc_codes = _codes(payload.get("consensus"))
    if len(rec_codes) != len(arc_codes):
        findings.append({"field": "predictions.consensus", "kind": "MISMATCH",
                         "severity": HARD,
                         "detail": f"票数不一致：台账 {len(rec_codes)} vs 归档 {len(arc_codes)}"})
    elif rec_codes != arc_codes:
        rank = next(i for i, (a, b) in enumerate(zip(rec_codes, arc_codes)) if a != b)
        findings.append({"field": "predictions.consensus", "kind": "MISMATCH",
                         "severity": HARD,
                         "detail": f"票数相同但名单第 {rank + 1} 位不一致："
                                   f"台账 {rec_codes[rank]!r} vs 归档 {arc_codes[rank]!r}"})

    rec_matched = _codes(predictions.get("matched"))
    arc_matched = _codes(payload.get("matched"))
    if len(rec_matched) != len(arc_matched):
        findings.append({"field": "predictions.matched", "kind": "MISMATCH",
                         "severity": HARD,
                         "detail": f"matched 票数不一致：台账 {len(rec_matched)} vs 归档 {len(arc_matched)}"})

    cost = record.get("predicted_cost")
    basket = cost.get("basket") if isinstance(cost, dict) else None
    if not isinstance(basket, dict):
        findings.append({"field": "predicted_cost.basket", "kind": "ABSENT", "severity": WARN,
                         "detail": "predicted_cost 缺失（可选字段，旧行本就没有）"})
        return findings
    cost_codes = _codes(basket.get("codes"))
    expected = arc_codes[:COST_BASKET_MAX]
    if cost_codes != expected:
        findings.append({"field": "predicted_cost.basket.codes", "kind": "MISMATCH",
                         "severity": HARD,
                         "detail": f"成本篮子不是 consensus 前 {COST_BASKET_MAX} 名："
                                   f"篮子 {len(cost_codes)} 只，前 3 与期望 "
                                   f"{cost_codes[:3]!r} vs {expected[:3]!r}"})
    if basket.get("consensus_count") != len(arc_codes):
        findings.append({"field": "predicted_cost.basket.consensus_count", "kind": "MISMATCH",
                         "severity": HARD,
                         "detail": f"consensus_count={basket.get('consensus_count')!r} "
                                   f"与归档全量 {len(arc_codes)} 不符"})
    if basket.get("source") not in (None, COST_BASKET_SOURCE):
        findings.append({"field": "predicted_cost.basket.source", "kind": "MISMATCH",
                         "severity": WARN,
                         "detail": f"source={basket.get('source')!r}，"
                                   f"口径应为 {COST_BASKET_SOURCE}"})
    return findings


def audit_record(record: dict[str, Any], selections_dir: Path) -> dict[str, Any]:
    """一条记录的三件事全查，返回带 verdict 的结果（纯只读）。"""
    findings = check_backfill(record) + check_fields(record)
    payload, archive_path, problem = load_archive(record, selections_dir)
    findings += check_archive(record, payload, archive_path, problem)
    if payload is not None:
        findings += check_basket(record, payload)
    hard = [f for f in findings if f["severity"] == HARD]
    # 「缺东西」与「写错了」分开报：全是 MISSING 硬伤时判 MISSING（无档案/缺字段），
    # 有任何一处写错（backfill≠0、票数不等、夹具来源）就是 FAIL。
    if not hard:
        verdict = PASS
    elif all(f["kind"] == "MISSING" for f in hard):
        verdict = MISSING
    else:
        verdict = FAIL
    return {
        "trade_date": record.get("trade_date"),
        "source_archive": record.get("source_archive"),
        "archive_path": str(archive_path) if archive_path else None,
        "backfill": record.get("backfill"),
        "consensus_count": (record.get("predictions") or {}).get("consensus_count")
        if isinstance(record.get("predictions"), dict) else None,
        "archive_consensus_count": len(_codes(payload.get("consensus"))) if payload else None,
        "findings": findings,
        "verdict": verdict,
        "hard": len(hard),
        "warn": len(findings) - len(hard),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="forward 首条记录体检（只读）")
    parser.add_argument("--ledger", default=None, help="台账文件或目录；缺省走 pipeline 口径")
    parser.add_argument("--selections-dir", default=None, help="归档目录；缺省 data/reports/selections")
    parser.add_argument("--date", default=None, help="只体检该交易日的记录（当日第一条）")
    parser.add_argument("--index", type=int, default=None, help="直接指定序号（0 起）")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    ledger = Path(args.ledger) if args.ledger else ledger_default()
    selections = Path(args.selections_dir) if args.selections_dir else DEFAULT_SELECTIONS
    if not ledger.exists():
        message = f"台账不存在：{ledger}"
        print(f"MISSING {message}")
        return 1
    try:
        records = load_records(ledger)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"CANNOT_RUN 台账读不懂：{type(exc).__name__}: {exc}")
        return 2

    record, why = pick_record(records, day=args.date, index=args.index)
    if record is None:
        print(f"MISSING {why}")
        return 1

    result = audit_record(record, selections)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"\n首条记录 {result['trade_date']}  source={result['source_archive']}  "
              f"backfill={result['backfill']!r}")
        print(f"  票数：台账 {result['consensus_count']} vs 归档 {result['archive_consensus_count']}")
        for finding in result["findings"]:
            print(f"  {finding['severity'].upper():<4} {finding['kind']:<12} "
                  f"{finding['field']}: {finding['detail']}")
        print(f"\n{result['verdict']} HARD={result['hard']} WARN={result['warn']}")
    return 0 if result["verdict"] == PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
