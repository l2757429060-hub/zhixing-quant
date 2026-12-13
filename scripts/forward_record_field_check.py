#!/usr/bin/env python3
"""scripts/forward_record_field_check.py — 前瞻台账 `input_summary` 逐字段对账（q-306，q-194 前半）

为什么要有这件"准备件"：12-07 22:30 落第一条真实快照后，`input_summary` 里的
signal_date / point_in_time_complete / ranking_version / ranking_frozen_on /
valid_candidates 到底是不是从归档的 `evaluation_metadata` / `stats` 抄过来的，
现在只能靠人肉 diff。字段抄错不会让哈希失效（`input_summary` 是整体进哈希的，
抄错也是"自洽"的错），所以必须在**归档原件 vs 台账记录**之间比，而不是台账内部自比。

只读：不写台账、不写归档、不落任何状态文件。今晚首条快照落盘后跑一条命令即可。

老记录天生缺字段也照报 MISSING，不许"看起来对"：现存 12-04 第一条就没有
`ranking_frozen_on`（该字段是后加的），脚本会如实打 MISSING，而不是跳过。

字段映射（唯一口径，写在 `FIELD_MAP`）：

| input_summary 键 | 归档来源 |
|---|---|
| signal_date | evaluation_metadata.signal_date |
| point_in_time_complete | evaluation_metadata.point_in_time_complete |
| ranking_version | evaluation_metadata.ranking_version |
| ranking_frozen_on | evaluation_metadata.ranking_frozen_on |
| valid_candidates | stats.valid |

## q-576：把 `input_summary.contract` 也审进来

q-568 起，`pipeline/forward_ledger.py::build_daily_snapshot` 会把归档字段的**出处与问题**
写进 `input_summary["contract"]`（`name` / `signal_date_source` /
`point_in_time_complete_source` / `problems`）。降级（signal_date 退回目录名、pit 缺省
记 False）只在台账里自报，审计侧如果只看值相等，**降级记录会被判 PASS**——这正是
"写在台账里"和"审计看得见"的差别。所以这里额外做三件事：

1. `problems` 每条都作为 `DEGRADED` 抛出并判 FAIL（降级快照不能当合格前瞻证据）；
2. 出处自洽性：`source=archive_dir_name` 但归档有合法 signal_date、`source=evaluation_metadata`
   但归档没有——都是 `CONTRACT_MISMATCH`；pit 同理；
3. `problems=[]` 却归档缺字段 → `CONTRACT_MISMATCH`（契约自称干净与原件不符）。

老记录（写入早于 q-568，`input_summary` 里没有 `contract` 键）记 `CONTRACT_ABSENT`，
只算 WARN：值本身仍按 `FIELD_MAP` 与归档比，字段缺了照样红，不存在"无契约就免检"。

另：`point_in_time_complete=False`（归档自报不完整）记 WARN，不算失败；
"pit=False 不许当合格前瞻"的硬判在验收侧（q-578），这里只负责看见。

退出码：

    0  全部字段一致且无降级/出处矛盾（可以有 WARN：夹具、contract 缺失、pit=False）
    1  至少一处 MISSING / MISMATCH / DEGRADED / CONTRACT_MISMATCH（含归档目录不存在）
    2  跑不起来（台账文件不存在 / 读不懂 / 该日无记录）

用法::

    .venv\\Scripts\\python.exe scripts\\forward_record_field_check.py --date 2026-12-04
    .venv\\Scripts\\python.exe scripts\\forward_record_field_check.py --date 2026-12-07 --json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import ARCHIVE_CONTRACT, ledger_path  # noqa: E402 — 口径唯一来源

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

#: input_summary 键 → 归档里 (段落, 键)
FIELD_MAP: dict[str, tuple[str, str]] = {
    "signal_date": ("evaluation_metadata", "signal_date"),
    "point_in_time_complete": ("evaluation_metadata", "point_in_time_complete"),
    "ranking_version": ("evaluation_metadata", "ranking_version"),
    "ranking_frozen_on": ("evaluation_metadata", "ranking_frozen_on"),
    "valid_candidates": ("stats", "valid"),
}

_MISSING = object()


def _dig(payload: Any, section: str, key: str) -> Any:
    if not isinstance(payload, dict):
        return _MISSING
    block = payload.get(section)
    if not isinstance(block, dict) or key not in block:
        return _MISSING
    return block[key]


def _show(value: Any) -> Any:
    return None if value is _MISSING else value


def compare_fields(record: dict[str, Any], payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    """台账一条记录 vs 归档原件；返回 findings（纯函数，单测直接喂）。

    - ``payload=None``（归档读不到/不存在）：五个字段全记 MISSING（side=archive）；
    - 记录侧键不存在记 MISSING（值为 None 是合法值，不叫缺）；
    - 值不等（含类型不同）记 MISMATCH。
    """
    summary = record.get("input_summary")
    if not isinstance(summary, dict):
        summary = {}
    findings: list[dict[str, Any]] = []
    for field, (section, key) in FIELD_MAP.items():
        record_has = field in summary
        record_value = summary.get(field)
        archive_value = _dig(payload, section, key) if payload is not None else _MISSING
        if not record_has:
            findings.append({"field": field, "kind": "MISSING", "side": "record",
                             "record": None, "archive": _show(archive_value)})
        elif payload is None:
            findings.append({"field": field, "kind": "MISSING", "side": "archive",
                             "record": record_value, "archive": "source_archive 不可读或不存在"})
        elif archive_value is _MISSING:
            findings.append({"field": field, "kind": "MISSING", "side": "archive",
                             "record": record_value, "archive": None})
        elif record_value != archive_value:
            findings.append({"field": field, "kind": "MISMATCH", "side": "both",
                             "record": record_value, "archive": archive_value})
    return findings


def _valid_signal_date(value: Any) -> bool:
    """与 ``pipeline.forward_ledger.resolve_archive_contract`` 同口径：严格 YYYY-MM-DD。"""
    if not isinstance(value, str):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def audit_contract(record: dict[str, Any], payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    """审 ``input_summary["contract"]``（q-576）：降级、出处矛盾、空 problems 与原件不符。

    返回的 findings 里 ``kind`` 取：

    - ``DEGRADED``：契约 ``problems`` 逐条（写侧自报的降级，判 FAIL）；
    - ``CONTRACT_MISMATCH``：出处/名称/形状与归档原件对不上（判 FAIL）；
    - ``CONTRACT_ABSENT``：老记录没有契约键（只 WARN，字段仍按 FIELD_MAP 比）。

    ``payload=None``（归档不可读）时只报记录侧问题，不做交叉核对。
    """
    summary = record.get("input_summary")
    if not isinstance(summary, dict):
        summary = {}
    contract = summary.get("contract")
    findings: list[dict[str, Any]] = []

    if contract is None:
        reason = ("source_archive 缺失（contract=None），无归档可对" if "contract" in summary
                  else "写入早于 selection_v1 契约（q-568），降级不可判")
        findings.append({"field": "contract", "kind": "CONTRACT_ABSENT", "side": "record",
                         "reason": reason})
        return findings
    if not isinstance(contract, dict):
        findings.append({"field": "contract", "kind": "CONTRACT_MISMATCH", "side": "record",
                         "reason": f"contract 类型非 dict: {type(contract).__name__}"})
        return findings

    problems = contract.get("problems")
    if not isinstance(problems, list):
        findings.append({"field": "contract.problems", "kind": "CONTRACT_MISMATCH",
                         "side": "record", "reason": f"problems 不是数组: {problems!r}"})
        problems = []
    for problem in problems:
        if isinstance(problem, str) and problem:
            findings.append({"field": "contract.problems", "kind": "DEGRADED",
                             "side": "record", "reason": problem})
        else:
            findings.append({"field": "contract.problems", "kind": "CONTRACT_MISMATCH",
                             "side": "record", "reason": f"problem 非字符串: {problem!r}"})

    name = contract.get("name")
    if name != ARCHIVE_CONTRACT:
        findings.append({"field": "contract.name", "kind": "CONTRACT_MISMATCH", "side": "record",
                         "reason": f"契约名 {name!r} ≠ 期望 {ARCHIVE_CONTRACT!r}"})

    if payload is None:
        return findings
    meta = payload.get("evaluation_metadata")
    meta = meta if isinstance(meta, dict) else {}

    signal_raw = meta.get("signal_date")
    signal_ok = _valid_signal_date(signal_raw)
    signal_source = contract.get("signal_date_source")
    if signal_source == "archive_dir_name" and signal_ok:
        findings.append({"field": "contract.signal_date_source", "kind": "CONTRACT_MISMATCH",
                         "side": "both",
                         "reason": f"记 archive_dir_name（退回交易日），但归档有合法 signal_date={signal_raw!r}"})
    elif signal_source == "evaluation_metadata" and not signal_ok:
        findings.append({"field": "contract.signal_date_source", "kind": "CONTRACT_MISMATCH",
                         "side": "both",
                         "reason": f"记 evaluation_metadata，但归档 signal_date={signal_raw!r} 缺失/非法"})
    elif signal_source not in ("archive_dir_name", "evaluation_metadata"):
        findings.append({"field": "contract.signal_date_source", "kind": "CONTRACT_MISMATCH",
                         "side": "record", "reason": f"未知出处 {signal_source!r}"})

    pit_raw = meta.get("point_in_time_complete")
    pit_is_bool = isinstance(pit_raw, bool)
    pit_source = contract.get("point_in_time_complete_source")
    if pit_source == "absent_default_false" and pit_is_bool:
        findings.append({"field": "contract.point_in_time_complete_source", "kind": "CONTRACT_MISMATCH",
                         "side": "both",
                         "reason": f"记缺省 False，但归档有 point_in_time_complete={pit_raw!r}"})
    elif pit_source == "evaluation_metadata" and not pit_is_bool:
        findings.append({"field": "contract.point_in_time_complete_source", "kind": "CONTRACT_MISMATCH",
                         "side": "both",
                         "reason": f"记 evaluation_metadata，但归档 point_in_time_complete={pit_raw!r} 缺失/非 bool"})
    elif pit_source not in ("evaluation_metadata", "absent_default_false"):
        findings.append({"field": "contract.point_in_time_complete_source", "kind": "CONTRACT_MISMATCH",
                         "side": "record", "reason": f"未知出处 {pit_source!r}"})

    if not problems and (not signal_ok or not pit_is_bool):
        missing = [k for k, ok in (("signal_date", signal_ok), ("point_in_time_complete", pit_is_bool)) if not ok]
        findings.append({"field": "contract.problems", "kind": "CONTRACT_MISMATCH", "side": "both",
                         "reason": f"problems=[] 自称干净，但归档缺 {'/'.join(missing)}"})
    return findings


def check_record(record: dict[str, Any], selections_dir: Path) -> dict[str, Any]:
    """一条记录：定位来源归档、读原件、逐字段比、收 WARN。"""
    name = record.get("source_archive")
    payload: dict[str, Any] | None = None
    archive_path: Path | None = None
    if isinstance(name, str) and name:
        archive_path = selections_dir / name / "selection.json"
        if archive_path.is_file():
            try:
                payload = json.loads(archive_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
    findings = compare_fields(record, payload)
    contract_findings = audit_contract(record, payload)
    warns: list[str] = []
    if payload is not None and (payload.get("stats") or {}).get("guards_skipped"):
        warns.append("来源归档 guards_skipped=True（夹具，不是全市场生产归档）")
    status = record.get("predictions_status")
    if status not in (None, "ok"):
        warns.append(f"predictions_status={status}")
    summary = record.get("input_summary")
    contract = summary.get("contract") if isinstance(summary, dict) else None
    degraded = any(f["kind"] == "DEGRADED" for f in contract_findings)
    if (isinstance(contract, dict)
            and contract.get("point_in_time_complete_source") == "evaluation_metadata"
            and record.get("input_summary", {}).get("point_in_time_complete") is False):
        warns.append("point_in_time_complete=False（来源归档自报不完整，不能当合格前瞻证据）")
    elif degraded:
        warns.append("契约自报降级（见 DEGRADED 行），该记录不能当合格前瞻证据")
    echo = None
    if isinstance(contract, dict):
        echo = {key: contract.get(key) for key in
                ("name", "signal_date_source", "point_in_time_complete_source", "problems")}
    return {
        "trade_date": record.get("trade_date"),
        "source_archive": name,
        "predicted_at": record.get("predicted_at"),
        "archive_path": str(archive_path) if archive_path else None,
        "contract": echo,
        "findings": findings,
        "contract_findings": contract_findings,
        "warns": warns,
    }


def _load_records(ledger: Path) -> list[dict[str, Any]]:
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError("台账里没有 records 数组")
    return [r for r in records if isinstance(r, dict)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="前瞻台账 input_summary 逐字段对账（只读）")
    parser.add_argument("--date", default=None, help="只对某一天；缺省=台账里所有记录")
    parser.add_argument("--ledger", default=None, help="台账路径；缺省走 pipeline.forward_ledger.ledger_path()")
    parser.add_argument("--selections-dir", default=None, help="归档目录；缺省 data/reports/selections")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    ledger = Path(args.ledger) if args.ledger else ledger_path()
    selections = Path(args.selections_dir) if args.selections_dir else ROOT / "data" / "reports" / "selections"
    if not ledger.is_file():
        print(f"CANNOT_RUN 台账不存在：{ledger}")
        return 2
    try:
        records = _load_records(ledger)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"CANNOT_RUN 台账读不懂：{type(exc).__name__}: {exc}")
        return 2
    if args.date:
        records = [r for r in records if str(r.get("trade_date")) == args.date]
    if not records:
        print(f"CANNOT_RUN 台账里没有 {args.date or '任何'} 记录")
        return 2

    results = [check_record(r, selections) for r in records]
    n_missing = sum(1 for r in results for f in r["findings"] if f["kind"] == "MISSING")
    n_mismatch = sum(1 for r in results for f in r["findings"] if f["kind"] == "MISMATCH")
    n_degraded = sum(1 for r in results for f in r["contract_findings"] if f["kind"] == "DEGRADED")
    n_contract_bad = sum(1 for r in results for f in r["contract_findings"]
                         if f["kind"] == "CONTRACT_MISMATCH")
    n_contract_absent = sum(1 for r in results for f in r["contract_findings"]
                            if f["kind"] == "CONTRACT_ABSENT")
    n_warn = sum(len(r["warns"]) for r in results)
    passed = n_missing == 0 and n_mismatch == 0 and n_degraded == 0 and n_contract_bad == 0

    if args.json:
        print(json.dumps({"date": args.date, "passed": passed, "records": results,
                          "missing": n_missing, "mismatch": n_mismatch,
                          "degraded": n_degraded, "contract_mismatch": n_contract_bad,
                          "contract_absent": n_contract_absent, "warn": n_warn},
                         ensure_ascii=False, indent=2))
        return 0 if passed else 1

    for result in results:
        print(f"\n{result['trade_date']}  source={result['source_archive']}  predicted_at={result['predicted_at']}")
        contract = result["contract"]
        if contract is None:
            print("  contract 缺失（老记录或来源归档缺失，降级不可判）")
        else:
            print(f"  contract name={contract.get('name')!r} "
                  f"signal_date_src={contract.get('signal_date_source')!r} "
                  f"pit_src={contract.get('point_in_time_complete_source')!r} "
                  f"problems={contract.get('problems')!r}")
        if not result["findings"] and not result["contract_findings"]:
            print("  OK    五个字段与归档一致，契约无降级/矛盾")
        for finding in result["findings"]:
            print(f"  {finding['kind']:<8} {finding['field']}: record={finding['record']!r} "
                  f"archive={finding['archive']!r} (side={finding['side']})")
        for finding in result["contract_findings"]:
            print(f"  {finding['kind']:<10} {finding['field']}: {finding['reason']} (side={finding['side']})")
        for warn in result["warns"]:
            print(f"  WARN    {warn}")
    verdict = "PASS" if passed else "FAIL"
    print(f"\n{verdict} records={len(results)} MISSING={n_missing} MISMATCH={n_mismatch} "
          f"DEGRADED={n_degraded} CONTRACT={n_contract_bad} CONTRACT_ABSENT={n_contract_absent} WARN={n_warn}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
