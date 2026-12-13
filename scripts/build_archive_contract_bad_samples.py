#!/usr/bin/env python
"""scripts/build_archive_contract_bad_samples.py — 归档契约坏样本集（q-589，只读读者复用）

为什么要有这件「准备件」：``selection_v1`` 契约（q-568）把 ``signal_date`` /
``point_in_time_complete`` 的缺失口径拆给了四个读者各管一段——

  1. ``pipeline.forward_ledger.resolve_archive_contract`` —— **写侧**：只校验格式
     （``signal_date`` 是否 ``YYYY-MM-DD``、pit 是否 bool），不合就退回保守值并在
     ``problems`` 里自报；
  2. ``scripts/forward_e2e_audit.py`` 的 ``archive`` 检查 —— **验收侧**：拿归档原件
     的 ``signal_date`` 直接比 ``trade_date``（缺省/差一天都判死），pit 必须是 True；
  3. ``scripts/forward_archive_presence_gate.py`` —— **门禁侧**：比的是「期望交易日」，
     ``--as-of`` 就能预演 22:30 会不会 ``archive_not_found``；
  4. ``scripts/forward_record_field_check.py`` —— **对账侧**：比「台账记录 vs 归档原件」
     抄没抄对，并把 ``input_summary.contract.problems`` 逐条抛成 DEGRADED。

四段口径本来就不该长得一样（写侧保守、验收侧严格），但**坏样本进来时四个读者必须
各自看得见**，任何一位静默放过就是一条能蒙混进 forward ledger 的降级记录。本器把
「一份坏归档 + 一条按写侧口径落出来的台账记录」喂给四个读者，把 verdict 拼成矩阵。

样本（``--date`` 缺省 2026-12-07，取不晚于它的最近交易日）：

| key | 归档里的样子 | 想钉的问题 |
|---|---|---|
| ``control_good`` | signal_date=当日、pit=True | 对照组：四个读者都必须放行 |
| ``signal_date_absent`` | ``evaluation_metadata`` 里没有 signal_date | 缺省 → 写侧退目录名、其余三位判死 |
| ``signal_date_off_by_one`` | signal_date=前一交易日 | **差一天**（格式合法）→ 写侧与对账侧都看不见 |
| ``pit_absent`` | 没有 point_in_time_complete | 缺省 → 写侧默认 False、其余三位判死 |
| ``pit_non_bool`` | ``"true"`` 字符串 | 非 bool → 写侧默认 False、其余三位判死 |
| ``pit_explicit_false`` | ``false``（合法 bool） | 归档自报不完整：写侧不降级、验收侧仍判死、对账侧只 WARN |

**预期 verdict 是写死的（``_EXPECT``）**：本器的验收口径是「读者行为与表中一致」，
不是「读者行为好看」。谁哪天把差一天也补进写侧/对账侧，这条矩阵会立刻变红——要么
更新预期并说明口径变更，要么说明是回归。

只读：不生成生产归档、不写台账、不动 ``data/reports/selections``。坏样本一律落在
``--workdir``（缺省 ``data/probe/archive_contract_bad_samples/<date>``）里。

用法::

    python scripts/build_archive_contract_bad_samples.py                  # 打印矩阵
    python scripts/build_archive_contract_bad_samples.py --json           # 机器可读
    python scripts/build_archive_contract_bad_samples.py --workdir <tmp>  # 夹具/离线
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SHANGHAI = timezone(timedelta(hours=8))
DEFAULT_DATE = "2026-12-07"
DEFAULT_WORKDIR = ROOT / "data" / "probe" / "archive_contract_bad_samples"

#: 与 tests/test_forward_e2e_audit.py 同形的最小名单（3 只），只用于让 picks/pool 两项
#: 自洽——坏样本要坏在归档契约字段上，不能让别的检查抢戏。
CODES = [
    ("000001", "平安银行", 8.68),
    ("600000", "浦发银行", 8.42),
    ("600519", "贵州茅台", 8.10),
]

_UNSET = object()


def _load_script(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


e2e = _load_script("acbs_e2e_audit", "scripts/forward_e2e_audit.py")
gate = _load_script("acbs_presence_gate", "scripts/forward_archive_presence_gate.py")
fcheck = _load_script("acbs_field_check", "scripts/forward_record_field_check.py")

from pipeline.forward_ledger import (  # noqa: E402 — 口径唯一来源
    ARCHIVE_CONTRACT,
    resolve_archive_contract,
)


def make_selection(trade_date: str, *, signal_date=_UNSET, pit=_UNSET,
                   valid: int = 38) -> dict[str, Any]:
    """按 write 侧真实形状造一份 selection.json；缺省键**不写**，不是写 None。"""
    meta: dict[str, Any] = {
        "ranking_version": "consensus-v2-tiebreak",
        "ranking_frozen_on": "2026-09-04",
        "generated_at": f"{trade_date}T21:58:53.655895+08:00",
    }
    if signal_date is not _UNSET:
        meta["signal_date"] = signal_date
    if pit is not _UNSET:
        meta["point_in_time_complete"] = pit
    return {
        "evaluation_metadata": meta,
        "stats": {"valid": valid},
        "consensus": [
            {"code": c, "name": n, "composite_score": s, "strategies": ["BrickChartStrategy"]}
            for c, n, s in CODES
        ],
        "matched": [],
    }


SAMPLES: list[dict[str, Any]] = [
    {
        "key": "control_good",
        "title": "对照组：signal_date=当日、pit=True",
        "kwargs": {"signal_date": "{date}", "pit": True},
        "why": "四个读者都必须放行；任何一位对好归档报红，样本集本身不可信",
    },
    {
        "key": "signal_date_absent",
        "title": "signal_date 键缺省",
        "kwargs": {"pit": True},
        "why": "写侧退 archive_dir_name 自报；验收侧把 None 判死；门禁 BAD；对账侧 MISSING+DEGRADED",
    },
    {
        "key": "signal_date_off_by_one",
        "title": "signal_date=前一交易日（格式合法）",
        "kwargs": {"signal_date": "{prev_trading}", "pit": True},
        "why": "写侧只校验格式 → 静默抄了错日子；对账侧只比「抄没抄对」→ 也放过；只有验收侧/门禁比 trade_date",
    },
    {
        "key": "pit_absent",
        "title": "point_in_time_complete 键缺省",
        "kwargs": {"signal_date": "{date}"},
        "why": "写侧默认 False 并自报；验收侧判死；门禁 BAD；对账侧 MISSING+DEGRADED",
    },
    {
        "key": "pit_non_bool",
        "title": 'point_in_time_complete="true"（字符串）',
        "kwargs": {"signal_date": "{date}", "pit": "true"},
        "why": "非 bool 不是 True：写侧默认 False；对账侧值不等记 MISMATCH，不是 MISSING",
    },
    {
        "key": "pit_explicit_false",
        "title": "point_in_time_complete=false（合法 bool）",
        "kwargs": {"signal_date": "{date}", "pit": False},
        "why": "归档自报不完整：写侧不算降级（problems 空）；验收侧仍判死；对账侧只 WARN，不判 FAIL",
    },
]

#: 预期 verdict（写死 = 回归锚）。语义见模块 docstring，不要为了让矩阵好看而改。
_EXPECT: dict[str, dict[str, Any]] = {
    "control_good": {
        "contract": {"min_problems": 0, "signal_source": "evaluation_metadata",
                     "pit_source": "evaluation_metadata"},
        "e2e": {"ok": True},
        "gate": {"rc": 0},
        "field": {"must_have": [], "passed": True},
    },
    "signal_date_absent": {
        "contract": {"min_problems": 1, "signal_source": "archive_dir_name",
                     "pit_source": "evaluation_metadata"},
        "e2e": {"ok": False, "detail_has": ["signal_date=None", "trade_date"]},
        "gate": {"rc": 1},
        "field": {"must_have": ["MISSING", "DEGRADED"], "passed": False},
    },
    "signal_date_off_by_one": {
        # 写侧只校验格式：合法日期就照抄，problems 为空、来源仍是 evaluation_metadata
        "contract": {"min_problems": 0, "signal_source": "evaluation_metadata",
                     "pit_source": "evaluation_metadata"},
        "e2e": {"ok": False, "detail_has": ["signal_date=", "trade_date"]},
        "gate": {"rc": 1},
        # 对账侧比的是「记录 vs 归档」：两边都是 12-04，自洽 → 无 finding
        "field": {"must_have": [], "passed": True},
    },
    "pit_absent": {
        "contract": {"min_problems": 1, "signal_source": "evaluation_metadata",
                     "pit_source": "absent_default_false"},
        "e2e": {"ok": False, "detail_has": ["point_in_time_complete=None"]},
        "gate": {"rc": 1},
        "field": {"must_have": ["MISSING", "DEGRADED"], "passed": False},
    },
    "pit_non_bool": {
        "contract": {"min_problems": 1, "signal_source": "evaluation_metadata",
                     "pit_source": "absent_default_false"},
        "e2e": {"ok": False, "detail_has": ["point_in_time_complete='true'"]},
        "gate": {"rc": 1},
        "field": {"must_have": ["MISMATCH", "DEGRADED"], "passed": False},
    },
    "pit_explicit_false": {
        "contract": {"min_problems": 0, "signal_source": "evaluation_metadata",
                     "pit_source": "evaluation_metadata"},
        "e2e": {"ok": False, "detail_has": ["point_in_time_complete=False"]},
        "gate": {"rc": 1},
        # 值抄对了（都 False）→ 无 finding；但 check_record 会挂 WARN「不能当合格前瞻证据」
        "field": {"must_have": [], "passed": True, "min_warns": 1},
    },
}


def _fill(value: Any, trade_date: str, prev_trading: str) -> Any:
    if value == "{date}":
        return trade_date
    if value == "{prev_trading}":
        return prev_trading
    return value


def build_record(trade_date: str, archive_name: str, payload: dict[str, Any],
                 contract: dict[str, Any]) -> dict[str, Any]:
    """按**写侧真实口径**落一条台账记录：契约解析出来的值原样抄进 input_summary。

    这样坏样本同时考两件事：写侧有没有降级自报、读者能不能看见。哈希用
    ``forward_e2e_audit`` 的同一套函数算，好让 hash 项保持 PASS（不让别的检查抢戏）。
    """
    meta = payload["evaluation_metadata"]
    consensus = [
        {"rank": i, "code": c, "name": n, "composite_score": s,
         "strategies": ["BrickChartStrategy"], "macd_status": "dif_positive",
         "strongest_signal": "brick_xg", "industry": "深市主板", "resonance": "single"}
        for i, (c, n, s) in enumerate(CODES, start=1)
    ]
    record: dict[str, Any] = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "run_id": f"bad-sample-{trade_date}-{archive_name}",
        "trade_date": trade_date,
        "predicted_at": f"{trade_date}T22:31:05+08:00",
        "factor_snapshot_version": meta.get("ranking_version"),
        "model_fingerprint": {"fingerprint": "deadbeef0001",
                              "ranking_version": meta.get("ranking_version"),
                              "legacy": False},
        "data_cutoff": {"signal_date": contract["signal_date"],
                        "archive_generated_at": meta.get("generated_at"),
                        "data_as_of": trade_date},
        "backfill": 0,
        "source_archive": archive_name,
        "predictions_status": "ok",
        "input_summary": {
            "valid_candidates": payload["stats"]["valid"],
            "signal_date": contract["signal_date"],
            "point_in_time_complete": contract["point_in_time_complete"],
            "ranking_version": meta.get("ranking_version"),
            "ranking_frozen_on": meta.get("ranking_frozen_on"),
            "archives_on_date": 1,
            "contract": {
                "name": ARCHIVE_CONTRACT,
                "signal_date_source": contract["signal_date_source"],
                "point_in_time_complete_source": contract["point_in_time_complete_source"],
                "problems": contract["problems"],
            },
        },
        "predictions": {
            "consensus": consensus,
            "matched": [],
            "consensus_count": len(consensus),
            "matched_count": 0,
        },
        "amv_timing": {"active": False, "signal_date": trade_date},
    }
    record["content_hash"] = e2e._content_hash(e2e._hash_body(record))
    return record


def build_samples(workdir: Path, trade_date: str) -> dict[str, Any]:
    """写坏样本 + 跑四读者，返回 {date, workdir, rows, ok}。纯输入→输出，可重跑。"""
    from utils.trading_calendar import latest_trading_day

    as_of = date.fromisoformat(trade_date)
    expected = latest_trading_day(as_of)
    trade_date = expected.isoformat()
    prev_trading = latest_trading_day(as_of - timedelta(days=1)).isoformat()

    root = workdir / trade_date
    if root.is_dir():
        shutil.rmtree(root)          # 只清自己的工作目录，重跑幂等
    root.mkdir(parents=True)

    rows: list[dict[str, Any]] = []
    for index, spec in enumerate(SAMPLES, start=1):
        key = spec["key"]
        kwargs = {k: _fill(v, trade_date, prev_trading) for k, v in spec["kwargs"].items()}
        payload = make_selection(trade_date, **kwargs)

        # 每个样本独占一个 selections 根：门禁的池子上限/当日目录数才不会互相串味
        sample_root = root / key
        archive_name = f"{trade_date}_215853_{index:06d}"
        archive_dir = sample_root / archive_name
        archive_dir.mkdir(parents=True)
        (archive_dir / "selection.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        meta = payload["evaluation_metadata"]
        contract = resolve_archive_contract(meta, trade_date)
        record = build_record(trade_date, archive_name, payload, contract)

        e2e_checks = {c["name"]: c for c in e2e.audit_record(record, sample_root)}
        gate_result = gate.check(sample_root, expected)
        field_result = fcheck.check_record(record, sample_root)

        field_kinds = sorted({f["kind"] for f in field_result["findings"]}
                             | {f["kind"] for f in field_result["contract_findings"]})
        row = {
            "key": key,
            "title": spec["title"],
            "why": spec["why"],
            "archive": archive_name,
            "contract": {
                "problems": contract["problems"],
                "signal_date": contract["signal_date"],
                "pit": contract["point_in_time_complete"],
                "signal_source": contract["signal_date_source"],
                "pit_source": contract["point_in_time_complete_source"],
            },
            "e2e": {"ok": e2e_checks["archive"]["ok"],
                    "detail": e2e_checks["archive"]["detail"]},
            "gate": {"status": gate_result["status"], "rc": gate_result["rc"],
                     "notes": gate_result["notes"],
                     "problems": (gate_result["rows"][0]["problems"]
                                  if gate_result["rows"] else [])},
            "field": {"kinds": field_kinds,
                      "passed": not any(f["kind"] in ("MISSING", "MISMATCH", "DEGRADED",
                                                      "CONTRACT_MISMATCH")
                                        for f in field_result["findings"] + field_result["contract_findings"]),
                      "warns": field_result["warns"],
                      "findings": field_result["findings"] + field_result["contract_findings"]},
        }
        row["mismatches"] = check_row(row, _EXPECT[key])
        rows.append(row)

    return {
        "trade_date": trade_date,
        "prev_trading_day": prev_trading,
        "expected_trading_day": expected.isoformat(),
        "workdir": str(root),
        "rows": rows,
        "ok": all(not r["mismatches"] for r in rows),
    }


def check_row(row: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """把实际 verdict 与写死的预期逐项比；返回不一致说明（空列表=一致）。"""
    bad: list[str] = []
    want_c = expected["contract"]
    got_c = row["contract"]
    if len(got_c["problems"]) < want_c["min_problems"]:
        bad.append(f"contract.problems={got_c['problems']!r}，少于 {want_c['min_problems']} 条")
    if want_c.get("signal_source") and got_c["signal_source"] != want_c["signal_source"]:
        bad.append(f"contract.signal_source={got_c['signal_source']!r} != {want_c['signal_source']!r}")
    if want_c.get("pit_source") and got_c["pit_source"] != want_c["pit_source"]:
        bad.append(f"contract.pit_source={got_c['pit_source']!r} != {want_c['pit_source']!r}")

    want_e = expected["e2e"]
    if row["e2e"]["ok"] != want_e["ok"]:
        bad.append(f"e2e.archive.ok={row['e2e']['ok']!r} != {want_e['ok']!r}")
    for needle in want_e.get("detail_has", ()):
        if needle not in row["e2e"]["detail"]:
            bad.append(f"e2e.detail 缺片段 {needle!r}")

    if row["gate"]["rc"] != expected["gate"]["rc"]:
        bad.append(f"gate.rc={row['gate']['rc']} != {expected['gate']['rc']}")

    want_f = expected["field"]
    missing = [k for k in want_f["must_have"] if k not in row["field"]["kinds"]]
    if missing:
        bad.append(f"field.kinds 缺 {missing!r}（实得 {row['field']['kinds']!r}）")
    if row["field"]["passed"] != want_f["passed"]:
        bad.append(f"field.passed={row['field']['passed']!r} != {want_f['passed']!r}")
    if len(row["field"]["warns"]) < want_f.get("min_warns", 0):
        bad.append(f"field.warns={row['field']['warns']!r}，少于 {want_f['min_warns']} 条")
    return bad


def _compact_contract(c: dict[str, Any]) -> str:
    return (f"problems={len(c['problems'])}｜sig_src={c['signal_source']}"
            f"｜pit_src={c['pit_source']}｜sig={c['signal_date']}｜pit={c['pit']}")


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        f"交易日 {result['trade_date']}（前一交易日 {result['prev_trading_day']}）｜工作目录 `{result['workdir']}`",
        "",
        "| 样本 | 契约读者 resolve_archive_contract | e2e archive 检查 | 在位门禁 | 台账字段对账 |",
        "|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        e2e_cell = ("PASS" if row["e2e"]["ok"] else "FAIL")
        gate_cell = f"{row['gate']['status']}(rc={row['gate']['rc']})"
        field_cell = ("OK" if not row["field"]["kinds"] else "+".join(row["field"]["kinds"]))
        if row["field"]["warns"]:
            field_cell += f"＋WARN×{len(row['field']['warns'])}"
        if not row["field"]["passed"]:
            field_cell += "(FAIL)"
        lines.append(f"| {row['key']}｜{row['title']} | {_compact_contract(row['contract'])} "
                     f"| {e2e_cell} | {gate_cell} | {field_cell} |")
    lines.append("")
    lines.append(f"结论：{'PASS' if result['ok'] else 'FAIL'} "
                 f"（{sum(1 for r in result['rows'] if not r['mismatches'])}/{len(result['rows'])} 行与预期一致）")
    for row in result["rows"]:
        if row["mismatches"]:
            lines.append(f"- {row['key']}: " + "；".join(row["mismatches"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="归档契约坏样本集：喂四读者出矩阵（只读）")
    parser.add_argument("--date", default=DEFAULT_DATE, help="交易日（YYYY-MM-DD，缺省 2026-12-07）")
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR),
                        help="坏样本落盘根（缺省 data/probe/archive_contract_bad_samples）")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    try:
        result = build_samples(Path(args.workdir), args.date)
    except (ValueError, TypeError) as exc:
        print(f"CANNOT_RUN 日期/日历不可用：{type(exc).__name__}: {exc}")
        return 2

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render_markdown(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
