#!/usr/bin/env python3
"""scripts/forward_snapshot_check.py — 首条 forward 快照签字门（q-316；q-612 补 archive/pool）

回答一个问题：某一天的台账记录，能不能作为「A 级真实前瞻」签字。看五件事：

1. ``backfill=0`` 且 ``forward_eligible()`` 认它是前瞻（当日 22:30 后落盘、归档生成日不晚于 trade_date）；
2. 字段齐全（``REQUIRED_FIELDS`` 一个不缺，run_id 非 legacy、predicted_at 带时区）；
3. ``predictions.consensus`` 与当日归档排名逐位一致（code / rank / score / name）；
4. ``source_archive`` 是当日归档、非跳门禁/夹具归档（q-612 补：隔日名单挂当日曾能签成 PASS，
   实测 `data/probes/forward_bad` 的 `archive_prev_day` 漏签 1 例）；
5. 候选池量级对得上（``valid_candidates`` 不低于当日生产归档的 1/10；夹具池 420 冒充全市场曾能签成 PASS，
   实测 `fixture_pool` 漏签 1 例）。

**判断口径不在这里复写**：``scripts/forward_e2e_audit.py``（q-146）的 ``audit_record()``
是八项全审的唯一实现，本脚本只把它投影成这五项、定退出码、给一条命令。
``tests/test_forward_snapshot_check.py::test_projection_matches_audit_record_checks``
守着这层投影不漂移。八项里只剩 hash / fingerprint 不在签字门里，需要全审就跑
``forward_e2e_audit.py``。

三态退出码（与 e2e 审计同语义）::

    0  PASS      五项全过
    1  FAIL      至少一项没过（逐项打证据）
    2  CANNOT_RUN 台账不存在 / 读不懂
    3  PENDING   该日期台账里没有记录（首条快照还没落盘，不许签字）

用法（首条快照落盘后一条命令）::

    .venv\\Scripts\\python.exe scripts/forward_snapshot_check.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts/forward_snapshot_check.py --date 2026-12-07 --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import (  # noqa: E402 — 前瞻口径唯一来源
    REQUIRED_FIELDS,
    _archive_skip_reason,
    forward_eligible,
    ledger_path,
)
from scripts.forward_e2e_audit import (  # noqa: E402 — 八项全审的唯一实现
    MIN_PICK_TIME,
    _load_archive,
    audit_record,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

#: 投影后的五项（顺序固定，输出与退出码都按它）。
ITEM_ORDER = ("backfill", "fields", "picks", "archive", "pool")
ITEM_LABELS = {
    "backfill": "backfill=0（真实前瞻）",
    "fields": "字段齐全",
    "picks": "picks 与当日排名一致",
    "archive": "source_archive 是当日生产归档",
    "pool": "候选池量级对得上生产归档",
}


def _backfill_flag(value: Any) -> int | None:
    """0/False→0，1/True→1，其余（含 0.0 这种浮点、字符串、None）→None。"""
    if isinstance(value, float) or isinstance(value, str):
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    return None


def project_items(record: dict[str, Any], checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把 ``audit_record`` 的八项投影成签字五项（纯函数，单测直接喂）。"""
    by_name = {c.get("name"): c for c in checks}
    timing = by_name.get("timing") or {"ok": False, "detail": "无 timing 证据"}
    provenance = by_name.get("provenance") or {"ok": False, "detail": "无 provenance 证据"}
    picks = by_name.get("picks") or {"ok": False, "detail": "无 picks 证据"}
    archive = by_name.get("archive") or {"ok": False, "detail": "无 archive 证据"}
    pool = by_name.get("pool") or {"ok": False, "detail": "无 pool 证据"}

    flag = _backfill_flag(record.get("backfill"))
    eligible = forward_eligible(record)
    backfill_ok = flag == 0 and eligible and bool(timing.get("ok"))
    backfill_detail = (
        f"backfill={record.get('backfill')!r}；forward_eligible={eligible}；"
        f"{timing.get('detail') or '无 timing 证据'}"
    )

    return [
        {"name": "backfill", "label": ITEM_LABELS["backfill"],
         "ok": backfill_ok, "detail": backfill_detail},
        {"name": "fields", "label": ITEM_LABELS["fields"],
         "ok": bool(provenance.get("ok")), "detail": provenance.get("detail") or "无 provenance 证据"},
        {"name": "picks", "label": ITEM_LABELS["picks"],
         "ok": bool(picks.get("ok")), "detail": picks.get("detail") or "无 picks 证据"},
        {"name": "archive", "label": ITEM_LABELS["archive"],
         "ok": bool(archive.get("ok")), "detail": archive.get("detail") or "无 archive 证据"},
        {"name": "pool", "label": ITEM_LABELS["pool"],
         "ok": bool(pool.get("ok")), "detail": pool.get("detail") or "无 pool 证据"},
    ]


def check_row(record: dict[str, Any], selections_dir: Path) -> dict[str, Any]:
    """一条记录 → 三件套结果 + WARN（不降级为 FAIL）。"""
    checks = audit_record(record, selections_dir, min_pick_time=MIN_PICK_TIME)
    items = project_items(record, checks)
    warns: list[str] = []
    status = record.get("predictions_status")
    if status not in (None, "ok"):
        warns.append(f"predictions_status={status}")
    payload, archive, _err = _load_archive(selections_dir, record)
    if payload is not None:
        reason = _archive_skip_reason(archive)
        if reason:
            warns.append(
                f"来源归档 {archive.name} 是跳门禁/夹具归档（{reason}），"
                "候选池不是全市场；这条即使三项全过也不能单独当 A 级证据"
            )
    return {
        "trade_date": record.get("trade_date"),
        "source_archive": record.get("source_archive"),
        "predicted_at": record.get("predicted_at"),
        "run_id": record.get("run_id"),
        "passed": all(item["ok"] for item in items),
        "items": items,
        "warns": warns,
    }


def _read_rows(ledger: Path) -> list[dict[str, Any]]:
    """原样读台账（不过滤损坏行）：缺字段的记录必须能被看见并判红，不能被静默跳过。"""
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    rows = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("台账里没有 records 数组")
    return [row for row in rows if isinstance(row, dict)]


def check_date(
    trade_date: str,
    ledger: Path | str | None = None,
    selections_dir: Path | str | None = None,
) -> dict[str, Any]:
    """某一天的三件套自检（纯读，不写台账/归档/状态文件）。"""
    ledger = Path(ledger) if ledger else ledger_path()
    selections = (
        Path(selections_dir) if selections_dir
        else ROOT / "data" / "reports" / "selections"
    )
    if not ledger.is_file():
        return {"trade_date": trade_date, "verdict": "CANNOT_RUN",
                "reason": f"台账不存在：{ledger}", "rows": []}
    try:
        rows = _read_rows(ledger)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"trade_date": trade_date, "verdict": "CANNOT_RUN",
                "reason": f"台账读不懂：{type(exc).__name__}: {exc}", "rows": []}

    on_date = [row for row in rows if str(row.get("trade_date")) == trade_date]
    if not on_date:
        seen = sorted({str(row.get("trade_date")) for row in rows if row.get("trade_date")})
        return {"trade_date": trade_date, "verdict": "PENDING",
                "reason": f"台账里没有 {trade_date} 的记录（已有日期：{seen[-5:] or '无'}）",
                "rows": []}

    results = [check_row(row, selections) for row in on_date]
    verdict = "PASS" if any(result["passed"] for result in results) else "FAIL"
    return {"trade_date": trade_date, "verdict": verdict, "reason": "",
            "rows": results,
            "warn": sum(len(result["warns"]) for result in results)}


def _format(result: dict[str, Any]) -> str:
    lines: list[str] = []
    for row in result["rows"]:
        lines.append(f"\n{row['trade_date']}  source={row['source_archive']}  "
                     f"predicted_at={row['predicted_at']}")
        for item in row["items"]:
            mark = "PASS" if item["ok"] else "FAIL"
            lines.append(f"  {mark:<5} {item['label']}：{item['detail']}")
        for warn in row["warns"]:
            lines.append(f"  WARN  {warn}")
    verdict = result["verdict"]
    if verdict == "PASS":
        failed = ""
    else:
        failed_items = sorted({item["name"] for row in result["rows"]
                               for item in row["items"] if not item["ok"]})
        failed = f" 未过={'/'.join(failed_items)}" if failed_items else ""
    tail = result.get("reason") or ""
    lines.append(f"\n{verdict} date={result['trade_date']} rows={len(result['rows'])}{failed}"
                 + (f"｜{tail}" if tail else ""))
    return "\n".join(lines).lstrip("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首条 forward 快照三件套自检（只读）")
    parser.add_argument("--date", required=True, help="trade_date（YYYY-MM-DD）")
    parser.add_argument("--ledger", default=None, help="台账路径；缺省走 pipeline.forward_ledger.ledger_path()")
    parser.add_argument("--selections-dir", default=None, help="归档目录；缺省 data/reports/selections")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    # 日期格式先拦：写错日期得到 PENDING 会像「还没落盘」，掩盖参数错误。
    from datetime import datetime
    try:
        datetime.strptime(args.date, "%Y-%m-%d")
    except ValueError:
        print(f"CANNOT_RUN trade_date 格式必须为 YYYY-MM-DD: {args.date!r}")
        return 2

    result = check_date(args.date, args.ledger, args.selections_dir)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(_format(result))
    return {"PASS": 0, "FAIL": 1, "CANNOT_RUN": 2, "PENDING": 3}[result["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
