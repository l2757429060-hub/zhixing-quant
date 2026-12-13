#!/usr/bin/env python3
"""scripts/forward_eligibility_audit.py — A 级计数防误记：逐条机器化核对（q-697）

回答一个问题：forward 台账里的每一条记录，按「A 级真实前瞻」的硬判据逐条核对，
输出 ``eligible`` 与命中原因 ``reasons``。**只读**：不写台账、不改 pipeline、不改配置。

判据（全部满足才 eligible=true；任一命中即 false）:

1. ``backfill == 0`` —— ``1``/``true``/其它值都算补录；
2. ``predicted_at`` 的日期 **等于** ``trade_date`` —— 隔日补跑、缺失、非法都 false
   （生产 ``forward_eligible()`` 允许早于 trade_date，本审计按验收口径要求同日，
   两者不一致时在结果里标 ``divergence``，不静默）；
3. 来源归档可用：``source_archive`` 目录与 ``selection.json`` 在位、可读，
   且不跳过门禁（``stats.guards_skipped`` / ``synthetic`` 一律 false）；
4. 池子量级：``input_summary.valid_candidates`` 不低于**当日最大生产归档
   ``stats.valid`` 的 1/10**（与 ``scripts/forward_e2e_audit.py`` 第 6 项同口径：
   2026-12-04 夹具 38 只 vs 生产 4984 只，差一个数量级就是夹具池冒充全市场）；
   当日无生产归档、或记录缺该字段 → 无法验证，保守判 false；
5. ``consensus >= 20``（``predictions.consensus_count``，缺失时取名单长度）。

退出码::

    0 审计跑完（合格与否看输出）
    1 ``--expect-eligible`` 与实际不符
    2 台账不存在（NOT_READY）
    3 台账整文件读不出（CORRUPT）

用法::

    .venv\\Scripts\\python.exe scripts/forward_eligibility_audit.py
    .venv\\Scripts\\python.exe scripts/forward_eligibility_audit.py --json
    .venv\\Scripts\\python.exe scripts/forward_eligibility_audit.py --expect-eligible 0
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import (  # noqa: E402 — 前瞻口径与归档扫描的唯一来源
    _archive_skip_reason,
    forward_eligible,
    ledger_path,
    scan_source_archives,
    split_records,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MIN_CONSENSUS = 20
POOL_FLOOR_RATIO = 0.1

EXIT_OK = 0
EXIT_EXPECT_MISMATCH = 1
EXIT_NOT_READY = 2
EXIT_CORRUPT = 3

#: reasons 的机器码 → 人读标签（输出与测试都认码，标签只用于展示）。
REASON_LABELS = {
    "backfill_nonzero": "补录行",
    "predicted_at_not_trade_date": "predicted_at 与 trade_date 不同日",
    "predicted_at_invalid": "predicted_at 缺失/非法",
    "archive_missing": "来源归档不在位",
    "archive_unreadable": "来源归档读不出",
    "archive_guards_skipped": "归档跳过门禁（夹具池）",
    "archive_synthetic": "归档为合成数据",
    "pool_unknown": "池子量级无法验证",
    "valid_candidates_below_pool": "valid_candidates 低于池子量级门槛",
    "consensus_below_min": "consensus 少于门槛",
}


def _reason(code: str, detail: str) -> dict[str, str]:
    return {"code": code, "detail": detail}


def consensus_count(record: dict[str, Any]) -> int:
    """consensus 只数：优先 ``predictions.consensus_count``，否则数名单长度。"""
    preds = record.get("predictions") or {}
    count = preds.get("consensus_count")
    if isinstance(count, int) and not isinstance(count, bool):
        return count
    return len(preds.get("consensus") or [])


def pool_ceiling(selections_dir: Path, trade_date: str) -> tuple[int | None, int]:
    """当日**生产归档**里最大的 ``stats.valid``；返回 ``(上限, 被跳门禁归档数)``。

    跳门禁/合成归档（``_archive_skip_reason`` 非空）的候选池是夹具，不能当分母；
    当日没有生产归档时上限记 None（池子量级无法验证）。
    """
    production, skipped = scan_source_archives(selections_dir, trade_date)
    best: int | None = None
    for path in production:
        try:
            payload = json.loads((path / "selection.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        valid = (payload.get("stats") or {}).get("valid")
        if isinstance(valid, int) and not isinstance(valid, bool):
            best = valid if best is None else max(best, valid)
    return best, len(skipped)


def _archive_check(record: dict[str, Any], selections_dir: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """来源归档可用性：返回 ``(reasons, 事实)``；事实里带 valid/guards_skipped。"""
    facts: dict[str, Any] = {"name": record.get("source_archive"), "valid": None}
    name = record.get("source_archive")
    if not name:
        return [_reason("archive_missing", "source_archive 为空，无法追到当日归档")], facts
    path = selections_dir / str(name)
    facts["path"] = str(path)
    if not path.is_dir():
        return [_reason("archive_missing", f"归档目录不存在: {path}")], facts
    if not (path / "selection.json").exists():
        return [_reason("archive_missing", f"归档缺 selection.json: {path}")], facts

    skip = _archive_skip_reason(path)
    try:
        payload = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [_reason("archive_unreadable", f"selection.json 读不出: {type(exc).__name__}: {exc}")], facts
    facts["valid"] = (payload.get("stats") or {}).get("valid")
    facts["generated_at"] = (payload.get("evaluation_metadata") or {}).get("generated_at")

    reasons: list[dict[str, str]] = []
    if skip.startswith("unreadable"):
        reasons.append(_reason("archive_unreadable", skip))
    elif skip == "guards_skipped":
        reasons.append(_reason(
            "archive_guards_skipped",
            f"归档 stats.guards_skipped=True（valid={facts['valid']}，候选池是夹具不是全市场）",
        ))
    elif skip:
        reasons.append(_reason("archive_synthetic", f"归档来源不可用: {skip}"))
    return reasons, facts


def audit_record(
    record: dict[str, Any],
    selections_dir: Path,
    *,
    min_consensus: int = MIN_CONSENSUS,
    pool_floor_ratio: float = POOL_FLOOR_RATIO,
    ceiling: int | None = None,
    skipped_archives: int = 0,
) -> dict[str, Any]:
    """单条记录的五类判据核对（纯函数式：只读台账与归档，不写任何东西）。"""
    reasons: list[dict[str, str]] = []
    trade_date = str(record.get("trade_date") or "")

    # 1 backfill
    backfill = record.get("backfill", 0)
    if backfill != 0:
        reasons.append(_reason("backfill_nonzero", f"backfill={backfill!r}（补录行不算前瞻）"))

    # 2 predicted_at 同日
    predicted_at = str(record.get("predicted_at") or "")
    if not predicted_at:
        reasons.append(_reason("predicted_at_invalid", "predicted_at 缺失"))
    else:
        try:
            predicted_day = date.fromisoformat(predicted_at[:10])
        except ValueError:
            reasons.append(_reason("predicted_at_invalid", f"predicted_at 不是合法日期: {predicted_at!r}"))
        else:
            try:
                signal_day = date.fromisoformat(trade_date)
            except ValueError:
                reasons.append(_reason(
                    "predicted_at_not_trade_date",
                    f"trade_date 非法({trade_date!r})，无法比对 predicted_at={predicted_at}",
                ))
            else:
                if predicted_day != signal_day:
                    reasons.append(_reason(
                        "predicted_at_not_trade_date",
                        f"predicted_at={predicted_at} 日期 != trade_date={trade_date}",
                    ))

    # 3 归档可用性
    archive_reasons, archive_facts = _archive_check(record, selections_dir)
    reasons.extend(archive_reasons)

    # 4 池子量级
    summary = record.get("input_summary") or {}
    valid = summary.get("valid_candidates")
    if not isinstance(valid, int) or isinstance(valid, bool):
        reasons.append(_reason("pool_unknown", f"valid_candidates={valid!r} 缺失/非整数，池子量级无法验证"))
    elif ceiling is None:
        reasons.append(_reason(
            "pool_unknown",
            f"valid_candidates={valid}，但当日无生产归档可当分母（跳门禁归档 {skipped_archives} 个）",
        ))
    else:
        floor = ceiling * pool_floor_ratio
        if valid < floor:
            reasons.append(_reason(
                "valid_candidates_below_pool",
                f"valid_candidates={valid} < {floor:g}（当日生产上限 {ceiling} 的 {pool_floor_ratio:g}）",
            ))

    # 5 consensus
    count = consensus_count(record)
    if count < min_consensus:
        reasons.append(_reason("consensus_below_min", f"consensus={count} < {min_consensus}"))

    prod = bool(forward_eligible(record))
    result: dict[str, Any] = {
        "trade_date": trade_date,
        "source_archive": record.get("source_archive"),
        "run_id": record.get("run_id"),
        "eligible": not reasons,
        "reasons": reasons,
        "prod_forward_eligible": prod,
        "divergence": (not reasons) != prod,
        "archive": archive_facts,
        "valid_candidates": valid,
        "pool_ceiling": ceiling,
        "consensus_count": count,
    }
    if result["divergence"]:
        result["divergence_detail"] = (
            "审计更严：生产 forward_eligible 允许 predicted_at 早于 trade_date；"
            "本审计按验收要求同日。生产口径不得当作 A 级计数。"
            if prod else
            "生产 forward_eligible=false 而审计=true（不应发生，检查判据实现）"
        )
    return result


def audit_ledger(
    records: Sequence[dict[str, Any]],
    selections_dir: Path,
    *,
    min_consensus: int = MIN_CONSENSUS,
    pool_floor_ratio: float = POOL_FLOOR_RATIO,
    date_filter: str | None = None,
) -> dict[str, Any]:
    """整本台账逐条核对，返回 ``{summary, records}``。"""
    selected = [
        r for r in records
        if date_filter is None or str(r.get("trade_date") or "") == date_filter
    ]
    buckets = split_records(list(selected))
    bucket_of = {id(r): name for name, rows in buckets.items() for r in rows}

    ceiling_cache: dict[str, tuple[int | None, int]] = {}
    results: list[dict[str, Any]] = []
    for i, record in enumerate(selected):
        trade_date = str(record.get("trade_date") or "")
        if trade_date not in ceiling_cache:
            ceiling_cache[trade_date] = pool_ceiling(selections_dir, trade_date) if trade_date else (None, 0)
        ceiling, skipped = ceiling_cache[trade_date]
        item = audit_record(
            record, selections_dir,
            min_consensus=min_consensus, pool_floor_ratio=pool_floor_ratio,
            ceiling=ceiling, skipped_archives=skipped,
        )
        item["index"] = i
        item["prod_bucket"] = bucket_of.get(id(record), "unknown")
        results.append(item)

    reason_counts: dict[str, int] = {}
    for item in results:
        for reason in item["reasons"]:
            reason_counts[reason["code"]] = reason_counts.get(reason["code"], 0) + 1
    eligible = sum(1 for item in results if item["eligible"])
    summary = {
        "records": len(results),
        "eligible": eligible,
        "not_eligible": len(results) - eligible,
        "divergence": sum(1 for item in results if item["divergence"]),
        "prod_bucket": {name: len(rows) for name, rows in buckets.items()},
        "reason_counts": dict(sorted(reason_counts.items())),
        "min_consensus": min_consensus,
        "pool_floor_ratio": pool_floor_ratio,
        "date_filter": date_filter,
    }
    return {"summary": summary, "records": results}


def _load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("台账根节点不是 JSON 对象")
    records = payload.get("records") or []
    if not isinstance(records, list):
        raise ValueError("records 不是列表")
    return records


def _render(result: dict[str, Any], ledger: Path) -> str:
    summary = result["summary"]
    lines = [
        f"A 级计数防误记审计｜台账={ledger}｜记录 {summary['records']} 条",
        f"判据：backfill=0；predicted_at 日期==trade_date；归档非跳门禁；"
        f"valid_candidates≥当日生产上限/{1 / summary['pool_floor_ratio']:g}；"
        f"consensus≥{summary['min_consensus']}",
        "",
    ]
    for item in result["records"]:
        lines.append(
            f"[#{item['index']}] trade_date={item['trade_date']} archive={item['source_archive']}"
        )
        lines.append(
            f"   eligible={'TRUE' if item['eligible'] else 'FALSE'}"
            f"  (生产 forward_eligible={str(item['prod_forward_eligible']).lower()}；"
            f"桶={item['prod_bucket']})"
        )
        if item["reasons"]:
            for reason in item["reasons"]:
                label = REASON_LABELS.get(reason["code"], reason["code"])
                lines.append(f"   - {reason['code']}({label}): {reason['detail']}")
        else:
            lines.append("   - 五类判据全部通过")
        if item["divergence"]:
            lines.append(f"   ! divergence: {item['divergence_detail']}")
        lines.append("")
    lines.append(
        f"汇总：eligible={summary['eligible']} / {summary['records']}；"
        f"not_eligible={summary['not_eligible']}；divergence={summary['divergence']}"
    )
    lines.append(
        "生产桶：" + " ".join(f"{k}={v}" for k, v in summary["prod_bucket"].items())
    )
    if summary["reason_counts"]:
        lines.append("原因计数：" + "、".join(f"{k}={v}" for k, v in summary["reason_counts"].items()))
    lines.append(
        f"结论：A 级 {summary['eligible']} 条"
        + ("（0 条时与 q-683 forward=0 同口径）" if summary["eligible"] == 0 else "")
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A 级 forward_eligible 判据机器化核对（只读）")
    parser.add_argument("--ledger", default=str(ledger_path()), help="台账路径（默认 forward 台账）")
    parser.add_argument("--data-dir", default=str(ROOT / "data"), help="数据根目录（取 selections 归档）")
    parser.add_argument("--date", default=None, help="只核对某交易日（YYYY-MM-DD）")
    parser.add_argument("--min-consensus", type=int, default=MIN_CONSENSUS)
    parser.add_argument("--pool-floor-ratio", type=float, default=POOL_FLOOR_RATIO)
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--expect-eligible", type=int, default=None, help="期望 A 级条数，不符 rc=1")
    args = parser.parse_args(argv)

    ledger = Path(args.ledger)
    if not ledger.exists():
        print(f"NOT_READY：台账不存在: {ledger}")
        return EXIT_NOT_READY
    try:
        records = _load_records(ledger)
    except (OSError, ValueError) as exc:
        print(f"CORRUPT：台账读不出: {type(exc).__name__}: {exc}")
        return EXIT_CORRUPT

    selections_dir = Path(args.data_dir) / "reports" / "selections"
    result = audit_ledger(
        records, selections_dir,
        min_consensus=args.min_consensus,
        pool_floor_ratio=args.pool_floor_ratio,
        date_filter=args.date,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(_render(result, ledger))

    if args.expect_eligible is not None and result["summary"]["eligible"] != args.expect_eligible:
        print(
            f"EXPECT_MISMATCH：期望 A 级 {args.expect_eligible} 条，实际 {result['summary']['eligible']} 条"
        )
        return EXIT_EXPECT_MISMATCH
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
