"""台账字段覆盖率体检（q-521，只读）。

回答三个问题：``predicted_cost`` / ``neutral_observational`` / ``cadence_obs``
在前向台账 ``daily_forecast_snapshot`` 的**每一行**里到底有没有、空没空、降没降级，
以及这三个可选字段各自在磁盘上的**首次出现**（当前台账 / 本地备份分别算，备份只作
溯源证据，不混进当前覆盖率）。

只读：打开文件读字节，不写台账、不写归档、不改任何代码路径。
可选字段口径以 ``pipeline/forward_ledger.py`` 模块文档为准：
* ``predicted_cost``（q-219/q-308）缺当日成交额时 ``degraded=true``，不回填历史行；
* ``neutral_observational``（q-427）只观测，行业映射缺失即 ``degraded=true``；
* ``cadence_obs``（q-472）只观测、不进内容哈希，首日必然因 ``no_prior_snapshot`` 降级。

用法::

    python scripts/ledger_field_coverage.py                 # 人读表
    python scripts/ledger_field_coverage.py --json          # 机器读
    python scripts/ledger_field_coverage.py --out reports/x.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

FIELDS: tuple[str, ...] = ("predicted_cost", "neutral_observational", "cadence_obs")

DEFAULT_LEDGER = Path("data") / "reports" / "forward_ledger" / "daily_snapshots.json"

#: 备份文件名前缀；只按前缀匹配，避免把别的 json 误当台账备份。
BACKUP_GLOB = "daily_snapshots.json.bak-*"

EXIT_OK = 0
EXIT_BAD_LEDGER = 2


class LedgerFormatError(ValueError):
    """台账不是合法 JSON / 缺 records 列表 / 行不是对象。"""


def load_ledger(path: Path) -> dict[str, Any]:
    """读台账 JSON 并做最小结构校验；坏文件抛 :class:`LedgerFormatError`。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise LedgerFormatError(f"台账不存在: {path}") from exc
    except json.JSONDecodeError as exc:
        raise LedgerFormatError(f"台账不是合法 JSON: {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        raise LedgerFormatError(f"台账缺 records 列表: {path}")
    for i, rec in enumerate(data["records"]):
        if not isinstance(rec, dict):
            raise LedgerFormatError(f"台账第 {i} 行不是对象: {path}")
    return data


def _block(record: dict[str, Any], field: str) -> dict[str, Any] | None:
    value = record.get(field)
    return value if isinstance(value, dict) else None


def record_view(record: dict[str, Any], field: str,
                seq: int | None = None) -> dict[str, Any]:
    """单行单字段的体检结果：存在 / 空 / 降级 / 关键子字段摘要。

    ``seq`` 是行在台账里的追加序号（append-only，序号即写入顺序），只用于
    「同一天多行、都没有 predicted_at」时的稳定排序；不参与对外输出。
    """
    present = field in record
    value = record.get(field)
    block = _block(record, field)
    null_block = present and value is None
    degraded = bool(block.get("degraded")) if block else (None if not present else True)

    detail: dict[str, Any] = {}
    if block is not None:
        if field == "predicted_cost":
            basket = block.get("basket") or {}
            detail = {
                "schema": block.get("schema"),
                "basket_size": basket.get("size"),
                "calibers": sorted((block.get("calibers") or {}).keys()),
            }
        elif field == "neutral_observational":
            overlap = block.get("overlap_vs_production") or {}
            detail = {
                "top_n": block.get("top_n"),
                "overlap_count": overlap.get("count"),
                "industry_source": (block.get("industry_map") or {}).get("source"),
            }
        elif field == "cadence_obs":
            detail = {
                "schema": block.get("schema"),
                "cadences": sorted((block.get("cadences") or {}).keys()),
                "history_records": (block.get("history") or {}).get("records"),
            }

    return {
        "trade_date": record.get("trade_date"),
        "run_id": record.get("run_id"),
        "predicted_at": record.get("predicted_at"),
        "present": present,
        "null": bool(null_block),
        "degraded": degraded,
        "degraded_reason": block.get("degraded_reason") if block else None,
        "detail": detail,
        "_seq": seq,
    }


def _appearance_key(row: dict[str, Any]) -> tuple[str, str, int]:
    """首次出现的排序键：predicted_at 优先，退到 trade_date，再退到追加序号。

    台账是 append-only，序号即写入顺序；同一交易日多行且都缺 predicted_at 时，
    序号是最接近「谁先写」的证据。跨文件比较只靠日期，序号仅在文件内可比，
    因此日期不同时序号不会影响结果。
    """
    ts = str(row.get("predicted_at") or row.get("trade_date") or "")
    return (ts, str(row.get("trade_date") or ""), int(row.get("_seq") or 0))


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """按字段汇总存在率 / 空值 / 降级 / 首个出现的行（仅当前台账）。"""
    out: dict[str, Any] = {"total_records": len(records), "fields": {}}
    for field in FIELDS:
        rows = [record_view(rec, field, seq=i) for i, rec in enumerate(records)]
        present_rows = [r for r in rows if r["present"]]
        first = None
        if present_rows:
            first = {k: v for k, v in min(present_rows, key=_appearance_key).items()
                     if k != "_seq"}
        out["fields"][field] = {
            "present": len(present_rows),
            "missing": len(rows) - len(present_rows),
            "null": sum(1 for r in present_rows if r["null"]),
            "degraded": sum(1 for r in present_rows if r["degraded"]),
            "rate": round(len(present_rows) / len(rows), 4) if rows else None,
            "first": first,
            "per_record": [{k: v for k, v in r.items() if k != "_seq"} for r in rows],
        }
    return out


def scan_backups(ledger_path: Path) -> list[dict[str, Any]]:
    """扫同目录 ``daily_snapshots.json.bak-*``；坏备份只记 error，不中断。"""
    path = Path(ledger_path)
    scanned: list[dict[str, Any]] = []
    for bak in sorted(path.parent.glob(BACKUP_GLOB)):
        if bak.name == path.name:
            continue
        entry: dict[str, Any] = {"path": str(bak), "name": bak.name}
        try:
            data = load_ledger(bak)
        except LedgerFormatError as exc:
            entry["error"] = str(exc)
            scanned.append(entry)
            continue
        entry["summary"] = summarize(data["records"])
        scanned.append(entry)
    return scanned


def first_appearance(summary: dict[str, Any],
                     backups: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """跨「当前台账 + 备份」找每字段最早的带值行；备份行标 source=backup。

    备份只作溯源：它可能包含后来被 selfclean 的误写行，报告里必须能区分
    「当前台账首次」与「磁盘上最早出现过（备份）」，不能拿备份行充当前覆盖率。
    """
    best: dict[str, Any] = {field: None for field in summary["fields"]}
    candidates: list[tuple[str, dict[str, Any]]] = []
    for field, block in summary["fields"].items():
        if block["first"]:
            candidates.append(("ledger", {**block["first"], "field": field}))
    for bak in backups:
        block_fields = (bak.get("summary") or {}).get("fields") or {}
        for field, block in block_fields.items():
            if block.get("first"):
                candidates.append(("backup", {
                    **block["first"],
                    "field": field,
                    "source_path": bak.get("path"),
                    "source_name": bak.get("name"),
                }))
    for source, row in candidates:
        field = row["field"]
        row = {**row, "source": source}
        current = best.get(field)
        if current is None or _appearance_key(row) < _appearance_key(current):
            best[field] = row
    return best


def audit(ledger_path: Path | str = DEFAULT_LEDGER,
          include_backups: bool = True) -> dict[str, Any]:
    """一次完整体检的返回体（纯函数，不打印）。"""
    path = Path(ledger_path)
    data = load_ledger(path)
    summary = summarize(data["records"])
    backups = scan_backups(path) if include_backups else []
    return {
        "ledger_path": str(path),
        "ledger_mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(
            timespec="seconds"),
        "summary": summary,
        "backups": backups,
        "first_appearance": first_appearance(summary, backups),
        "fields": list(FIELDS),
    }


# ---------------------------------------------------------------- 人读渲染

def _fmt_first(row: dict[str, Any] | None) -> str:
    if not row:
        return "—"
    bits = [str(row.get("trade_date") or "?"), str(row.get("run_id") or "?")]
    if row.get("source") == "backup":
        bits.append(f"备份 {row.get('source_name')}")
    extra = []
    if row.get("null"):
        extra.append("null")
    if row.get("degraded"):
        extra.append("degraded")
    if extra:
        bits.append("/".join(extra))
    return "｜".join(bits)


def render_text(result: dict[str, Any]) -> str:
    s = result["summary"]
    lines = [
        f"台账字段覆盖率体检（只读）｜{result['ledger_path']}",
        f"记录数 {s['total_records']}｜mtime {result['ledger_mtime']}",
        "",
        f"{'字段':<22}{'存在/总':>10}{'空':>4}{'降级':>5}  首次出现",
    ]
    for field in result["fields"]:
        b = s["fields"][field]
        lines.append(
            f"{field:<22}{b['present']}/{s['total_records']:<8}"
            f"{b['null']:>4}{b['degraded']:>5}  {_fmt_first(b['first'])}"
        )
    disk = result.get("first_appearance") or {}
    if any(disk.get(f) for f in result["fields"]):
        lines += ["", "磁盘上最早出现过（含本地备份，备份行不算当前覆盖率）:"]
        for field in result["fields"]:
            row = disk.get(field)
            lines.append(f"  {field:<22}{_fmt_first(row)}"
                         + (f"｜source={row['source']}" if row else ""))
    for bak in result.get("backups") or []:
        if bak.get("error"):
            lines.append(f"\n备份不可读: {bak['name']}: {bak['error']}")
            continue
        bk = bak["summary"]
        present = {f: bk["fields"][f]["present"] for f in result["fields"]}
        lines.append(
            f"\n备份 {bak['name']}｜{bk['total_records']} 行｜存在数 {present}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="台账三字段覆盖率体检（只读）")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER),
                        help=f"台账路径（默认 {DEFAULT_LEDGER}）")
    parser.add_argument("--no-backups", action="store_true",
                        help="不扫本地 .bak-* 备份（只算当前台账）")
    parser.add_argument("--json", action="store_true", help="输出 JSON 到 stdout")
    parser.add_argument("--out", default=None, help="把 JSON 另存到指定路径")
    args = parser.parse_args(argv)

    try:
        result = audit(args.ledger, include_backups=not args.no_backups)
    except LedgerFormatError as exc:
        print(f"BAD_LEDGER {exc}", file=sys.stderr)
        return EXIT_BAD_LEDGER

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text if args.json else render_text(result))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
