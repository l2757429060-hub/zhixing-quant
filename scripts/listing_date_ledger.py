"""scripts/listing_date_ledger.py — 上市日台账最小 schema 与短历史核验（q-719）。

背景：2026-12-08 的 q-715 报告发现全池 5192 个日线 CSV 里有 32 个不足 100 行；
其中 3 只（000004/000016/000048）有本地反证属真断档，其余 29 只疑似新股，
但本机没有上市日数据源，无法逐只判断。本脚本先把「台账长什么样、怎么校验」
定死，再给 32 只短历史输出 known/unknown 两态——**unknown 绝不判断档**
（既不说断档，也不说新股），等上市日补齐后再跑同一条命令即可闭环。

schema（与 `scripts/oos_validate.py` 的 `data/pit_universe.json` 消费契约一致）：
    顶层为扁平对象，键是 6 位代码；值是记录：
    {
      "600001": {
        "listing_date": "1998-01-22",      # YYYY-MM-DD；null = 明确未知（不是"没有"）
        "source": "sse_delist_list",       # 非空，写明出处
        "fetched_at": "2026-12-08T01:40:00+08:00",
        "delisting_date": "2009-12-29",    # 可选，给 oos_validate 用
        "st_ranges": [["2020-01-01", null]],  # 可选
        "st_current": false                # 可选
      },
      "_meta": {"coverage": {"note": "...", "as_of": "2026-12-08"}}  # 可选，校验器跳过
    }
覆盖范围：台账只对**出现过的 code** 负责；没出现的 code 一律 unknown，
不能用首根 K 线反推上市日（那正是 q-715 拒绝做的事）。

用法：
    python scripts/listing_date_ledger.py                          # 校验 data/pit_universe.json + 32 只短历史
    python scripts/listing_date_ledger.py --bootstrap-members      # 用 data/pit_finance/members.csv 引导（369 只退市股）
    python scripts/listing_date_ledger.py --ledger path.json --codes 688827,001381
    python scripts/listing_date_ledger.py --report reports/x.md --json-out reports/x.json

退出码：0=台账无缺陷；2=缺表/坏行/未来日期等台账缺陷（结果照出，但不算通过）；1=连行情都读不了。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = PROJECT_ROOT / "data" / "pit_universe.json"
DEFAULT_BOOTSTRAP_MEMBERS = PROJECT_ROOT / "data" / "pit_finance" / "members.csv"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "listing_date_ledger_2026-12-08.md"

BAR_SUBDIRS = ("00", "30", "60", "68")
SHORT_HISTORY_ROWS = 100      # 行数 < 此值算「短历史」（与 q-715 的 1-99 行桶同口径）
LISTING_GRACE_DAYS = 12       # 首根距上市日 ≤ 12 个自然日 → 允许上市首日/长假次日
MIN_LISTING_DATE = date(1990, 1, 1)
RX_CODE = re.compile(r"^\d{6}$")

STATE_KNOWN = "known"
STATE_UNKNOWN = "unknown"
BUCKET_NEW = "new_listing_partial"
BUCKET_GAP = "data_gap"
BUCKET_BAR_BEFORE = "bar_before_listing"


@dataclass(frozen=True)
class BarSpan:
    rows: int
    first: date | None
    last: date | None


@dataclass(frozen=True)
class LedgerRecord:
    code: str
    listing_date: date | None
    source: str
    fetched_at: str
    delisting_date: date | None = None
    errors: tuple[str, ...] = ()


@dataclass
class Ledger:
    path: Path | None
    exists: bool
    records: dict[str, LedgerRecord] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _parse_date(value: Any) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError("空值")
    text = value.strip().replace("/", "-")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:  # noqa: TRY003 - 统一成一条可读错误
        raise ValueError(f"不是 YYYY-MM-DD：{value!r}") from exc


def _parse_fetched_at(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("空值")
    text = value.strip()
    try:
        if "T" in text or " " in text:
            datetime.fromisoformat(text.replace("Z", "+00:00"))
        else:
            date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"不是 ISO 日期/时间：{value!r}") from exc
    return text


def build_record(
    code: str,
    row: dict[str, Any],
    *,
    as_of: date,
    fetched_at_default: str | None = None,
) -> LedgerRecord:
    """把一条原始记录规范成 LedgerRecord；所有缺陷进 errors，不抛异常。"""
    errs: list[str] = []
    listing: date | None = None

    if "listing_date" not in row:
        errs.append("缺 listing_date 字段")
    elif row.get("listing_date") in (None, ""):
        listing = None  # 显式 null：允许，表示「明确未知」
    else:
        try:
            listing = _parse_date(row.get("listing_date"))
        except ValueError as exc:
            errs.append(f"listing_date 坏值（{exc}）")

    source = str(row.get("source") or "").strip()
    if not source:
        errs.append("缺 source")

    raw_fetched = row.get("fetched_at") or fetched_at_default
    try:
        fetched_at = _parse_fetched_at(raw_fetched)
    except ValueError as exc:
        errs.append(f"fetched_at 坏值（{exc}）")
        fetched_at = str(raw_fetched or "").strip()

    delisting: date | None = None
    if row.get("delisting_date") not in (None, ""):
        try:
            delisting = _parse_date(row.get("delisting_date"))
            if listing is not None and delisting < listing:
                errs.append("delisting_date 早于 listing_date")
        except ValueError as exc:
            errs.append(f"delisting_date 坏值（{exc}）")

    if listing is not None:
        if listing > as_of:
            errs.append(f"未来日期（listing_date {listing} > as_of {as_of}）")
        if listing < MIN_LISTING_DATE:
            errs.append(f"listing_date 早于 {MIN_LISTING_DATE}")

    for item in row.get("st_ranges") or []:
        try:
            start, stop = item[0], item[1]
            _parse_date(start)
            if stop is not None:
                _parse_date(stop)
        except (TypeError, IndexError, ValueError):
            errs.append("st_ranges 坏值")

    return LedgerRecord(
        code=code,
        listing_date=listing,
        source=source,
        fetched_at=fetched_at,
        delisting_date=delisting,
        errors=tuple(errs),
    )


def load_json_ledger(path: Path, *, as_of: date) -> Ledger:
    if not path.exists():
        return Ledger(path=path, exists=False, issues=[f"缺表：{path} 不存在"])
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return Ledger(path=path, exists=True, issues=[f"坏文件：无法解析 JSON（{exc}）"])
    if not isinstance(blob, dict):
        return Ledger(path=path, exists=True, issues=["坏文件：顶层必须是对象（code → 记录）"])

    ledger = Ledger(path=path, exists=True)
    meta = blob.get("_meta")
    ledger.meta = meta if isinstance(meta, dict) else {}
    for key, row in blob.items():
        if key == "_meta":
            continue
        if not isinstance(row, dict):
            ledger.issues.append(f"坏行：{key} 的记录不是对象")
            continue
        if not RX_CODE.match(str(key)):
            ledger.issues.append(f"坏行：非法代码 {key!r}（须 6 位数字）")
            continue
        record = build_record(str(key), row, as_of=as_of)
        ledger.records[str(key)] = record
        ledger.issues.extend(f"坏行：{key} {msg}" for msg in record.errors)
    return ledger


def load_csv_ledger(
    path: Path, *, as_of: date, fetched_at_default: str | None = None
) -> Ledger:
    """把 members.csv 这类 (code, listing_date, delisting_date, source) 引导成台账。"""
    if not path.exists():
        return Ledger(path=path, exists=False, issues=[f"缺表：{path} 不存在"])
    fallback_fetched = fetched_at_default or datetime.fromtimestamp(
        path.stat().st_mtime
    ).astimezone().isoformat(timespec="seconds")
    ledger = Ledger(path=path, exists=True, meta={"format": "csv", "fetched_at_basis": "file_mtime"})
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "code" not in reader.fieldnames:
            return Ledger(path=path, exists=True, issues=["坏文件：CSV 缺 code 列"])
        for row in reader:
            code = str(row.get("code") or "").strip()
            if not RX_CODE.match(code):
                ledger.issues.append(f"坏行：非法代码 {code!r}")
                continue
            if code in ledger.records:
                ledger.issues.append(f"坏行：{code} 重复出现（保留首条）")
                continue
            record = build_record(
                code,
                {
                    "listing_date": row.get("listing_date"),
                    "source": row.get("source") or path.name,
                    "fetched_at": row.get("fetched_at") or fallback_fetched,
                    "delisting_date": row.get("delisting_date"),
                },
                as_of=as_of,
            )
            ledger.records[code] = record
            ledger.issues.extend(f"坏行：{code} {msg}" for msg in record.errors)
    return ledger


def load_ledger(path: Path, *, as_of: date) -> Ledger:
    if path.suffix.lower() == ".csv":
        return load_csv_ledger(path, as_of=as_of)
    return load_json_ledger(path, as_of=as_of)


def scan_bars(data_dir: Path, subdirs: Sequence[str] = BAR_SUBDIRS) -> dict[str, BarSpan]:
    """扫日线目录，返回每只票的有效行数与最早/最晚 bar。CSV 是「最新在前」。"""
    spans: dict[str, BarSpan] = {}
    for sub in subdirs:
        folder = data_dir / sub
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.csv")):
            code = path.stem
            rows = 0
            first: date | None = None
            last: date | None = None
            with path.open(encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    raw = (row.get("date") or "").strip()
                    if not raw:
                        continue
                    try:
                        day = _parse_date(raw)
                    except ValueError:
                        continue
                    rows += 1
                    first = day if first is None or day < first else first
                    last = day if last is None or day > last else last
            spans[code] = BarSpan(rows=rows, first=first, last=last)
    return spans


def classify(code: str, span: BarSpan | None, record: LedgerRecord | None) -> dict[str, Any]:
    """两态判定。unknown 时 bucket 恒为 None——不判断档。"""
    out: dict[str, Any] = {
        "code": code,
        "rows": span.rows if span else 0,
        "first_bar": span.first.isoformat() if span and span.first else None,
        "last_bar": span.last.isoformat() if span and span.last else None,
        "listing_date": record.listing_date.isoformat() if record and record.listing_date else None,
        "state": STATE_UNKNOWN,
        "bucket": None,
        "reason": "",
    }
    if span is None or span.first is None:
        out["reason"] = "无行情文件或文件无有效 bar，无从核对"
        return out
    if record is None:
        out["reason"] = "台账无记录（缺表或未覆盖）：不判断档，既不断档也不新股"
        return out
    if record.errors:
        out["reason"] = f"台账记录无效（{record.errors[0]}）：不判断档"
        return out
    if record.listing_date is None:
        out["reason"] = "listing_date 为空（明确未知）：不判断档"
        return out

    days = (span.first - record.listing_date).days
    out["state"] = STATE_KNOWN
    if days < 0:
        out["bucket"] = BUCKET_BAR_BEFORE
        out["reason"] = f"首根 {span.first} 早于上市日 {record.listing_date} {abs(days)} 天：行情或台账必有一错"
    elif days <= LISTING_GRACE_DAYS:
        out["bucket"] = BUCKET_NEW
        out["reason"] = f"首根距上市日 {days} 天（≤{LISTING_GRACE_DAYS}）：新股部分历史"
    else:
        out["bucket"] = BUCKET_GAP
        out["reason"] = (
            f"首根距上市日 {days} 天（>{LISTING_GRACE_DAYS}）：上市已久但行情只从 {span.first} 开始，判断档"
        )
    return out


def build_payload(
    ledger: Ledger,
    spans: dict[str, BarSpan],
    *,
    codes: Iterable[str] | None = None,
    short_limit: int = SHORT_HISTORY_ROWS,
    as_of: date | None = None,
) -> dict[str, Any]:
    if codes is None:
        short_codes = [c for c, s in spans.items() if s.rows < short_limit]
    else:
        short_codes = list(dict.fromkeys(str(c).strip() for c in codes if str(c).strip()))
    rows = [classify(code, spans.get(code), ledger.records.get(code)) for code in short_codes]
    known = sum(1 for r in rows if r["state"] == STATE_KNOWN)
    buckets = Counter(r["bucket"] for r in rows if r["bucket"])
    known_dates = [r.listing_date for r in ledger.records.values() if r.listing_date]
    sources = Counter(r.source or "（空）" for r in ledger.records.values())
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "as_of": (as_of or date.today()).isoformat(),
        "schema": {
            "file": "data/pit_universe.json",
            "shape": "扁平对象：6 位代码 → 记录",
            "fields": ["listing_date", "source", "fetched_at", "delisting_date?", "st_ranges?", "st_current?"],
            "missing_code_means": "unknown（绝不从首根 K 线反推上市日）",
            "coverage": "以出现过的 code 为准；_meta.coverage 仅注释",
        },
        "ledger": {
            "path": str(ledger.path) if ledger.path else None,
            "exists": ledger.exists,
            "records": len(ledger.records),
            "issues": list(ledger.issues),
            "meta": ledger.meta,
            "sources": dict(sources.most_common()),
            "listing_date_range": [min(known_dates).isoformat(), max(known_dates).isoformat()] if known_dates else None,
        },
        "bars": {
            "files": len(spans),
            "short_history_limit": short_limit,
            "short_history": len(short_codes),
        },
        "summary": {
            "known": known,
            "unknown": len(rows) - known,
            "buckets": dict(buckets),
        },
        "codes": rows,
    }


def exit_code(payload: dict[str, Any]) -> int:
    if not payload["bars"]["files"]:
        return 1
    if not payload["ledger"]["exists"] or payload["ledger"]["issues"]:
        return 2
    return 0


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    ledger = payload["ledger"]
    lines = [
        "# 上市日台账校验与短历史核验（2026-12-08）",
        "",
        f"**台账**：`{ledger['path']}`｜存在={ledger['exists']}｜记录 {ledger['records']} 只｜"
        f"缺陷 {len(ledger['issues'])} 条",
        f"**短历史**：{payload['bars']['short_history']} 只（不足 {payload['bars']['short_history_limit']} 行）｜"
        f"known {summary['known']}｜unknown {summary['unknown']}",
        "",
        "口径：只有台账给出上市日（known）才判档；unknown 一律不判断档，既不说断档也不说新股。",
        "",
        "| 代码 | 行数 | 首根 | 末根 | 上市日 | 状态 | 判定 | 理由 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["codes"]:
        lines.append(
            "| {code} | {rows} | {first_bar} | {last_bar} | {listing_date} | {state} | {bucket} | {reason} |".format(
                **{**row, "bucket": row["bucket"] or "—", "listing_date": row["listing_date"] or "—"}
            )
        )
    lines += ["", "## 台账缺陷", ""]
    if ledger["issues"]:
        lines += [f"- {msg}" for msg in ledger["issues"][:20]]
        if len(ledger["issues"]) > 20:
            lines.append(f"- ……共 {len(ledger['issues'])} 条")
    else:
        lines.append("- 无")
    if ledger["listing_date_range"]:
        lines += ["", f"上市日覆盖：{ledger['listing_date_range'][0]} ～ {ledger['listing_date_range'][1]}；"
                     f"来源分布 {ledger['sources']}"]
    lines += [
        "",
        "## 验收命令",
        "",
        "```bash",
        "python scripts/listing_date_ledger.py --bootstrap-members --report reports/listing_date_ledger_2026-12-08.md",
        "python -m pytest tests/test_listing_date_ledger.py -q",
        "```",
        "",
        "补数据来源：交易所退市清单（`data/pit_finance/members.csv`，369 条含上市日）、"
        "akshare `stock_individual_info_em`（当前网络不可达）、巨潮/交易所新股发行公告。",
    ]
    return "\n".join(lines) + "\n"


def print_payload(payload: dict[str, Any], limit: int = 40) -> None:
    print(f"台账: {payload['ledger']['path']} exists={payload['ledger']['exists']} "
          f"records={payload['ledger']['records']} issues={len(payload['ledger']['issues'])}")
    print(f"短历史: {payload['bars']['short_history']} 只 / 全池 {payload['bars']['files']} 文件；"
          f"known={payload['summary']['known']} unknown={payload['summary']['unknown']} "
          f"buckets={payload['summary']['buckets']}")
    for row in payload["codes"][:limit]:
        print(f"  {row['code']} rows={row['rows']:>3} first={row['first_bar']} "
              f"listing={row['listing_date'] or '—'} state={row['state']} "
              f"bucket={row['bucket'] or '—'} | {row['reason']}")
    if len(payload["codes"]) > limit:
        print(f"  ……共 {len(payload['codes'])} 只")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="上市日台账 schema 校验 + 短历史 known/unknown 核验")
    parser.add_argument("--ledger", default=None, help=f"台账路径（默认 {DEFAULT_LEDGER}）")
    parser.add_argument("--bootstrap-members", action="store_true",
                        help=f"改用 {DEFAULT_BOOTSTRAP_MEMBERS} 引导（仅退市股，含上市日）")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="日线目录（默认 data）")
    parser.add_argument("--codes", default=None, help="只核对这些代码（逗号分隔）；默认自动取短历史")
    parser.add_argument("--short-limit", type=int, default=SHORT_HISTORY_ROWS)
    parser.add_argument("--as-of", default=None, help="校验基准日（默认今天）")
    parser.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None,
                        help="写 Markdown 报告（不带路径则写默认位置）")
    parser.add_argument("--json", action="store_true", help="stdout 输出完整 JSON")
    parser.add_argument("--json-out", default=None, help="完整 JSON 落盘路径")
    args = parser.parse_args(argv)

    as_of = _parse_date(args.as_of) if args.as_of else date.today()
    ledger_path = Path(args.ledger) if args.ledger else (
        DEFAULT_BOOTSTRAP_MEMBERS if args.bootstrap_members else DEFAULT_LEDGER
    )
    if not ledger_path.is_absolute():
        ledger_path = PROJECT_ROOT / ledger_path
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    ledger = load_ledger(ledger_path, as_of=as_of)
    try:
        spans = scan_bars(data_dir)
    except OSError as exc:
        print(f"读行情失败：{exc}", file=sys.stderr)
        return 1

    codes = [c for c in args.codes.split(",") if c.strip()] if args.codes else None
    payload = build_payload(ledger, spans, codes=codes, short_limit=args.short_limit, as_of=as_of)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print_payload(payload)
    if args.json_out:
        out = Path(args.json_out)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.report:
        out = Path(args.report)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_markdown(payload), encoding="utf-8")

    rc = exit_code(payload)
    print(f"rc={rc}（0=台账无缺陷；2=缺表/坏行/未来日期；1=读不到行情）")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
