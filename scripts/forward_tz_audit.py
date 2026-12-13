#!/usr/bin/env python3
"""scripts/forward_tz_audit.py —— forward 台账时区陷阱审计（q-656，只读）

问题：`data/reports/forward_ledger/daily_snapshots.json` 里每条记录都有
`trade_date`（上海口径的交易日）与 `predicted_at` / `captured_at`（写入时刻）。
写入时刻的字符串如果没带 offset，或者带了非 +08:00 的 offset，**换算到上海本地
日期后可能已经不是那个 trade_date 了**（例：`2026-12-04T23:30:00Z` = 上海
12-05 07:30）。这种记录按 `trade_date` 归日、按 `predicted_at` 排序，两边会打架。

本脚本只回答一件事：**逐条列出换算后与 trade_date 不一致的记录**，并给出
「无法判定」的那两类（无时区、解析不了）。不写盘、不改台账、不改
`forward_eligible` 口径。

字段判定分桶：

     ok            能解析且带 offset，换算上海后日期 == trade_date
     tz_cross      带非 +08:00 offset，换算上海后日期 != trade_date（真·时区跨日）
     late_write    带 +08:00 offset，但换算后的上海日期 != trade_date——**不是时区问题**，
                  是写入时刻本来就晚了（隔日补跑/补录，2026-12-04 那两条就是 12-05 才写）；
                  这一类再按 backfill 分流：
                    late_write（backfill=1）  合法补录，只列 warn，不升级
                    late_write_unlabeled      backfill=0/缺省——隔日补跑被标成真实记录，error
     naive         能解析但 tzinfo 为空——不知道是 UTC 还是 +08，**不能默认当 +08**
     invalid       字符串解析不了
     missing       字段为空/null（无法核对，单列出来，不计入不一致）

退出码::

    0  OK          无 tz_cross / late_write / naive / invalid，且 trade_date 全部可解析
    1  MISMATCH    有上述任一类（missing 单独列出，不单独触发 1）
    2  CANNOT_RUN  文件不存在 / 读不懂 / 结构不对

用法::

    python scripts/forward_tz_audit.py            # 人读
    python scripts/forward_tz_audit.py --json     # 机器读
    python scripts/forward_tz_audit.py --path <临时夹具> --json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.trading_calendar import SHANGHAI  # noqa: E402  — 上海口径的唯一来源

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
FIELDS = ("predicted_at", "captured_at")
BAD = ("tz_cross", "late_write_unlabeled", "naive", "invalid")


def parse_ts(raw: Any) -> datetime:
    """把台账里的时间字符串解析成 datetime；解析不了抛 ValueError（不做任何猜测）。"""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"不是非空字符串：{raw!r}")
    text = raw.strip()
    # Python 3.11+ 接受 "Z"；老的 fromisoformat 不认，兜一层，避免把合法 UTC 判成 invalid
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"解析失败：{raw!r}（{exc}）") from exc


def classify(field: str, raw: Any, trade_date: date) -> dict:
    """判一条记录的单个时间字段。返回 {field, code, raw, shanghai_date, offset, detail}。"""
    base = {"field": field, "raw": raw, "shanghai_date": None, "offset": None}
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {**base, "code": "missing", "detail": "字段为空，无法核对"}
    try:
        ts = parse_ts(raw)
    except ValueError as exc:
        return {**base, "code": "invalid", "detail": str(exc)}
    if ts.tzinfo is None:
        # 这里绝不能 astimezone：naive 的 datetime 会被当成“本机时区”，结果看似成功
        return {**base, "code": "naive",
                "detail": f"无 offset（{raw}），UTC/+08 都有可能，不默认按 +08 处理"}
    local = ts.astimezone(SHANGHAI)
    offset = ts.strftime("%z")
    if local.date() != trade_date:
        days = (local.date() - trade_date).days
        if offset == "+0800":
            return {**base, "code": "late_write", "shanghai_date": local.date().isoformat(),
                    "offset": offset,
                    "detail": f"写入时刻已是上海 {local.date()}（trade_date {days:+d} 天）——隔日补跑/补录，不是时区问题"}
        return {**base, "code": "tz_cross", "shanghai_date": local.date().isoformat(),
                "offset": offset,
                "detail": f"offset={offset} 换算上海后是 {local.date()}（{days:+d} 天），不是 trade_date"}
    return {**base, "code": "ok", "shanghai_date": local.date().isoformat(), "offset": offset,
            "detail": ("offset 不是 +08:00，但同一天" if offset != "+0800" else "")}


def audit_records(records: list[dict]) -> dict:
    """逐条核对；返回 {rc, rows, counts, by_code}。rows 只保留有问题的记录 + 全量计数。"""
    rows: list[dict] = []
    warnings: list[dict] = []
    counts = {k: 0 for k in ("records", "ok", "tz_cross", "late_write",
                             "late_write_unlabeled", "naive", "invalid",
                             "missing", "bad_trade_date")}
    for idx, rec in enumerate(records):
        rec = rec if isinstance(rec, dict) else {}
        raw_td = rec.get("trade_date")
        try:
            td = date.fromisoformat(str(raw_td).strip())
        except ValueError:
            counts["records"] += 1
            counts["bad_trade_date"] += 1
            rows.append({"index": idx, "trade_date": raw_td, "field": "trade_date",
                         "code": "bad_trade_date",
                         "detail": f"trade_date 不是合法 YYYY-MM-DD：{raw_td!r}"})
            continue
        counts["records"] += 1
        issue_fields: list[dict] = []
        for field in FIELDS:
            check = classify(field, rec.get(field), td)
            # 隔日写入再按 backfill 分流：只有明确标了补录（backfill==1）才只算 warn
            if check["code"] == "late_write" and rec.get("backfill") != 1:
                check["code"] = "late_write_unlabeled"
                check["detail"] += f"；且 backfill={rec.get('backfill')!r}，不是补录记录"
            counts[check["code"]] += 1
            if check["code"] in BAD:
                issue_fields.append(check)
            elif check["code"] == "late_write":
                warnings.append({"index": idx, "trade_date": td.isoformat(),
                                 "backfill": rec.get("backfill"), **check})
        if issue_fields:
            rows.append({"index": idx, "trade_date": td.isoformat(),
                         "backfill": rec.get("backfill"), "issues": issue_fields})
    # 一条记录可能同时有两处坏字段，rows 按「记录」聚合；rc 只看有没有 error 类
    rc = 1 if any(counts[c] for c in BAD) or counts["bad_trade_date"] else 0
    return {"rc": rc, "counts": counts, "rows": rows, "warnings": warnings}


def render(result: dict, path: Path) -> str:
    c = result["counts"]
    lines = [
        f"台账：{path}",
        f"记录 {c['records']} 条｜predicted_at/captured_at 共 {c['records'] * len(FIELDS)} 个字段："
        f"ok={c['ok']} tz_cross={c['tz_cross']} late_write={c['late_write']} "
        f"late_write_unlabeled={c['late_write_unlabeled']} "
        f"naive={c['naive']} invalid={c['invalid']} missing={c['missing']}",
        f"trade_date 非法：{c['bad_trade_date']}",
    ]
    if result["warnings"]:
        lines.append("")
        lines.append("隔日写入但已标 backfill（合法补录，仅提示）：")
        for w in result["warnings"]:
            lines.append(f"  - record#{w['index']} trade_date={w['trade_date']} "
                         f"backfill={w['backfill']} {w['field']}＝{w['raw']}")
    if not result["rows"]:
        lines.append("")
        lines.append("结论：PASS——没有换算后与 trade_date 不一致/无法判定的时间字段")
        return "\n".join(lines)
    lines.append("")
    lines.append("error 明细（tz_cross / late_write_unlabeled / naive / invalid）：")
    for row in result["rows"]:
        if row.get("field") == "trade_date":
            lines.append(f"  - record#{row['index']} {row['code']}：{row['detail']}")
            continue
        for issue in row["issues"]:
            lines.append(f"  - record#{row['index']} trade_date={row['trade_date']} "
                         f"backfill={row['backfill']} {issue['field']}："
                         f"{issue['code']}｜{issue['detail']}")
    lines.append("")
    lines.append("结论：FAIL——按 tz_cross / late_write_unlabeled / naive / invalid 分桶逐条处理："
                 "tz_cross 是 offset 口径，late_write_unlabeled 是隔日补跑被标成真实记录，"
                 "naive 是缺 offset")
    return "\n".join(lines)


def load_records(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("顶层不是对象")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("records 不是数组")
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward 台账时区陷阱审计（只读）")
    ap.add_argument("--path", default=str(DEFAULT_LEDGER), help="台账路径（默认 daily_snapshots.json）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args(argv)
    path = Path(args.path)
    if not path.is_file():
        print(f"CANNOT_RUN 台账不存在：{path}")
        return 2
    try:
        records = load_records(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"CANNOT_RUN 台账读不懂：{type(exc).__name__}: {exc}")
        return 2
    result = audit_records(records)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result, path))
    return result["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
