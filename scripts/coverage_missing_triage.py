#!/usr/bin/env python
"""scripts/coverage_missing_triage.py — 覆盖率缺失分流（只读，q-700 / b-563）

一条命令回答：``daily_coverage_gate`` 报的那批缺失，哪些是**真缺**（数据源/整池没更新），
哪些是**停牌/退市**（不该算进覆盖率分母），每一只的本地证据是什么。

    python scripts/coverage_missing_triage.py --date 2026-12-07
    python scripts/coverage_missing_triage.py --date 2026-12-04 --json
    python scripts/coverage_missing_triage.py --codes 000004,000016,688496 --json

输入即 ``daily_coverage_gate.coverage_report()`` 的 ``missing`` 清单（同一份口径，不另算一套）。
对每一只缺失只取本地证据：最后 5 行（date/close/volume/amount）、``data/stock_names.json``
是否有名、尾部连续零成交量天数、尾部连续同价天数。**不联网、不改任何数据文件。**

分类（只依据本地可复现证据，外部公告需人工/另一路确认）：

* ``never_had_bar``   —— 文件缺失 / 不可解析 / 零行：从来没有可用 bar；
* ``stale_suspended`` —— 停牌/退市嫌疑（任一命中）：
  - 尾部连续零成交量 ≥ 1 行（停牌最硬的本地证据）；
  - 名称缺失且最新收盘 ≤ 1.5（摘牌/退市整理特征）；
  - 名称含 ``ST`` 且最新收盘 ≤ 1.5（*ST 低价退市风险）；
  - 尾部连续同价 ≥ 3 行（无波动、停牌特征）；
* ``stale_unknown``   —— 只是停更，本地没有停牌/退市证据（真缺，需外部源确认）；
  其中**整池同一天一起停更**（缺失清单里同一 ``latest`` 占比 ≥ 50%）单独标
  ``pool_wide_stale``：这是数据源/更新链的问题，不是单只停牌，**不能进白名单**。

白名单建议（只出建议，不改 90% 阈值、不改 gate 代码）：见报告末节。

退出码：0 正常出报告｜2 输入/数据错误（日期非法、data 目录无 CSV、代码清单为空）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_NAMES = ROOT / "data" / "stock_names.json"
DEFAULT_READ_LINES = 300
TAIL_ROWS = 5

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
POOL_WIDE_SHARE = 0.50
MIN_POOL_WIDE = 10  # 少于一打的缺失清单不判「整池停更」，避免 --codes 小样本误标
LOW_PRICE_CUTOFF = 1.50
FLAT_CLOSE_STREAK = 3

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------- 基础读取

def parse_date(value: str | None) -> date | None:
    if value is None:
        return None
    try:
        return datetime.fromisoformat(str(value).strip()[:10]).date()
    except (TypeError, ValueError):
        return None


def _num(text: Any) -> float | None:
    value = str(text).strip()
    if not value:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_names(path: Path | str) -> dict[str, str]:
    """stock_names.json（code -> 名称）。不存在/坏文件按空表处理，不阻断分流。"""
    file = Path(path)
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if str(v).strip()}


def resolve_csv(data_dir: Path | str, code: str) -> Path:
    """与 gate 同一布局：data/<两位前缀>/<代码>.csv。"""
    code = str(code).strip()
    return Path(data_dir) / code[:2] / f"{code}.csv"


def read_bars(path: Path, limit: int = DEFAULT_READ_LINES) -> dict[str, Any]:
    """读一只股票最近 ``limit`` 行。返回 {rows, error, total_read}。

    rows 已按 date 倒序（最新在前）；若文件是升序（最旧在前），本函数会整份重读，
    避免把 2020 年的行当成"尾部"。
    """
    info: dict[str, Any] = {"rows": [], "error": "", "total_read": 0}
    try:
        handle = open(path, "r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        info["error"] = f"open_error:{type(exc).__name__}"
        return info
    with handle:
        reader = csv.reader(handle)
        try:
            header = [str(c).strip().lower() for c in next(reader)]
        except StopIteration:
            info["error"] = "empty_file"
            return info
        columns = {name: index for index, name in enumerate(header)}
        absent = [name for name in REQUIRED_COLUMNS if name not in columns]
        if absent:
            info["error"] = "header_missing:" + ",".join(absent)
            return info

        rows: list[dict[str, Any]] = []
        ascending = False
        for line_no, row in enumerate(reader):
            if not row or not str(row[0]).strip():
                continue
            day = parse_date(str(row[0]))
            if day is None:
                info["error"] = "bad_date_row"
                return info
            rows.append(
                {
                    "date": day.isoformat(),
                    "close": str(row[columns["close"]]).strip(),
                    "volume": str(row[columns["volume"]]).strip(),
                    "amount": str(row[columns["amount"]]).strip() if "amount" in columns and len(row) > columns["amount"] else "",
                }
            )
            if len(rows) == 2 and rows[1]["date"] > rows[0]["date"]:
                ascending = True
            if ascending:
                continue  # 升序文件：读完整份再排序
            if len(rows) >= limit:
                break

        info["total_read"] = len(rows)
        if not rows:
            info["error"] = "no_rows"
            return info
        rows.sort(key=lambda item: item["date"], reverse=True)
        info["rows"] = rows[:limit]
        return info


# --------------------------------------------------------------------------- 证据

def tail_streaks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """尾部连续零量 / 连续同价天数（按 date 倒序的 rows）。"""
    zero_volume_tail = 0
    for item in rows:
        volume = _num(item["volume"])
        if volume is None or volume != 0:
            break
        zero_volume_tail += 1

    flat_close_tail = 1 if rows else 0
    for previous, current in zip(rows, rows[1:]):
        if str(previous["close"]).strip() == str(current["close"]).strip():
            flat_close_tail += 1
        else:
            break

    return {
        "zero_volume_tail": zero_volume_tail,
        "flat_close_tail": flat_close_tail,
        "zero_volume_rows": sum(1 for item in rows if _num(item["volume"]) == 0),
    }


def stock_evidence(
    data_dir: Path | str,
    code: str,
    target: date,
    names: dict[str, str],
    *,
    limit: int = DEFAULT_READ_LINES,
) -> dict[str, Any]:
    """单只股票的本地证据（只读）。"""
    path = resolve_csv(data_dir, code)
    info = read_bars(path, limit) if path.exists() else {"rows": [], "error": "no_file", "total_read": 0}
    rows = info["rows"]
    streaks = tail_streaks(rows)
    name = names.get(str(code).strip()) or ""
    latest = rows[0]["date"] if rows else ""
    last_day = parse_date(latest) if latest else None
    last_close = _num(rows[0]["close"]) if rows else None
    age_days = (target - last_day).days if last_day else None

    evidence: dict[str, Any] = {
        "code": str(code).strip(),
        "path": str(path),
        "exists": path.exists(),
        "name": name,
        "name_known": bool(name),
        "latest": latest,
        "age_days": age_days,
        "last_close": last_close,
        "error": info["error"],
        "rows_read": info["total_read"],
        "tail": [
            {
                "date": item["date"],
                "close": item["close"],
                "volume": item["volume"],
                "amount": item["amount"],
            }
            for item in rows[:TAIL_ROWS]
        ],
        **streaks,
    }
    evidence.update(classify(evidence))
    return evidence


def classify(evidence: dict[str, Any], *, pool_wide: bool = False) -> dict[str, str]:
    """把单只证据归入三类。纯函数，便于单测把 pool_wide 单独打开/关闭。"""
    if not evidence["exists"]:
        return {"classification": "never_had_bar", "reason": "no_file"}
    if evidence["error"]:
        return {"classification": "never_had_bar", "reason": "unreadable:" + evidence["error"]}
    if not evidence["tail"]:
        return {"classification": "never_had_bar", "reason": "no_rows"}
    if evidence["age_days"] is not None and evidence["age_days"] <= 0:
        # 最新 bar 已在目标日之后：只是目标日单日缺（回补/补跑场景），不是停牌
        return {"classification": "stale_unknown", "reason": "single_day_gap"}
    if pool_wide:
        return {"classification": "stale_unknown", "reason": "pool_wide_stale"}
    if evidence["zero_volume_tail"] >= 1:
        return {"classification": "stale_suspended", "reason": "zero_volume_tail"}
    name = evidence["name"]
    last_close = evidence["last_close"]
    if last_close is not None and last_close <= LOW_PRICE_CUTOFF:
        if "ST" in name.upper():
            return {"classification": "stale_suspended", "reason": "st_name_low_price"}
        if not evidence["name_known"]:
            return {"classification": "stale_suspended", "reason": "delisted_low_price"}
    if evidence["flat_close_tail"] >= FLAT_CLOSE_STREAK:
        return {"classification": "stale_suspended", "reason": "flat_close_tail"}
    return {"classification": "stale_unknown", "reason": "stale_no_local_signal"}


# --------------------------------------------------------------------------- 分流

def pool_wide_latest(missing: list[dict[str, Any]]) -> tuple[str, float]:
    """缺失清单里占比最高的 latest；≥50% 才认「整池停更」。"""
    if not missing or len(missing) < MIN_POOL_WIDE:
        return "", 0.0
    counter = Counter(str(item.get("latest") or "?") for item in missing)
    latest, count = counter.most_common(1)[0]
    share = count / len(missing)
    return (latest, share) if share >= POOL_WIDE_SHARE else ("", 0.0)


def triage(
    missing: list[dict[str, Any]],
    data_dir: Path | str = DEFAULT_DATA_DIR,
    names: dict[str, str] | None = None,
    *,
    target: date | None = None,
    limit: int = DEFAULT_READ_LINES,
) -> dict[str, Any]:
    """对门禁缺失清单逐只取本地证据并分类。只读，不改文件。"""
    name_map = names if names is not None else load_names(DEFAULT_NAMES)
    day = target or date.today()
    pool_latest, pool_share = pool_wide_latest(missing)

    stocks: list[dict[str, Any]] = []
    for item in missing:
        code = str(item.get("code") or "").strip()
        if not code:
            continue
        evidence = stock_evidence(data_dir, code, day, name_map, limit=limit)
        if pool_latest and evidence["latest"] == pool_latest:
            evidence.update(classify(evidence, pool_wide=True))
        evidence["gate_status"] = item.get("status", "")
        evidence["gate_reason"] = item.get("reason", "")
        stocks.append(evidence)

    summary = Counter(item["classification"] for item in stocks)
    reasons = Counter(item["reason"] for item in stocks)
    return {
        "date": day.isoformat(),
        "missing_count": len(stocks),
        "summary": {key: summary.get(key, 0) for key in ("stale_unknown", "stale_suspended", "never_had_bar")},
        "reason_counts": dict(reasons.most_common()),
        "pool_wide_latest": pool_latest,
        "pool_wide_share": round(pool_share, 6),
        "stocks": stocks,
    }


def whitelist_advice(result: dict[str, Any], *, total_universe: int | None = None, with_bar: int | None = None) -> dict[str, Any]:
    """白名单建议：只覆盖停牌/退市，整池停更不许进。"""
    confirmed = [item for item in result["stocks"] if item["classification"] == "stale_suspended"]
    pool_wide = [item for item in result["stocks"] if item["reason"] == "pool_wide_stale"]
    unknown_named = [
        item
        for item in result["stocks"]
        if item["classification"] == "stale_unknown" and item["reason"] != "pool_wide_stale"
    ]
    advice: dict[str, Any] = {
        "needed": bool(confirmed),
        "candidate_codes": [item["code"] for item in confirmed],
        "candidate_rows": [
            {
                "code": item["code"],
                "name": item["name"],
                "reason": item["reason"],
                "latest": item["latest"],
                "age_days": item["age_days"],
            }
            for item in confirmed
        ],
        "must_not_whitelist": {"count": len(pool_wide), "reason": "pool_wide_stale 是数据源/更新链缺日，不是单只停牌"},
        "needs_external_confirmation": [item["code"] for item in unknown_named],
        "threshold_unchanged": 0.90,
        "gate_code_unchanged": True,
        "gate_impact": "白名单只清噪，不改判定：它把确认停牌/退市的代码从分母剔除并单列，不能把整池缺日抬过 90%",
    }
    if total_universe and confirmed:
        reduced = total_universe - len(confirmed)
        if with_bar is not None and reduced > 0:
            advice["gate_impact_numbers"] = {
                "total_before": total_universe,
                "total_after": reduced,
                "with_bar": with_bar,
                "ratio_before": round(with_bar / total_universe, 6),
                "ratio_after": round(with_bar / reduced, 6),
            }
    return advice


# --------------------------------------------------------------------------- 渲染

def render_text(result: dict[str, Any], advice: dict[str, Any], *, missing: int = TAIL_ROWS) -> str:
    summary = result["summary"]
    lines = [
        f"日期 {result['date']}｜缺失 {result['missing_count']} 只 → "
        f"stale_unknown={summary['stale_unknown']} "
        f"stale_suspended={summary['stale_suspended']} "
        f"never_had_bar={summary['never_had_bar']}",
    ]
    if result["pool_wide_latest"]:
        lines.append(
            f"整池停更：latest={result['pool_wide_latest']} 占缺失 {result['pool_wide_share'] * 100:.1f}%"
            f"（数据源缺日，不进停牌白名单）"
        )
    lines.append("分类依据：尾部零量≥1｜名称缺失/ST 且收盘≤1.5｜尾部连续同价≥3；其余记真缺待外部确认")
    lines.append("")
    lines.append(f"逐只证据（尾部 {TAIL_ROWS} 行；共 {min(missing, len(result['stocks']))} 只）：")
    for item in result["stocks"][:missing]:
        lines.append(
            f"  {item['code']} {item['name'] or '(无名)'}  latest={item['latest'] or '?'} "
            f"age={item['age_days']}d  {item['classification']}/{item['reason']}"
        )
        for bar in item["tail"]:
            lines.append(
                f"      {bar['date']} close={bar['close']} volume={bar['volume']} amount={bar['amount']}"
            )
        lines.append(
            f"      连续零量={item['zero_volume_tail']} 连续同价={item['flat_close_tail']} "
            f"名称={'有' if item['name_known'] else '缺'} 读行={item['rows_read']}"
        )
    lines.append("")
    lines.append("白名单建议：" + ("需要（窄口径，仅停牌/退市）" if advice["needed"] else "暂不需要"))
    if advice["candidate_codes"]:
        lines.append("  候选：" + "、".join(advice["candidate_codes"]))
    if advice["needs_external_confirmation"]:
        lines.append("  待外部确认（本地无停牌证据，不得直接入白名单）：" + "、".join(advice["needs_external_confirmation"]))
    lines.append(
        f"  不许入白名单：整池停更 {advice['must_not_whitelist']['count']} 只（"
        + advice["must_not_whitelist"]["reason"] + "）"
    )
    lines.append(f"  90% 阈值与 gate 代码均不动（threshold={advice['threshold_unchanged']}）")
    if "gate_impact_numbers" in advice:
        numbers = advice["gate_impact_numbers"]
        lines.append(
            f"  分母影响：{numbers['total_before']}→{numbers['total_after']}，"
            f"覆盖率 {numbers['ratio_before'] * 100:.2f}%→{numbers['ratio_after'] * 100:.2f}%（仍不改变判定）"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="覆盖率缺失分流（只读）")
    parser.add_argument("--date", default=None, help="目标交易日 YYYY-MM-DD（默认取周一日/最近交易日）")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--names", default=str(DEFAULT_NAMES))
    parser.add_argument("--codes", default="", help="逗号分隔代码；不给则复用 daily_coverage_gate 的缺失清单")
    parser.add_argument("--read-lines", type=int, default=DEFAULT_READ_LINES, help="每只最多读多少行，默认 300")
    parser.add_argument("--missing", type=int, default=TAIL_ROWS, help="证据表打印只数；-1=全部，默认 5")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--json-out", default="", help="可选：把 JSON 写到该路径（唯一写操作）")
    args = parser.parse_args(argv)

    if args.read_lines <= 0:
        print("ERROR bad_read_lines: 必须 > 0")
        return 2

    names = load_names(args.names)
    data_dir = Path(args.data_dir)

    if args.codes.strip():
        codes = [item.strip() for item in args.codes.split(",") if item.strip()]
        if not codes:
            print("ERROR empty_codes")
            return 2
        target = parse_date(args.date) if args.date else date.today()
        if target is None:
            print(f"ERROR bad_date: {args.date!r} 不是 YYYY-MM-DD")
            return 2
        result = triage([{"code": code} for code in codes], data_dir, names, target=target, limit=args.read_lines)
        advice = whitelist_advice(result)
        total_universe = with_bar = None
    else:
        try:
            from scripts.daily_coverage_gate import coverage_report, parse_date as gate_parse_date
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR import_gate: {type(exc).__name__}: {exc}")
            return 2
        target = gate_parse_date(args.date) if args.date else None
        if args.date and target is None:
            print(f"ERROR bad_date: {args.date!r} 不是 YYYY-MM-DD")
            return 2
        report = coverage_report(data_dir, target)
        if report["error"]:
            print(f"ERROR gate: {report['error']}")
            return 2
        result = triage(report["missing"], data_dir, names, target=parse_date(report["date"]), limit=args.read_lines)
        advice = whitelist_advice(
            result,
            total_universe=report["total"],
            with_bar=report["with_bar"],
        )
        total_universe = report["total"]
        with_bar = report["with_bar"]

    payload = {
        **result,
        "universe": {"total": total_universe, "with_bar": with_bar},
        "whitelist": advice,
    }

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    else:
        limit = len(result["stocks"]) if args.missing is not None and args.missing < 0 else args.missing
        print(render_text(result, advice, missing=limit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
