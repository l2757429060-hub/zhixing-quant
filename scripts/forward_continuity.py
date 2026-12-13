#!/usr/bin/env python3
"""scripts/forward_continuity.py — forward 台账「逐日连续性」核验（断更 ≥2 交易日报警）。

为什么要有这个脚本：22:35 的 ``check_forward_chain.py`` 只认「当日」——它解决的是
「昨晚那一步有没有真的跑、有没有拿补录冒充前瞻」。但「连着两天没落盘」跨日才看得见，
单日验收永远查不出来：每天都没有 END 行时，每天都只是 FAIL，没人会把它读成
「A 级证据链已经断了 3 个交易日」。GOAL §4 的 A 级证据是逐日累计的，一天缺口就是永久缺口。

三类坏日分别计数（外加一类单列，理由见下）：

    缺日   missing      当日台账里没有 trade_date=当日的任何记录
    空预测 empty        有记录，但 predictions 为空 / predictions_status≠ok（跑了等于没跑）
    补录   backfill     当日只有 backfill≠0 的记录（事后补录不算前瞻）

另单列 ``mislabelled``（标签异常）：backfill=0 但 ``predicted_at`` 晚于 trade_date。
这不是凑数——2026-12-04 那条就是这种：backfill 写着 0，落盘时间却是 12-05 21:53。
若按 backfill 标记粗算，这天会被当成有效日，A 级证据凭空多一天。所以「有效」的唯一口径
仍是 ``pipeline.forward_ledger.forward_eligible``，与 22:35 验收、统计口径同源。

断更判据：从台账首条记录（inception）起逐**交易日**判（周末/节假日不算断），
连续没有「有效」记录的交易日数 ≥ ``--min-gap``（默认 2）即报警，写两处：

* ``data/alerts/alerts_YYYYMM.log`` 追加一块（格式对齐 utils/anomaly_alerts 的既有块）
* ``reports/forward_continuity_2026.md`` 追加一行

同一段断更（签名 ``gap:<start>~<end>``）只写一次：脚本可以每 5 分钟跑，告警不能刷屏。

默认只读；``--write`` 才写盘。``--now/--start/--end`` 只为测试注入。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_continuity.py            # 只看
    .venv\\Scripts\\python.exe scripts\\forward_continuity.py --json     # 机器读
    .venv\\Scripts\\python.exe scripts\\forward_continuity.py --write    # 断更才写告警
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 有效口径唯一来源
from utils.trading_calendar import (  # noqa: E402
    CalendarCoverageError,
    is_trading_day,
    latest_completed_trading_day,
    shanghai_now,
)

LEDGER = "data/reports/forward_ledger/daily_snapshots.json"
ALERT_DIR = "data/alerts"
REPORT = "reports/forward_continuity_2026.md"
#: forward 快照 22:30 起跑，留 5 分钟后才算「这一天已经有过落盘机会」。
CHAIN_READY = time(22, 35)
MIN_GAP = 2

STATES = ("valid", "missing", "empty", "backfill", "mislabelled")
REPORT_HEADER = """# forward ledger 连续性核验

> 由 `scripts/forward_continuity.py` 自动追加：只有「断更 ≥2 交易日」的行会出现在这里，
> 没有行不代表健康，只代表没到断更阈值。逐日计数请直接跑脚本。

"""


def _usable_predictions(record: dict) -> bool:
    """这条记录里有没有真的选出票来（跑了但零预测 = 空预测）。"""
    preds = record.get("predictions")
    if isinstance(preds, list):
        return len(preds) > 0
    if not isinstance(preds, dict):
        return False
    status = record.get("predictions_status")
    if status is not None and str(status) != "ok":
        return False
    return any(preds.get(key) for key in ("consensus", "matched"))


def classify_day(records: list[dict]) -> str:
    """一天只能落一个标签；顺序即「最该先修的那件事」：缺 → 空 → 补录 → 标签异常 → 有效。

    一天里只要有一条 ``forward_eligible`` 记录就算有效（补录行并存不影响 A 级证据）。
    「空预测」排在「补录」前面：管线根本没出票比事后补写更严重，先修这个。
    """
    if not records:
        return "missing"
    if not any(_usable_predictions(r) for r in records):
        return "empty"
    if any(_safe_eligible(r) and _usable_predictions(r) for r in records):
        return "valid"
    if any(r.get("backfill", 0) != 0 for r in records):
        return "backfill"
    return "mislabelled"


def _safe_eligible(record: dict) -> bool:
    """口径函数抛错按「不是前瞻」处理：宁可低估证据，不能让核验崩。"""
    try:
        return bool(forward_eligible(record))
    except Exception:  # noqa: BLE001
        return False


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def iter_trading_days(start: date, end: date) -> list[date]:
    days: list[date] = []
    day = start
    while day <= end:
        if is_trading_day(day):
            days.append(day)
        day += timedelta(days=1)
    return days


def _group_by_day(records: list[dict]) -> tuple[dict[str, list[dict]], str | None]:
    by_day: dict[str, list[dict]] = {}
    inception: str | None = None
    for record in records:
        if not isinstance(record, dict):
            continue
        day = str(record.get("trade_date") or "")[:10]
        if not day:
            continue
        by_day.setdefault(day, []).append(record)
        if inception is None or day < inception:
            inception = day
    return by_day, inception


def scan(records: list[dict], start=None, end=None, *, min_gap: int = MIN_GAP) -> dict:
    """逐日核验并返回结构化结果；不写盘（写盘在 ``write_alerts``）。

    ``start`` 缺省取台账首条记录那天：**台账还没开张的日子不算缺日**，否则第一次跑
    就会拿「上线前十年」报警，告警立刻变成噪音。显式传 ``--start`` 则表示「我知道
    那时台账密钥已经在跑」。
    """
    records = [r for r in (records or []) if isinstance(r, dict)]
    by_day, inception = _group_by_day(records)
    if not by_day:
        return {"state": "NO_BASELINE", "rc": 2, "inception": None, "window": None,
                "counts": {s: 0 for s in STATES}, "days": [], "gaps": [],
                "reason": "台账里没有任何带 trade_date 的记录：没有基线，判不了「断没断」"}

    end_d = _as_date(end) if end is not None else latest_completed_trading_day(ready_at=CHAIN_READY)
    start_d = _as_date(start) if start is not None else date.fromisoformat(inception)
    if start_d > end_d:
        return {"state": "NO_WINDOW", "rc": 2, "inception": inception,
                "window": [start_d.isoformat(), end_d.isoformat()],
                "counts": {s: 0 for s in STATES}, "days": [], "gaps": [],
                "reason": f"窗口为空：起始 {start_d} 晚于结束 {end_d}"}

    days = []
    counts = {s: 0 for s in STATES}
    for day in iter_trading_days(start_d, end_d):
        iso = day.isoformat()
        rows = by_day.get(iso, [])
        state = classify_day(rows)
        counts[state] += 1
        days.append({"date": iso, "state": state, "records": len(rows),
                     "backfill": sum(1 for r in rows if r.get("backfill", 0) != 0),
                     # 标签异常的行数单列：一天里补录行与「白标签」行可能并存（12-04 就是）
                     "mislabelled": sum(1 for r in rows
                                       if r.get("backfill", 0) == 0 and not _safe_eligible(r))})

    gaps = []
    run: list[dict] = []
    for item in days:
        if item["state"] == "valid":
            if run:
                gaps.append(run)
                run = []
        else:
            run.append(item)
    if run:
        gaps.append(run)

    alerts = []
    for run in gaps:
        if len(run) >= max(1, int(min_gap)):
            alerts.append({
                "signature": f"gap:{run[0]['date']}~{run[-1]['date']}",
                "start": run[0]["date"], "end": run[-1]["date"], "trading_days": len(run),
                "states": {s: sum(1 for i in run if i["state"] == s) for s in STATES if s != "valid"},
                "detail": ", ".join(f"{i['date']} {i['state']}" for i in run),
            })

    return {"state": "ALERT" if alerts else "OK", "rc": 1 if alerts else 0,
            "inception": inception, "window": [start_d.isoformat(), end_d.isoformat()],
            "counts": counts, "days": days, "gaps": alerts,
            "longest_run": max((len(g) for g in gaps), default=0),
            "reason": (f"断更 {alerts[0]['trading_days']} 个交易日（{alerts[0]['start']}~{alerts[0]['end']}）"
                       if alerts else "窗口内没有 ≥2 交易日的连续断更")}


def _contains_signature(path: Path, signature: str) -> bool:
    try:
        return signature in path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def _alert_block(run: dict, result: dict, now: datetime) -> str:
    counts = result["counts"]
    parts = "｜".join(f"{label}={counts[key]}" for key, label in
                      (("missing", "缺日"), ("empty", "空预测"),
                       ("backfill", "补录"), ("mislabelled", "标签异常")))
    return (
        "\n" + "=" * 40 + "\n"
        f"{now.isoformat(timespec='seconds')} | forward 台账断更 {run['trading_days']} 个交易日\n"
        "## 🚨 forward ledger 断更\n"
        f"**区间**: {run['start']} ~ {run['end']}（{run['trading_days']} 个交易日）\n"
        f"**窗口逐日计数**: {parts}（窗口 {result['window'][0]}~{result['window'][1]}）\n"
        f"**明细**: {run['detail']}\n"
        "**判据**: A 级证据只认 forward_eligible 记录；连续 ≥2 交易日无有效落盘按 "
        "AUTONOMY §6 上报（forward ledger 断更超过 2 个交易日要叫醒用户）\n"
        f"**签名**: {run['signature']}\n"
    )


def _report_line(run: dict, result: dict, now: datetime) -> str:
    counts = result["counts"]
    return (f"- {now.isoformat(timespec='seconds')}｜断更 {run['trading_days']} 交易日"
            f"（{run['start']}~{run['end']}）｜缺日 {counts['missing']}｜空预测 {counts['empty']}"
            f"｜补录 {counts['backfill']}｜标签异常 {counts['mislabelled']}"
            f"｜明细：{run['detail']}｜sig={run['signature']}\n")


def write_alerts(result: dict, *, alerts_dir: Path, report_path: Path,
                 now: datetime) -> list[str]:
    """按签名去重写两处；返回本次真正写下的签名（幂等，可反复跑）。"""
    written: list[str] = []
    if result.get("state") != "ALERT":
        return written
    alerts_dir.mkdir(parents=True, exist_ok=True)
    alert_file = alerts_dir / f"alerts_{now.strftime('%Y%m')}.log"
    if not report_path.exists():
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(REPORT_HEADER, encoding="utf-8")

    for run in result["gaps"]:
        signature = run["signature"]
        if not _contains_signature(alert_file, signature):
            with alert_file.open("a", encoding="utf-8") as fh:
                fh.write(_alert_block(run, result, now))
            written.append(signature)
        if not _contains_signature(report_path, signature):
            with report_path.open("a", encoding="utf-8") as fh:
                fh.write(_report_line(run, result, now))
    return written


def render(result: dict) -> str:
    if result["state"] in ("NO_BASELINE", "NO_WINDOW"):
        return f"{result['state']}：{result['reason']}"
    counts = result["counts"]
    lines = [
        f"{result['state']} 窗口 {result['window'][0]}~{result['window'][1]}"
        f"（inception={result['inception']}）：{result['reason']}",
        f"  逐日：有效={counts['valid']}｜缺日={counts['missing']}｜空预测={counts['empty']}"
        f"｜补录={counts['backfill']}｜标签异常={counts['mislabelled']}"
        f"｜最长连续断更={result['longest_run']} 交易日",
    ]
    for run in result["gaps"]:
        lines.append(f"  断更 {run['trading_days']} 交易日：{run['detail']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward 台账逐日连续性核验（默认只读）")
    ap.add_argument("--ledger", default=LEDGER, help="forward 台账（只读）")
    ap.add_argument("--start", default=None, help="窗口起点 YYYY-MM-DD（默认台账首条记录）")
    ap.add_argument("--end", default=None, help="窗口终点 YYYY-MM-DD（默认最近已完成的交易日 22:35 起算）")
    ap.add_argument("--min-gap", type=int, default=MIN_GAP, help="连续断更多少交易日算告警（默认 2）")
    ap.add_argument("--write", action="store_true",
                    help=f"断更时写 {ALERT_DIR}/alerts_YYYYMM.log 与 {REPORT}（按签名去重）")
    ap.add_argument("--alerts-dir", default=ALERT_DIR, help="告警目录（相对仓库根）")
    ap.add_argument("--report", default=REPORT, help="报告文件（相对仓库根）")
    ap.add_argument("--now", default=None, help="注入当前时间（测试用，ISO 格式）")
    ap.add_argument("--json", action="store_true", help="输出结构化结果")
    args = ap.parse_args(argv)

    ledger_path = ROOT / args.ledger
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
    except OSError as exc:
        print(f"NO_LEDGER：读不到 {args.ledger}（{exc}）：没有台账就判不了连续性", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"CORRUPT：{args.ledger} 不是合法 JSON（{exc}）：先跑 forward_ledger.migrate", file=sys.stderr)
        return 2
    records = data.get("records") if isinstance(data, dict) else None

    now = datetime.fromisoformat(args.now) if args.now else shanghai_now()
    try:
        result = scan(records or [], start=args.start, end=args.end, min_gap=args.min_gap)
    except CalendarCoverageError as exc:
        print(f"NO_CALENDAR：{exc}", file=sys.stderr)
        return 2

    if args.write and result.get("state") == "ALERT":
        written = write_alerts(result, alerts_dir=ROOT / args.alerts_dir,
                               report_path=ROOT / args.report, now=now)
        result["written"] = written

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(render(result))
        if args.write:
            print(f"  写盘：{len(result.get('written') or [])} 段新告警"
                  f"（已写过的不重复写）")
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
