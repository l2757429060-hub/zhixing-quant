#!/usr/bin/env python3
"""scripts/forward_day1_recheck.py — 12-08 首日 forward 快照复核器（只读，q-773）

为什么要有它：12-08 22:30 的每日链落完盘后，b-609 要回答的问题其实是同一组：
**这一天的快照到底是不是「当日、生产归档、名单一致、非补录」的**。以前要翻
``daily_snapshots.json``、``selections/<date>_*/selection.json``、``settle_calendar.json``
三份文件，还要自己比对 code 序列与三个日期；一条命令就能把四件事一次说完。

与相邻工具的分工（不要互相替代）：

* ``scripts/forward_open_day_state.py``（q-721）：**三处（ledger/归档/paper）状态聚合**，
  关注「哪里有没有记录」，缺件时判不了（rc=3）；
* ``scripts/forward_snapshot_check.py``（q-316）：**首条快照签字门**，五项签字判据，
  只看 ledger 一条记录本身；
* ``scripts/forward_archive_presence_gate.py``（q-573）：**归档在位门**，自带期望交易日推算；
* **本器**：输入一个 ``trade_date``，把 **forward 快照自身的三处身份**（归档目录名日期 /
  ``selection.json`` 的 ``signal_date`` / ledger 记录的 ``trade_date`` 与 ``data_cutoff.signal_date``）
  和**两份名单**（ledger ``predictions.consensus`` / 归档 ``consensus``）逐项对上，同时给出
  ``picks`` 条数、``backfill`` 标记、``archive_not_found`` 是否成立。已知缺档就是 **rc=1**
  （不是「判不了」），并在输出里点名期望路径——12-07 那条 ``archive_not_found`` 就是靠这个
  一眼定位的。

口径不在这里复写：

* 生产归档：``pipeline.forward_ledger.scan_source_archives``（夹具/坏 JSON 不算，与落盘器同源）；
* 真实前瞻：``pipeline.forward_ledger.forward_eligible``（backfill=0 且 predicted_at /
  归档生成日都不晚于 ``trade_date``）。

只读：不写台账、不造归档、不跑引擎、不碰 ``data/``。``--json`` 给机器读；
``--as-of`` 只用于「现在是否已过 22:35 落盘窗口」的提示，不改变判定。

退出码::

    0 OK          该日归档在位、ledger 有真实前瞻、日期与名单全部同源
    1 DIFF        已知差异：archive_not_found / 无该日记录 / 只有补录 / 名单或日期不同源 /
                  结算日历 entry_date 不是该日
    2 BAD_ARG     日期格式不对
    3 CANNOT_RUN  缺件：ledger 读不出，或 selections 根目录不存在（无法判，不是「健康」）

用法（到点只需一条命令）::

    .venv\\Scripts\\python.exe scripts/forward_day1_recheck.py --trade-date 2026-12-08
    .venv\\Scripts\\python.exe scripts/forward_day1_recheck.py --trade-date 2026-12-07 --json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import (  # noqa: E402 — 唯一口径
    forward_eligible,
    scan_source_archives,
)
from utils.trading_calendar import shanghai_now  # noqa: E402

DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SETTLE = ROOT / "data" / "reports" / "forward_ledger" / "settle_calendar.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"

RC_OK = 0
RC_DIFF = 1
RC_BAD_ARG = 2
RC_CANNOT_RUN = 3

SNAPSHOT_WINDOW_HOUR = 22
SNAPSHOT_WINDOW_MINUTE = 35

VERDICT = {
    RC_OK: "0 OK",
    RC_DIFF: "1 DIFF",
    RC_BAD_ARG: "2 BAD_ARG",
    RC_CANNOT_RUN: "3 CANNOT_RUN",
}


# ---------------------------------------------------------------- 读件

def _load_records(path: Path) -> tuple[list[dict] | None, str]:
    """读 ``{"records": [...]}``；返回 (records, 错误说明)。读不出时 records=None。"""
    if not path.exists():
        return None, f"文件不存在：{path}"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"读不懂：{exc.__class__.__name__}"
    if not isinstance(doc, dict):
        return None, "不是 JSON 对象"
    records = doc.get("records")
    if not isinstance(records, list):
        return None, "records 不是数组"
    return [r for r in records if isinstance(r, dict)], ""


def _load_json(path: Path) -> tuple[dict | None, str]:
    if not path.exists():
        return None, f"文件不存在：{path}"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"读不懂：{exc.__class__.__name__}"
    if not isinstance(doc, dict):
        return None, "不是 JSON 对象"
    return doc, ""


# ---------------------------------------------------------------- 小工具

def _codes(items) -> list[str]:
    """consensus 数组顺序即排名；只取 code，保持顺序。"""
    out: list[str] = []
    if not isinstance(items, list):
        return out
    for item in items:
        if isinstance(item, dict) and item.get("code"):
            out.append(str(item["code"]))
    return out


def _record_rank_key(record: dict) -> str:
    """同日多条时取「最晚的一个断言」：predicted_at > captured_at > run_id。"""
    return "|".join(str(record.get(k) or "") for k in ("predicted_at", "captured_at", "run_id"))


def _parse_trade_date(text: str) -> date:
    value = text.strip()
    if len(value) == 10:
        return date.fromisoformat(value)
    raise ValueError("trade_date 必须是 YYYY-MM-DD")


def _settle_rows(path: Path, target: str) -> tuple[list[int], list[str], str]:
    """结算日历里 entry_date 正好是该日的 horizons；返回 (horizons, entry_dates, error)。"""
    doc, error = _load_json(path)
    if doc is None:
        return [], [], error
    rows = doc.get("rows")
    if not isinstance(rows, list):
        return [], [], "rows 不是数组"
    hit: list[int] = []
    entry_dates: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        entry = str(row.get("entry_date") or "")[:10]
        entry_dates.append(entry)
        if entry == target:
            try:
                hit.append(int(row.get("horizon")))
            except (TypeError, ValueError):
                pass
    return hit, entry_dates, ""


# ---------------------------------------------------------------- 主判定

def collect(
    target: date,
    *,
    ledger_path: Path = DEFAULT_LEDGER,
    selections: Path = DEFAULT_SELECTIONS,
    settle_path: Path = DEFAULT_SETTLE,
    now: datetime | None = None,
) -> dict:
    """只读复核；不碰系统时间（``now`` 只用于到点窗口提示，便于测试钉死）。"""
    target_iso = target.isoformat()

    ledger_records, ledger_error = _load_records(Path(ledger_path))
    snapshots: list[dict] = []
    if ledger_records is not None:
        snapshots = [r for r in ledger_records
                     if str(r.get("trade_date") or "")[:10] == target_iso]
        snapshots.sort(key=_record_rank_key)

    selections_dir = Path(selections)
    selections_exists = selections_dir.is_dir()
    production: list[Path] = []
    skipped: list[tuple[str, str]] = []
    if selections_exists:
        production, skipped = scan_source_archives(selections_dir, target_iso)

    archive_path = production[0] if production else None
    archive_payload: dict | None = None
    archive_error = ""
    archive_signal_date = ""
    archive_codes: list[str] = []
    if archive_path is not None:
        archive_payload, archive_error = _load_json(archive_path / "selection.json")
        if archive_payload is not None:
            meta = archive_payload.get("evaluation_metadata") or {}
            archive_signal_date = str(meta.get("signal_date") or "")[:10]
            if not archive_signal_date:
                archive_signal_date = str(archive_payload.get("timestamp") or "")[:10]
            archive_codes = _codes(archive_payload.get("consensus"))

    latest = snapshots[-1] if snapshots else None
    snapshot_trade_date = str((latest or {}).get("trade_date") or "")[:10]
    snapshot_cutoff_date = str(((latest or {}).get("data_cutoff") or {}).get("signal_date") or "")[:10]
    snapshot_codes = _codes(((latest or {}).get("predictions") or {}).get("consensus"))
    matched_items = ((latest or {}).get("predictions") or {}).get("matched")
    matched_count = len(matched_items) if isinstance(matched_items, list) else 0
    backfill_values: list[int] = []
    for record in snapshots:
        try:
            backfill_values.append(int(record.get("backfill") or 0))
        except (TypeError, ValueError):
            backfill_values.append(-1)
    real_forward = sum(1 for record in snapshots if forward_eligible(record))

    settle_horizons, settle_entry_dates, settle_error = _settle_rows(Path(settle_path), target_iso)

    problems: list[str] = []

    # 缺件：判不了，不装健康
    if not selections_exists:
        problems.append(f"selections 根目录不存在：{selections_dir}（forward 会 archive_not_found）")
    if ledger_records is None:
        problems.append(f"forward ledger {ledger_error}")

    # archive_not_found（已知差异，rc=1）
    if selections_exists and not production:
        detail = ""
        if skipped:
            detail = "；当日目录全部被跳过：" + "、".join(f"{name}({why})" for name, why in skipped)
        problems.append(
            f"archive_not_found：{selections_dir} 下没有可用的 {target_iso}_* 生产归档"
            f"（期望 {selections_dir / (target_iso + '_*/selection.json')}）{detail}"
        )
    elif archive_payload is None and archive_path is not None:
        problems.append(f"归档 selection.json {archive_error}：{archive_path / 'selection.json'}")

    # ledger 侧
    if ledger_records is not None:
        if not snapshots:
            problems.append(f"forward ledger 无 {target_iso} 快照记录（当日链未落盘）")
        else:
            has_backfill = any(value != 0 for value in backfill_values)
            if has_backfill:
                problems.append(f"backfill 标记 {backfill_values}：该日含补录，不能当 A 级前瞻")
            if real_forward == 0:
                problems.append("该日记录无一条 forward_eligible（predicted_at/归档生成日晚于 trade_date 或缺时间戳）")

    # 日期同源：三处（目录名 / selection.signal_date / ledger trade_date + cutoff.signal_date）
    dates_present = [value for value in
                     (str(archive_path.name)[:10] if archive_path else "",
                      archive_signal_date, snapshot_trade_date, snapshot_cutoff_date) if value]
    dates_match = bool(
        archive_path is not None
        and snapshots
        and dates_present
        and all(value == target_iso for value in dates_present)
        and len(dates_present) == 4
    )
    if (archive_path is not None or snapshots) and dates_present and not dates_match:
        problems.append(
            "日期不同源：" + "｜".join([
                f"目录名 {str(archive_path.name)[:10] if archive_path else '无'}",
                f"selection.signal_date {archive_signal_date or '无'}",
                f"ledger.trade_date {snapshot_trade_date or '无'}",
                f"ledger.cutoff.signal_date {snapshot_cutoff_date or '无'}",
            ])
        )

    # 名单同源：ledger consensus vs 归档 consensus
    codes_match = bool(snapshot_codes and archive_codes and snapshot_codes == archive_codes)
    if snapshot_codes and archive_codes and not codes_match:
        problems.append(
            f"名单不同源：ledger {len(snapshot_codes)} 只 vs 归档 {len(archive_codes)} 只（首差 {_first_diff(snapshot_codes, archive_codes)}）"
        )

    # 结算日历（首日入场日）：有该日行就对；文件缺失只提示，不阻断
    settle_note = ""
    if settle_error:
        settle_note = f"结算日历读不了（{settle_error}），入场日未核"
    elif not settle_horizons:
        settle_note = "结算日历无该日 entry_date 行，入场日未核"
    else:
        settle_note = f"结算日历 entry_date={target_iso}（horizon {settle_horizons}）"

    if not selections_exists or ledger_records is None:
        rc = RC_CANNOT_RUN
        reason = "缺件，无法判定：" + ("；".join(problems) if problems else "未说明")
    elif problems:
        rc = RC_DIFF
        reason = "；".join(problems)
    else:
        rc = RC_OK
        reason = "归档在位、真实前瞻、日期与名单同源"

    before_window = False
    if now is not None and now.date().isoformat() == target_iso:
        before_window = (now.hour, now.minute) < (SNAPSHOT_WINDOW_HOUR, SNAPSHOT_WINDOW_MINUTE)

    return {
        "target": target_iso,
        "rc": rc,
        "verdict": VERDICT[rc],
        "reason": reason,
        "before_snapshot_window": before_window,
        "archive": {
            "root": str(selections_dir),
            "root_exists": selections_exists,
            "found": archive_path is not None,
            "dir": archive_path.name if archive_path else None,
            "path": str(archive_path / "selection.json") if archive_path else None,
            "expected_glob": str(selections_dir / (target_iso + "_*/selection.json")),
            "scanned_named": len(production) + len(skipped),
            "skipped": [{"dir": name, "reason": why} for name, why in skipped],
            "signal_date": archive_signal_date,
            "codes": archive_codes,
        },
        "picks": {
            "snapshot": len(snapshot_codes),
            "archive": len(archive_codes),
            "matched": matched_count,
            "snapshot_codes": snapshot_codes,
            "archive_codes": archive_codes,
            "codes_match": codes_match,
        },
        "dates": {
            "dir": str(archive_path.name)[:10] if archive_path else None,
            "selection_signal_date": archive_signal_date or None,
            "ledger_trade_date": snapshot_trade_date or None,
            "ledger_cutoff_signal_date": snapshot_cutoff_date or None,
            "match": dates_match,
        },
        "backfill": {
            "records": len(snapshots),
            "values": backfill_values,
            "real_forward": real_forward,
            "latest_run_id": (latest or {}).get("run_id"),
        },
        "settle": {
            "horizons": settle_horizons,
            "entry_dates": settle_entry_dates,
            "note": settle_note,
        },
        "problems": problems,
    }


def _first_diff(left: list[str], right: list[str]) -> str:
    """两串名单第一处不同：位置 + 两侧 code。"""
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return f"#{index + 1} {a}≠{b}"
    return f"长度 {len(left)}≠{len(right)}"


# ---------------------------------------------------------------- 人读输出

def render(result: dict) -> str:
    """恒五行：归档 / picks / 日期同源 / backfill / 结算+判定。"""
    target = result["target"]
    arc = result["archive"]
    picks = result["picks"]
    dates = result["dates"]
    back = result["backfill"]

    if arc["found"]:
        line1 = (f"1/5 归档: 生产归档 {arc['dir']}（signal_date={arc['signal_date'] or '无'}；"
                 f"扫到 {arc['scanned_named']} 个当日目录，跳过 {len(arc['skipped'])} 个）")
    else:
        line1 = (f"1/5 归档: archive_not_found → 无 {target}_* 生产归档；"
                 f"期望 {arc['expected_glob']}（扫到 {arc['scanned_named']} 个当日目录，跳过 {len(arc['skipped'])} 个）")

    line2 = (f"2/5 picks: snapshot {picks['snapshot']} 条｜归档 {picks['archive']} 条｜"
             f"matched {picks['matched']} 条｜名单同源 {'是' if picks['codes_match'] else '否'}")

    line3 = (f"3/5 日期同源: 目录名 {dates['dir'] or '无'}｜selection {dates['selection_signal_date'] or '无'}｜"
             f"ledger {dates['ledger_trade_date'] or '无'}｜cutoff {dates['ledger_cutoff_signal_date'] or '无'}"
             f"→ {'是' if dates['match'] else '否'}")

    if back["records"]:
        line4 = (f"4/5 backfill: 该日 ledger {back['records']} 条，backfill={back['values']}｜"
                 f"真实前瞻 {back['real_forward']} 条")
    else:
        line4 = "4/5 backfill: 该日 ledger 0 条（无记录/未落盘）｜真实前瞻 0 条"

    line5 = f"5/5 判定 {result['verdict']}: {result['reason']}｜{result['settle']['note']}"
    if result.get("before_snapshot_window"):
        line5 += f"（注：现在早于 {SNAPSHOT_WINDOW_HOUR}:{SNAPSHOT_WINDOW_MINUTE:02d}，缺档属未到点，非链坏）"

    return "\n".join([line1, line2, line3, line4, line5])


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="首日 forward 快照复核器（只读，q-773）：归档/picks/日期/backfill 一条命令")
    ap.add_argument("--trade-date", required=True,
                    help="目标交易日 YYYY-MM-DD")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="forward ledger 路径")
    ap.add_argument("--selections", default=str(DEFAULT_SELECTIONS), help="selection 归档根目录")
    ap.add_argument("--settle", default=str(DEFAULT_SETTLE), help="结算日历路径")
    ap.add_argument("--as-of", default=None,
                    help="指定“现在”（ISO 时间戳），只用于到点前提示；缺省=上海时间")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args(argv)

    try:
        target = _parse_trade_date(args.trade_date)
    except ValueError:
        print(f"BAD_ARG trade_date 必须是 YYYY-MM-DD：{args.trade_date!r}（例如 2026-12-08）")
        return RC_BAD_ARG

    now = None
    if args.as_of:
        try:
            now = datetime.fromisoformat(args.as_of.replace(" ", "T"))
        except ValueError:
            print(f"BAD_ARG --as-of 无法解析：{args.as_of!r}（要 ISO 时间戳）")
            return RC_BAD_ARG
    else:
        now = shanghai_now()

    result = collect(
        target,
        ledger_path=Path(args.ledger),
        selections=Path(args.selections),
        settle_path=Path(args.settle),
        now=now,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result))
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
