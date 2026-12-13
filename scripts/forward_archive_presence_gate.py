#!/usr/bin/env python
"""scripts/forward_archive_presence_gate.py — 当日归档在位核对器（只读，q-573）

一条命令回答：**今天（或指定 --as-of）22:30 的 forward snapshot 去找 selection 归档时，
会不会得到 ``archive_not_found``？**

与相邻两件工具的分工（不要互相替代）：

  * ``scripts/forward_archive_gap_check.py``（q-566）：判「最新生产归档的生成时刻是否早于 22:30」；
  * ``scripts/forward_archive_prep.py``（q-567）：判「数据面 × bat 段序」，到点前一条命令看链；
  * **本器**：自带期望交易日推算，只看「在位 + 四个字段」，输出**一行** PASS / MISSING，
    适合随时预演（不依赖 22:30 时点）、被别的脚本或人当门禁 rc 用。

判定口径（与 ``pipeline.forward_ledger`` 对齐）：

1. **期望交易日** = 不晚于 ``--as-of`` 的最近交易日（周末/节假日自动回退）。
   刻意不用 ``latest_completed_trading_day``：它在 16:00 前会退回上一交易日，
   15:00 预演就会拿昨天的归档报 PASS，恰好把今晚的空档掩盖掉。
2. **在位按目录名判**：``scan_source_archives`` 只扫 ``<trade_date>_*`` 目录，
   所以「有目录但名字不是期望日」骗不过 forward，仍会 archive_not_found。
3. **生产口径**：``stats.guards_skipped`` / ``synthetic`` / 非 pipeline schema 会被
   ``find_source_archive`` 跳过——只有夹具时同样 archive_not_found（12-04 台账 #1 事故）。
4. **字段**：选 forward 实际会用的那一个（目录名倒序的最新生产归档）核四项——
   ``selection.json`` 存在 / 合法 JSON 对象 / ``consensus`` 条数 >= 1 /
   ``evaluation_metadata.point_in_time_complete is True``，且 ``signal_date == 期望日``
   （不符会写出一条 mislabeled 记录，字段不合格同样 rc=1）。

只读：不生成归档、不写台账、不跑 pipeline、不启停进程。生成归档归 q-395（daily_pipeline）。

退出码：0 PASS｜1 有目录但字段不合格（或只有非生产归档）｜2 没有任何当日归档（MISSING）。

用法：
    python scripts/forward_archive_presence_gate.py                     # 今天
    python scripts/forward_archive_presence_gate.py --as-of 2026-12-04
    python scripts/forward_archive_presence_gate.py --as-of 2026-12-05  # 周六 → 期望 12-04
    python scripts/forward_archive_presence_gate.py --verbose --json
    python scripts/forward_archive_presence_gate.py --selections-dir <dir>  # 夹具/离线
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"

#: 与 pipeline.forward_ledger 同口径（q-257）：22:30 开闸。
SNAPSHOT_TIME = "22:30"
#: 生成当日归档的那条命令（只打印，不在本器里执行）。
GENERATE_CMD = "cmd /c daily_pipeline.bat"
CHAIN_CMD = "scripts\\forward_ledger_daily_run.bat"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 脚本模式（python scripts/xxx.py）下 sys.path[0] 是 scripts/，仓库根的 utils 不可见；
# 显式把根插到最前，既找到 utils.trading_calendar，也不遮蔽任何标准库。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # 时区唯一来源与 forward_ledger_daily 相同；离线环境退回本机日期
    from utils.trading_calendar import SHANGHAI, shanghai_now
except Exception:  # noqa: BLE001 — 缺日历包时默认值仍要能跑
    SHANGHAI = None
    shanghai_now = None


def parse_as_of(value: str | None) -> date | None:
    """接受 YYYY-MM-DD 或 ISO 时间戳；带时区的一律先换成上海时间再取日期。"""
    if value is None:
        return shanghai_now().date() if shanghai_now else date.today()
    try:
        dt = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is not None and SHANGHAI is not None:
        dt = dt.astimezone(SHANGHAI)
    return dt.date()


def expected_trading_day(as_of: date) -> date:
    """不晚于 as_of 的最近交易日（周末/节假日回退）。日历未覆盖时抛出。"""
    from utils.trading_calendar import latest_trading_day

    return latest_trading_day(as_of)


def read_payload(path: Path) -> tuple[dict | None, str]:
    """selection.json → (payload, 错误)。不存在/读不出/不是对象都算不可用。"""
    j = path / "selection.json"
    if not j.is_file():
        return None, "missing_selection_json"
    try:
        doc = json.loads(j.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return None, f"unreadable: {type(exc).__name__}: {exc}"
    if not isinstance(doc, dict):
        return None, "unreadable: selection.json 不是 JSON 对象"
    return doc, ""


def skip_reason(payload: dict | None, error: str) -> str:
    """复刻 ``pipeline.forward_ledger._archive_skip_reason``；空串=可当生产。

    读不出的目录在实际扫描里也会被跳过（还要过 ``exists()``），所以错误原样返回。
    """
    if error:
        return error
    assert payload is not None
    stats = payload.get("stats") or {}
    if isinstance(stats, dict) and stats.get("guards_skipped") is True:
        return "guards_skipped"
    meta = payload.get("evaluation_metadata") or {}
    if payload.get("synthetic_data") or (isinstance(meta, dict) and meta.get("synthetic") is True):
        return "synthetic"
    if "evaluation_metadata" not in payload and "consensus" not in payload:
        return "non_pipeline_schema"
    return ""


def field_view(payload: dict | None) -> dict:
    """从归档里取四个字段；缺省不猜（pit 缺失一律 False，与契约一致）。"""
    out = {"signal_date": None, "point_in_time_complete": None,
           "consensus_count": None, "consensus_is_list": False}
    if payload is None:
        return out
    meta = payload.get("evaluation_metadata")
    meta = meta if isinstance(meta, dict) else {}
    signal = meta.get("signal_date")
    if signal is None:
        signal = payload.get("signal_date")  # 兼容把字段写顶层的写入器
    pit = meta.get("point_in_time_complete")
    if pit is None:
        pit = payload.get("point_in_time_complete")
    consensus = payload.get("consensus")
    out["signal_date"] = signal
    out["point_in_time_complete"] = pit
    out["consensus_is_list"] = isinstance(consensus, list)
    out["consensus_count"] = len(consensus) if isinstance(consensus, list) else None
    return out


def field_problems(fields: dict, expected: date) -> list[str]:
    problems: list[str] = []
    if fields["signal_date"] != expected.isoformat():
        problems.append(f"signal_date={fields['signal_date']!r} ≠ 期望 {expected.isoformat()}")
    if fields["point_in_time_complete"] is not True:
        problems.append(f"point_in_time_complete={fields['point_in_time_complete']!r}（要求 true）")
    if not fields["consensus_is_list"] or (fields["consensus_count"] or 0) < 1:
        problems.append("consensus 为空或不是数组（要求 >=1 只）")
    return problems


def inspect_dir(path: Path, expected: date) -> dict:
    payload, error = read_payload(path)
    fields = field_view(payload)
    reason = skip_reason(payload, error)
    problems = field_problems(fields, expected) if payload is not None else []
    return {
        "dir": path.name,
        "path": str(path),
        "selection_exists": (path / "selection.json").is_file(),
        "readable": payload is not None,
        "error": error,
        "skip_reason": reason,
        "production_usable": payload is not None and not reason,
        "signal_date": fields["signal_date"],
        "point_in_time_complete": fields["point_in_time_complete"],
        "consensus_count": fields["consensus_count"],
        "problems": problems,
    }


def _dated_name(name: str) -> date | None:
    """目录名前 10 位的日期戳；不是 ``YYYY-MM-DD_`` 开头返回 None。"""
    try:
        return date.fromisoformat(name[:10])
    except ValueError:
        return None


def check(selections: Path, expected: date, window_days: int = 7) -> dict:
    """纯只读判定；不碰系统时间，便于假目录钉口径。"""
    if not selections.is_dir():
        return {"expected": expected.isoformat(), "status": "MISSING", "rc": 2,
                "named": 0, "production": 0, "chosen": None, "rows": [], "notes": [
                    f"selections 根目录不存在：{selections} —— forward 同样会 archive_not_found"],
                "remediation": [f"确认 data/reports/selections 路径；生成归档：{GENERATE_CMD}"]}

    named_dirs = sorted(
        (p for p in selections.iterdir() if p.is_dir() and p.name.startswith(f"{expected.isoformat()}_")),
        key=lambda p: p.name,
        reverse=True,
    )
    rows = [inspect_dir(p, expected) for p in named_dirs]
    production = [r for r in rows if r["production_usable"]]

    # 额外扫一眼「名字不是期望日、payload 却自称期望日」的目录：只作为提示，
    # forward 按目录名扫描不会用它，所以它不能把 MISSING 抬成 PASS。
    misnamed: list[dict] = []
    for p in selections.iterdir():
        if not p.is_dir() or p.name in {r["dir"] for r in rows}:
            continue
        stamp = _dated_name(p.name)
        if stamp is not None and abs((stamp - expected).days) > window_days:
            continue
        if not (p / "selection.json").is_file():
            continue
        payload, _err = read_payload(p)
        if payload is not None and field_view(payload)["signal_date"] == expected.isoformat():
            misnamed.append({"dir": p.name, "path": str(p)})

    notes: list[str] = []
    remediation: list[str] = []
    chosen: dict | None = None

    if not rows:
        status, rc = "MISSING", 2
        notes.append(f"data/reports/selections 里没有「{expected.isoformat()}_*」目录，"
                     f"{SNAPSHOT_TIME} 的 forward snapshot 会写 archive_not_found")
        remediation = [GENERATE_CMD, f"python scripts/forward_archive_presence_gate.py "
                                    f"--as-of {expected.isoformat()}"]
    elif not production:
        status, rc = "BAD", 1
        notes.append(f"{len(rows)} 个当日目录，但没有一个能当生产归档——"
                     f"forward 会 archive_not_found（夹具/坏 JSON/半截都不算）")
        remediation = [GENERATE_CMD + "  # 重跑生成，不要手工拼 selection.json",
                       f"python scripts/forward_archive_presence_gate.py --as-of {expected.isoformat()}"]
    else:
        chosen = production[0]  # 目录名倒序的最新生产归档，与 find_source_archive 同口径
        if chosen["problems"]:
            status, rc = "BAD", 1
            notes.append("forward 会采用 " + chosen["dir"] + "，但字段不合格："
                         + "；".join(chosen["problems"]))
            earlier_ok = [r["dir"] for r in production[1:] if not r["problems"]]
            if earlier_ok:
                notes.append("更早的生产归档字段齐全（" + "、".join(earlier_ok[:2])
                             + "），但 forward 取最新一个，不会回退")
        else:
            status, rc = "PASS", 0

    if misnamed:
        notes.append("另有 %d 个目录 payload 自称 signal_date=%s 但目录名不是当日——"
                     "forward 按目录名扫描不会采用（%s）"
                     % (len(misnamed), expected.isoformat(),
                        "、".join(m["dir"] for m in misnamed[:3])))

    return {
        "expected": expected.isoformat(),
        "status": status,
        "rc": rc,
        "snapshot_time": SNAPSHOT_TIME,
        "named": len(rows),
        "production": len(production),
        "chosen": chosen["dir"] if chosen else None,
        "chosen_fields": ({k: chosen[k] for k in
                           ("signal_date", "point_in_time_complete", "consensus_count")}
                          if chosen else None),
        "rows": rows,
        "misnamed": misnamed,
        "notes": notes,
        "remediation": remediation,
    }


def render(result: dict, verbose: bool = False) -> str:
    """默认一行（给门禁/人读）；--verbose 才展开每个目录与补救命令。"""
    expected = result["expected"]
    if result["status"] == "PASS":
        f = result["chosen_fields"] or {}
        head = (f"PASS {expected} ← {result['chosen']}"
                f"（signal_date={f.get('signal_date')}｜pit={f.get('point_in_time_complete')}"
                f"｜consensus={f.get('consensus_count')}）")
    elif result["status"] == "BAD":
        head = (f"BAD {expected} 会 archive_not_found（或写出不合格记录）"
                f"｜当日目录 {result['named']} 个、可用生产 {result['production']} 个")
    else:
        head = (f"MISSING {expected} 会 archive_not_found"
                f"｜data/reports/selections 无「{expected}_*」目录")
    lines = [head]
    if verbose:
        for row in result["rows"]:
            if row["skip_reason"]:
                flag = "跳过:" + row["skip_reason"]
            else:
                flag = "生产" if row["production_usable"] else "不可用"
            fields = (f"signal_date={row['signal_date']}｜pit={row['point_in_time_complete']}"
                      f"｜consensus={row['consensus_count']}")
            lines.append(f"  {row['dir']}：{flag}｜{fields}")
            for p in row["problems"]:
                lines.append(f"    ✗ {p}")
        for n in result["notes"]:
            lines.append(f"注意：{n}")
        for cmd in result["remediation"]:
            lines.append(f"补救：{cmd}")
        lines.append(f"说明：只核对不生成；{SNAPSHOT_TIME} 的链：{CHAIN_CMD}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="当日 selection 归档在位核对器（只读，q-573）")
    ap.add_argument("--as-of", default=None,
                    help="日期或时间戳（YYYY-MM-DD / ISO），默认今天；只取日期，"
                         "期望交易日 = 不晚于它的最近交易日")
    ap.add_argument("--selections-dir", default=None,
                    help="归档目录，默认 data/reports/selections")
    ap.add_argument("--window-days", type=int, default=7,
                    help="额外扫「名字不是当日但 payload 自称当日」的目录窗口（默认 7 天）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--verbose", action="store_true", help="展开每个目录与补救命令")
    args = ap.parse_args(argv)

    as_of = parse_as_of(args.as_of)
    if as_of is None:
        print(f"BAD_ARG --as-of 无法解析：{args.as_of!r}（要求 YYYY-MM-DD 或 ISO 时间戳）")
        return 2
    try:
        expected = expected_trading_day(as_of)
    except Exception as exc:  # noqa: BLE001 — 日历没覆盖时不能假装算得出
        print(f"CANNOT_COMPUTE 期望交易日：{type(exc).__name__}: {exc}")
        return 2

    selections = Path(args.selections_dir) if args.selections_dir else DEFAULT_SELECTIONS
    result = check(selections, expected, max(0, args.window_days))
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json
          else render(result, verbose=args.verbose))
    return int(result["rc"])


if __name__ == "__main__":
    sys.exit(main())
