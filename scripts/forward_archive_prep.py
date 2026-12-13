#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""forward 归档前置体检（准备件，q-567）：q-395 到点前一条命令判两面。

只读：不生成归档、不改 bat、不启动/不杀进程、不写台账。给 22:30 的
``forward_ledger_daily.py record`` 做前置判断：

① 数据面：``data/reports/selections/<date>_*/selection.json`` 里**最新生产归档**
   是否存在且字段可用——``signal_date == <date>``、``point_in_time_complete == true``、
   ``consensus`` 非空（>=1）。生产口径与 ``pipeline.forward_ledger.scan_source_archives``
   一致：按目录名倒序、``guards_skipped=true``/``synthetic``/读不出的不算生产。
   为什么必须核生产：2026-12-04 台账 #1 就是被 21:58 的夹具归档（valid=38/consensus=1）
   顶掉了 20:40 的生产归档（4984/132），见 ``reports/forward_source_archive_2026.md``。
② 链路面：``scripts/forward_ledger_daily_run.bat`` 里「生成当日归档」的命令
   （``daily_pipeline`` / ``run_pipeline_if_ready``）必须出现在
   ``forward_ledger_daily.py record`` **之前**；``rem``/``echo``/``set`` 行不算。

退出码（判两面）：
  0 PASS        数据面过 + 链路面过
  1 WARN        数据面过，链路面不过（今晚靠 16:00 那趟/人手工，链自身不保证）
  2 FAIL        数据面不过（缺/字段不合格/只有非生产归档），链路面过
  3 FAIL        两面都不过
  4 CANNOT_RUN  取不到（selections 根目录/bat 文件缺失或读不了、日期非法）

``--json`` 输出机器可读结果；``--selections-dir`` / ``--bat`` 可指向夹具。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"
DEFAULT_BAT = ROOT / "scripts" / "forward_ledger_daily_run.bat"

# 「生成当日归档」的候选命令；bat 里出现其中任一且位于 record 之前即视为已接段。
ARCHIVE_CMD_RE = re.compile(r"daily_pipeline(?:\.py|\.bat)?|run_pipeline_if_ready(?:\.ps1)?", re.I)
RECORD_RE = re.compile(r"forward_ledger_daily(?:\.py)?\s+record\b", re.I)
OTHER_SUBCMD_RE = re.compile(r"forward_ledger_daily(?:\.py)?\s+(?:verify|score|stats|migrate)\b", re.I)
LEDGER_CALL_RE = re.compile(r"forward_ledger_daily(?:\.py)?\b", re.I)

NEXT_GENERATE = r"cmd /c daily_pipeline.bat"
NEXT_CHAIN = r"scripts\forward_ledger_daily_run.bat"


def today_iso() -> str:
    """仓库默认的上海时区当天；导入失败退回本机时间（不阻塞体检）。"""
    try:
        from utils.trading_calendar import shanghai_now

        return shanghai_now().strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001 — 时区辅助只是默认值
        return datetime.now().strftime("%Y-%m-%d")


def _valid_date(value: str) -> bool:
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _payload(path: Path) -> Tuple[Optional[Dict[str, Any]], str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — 读不出按不可用，与 scan_source_archives 同口径
        return None, f"unreadable: {type(exc).__name__}"
    if not isinstance(data, dict):
        return None, "not_object"
    return data, ""


def skip_reason(payload: Optional[Dict[str, Any]], err: str) -> str:
    """归档不能当生产来源的原因；空串表示可用（对齐 pipeline.forward_ledger）。"""
    if err:
        return err
    assert payload is not None
    stats = payload.get("stats") or {}
    if isinstance(stats, dict) and stats.get("guards_skipped") is True:
        return "guards_skipped"
    meta = payload.get("evaluation_metadata") or {}
    if payload.get("synthetic_data") or (isinstance(meta, dict) and meta.get("synthetic") is True):
        return "synthetic"
    if "evaluation_metadata" not in payload and "consensus" not in payload:
        # ai_selector/selection_archive.py 的另一套 schema：record 读它会得到
        # signal_date=None、consensus=[]，不能假装是生产归档。
        return "non_pipeline_schema"
    return ""


def scan_date_archives(selections: Path, date: str) -> Tuple[List[Path], List[Tuple[str, str]], List[str]]:
    """当日归档倒序扫描 → (生产列表, [(跳过目录, 原因)], 不含 selection.json 的半截目录)。"""
    prefix = f"{date}_"
    candidates = sorted(
        [p for p in selections.iterdir() if p.is_dir() and p.name.startswith(prefix)],
        key=lambda p: p.name,
        reverse=True,
    )
    production: List[Path] = []
    skipped: List[Tuple[str, str]] = []
    incomplete: List[str] = []
    for p in candidates:
        sel = p / "selection.json"
        if not sel.exists():
            incomplete.append(p.name)
            continue
        payload, err = _payload(sel)
        reason = skip_reason(payload, err)
        if reason:
            skipped.append((p.name, reason))
        else:
            production.append(p)
    return production, skipped, incomplete


def check_data_face(selections: Path, date: str) -> Dict[str, Any]:
    """当日归档是否可用于 22:30 的 record；pure read。"""
    production, skipped, incomplete = scan_date_archives(selections, date)
    base = {
        "date": date,
        "candidates": len(production) + len(skipped) + len(incomplete),
        "production": len(production),
        "skipped": [{"dir": n, "reason": r} for n, r in skipped],
        "incomplete": incomplete,
        "path": None,
        "signal_date": None,
        "point_in_time_complete": None,
        "consensus": None,
        "problems": [],
    }
    if not production:
        base["status"] = "non_production" if (skipped or incomplete) else "missing"
        base["detail"] = (
            f"当日 {date} 没有可用的生产归档"
            if base["status"] == "non_production"
            else f"当日 {date} 没有任何 {date}_*/selection.json"
        )
        return base

    archive = production[0]
    payload, _err = _payload(archive / "selection.json")  # scan 已验过可读，这里只取值
    base["path"] = str(archive)
    meta = (payload or {}).get("evaluation_metadata")
    meta = meta if isinstance(meta, dict) else {}
    signal_date = meta.get("signal_date")
    pit = meta.get("point_in_time_complete")
    if signal_date is None:
        signal_date = payload.get("signal_date")  # 兼容把字段写顶层的写入器
    if pit is None:
        pit = payload.get("point_in_time_complete")
    consensus = payload.get("consensus")
    base["signal_date"] = signal_date
    base["point_in_time_complete"] = pit
    base["consensus"] = len(consensus) if isinstance(consensus, list) else None

    problems: List[str] = []
    if signal_date != date:
        problems.append(f"signal_date={signal_date!r} ≠ 期望 {date}")
    if pit is not True:
        problems.append(f"point_in_time_complete={pit!r}（要求 true）")
    if not isinstance(consensus, list) or len(consensus) < 1:
        problems.append("consensus 为空或不是数组（要求 >=1 只）")
    if problems:
        base["status"] = "fields"
        base["problems"] = problems
        base["detail"] = "最新生产归档 " + archive.name + " 字段不合格"
    else:
        base["status"] = "ok"
        base["detail"] = f"{archive.name}：signal_date={signal_date}、pit=true、consensus={len(consensus)}"
        if meta.get("signal_date") is None:
            base["detail"] += "（字段取自顶层，非 evaluation_metadata）"
    return base


def _is_command(line: str) -> bool:
    """bat 行是否是一条会执行的命令；rem/echo/set 一律不算（避免注释假装接段）。"""
    s = line.strip()
    if not s:
        return False
    low = s.lower()
    if low.startswith("rem") and (len(low) == 3 or low[3] in " \t:"):
        return False
    if low.startswith("::"):
        return False
    for prefix in ("echo", "@echo", "setlocal", "endlocal", "chcp", "exit /b", "goto"):
        if low == prefix or low.startswith(prefix + " "):
            return False
    if low.startswith("set") and (len(low) == 3 or low[3] in " =\t"):
        return False
    return True


def parse_bat(text: str) -> Dict[str, Any]:
    """在 bat 文本里定位 record 段与生成归档段（行号 1 基）。"""
    lines = text.splitlines()
    record: Optional[Dict[str, Any]] = None
    ledger_lines: List[Dict[str, Any]] = []
    archives: List[Dict[str, Any]] = []
    for idx, raw in enumerate(lines, start=1):
        if not _is_command(raw):
            continue
        low = raw.lower()
        if RECORD_RE.search(raw) and record is None:
            record = {"line": idx, "text": raw.strip()}
        elif LEDGER_CALL_RE.search(raw) and not OTHER_SUBCMD_RE.search(raw):
            ledger_lines.append({"line": idx, "text": raw.strip()})
        if ARCHIVE_CMD_RE.search(raw):
            archives.append({"line": idx, "text": raw.strip()})
    return {"record": record, "ledger_calls": ledger_lines, "archives": archives}


def check_chain_face(bat: Path) -> Dict[str, Any]:
    """生成归档的一段是否在 record 之前；读不到 bat 交给 CANNOT_RUN。"""
    text = bat.read_text(encoding="utf-8", errors="replace")
    parsed = parse_bat(text)
    record = parsed["record"]
    archives = [a for a in parsed["archives"] if record is None or a["line"] != record["line"]]
    out = {
        "bat": str(bat),
        "record": record,
        "archive_segments": archives,
        "ledger_calls": parsed["ledger_calls"],
        "status": "ok",
        "detail": "",
    }
    if record is None:
        out["status"] = "no_record_segment"
        out["detail"] = "bat 里找不到 forward_ledger_daily.py record（链本身就没接落盘段）"
        return out
    if not archives:
        out["status"] = "no_archive_segment"
        out["detail"] = (
            "record 之前/之后都没有生成当日归档的命令（daily_pipeline / run_pipeline_if_ready）"
        )
        return out
    first = min(archives, key=lambda a: a["line"])
    if first["line"] > record["line"]:
        out["status"] = "archive_after_record"
        out["detail"] = (
            f"生成归档段 @L{first['line']} 在 record @L{record['line']} 之后——"
            "22:30 先落盘就会 archive_not_found"
        )
        return out
    out["detail"] = f"生成归档段 @L{first['line']} 在 record @L{record['line']} 之前"
    return out


VERDICT_RC = {
    ("ok", "ok"): ("PASS", 0),
    ("ok", "chain_bad"): ("WARN", 1),
    ("data_bad", "ok"): ("FAIL", 2),
    ("data_bad", "chain_bad"): ("FAIL", 3),
}


def evaluate(selections: Path, bat: Path, date: str) -> Dict[str, Any]:
    """两面体检；不写盘。"""
    data = check_data_face(selections, date)
    chain = check_chain_face(bat)
    data_ok = data["status"] == "ok"
    chain_ok = chain["status"] == "ok"
    verdict, rc = VERDICT_RC[("ok" if data_ok else "data_bad", "ok" if chain_ok else "chain_bad")]
    if data_ok:
        next_cmd = {"cmd": NEXT_CHAIN, "why": "22:30 直接跑每日链（两面都过）" if chain_ok
                    else "22:30 跑每日链；但链里没有生成归档的一段，须先手工跑 daily_pipeline.bat，或把该段接进 bat 的 record 之前"}
    else:
        next_cmd = {"cmd": NEXT_GENERATE, "why": "16:00 后跑，产出当日 selection.json；跑完再跑本脚本复核，再等 22:30 的链"}
    return {
        "date": date,
        "verdict": verdict,
        "rc": rc,
        "data": data,
        "chain": chain,
        "next": next_cmd,
    }


def render(result: Dict[str, Any]) -> str:
    data, chain = result["data"], result["chain"]
    head = (
        f"FORWARD_ARCHIVE_PREP {result['date']} {result['verdict']}"
        f"｜数据面={data['status'].upper()}｜链路面={chain['status'].upper()}"
        f"｜rc={result['rc']}"
    )
    out = [head]
    out.append(f"[DATA] {data['status'].upper()} {data['detail']}")
    out.append(
        f"  候选 {data['candidates']} 个目录｜生产 {data['production']}"
        f"｜跳过 {len(data['skipped'])}｜半截 {len(data['incomplete'])}"
    )
    if data["path"]:
        out.append(f"  选中：{data['path']}")
    for s in data["skipped"]:
        out.append(f"  跳过 {s['dir']}：{s['reason']}")
    for name in data["incomplete"]:
        out.append(f"  半截（无 selection.json）：{name}")
    for problem in data["problems"]:
        out.append(f"  ✗ {problem}")

    out.append(f"[CHAIN] {chain['status'].upper()} {chain['detail']}")
    if chain["record"]:
        out.append(f"  record @L{chain['record']['line']}: {chain['record']['text']}")
    for seg in chain["archive_segments"]:
        out.append(f"  生成归档 @L{seg['line']}: {seg['text']}")
    out.append(f"NEXT 到点前要跑的一条：{result['next']['cmd']}（{result['next']['why']}）")
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="forward 归档前置体检（只读，q-567）")
    ap.add_argument("--date", default=None, help="交易日 YYYY-MM-DD，默认今天（上海时区）")
    ap.add_argument("--selections-dir", default=None, help="归档目录，默认 data/reports/selections")
    ap.add_argument("--bat", default=None, help="每日链 bat，默认 scripts/forward_ledger_daily_run.bat")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args(argv)

    date = args.date or today_iso()
    selections = Path(args.selections_dir) if args.selections_dir else DEFAULT_SELECTIONS
    bat = Path(args.bat) if args.bat else DEFAULT_BAT

    if not _valid_date(date):
        print(f"CANNOT_RUN 日期非法：{date!r}（要求 YYYY-MM-DD）")
        return 4
    if not selections.is_dir():
        print(f"CANNOT_RUN 归档目录取不到：{selections}")
        return 4
    if not bat.is_file():
        print(f"CANNOT_RUN 每日链 bat 取不到：{bat}")
        return 4
    try:
        result = evaluate(selections, bat, date)
    except OSError as exc:
        print(f"CANNOT_RUN 读不了：{type(exc).__name__}: {exc}")
        return 4

    print(json.dumps(result, ensure_ascii=False, indent=1) if args.json else render(result))
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
