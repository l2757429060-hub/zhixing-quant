"""paper 台账缺行归因（只读）。

q-696 的问题不是「台账算错了」，而是「链跑过了、文件也被改写了，却没有追加当日行」——
读者看到 mtime 是 22:30:31，会以为当天记过账。这个工具只读四件物证，把「为什么没追加」
判成一个可核对的结论码，不改台账、不改生产链脚本。

判定的依据（缺一不可，全部来自磁盘）：
  1. 批次日志 ``data/logs/forward_ledger_daily.log`` 的当日段：五段 rc、paper 信号日、
     行情末日、是否幂等跳过 / 缺候选文件 / 上游 BLOCKED；
  2. paper 台账 ``reports/paper_ledger_2026.json``：有哪些 signal_date、settled_at、sha256；
  3. 候选 ``reports/portfolio_picks_latest.json``：signal_date 与 sha256（信号日的来源）；
  4. 预期交易日 ``--date``（调用方给的，通常取 latest_completed_trading_day）。

判定码（verdict / 退出码）：
  PRESENT                  台账已有当日记录                              0
  NON_TRADING_DAY          当日不是交易日，无当日行属正常                0
  MISSING_STALE_SIGNAL     候选信号日停在上一交易日 + 幂等跳过（静默点）  3
  MISSING_NO_PICKS         候选文件缺失，落账分支被跳过                  3
  MISSING_UPSTREAM_BLOCKED 上游被拦（BLOCKED/archive_not_found），paper 段没产出当日信号  3
  MISSING_APPEND_LOST      日志说已落账 / 台账没有 → 不一致，需人工        4
  MISSING_UNATTRIBUTED     日志无当日段，无法归因                         4

用法::

    .venv\\Scripts\\python.exe scripts\\paper_ledger_gap_audit.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts\\paper_ledger_gap_audit.py --date 2026-12-07 --json-out <path>

只读保证：本工具只 ``read_text`` / ``json.loads`` / ``hashlib``，唯一写操作是显式的
``--json-out``（调用方给路径才写）；不 import 生产链的落账模块，也不触碰台账本身。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:      # 脚本模式（sys.path[0]=scripts/）也要能 import utils.*
    sys.path.insert(0, str(ROOT))
DEFAULT_LOG = ROOT / "data" / "logs" / "forward_ledger_daily.log"
DEFAULT_LEDGER = ROOT / "reports" / "paper_ledger_2026.json"
DEFAULT_PICKS = ROOT / "reports" / "portfolio_picks_latest.json"

_TS = re.compile(r"^\[[^\]]*?(\d{4})/(\d{2})/(\d{2})[^\]]*\]\s*(.*)$")
_END_RCS = re.compile(r"\bEND\b(.*)$")
_RC_PAIR = re.compile(r"\b(record_rc|verify_rc|score_rc|picks_rc|paper_rc|audit_rc)=(\d+)")
_SIGNAL_LINE = re.compile(r"信号 (\d{4}-\d{2}-\d{2})：(已落账|已存在)")
_PAPER_SIGNAL = re.compile(r"paper 组合 .*?信号日\s*(\d{4}-\d{2}-\d{2})")
_BAR_RANGE = re.compile(r"行情\s*\d+\s*个交易日（(\d{4}-\d{2}-\d{2}) ~ (\d{4}-\d{2}-\d{2})）")
_PREFLIGHT_RC = re.compile(r"FORWARD_PREFLIGHT rc=(\d+)")
_ARCHIVE_RC = re.compile(r"FORWARD_ARCHIVE ensure_rc=(\d+)")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

EXIT_CODES = {
    "PRESENT": 0,
    "NON_TRADING_DAY": 0,
    "MISSING_STALE_SIGNAL": 3,
    "MISSING_NO_PICKS": 3,
    "MISSING_UPSTREAM_BLOCKED": 3,
    "MISSING_APPEND_LOST": 4,
    "MISSING_UNATTRIBUTED": 4,
}


class AuditInputError(Exception):
    """台账 / 日志读不出来时抛这个，CLI 映射成 rc=2（输入问题，不是结论）。"""


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def parse_segments(text: str, start_line_no: int = 1) -> list[dict[str, Any]]:
    """把批次日志切成「一次 22:30 链」的段；每段带 rc 与正文行。

    段以 ``START`` 开头、``END record_rc=...`` 收尾；没有 END 的段也保留（记录里
    ``closed=False``），因为「链跑到一半被杀」正是缺行归因要看的情形之一。
    """
    segments: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    total = 0
    for idx, raw in enumerate(text.splitlines()):
        total = idx
        line_no = start_line_no + idx
        m = _TS.match(raw.strip())
        if not m:
            if cur is not None and raw.strip():
                cur["lines"].append(raw.strip())
            continue
        body = m.group(4).strip()
        day = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        if body.startswith("START"):
            if cur is not None:
                cur["closed"] = False
                cur.setdefault("end_line", line_no - 1)
                segments.append(cur)
            cur = {"date": day, "start_line": line_no, "end_line": None,
                   "lines": [], "rcs": None, "closed": False}
            continue
        end = _END_RCS.search(body)
        if end is not None and cur is not None:
            # END 行历史上格式不一（12-05 只有 record_rc/verify_rc 两段），按 key 逐个取，
            # 不要求五段齐全——否则老段会被当成「没走完」而误判。
            cur["rcs"] = {key: int(val) for key, val in _RC_PAIR.findall(end.group(1))}
            cur["end_line"] = line_no
            cur["closed"] = True
            segments.append(cur)
            cur = None
            continue
        if cur is not None:
            cur["lines"].append(body)
    if cur is not None:
        cur["end_line"] = start_line_no + total
        segments.append(cur)
    return segments


def summarize_segment(seg: dict[str, Any]) -> dict[str, Any]:
    """从一段日志里抽出归因所需的全部事实（不做判断，只取数）。"""
    out: dict[str, Any] = {
        "found": True,
        "date": seg["date"],
        "start_line": seg["start_line"],
        "end_line": seg["end_line"],
        "closed": bool(seg.get("closed")),
        "record_rc": None,
        "verify_rc": None,
        "score_rc": None,
        "picks_rc": None,
        "paper_rc": None,
        "paper_signal_date": None,
        "paper_bar_end": None,
        "preflight_rc": None,
        "archive_rc": None,
        "recorded": [],
        "no_picks": False,
        "blocked": False,
        "blocked_reasons": [],
        "silent_skip": False,
    }
    if seg.get("rcs"):
        out.update(seg["rcs"])
    for body in seg["lines"]:
        m = _PREFLIGHT_RC.search(body)
        if m:
            out["preflight_rc"] = int(m.group(1))
        m = _ARCHIVE_RC.search(body)
        if m:
            out["archive_rc"] = int(m.group(1))
        if "BLOCKED" in body or "archive_not_found" in body:
            out["blocked"] = True
            out["blocked_reasons"].append(body)
        if "没有候选文件" in body:
            out["no_picks"] = True
        m = _PAPER_SIGNAL.search(body)
        if m:
            out["paper_signal_date"] = m.group(1)
        m = _BAR_RANGE.search(body)
        if m:
            out["paper_bar_end"] = m.group(2)
        m = _SIGNAL_LINE.search(body)
        if m:
            out["recorded"].append({"date": m.group(1), "added": m.group(2) == "已落账"})
    out["silent_skip"] = any(
        (not rec["added"]) and rec["date"] == out["paper_signal_date"]
        for rec in out["recorded"]
    )
    return out


def _load_json(path: Path) -> tuple[dict[str, Any], str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise AuditInputError(f"读不到 {path}: {exc}") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditInputError(f"{path} 不是合法 UTF-8 JSON: {exc}") from exc
    return data, _sha256(raw)


def _ledger_facts(path: Path) -> dict[str, Any]:
    data, digest = _load_json(path)
    records = data.get("records") or []
    signal_dates = sorted({str(r.get("signal_date") or "") for r in records} - {""})
    return {
        "path": str(path),
        "exists": True,
        "n_records": len(records),
        "signal_dates": signal_dates,
        "settled_at": data.get("settled_at"),
        "sha256": digest,
        "sha256_16": digest[:16],
    }


def _picks_facts(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False, "signal_date": None, "sha256": None}
    try:
        data, digest = _load_json(path)
    except AuditInputError:
        return {"path": str(path), "exists": True, "signal_date": None,
                "sha256": None, "error": "unreadable"}
    return {
        "path": str(path),
        "exists": True,
        "signal_date": data.get("signal_date"),
        "n_picks": len(data.get("picks") or []),
        "sha256": digest,
        "sha256_16": digest[:16],
    }


def _missing_run(date: str) -> dict[str, Any]:
    return {
        "found": False, "date": date, "closed": False,
        "start_line": None, "end_line": None,
        "record_rc": None, "verify_rc": None,
        "score_rc": None, "picks_rc": None, "paper_rc": None,
        "paper_signal_date": None, "paper_bar_end": None,
        "preflight_rc": None, "archive_rc": None,
        "recorded": [], "no_picks": False, "blocked": False,
        "blocked_reasons": [], "silent_skip": False,
    }


def decide(report: dict[str, Any]) -> tuple[str, int]:
    """把事实判成结论码；顺序很重要——先证「有」，再证「为什么没有」。"""
    run = report["run"]
    date = report["date"]
    if report["ledger"]["target_present"]:
        return "PRESENT", EXIT_CODES["PRESENT"]
    if report.get("trading_day") is False:
        # 周末/休市日没有当日行是正常的；把它判成缺行会把「空跑」记成事故。
        return "NON_TRADING_DAY", EXIT_CODES["NON_TRADING_DAY"]
    if not run["found"]:
        return "MISSING_UNATTRIBUTED", EXIT_CODES["MISSING_UNATTRIBUTED"]
    if run["no_picks"]:
        return "MISSING_NO_PICKS", EXIT_CODES["MISSING_NO_PICKS"]
    if any(rec["added"] and rec["date"] == date for rec in run["recorded"]):
        return "MISSING_APPEND_LOST", EXIT_CODES["MISSING_APPEND_LOST"]
    if run["silent_skip"] and run["paper_signal_date"] != date:
        return "MISSING_STALE_SIGNAL", EXIT_CODES["MISSING_STALE_SIGNAL"]
    if run["blocked"]:
        return "MISSING_UPSTREAM_BLOCKED", EXIT_CODES["MISSING_UPSTREAM_BLOCKED"]
    if run["paper_signal_date"] == date:
        return "MISSING_APPEND_LOST", EXIT_CODES["MISSING_APPEND_LOST"]
    return "MISSING_UNATTRIBUTED", EXIT_CODES["MISSING_UNATTRIBUTED"]


def _findings(report: dict[str, Any], verdict: str) -> list[dict[str, str]]:
    run = report["run"]
    led = report["ledger"]
    picks = report["picks"]
    out: list[dict[str, str]] = []
    if verdict == "PRESENT":
        out.append({"code": "ROW_PRESENT",
                    "text": f"台账已有 {report['date']} 记录，无需归因"})
        return out
    if verdict == "NON_TRADING_DAY":
        out.append({"code": "TRADING_DAY_SKIP",
                    "text": f"{report['date']} 不是交易日，台账无当日行属正常；"
                            "同日的链段只作参考"})
    if run["found"]:
        out.append({"code": "CHAIN_RAN",
                    "text": f"当日链日志段 {run['start_line']}-{run['end_line']} 行，"
                            f"record_rc={run['record_rc']} verify_rc={run['verify_rc']} "
                            f"score_rc={run['score_rc']} picks_rc={run['picks_rc']} "
                            f"paper_rc={run['paper_rc']}"})
    if picks["signal_date"] and picks["signal_date"] != report["date"]:
        out.append({"code": "STALE_SIGNAL_DATE",
                    "text": f"候选 signal_date={picks['signal_date']}，与预期交易日 {report['date']} 不同"})
    if run["paper_bar_end"] and run["paper_bar_end"] != report["date"]:
        out.append({"code": "STALE_PRICE_END",
                    "text": f"台账结算用的行情末日={run['paper_bar_end']}，未覆盖 {report['date']}"})
    if run["silent_skip"]:
        out.append({"code": "IDEMPOTENT_SKIP",
                    "text": f"record_signal 命中已有 (kind, signal_date={run['paper_signal_date']})，"
                            "未追加行，脚本仍返回 0"})
    if report["rewritten_without_row"]:
        out.append({"code": "TOUCH_ONLY_REWRITE",
                    "text": f"台账被重写（settled_at={led['settled_at']}，mtime 会变新），"
                            "但内容只有时间戳变化，没有新行"})
    if run["blocked"]:
        out.append({"code": "UPSTREAM_BLOCKED",
                    "text": f"上游落盘被拦（{len(run['blocked_reasons'])} 行证据，首条："
                            f"{run['blocked_reasons'][0][:120]}）"})
    if run["no_picks"]:
        out.append({"code": "NO_PICKS_FILE", "text": "候选文件缺失，落账分支被跳过（脚本只打一行 stdout）"})
    if not run["found"]:
        out.append({"code": "NO_LOG_SEGMENT", "text": f"日志里没有 {report['date']} 的链段，无法归因"})
    if not run["closed"] and run["found"]:
        out.append({"code": "SEGMENT_OPEN", "text": "该段没有 END 行（链未走完），rc 只能当缺失看"})
    return out


def audit(
    date: str,
    log_path: Path = DEFAULT_LOG,
    ledger_path: Path = DEFAULT_LEDGER,
    picks_path: Path = DEFAULT_PICKS,
    trading_day: bool | None = None,
) -> dict[str, Any]:
    """只读审计：返回可 JSON 序列化的报告；判断与取数分离，方便单测。"""
    if not _DATE_RE.match(date):
        raise AuditInputError(f"--date 必须是 YYYY-MM-DD: {date!r}")
    ledger = _ledger_facts(ledger_path)
    ledger["target_present"] = date in ledger["signal_dates"]
    picks = _picks_facts(picks_path)

    run = _missing_run(date)
    if log_path.exists():
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise AuditInputError(f"读不到日志 {log_path}: {exc}") from exc
        segments = [seg for seg in parse_segments(text) if seg["date"] == date]
        if segments:
            run = summarize_segment(segments[-1])

    settled_date = (ledger.get("settled_at") or "")[:10]
    report: dict[str, Any] = {
        "date": date,
        "trading_day": trading_day,
        "ledger": ledger,
        "picks": picks,
        "run": run,
        "log_path": str(log_path),
        "rewritten_without_row": bool(
            run["found"] and not ledger["target_present"] and settled_date == date),
    }
    verdict, rc = decide(report)
    report["verdict"] = verdict
    report["exit_code"] = rc
    report["findings"] = _findings(report, verdict)
    return report


def render(report: dict[str, Any]) -> str:
    run = report["run"]
    led = report["ledger"]
    picks = report["picks"]
    lines = [
        f"paper 台账缺行归因 · {report['date']}",
        f"判定：{report['verdict']}（rc={report['exit_code']}）"
        f"｜交易日={'是' if report.get('trading_day') else ('否' if report.get('trading_day') is False else '未校验')}",
        "",
        f"台账：{led['path']}｜{led['n_records']} 条｜signal_dates={','.join(led['signal_dates']) or '—'}",
        f"  当日记录：{'有' if led['target_present'] else '无'}｜settled_at={led['settled_at']}"
        f"｜sha256={led['sha256_16']}…",
        f"候选：{picks['path']}｜signal_date={picks.get('signal_date') or '—'}"
        + (f"｜sha256={picks['sha256_16']}…" if picks.get("sha256_16") else "（缺失/不可读）"),
    ]
    if run["found"]:
        lines.append(
            f"当日链：日志 {run['start_line']}-{run['end_line']} 行｜record_rc={run['record_rc']}"
            f" verify_rc={run['verify_rc']} score_rc={run['score_rc']}"
            f" picks_rc={run['picks_rc']} paper_rc={run['paper_rc']}")
        lines.append(
            f"  paper 信号日={run['paper_signal_date'] or '—'}"
            f"｜行情末日={run['paper_bar_end'] or '—'}"
            f"｜幂等跳过={'是' if run['silent_skip'] else '否'}"
            f"｜上游 BLOCKED={'是' if run['blocked'] else '否'}")
    else:
        lines.append("当日链：日志无该日段")
    lines.append("")
    lines.append("归因：" if report["findings"] else "归因：无")
    for item in report["findings"]:
        lines.append(f" - [{item['code']}] {item['text']}")
    return "\n".join(lines)


def _trading_day_flag(date: str) -> bool | None:
    """查离线交易日历；查不到就返回 None（不猜，也不因此把缺行判成事故）。"""
    try:
        from datetime import date as _date

        from utils.trading_calendar import is_trading_day
        return bool(is_trading_day(_date.fromisoformat(date)))
    except Exception:  # noqa: BLE001 — 日历不可用只是少一维判断，不该让审计失败
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="paper 台账缺行归因（只读）")
    parser.add_argument("--date", required=True, help="预期交易日 YYYY-MM-DD")
    parser.add_argument("--log", default=str(DEFAULT_LOG))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--picks", default=str(DEFAULT_PICKS))
    parser.add_argument("--json-out", default=None, help="把报告写成 JSON（可选，唯一的写操作）")
    parser.add_argument("--json", action="store_true", help="stdout 打 JSON 而不是人读文本")
    parser.add_argument("--no-calendar", action="store_true",
                        help="不查交易日历（测试/离线机器用）")
    args = parser.parse_args(argv)

    trading_day = None if args.no_calendar else _trading_day_flag(args.date)
    try:
        report = audit(args.date, Path(args.log), Path(args.ledger), Path(args.picks),
                       trading_day=trading_day)
    except AuditInputError as exc:
        print(f"输入错误：{exc}")
        return 2

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json
          else render(report))
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
