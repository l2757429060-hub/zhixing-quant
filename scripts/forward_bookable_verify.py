#!/usr/bin/env python3
"""scripts/forward_bookable_verify.py — 首条快照入账一键核验器（q-756，三口径串联）

落盘之后只跑这一条命令，就能回答「目标日的 forward 快照到底能不能入账」。
三个口径**串成与门**，任何一口径不过都判不可入账：

1. **q-751 入账判据**（``scripts/forward_first_snapshot_audit.py`` 的 ``scan``+``classify``）：
   ``backfill=0``、``predicted_at`` 同日且不早于 16:00（``GATE_CLOSE_TIME``）、picks 四个数据日
   字段与 ``trade_date`` 同源、``predictions.consensus`` 非空。
2. **q-747 结构审计**（``scripts/forward_snapshot_audit.py`` 的 ``audit``）：必备字段齐、同源、
   每只 pick 在当日日线里有可用 bar、无同日双写——rc 必须 0。
3. **台账口径**（``pipeline.forward_ledger.forward_eligible``）：``backfill=0`` 且 ``predicted_at``、
   归档生成日都不晚于 ``trade_date``，且该记录必须已经在台账里。

口径不另写：三处判据全部从原实现取，本文件只做串联与自报。

输出一行 ``BOOKABLE`` / ``UNBOOKABLE`` / ``NOT_FOUND``（输入不可读时 ``UNREADABLE``），
外加三段证据路径（快照文件#序号+sha256 / 台账路径+run_id / ``pipeline/forward_ledger.py:forward_eligible``）。
``--detail`` 追加逐条缺口，``--json`` 给机器读。

退出码::

    0 BOOKABLE   三口径全部通过
    1 UNBOOKABLE 目标日有快照/记录，但至少一口径不过
    2 输入不可读  --date 非法 / 台账读不出 / 扫描根全部不可用
    3 NOT_FOUND  扫描根与台账都没有目标日的记录（不伪造）

只读：不写台账、不改 data/、不跑引擎；只有显式 ``--evidence-json`` 才落一份证据包。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_bookable_verify.py --date 2026-12-08
    .venv\\Scripts\\python.exe scripts\\forward_bookable_verify.py            # 取最新一天
    .venv\\Scripts\\python.exe scripts\\forward_bookable_verify.py --date 2026-12-08 --detail
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = Path(__file__).resolve().parent

from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 唯一口径

RC_BOOKABLE = 0
RC_UNBOOKABLE = 1
RC_UNREADABLE = 2
RC_NOT_FOUND = 3

STATE_BOOKABLE = "BOOKABLE"
STATE_UNBOOKABLE = "UNBOOKABLE"
STATE_NOT_FOUND = "NOT_FOUND"
STATE_UNREADABLE = "UNREADABLE"

DEFAULT_ROOTS = ("data/forward", "data/reports", "reports")
DEFAULT_LEDGER = "data/reports/forward_ledger/daily_snapshots.json"
DEFAULT_DATA_DIR = "data"

FORWARD_ELIGIBLE_EVIDENCE = "pipeline/forward_ledger.py:forward_eligible"


def _load_sibling(module_name: str, filename: str):
    """按文件路径加载兄弟脚本（scripts/ 不是包，且要避免与同名模块混淆）。"""
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS / filename)
    if spec is None or spec.loader is None:  # pragma: no cover — 文件缺失才会走到
        raise ImportError(f"加载不出 {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_first_audit = _load_sibling("forward_first_snapshot_audit_for_bookable",
                             "forward_first_snapshot_audit.py")
_structure_audit = _load_sibling("forward_snapshot_audit_for_bookable",
                                 "forward_snapshot_audit.py")


def _as_date(value: Any) -> date | None:
    text = str(value or "").strip()[:10]
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _snap_label(item: Any) -> str:
    loc = f"{item.path}#{item.index}" if item.index is not None else str(item.path)
    return f"{loc} sha256={item.sha256[:16]}"


def _reason_kinds(reasons: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for reason in reasons:
        kind = str(reason.get("kind") or "unknown")
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def _fmt_counts(counts: dict[str, int]) -> str:
    return "、".join(f"{k}×{v}" for k, v in sorted(counts.items())) or "无"


def _snapshots_for(findings: Sequence[Any], target: str) -> list[Any]:
    return [f for f in findings if str(f.record.get("trade_date") or "")[:10] == target]


def run(target_date: str | None = None,
        roots: Iterable[str | Path] | None = None,
        ledger: str | Path | None = None,
        data_dir: str | Path | None = None) -> dict[str, Any]:
    """三口径串联核验；返回结果字典（``rc`` 与 ``line`` 是给调用方/CLI 的）。"""
    root_paths = [Path(p) if Path(p).is_absolute() else ROOT / p
                  for p in (roots if roots is not None else DEFAULT_ROOTS)]
    ledger_path = Path(ledger) if ledger is not None and Path(str(ledger)).is_absolute() \
        else ROOT / (ledger if ledger is not None else DEFAULT_LEDGER)
    data_path = Path(data_dir) if data_dir is not None and Path(str(data_dir)).is_absolute() \
        else ROOT / (data_dir if data_dir is not None else DEFAULT_DATA_DIR)

    result: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "target": None,
        "state": None,
        "rc": None,
        "roots": [str(p) for p in root_paths],
        "ledger": str(ledger_path),
        "data_dir": str(data_path),
        "gates": {},
        "credit": None,
        "blockers": [],
    }

    target: str | None = None
    if target_date is not None:
        parsed = _as_date(target_date)
        if parsed is None:
            return _finish(result, STATE_UNREADABLE, RC_UNREADABLE,
                           [{"kind": "date_argument_invalid", "value": target_date}])
        target = parsed.isoformat()
        result["target"] = target

    existing = [p for p in root_paths if p.exists()]
    if not existing:
        return _finish(result, STATE_UNREADABLE, RC_UNREADABLE,
                       [{"kind": "roots_missing", "roots": [str(p) for p in root_paths]}])

    # 口径 2 的读入先做：台账读不出就直接是不可读，不再往下猜。
    records, ledger_error = _structure_audit.load_ledger(ledger_path)
    if records is None:
        return _finish(result, STATE_UNREADABLE, RC_UNREADABLE,
                       [{"kind": "ledger_unreadable", "detail": ledger_error}])

    findings, scan_warnings = _first_audit.scan(existing)
    result["gates"]["first_snapshot"] = {
        "warnings": scan_warnings,
        "evidence": [str(p) for p in existing],
    }

    if target is None:
        candidates = {str(f.record.get("trade_date") or "")[:10] for f in findings}
        candidates |= {str(r.get("trade_date") or "")[:10] for r in records}
        parsed_dates = [d for d in (_as_date(c) for c in candidates) if d is not None]
        if not parsed_dates:
            result["gates"]["first_snapshot"]["rc"] = RC_NOT_FOUND
            result["gates"]["first_snapshot"]["snapshots"] = 0
            result["gates"]["first_snapshot"]["eligible"] = 0
            return _finish(result, STATE_NOT_FOUND, RC_NOT_FOUND, [{"kind": "no_records_any_date"}])
        target = max(parsed_dates).isoformat()
        result["target"] = target
        result["target_source"] = "latest"

    # 口径 1：q-751 五项判据，只取目标日
    same_751 = _snapshots_for(findings, target)
    for item in same_751:
        item.reasons = _first_audit.classify(item.record)
    eligible_751 = [f for f in same_751 if f.eligible]
    gate1_rc = RC_BOOKABLE if eligible_751 else (RC_UNBOOKABLE if same_751 else RC_NOT_FOUND)
    result["gates"]["first_snapshot"].update({
        "rc": gate1_rc,
        "snapshots": len(same_751),
        "eligible": len(eligible_751),
        "snapshots_evidence": [_snap_label(f) for f in same_751],
        "reason_kinds": _reason_kinds([r for f in same_751 for r in f.reasons]),
        "reason_detail": [r for f in same_751 for r in f.reasons],
    })

    # 口径 2：q-747 结构审计（自带 rc 0/1/2，2 已在上面处理）
    structure = _structure_audit.audit(ledger_path, data_path, target)
    if structure.get("rc") == RC_UNREADABLE:
        return _finish(result, STATE_UNREADABLE, RC_UNREADABLE,
                       [{"kind": "structure_unreadable", "detail": structure.get("error")}])
    result["gates"]["structure"] = {
        "rc": structure.get("rc"),
        "records": structure.get("records"),
        "forward": structure.get("forward"),
        "gap_count": len(structure.get("gaps") or []),
        "reason_kinds": _reason_kinds(structure.get("gaps") or []),
        "reason_detail": structure.get("gaps") or [],
        "evidence": str(ledger_path),
    }

    # 口径 3：台账真实前瞻口径（pipeline 唯一实现）
    ledger_same = [r for r in records if str(r.get("trade_date") or "")[:10] == target]
    eligible_forward = [r for r in ledger_same if forward_eligible(r)]
    gate3_pass = bool(eligible_forward)
    result["gates"]["forward_eligible"] = {
        "rc": RC_BOOKABLE if gate3_pass else RC_UNBOOKABLE,
        "records": len(ledger_same),
        "eligible": len(eligible_forward),
        "evidence": FORWARD_ELIGIBLE_EVIDENCE,
        "checks": [
            {
                "run_id": r.get("run_id"),
                "backfill": r.get("backfill"),
                "predicted_at": r.get("predicted_at"),
                "archive_generated_at": (r.get("data_cutoff") or {}).get("archive_generated_at"),
            }
            for r in ledger_same
        ],
    }

    if not same_751 and not ledger_same:
        return _finish(result, STATE_NOT_FOUND, RC_NOT_FOUND,
                       [{"kind": "no_record_for_date", "trade_date": target}])

    blockers: list[dict[str, Any]] = []
    if not eligible_751:
        blockers.append({"gate": "q-751", "kinds": _reason_kinds(
            [r for f in same_751 for r in f.reasons]), "snapshots": len(same_751)})
    if structure.get("rc") != RC_BOOKABLE:
        blockers.append({"gate": "q-747", "rc": structure.get("rc"),
                         "kinds": _reason_kinds(structure.get("gaps") or [])})
    if not gate3_pass:
        blockers.append({"gate": "forward_eligible", "records": len(ledger_same),
                         "detail": "台账里没有该日 backfill=0 且时间戳不晚于 trade_date 的记录"
                         if ledger_same else "台账里没有该日记录"})

    if blockers:
        return _finish(result, STATE_UNBOOKABLE, RC_UNBOOKABLE, blockers)

    # 三口径全过：挑一条同时在 751 与台账口径里都合格的记录作为入账凭据
    credit = None
    for finding in eligible_751:
        run_id = finding.record.get("run_id")
        match = next((r for r in eligible_forward
                      if run_id and r.get("run_id") == run_id), None)
        if match is None and len(eligible_forward) == 1:
            match = eligible_forward[0]
        if match is not None:
            credit = {
                "run_id": match.get("run_id"),
                "trade_date": target,
                "predicted_at": match.get("predicted_at"),
                "backfill": match.get("backfill"),
                "snapshot": str(finding.path),
                "record_index": finding.index,
                "sha256": finding.sha256,
                "mtime": finding.mtime,
                "picks": len((match.get("predictions") or {}).get("consensus") or []),
            }
            break
    result["credit"] = credit
    if credit is None:
        # 理论到不了：751 eligible 的 run_id 与台账 eligible 必须对上，否则判不可入账更诚实。
        return _finish(result, STATE_UNBOOKABLE, RC_UNBOOKABLE,
                       [{"gate": "identity", "detail": "751 可入账快照与台账可入账记录 run_id 对不上"}])
    return _finish(result, STATE_BOOKABLE, RC_BOOKABLE, [])


def _finish(result: dict[str, Any], state: str, rc: int,
            blockers: list[dict[str, Any]]) -> dict[str, Any]:
    result["state"] = state
    result["rc"] = rc
    result["blockers"] = blockers
    result["line"] = render_line(result)
    return result


def _evidence(result: dict[str, Any]) -> str:
    """三段证据路径：快照文件 / 台账 / pipeline 口径。"""
    credit = result.get("credit") or {}
    if credit:
        snap = f"{credit['snapshot']}#{credit['record_index']}" \
            if credit.get("record_index") is not None else str(credit.get("snapshot"))
        snap = f"{snap} sha256={str(credit.get('sha256') or '')[:16]}"
    else:
        gate1 = result.get("gates", {}).get("first_snapshot") or {}
        paths = list(gate1.get("snapshots_evidence") or [])
        if not paths:
            roots = list(gate1.get("evidence") or result.get("roots") or [])
            paths = ["、".join(roots) + "（目标日无源指纹）"]
        snap = "、".join(paths)
    ledger = str(result.get("ledger"))
    if credit.get("run_id"):
        ledger = f"{ledger}#{credit['run_id']}"
    return f"{snap} ; {ledger} ; {FORWARD_ELIGIBLE_EVIDENCE}"


def render_line(result: dict[str, Any]) -> str:
    state = result["state"]
    target = result.get("target") or "（未定）"
    head = f"{state} {target}"
    gates = result.get("gates") or {}
    gate1 = gates.get("first_snapshot") or {}
    gate2 = gates.get("structure") or {}
    gate3 = gates.get("forward_eligible") or {}

    if state == STATE_BOOKABLE:
        credit = result.get("credit") or {}
        return (f"{head}｜快照 {gate1.get('snapshots', 0)} 条/可入账 {gate1.get('eligible', 0)} 条"
                f"｜q-751 过｜q-747 rc=0｜forward_eligible=1"
                f"｜run_id={credit.get('run_id')}｜picks={credit.get('picks')}"
                f"｜evidence: {_evidence(result)}")

    if state == STATE_NOT_FOUND:
        kinds = _fmt_counts(_reason_kinds(result.get("blockers") or []))
        return (f"{head}｜快照 0 条、台账 0 条｜{kinds}｜不伪造"
                f"｜evidence: {_evidence(result)}")

    if state == STATE_UNREADABLE:
        kinds = _fmt_counts(_reason_kinds(result.get("blockers") or []))
        return (f"{head}｜输入不可读｜{kinds}｜evidence: {_evidence(result)}")

    # UNBOOKABLE
    bits = []
    if gate1.get("rc") not in (None, RC_BOOKABLE):
        bits.append(f"q-751={_fmt_counts(gate1.get('reason_kinds') or {})}")
    else:
        bits.append(f"q-751 过（{gate1.get('eligible', 0)} 条）")
    bits.append(f"q-747 rc={gate2.get('rc')} gaps={gate2.get('gap_count', 0)}"
                + (f"（{_fmt_counts(gate2.get('reason_kinds') or {})}）"
                   if gate2.get("reason_kinds") else ""))
    bits.append(f"forward_eligible={gate3.get('eligible', 0)}")
    return (f"{head}｜快照 {gate1.get('snapshots', 0)} 条/可入账 {gate1.get('eligible', 0)} 条"
            f"｜{'｜'.join(bits)}｜evidence: {_evidence(result)}")


def _detail_lines(result: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    gate1 = (result.get("gates") or {}).get("first_snapshot") or {}
    for reason in gate1.get("reason_detail") or []:
        extra = ", ".join(f"{k}={v}" for k, v in reason.items() if k != "kind")
        lines.append(f"GAP[751] {reason['kind']}" + (f"（{extra}）" if extra else ""))
    gate2 = (result.get("gates") or {}).get("structure") or {}
    for gap in gate2.get("reason_detail") or []:
        parts = [str(gap.get("kind"))]
        for key in ("trade_date", "run_id", "code", "name", "field", "value", "detail"):
            if gap.get(key) not in (None, ""):
                parts.append(f"{key}={gap[key]}")
        lines.append("GAP[747] " + "｜".join(parts))
    for blocker in result.get("blockers") or []:
        lines.append("BLOCK " + "｜".join(f"{k}={v}" for k, v in blocker.items()))
    for warning in gate1.get("warnings") or []:
        lines.append(f"WARN {warning}")
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="首条快照入账一键核验器（三口径串联，只读）")
    parser.add_argument("--date", dest="target_date", default=None,
                        help="目标 trade_date（YYYY-MM-DD）；省略则取扫描根与台账里最新的一天")
    parser.add_argument("--roots", default=",".join(DEFAULT_ROOTS),
                        help="逗号分隔的快照扫描根（默认 data/forward,data/reports,reports）")
    parser.add_argument("--ledger", default=DEFAULT_LEDGER, help="forward 台账路径")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="日线根目录")
    parser.add_argument("--detail", action="store_true", help="追加逐条缺口明细")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--evidence-json", default=None,
                        help="可选：把完整证据包写到这个路径（默认不写）")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    roots = [part.strip() for part in args.roots.split(",") if part.strip()]
    result = run(args.target_date, roots, args.ledger, args.data_dir)

    if args.evidence_json:
        out = Path(args.evidence_json)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print(result["line"])
        if args.detail:
            for line in _detail_lines(result):
                print(line)
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
