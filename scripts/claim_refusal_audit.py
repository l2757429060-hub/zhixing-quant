#!/usr/bin/env python3
"""claim 拒绝原因分布审计（只读）。

口径按 `ops/queue.py` 协议 v2 的退出码族：7 REFUSE（并发已满）/ 5 TAKEN_BY
（被预留或持有）/ 6 NOT_CLAIMABLE（文件冲突、黑板撞车、未到点、已关闭等）/
4 NOT_FOUND / 3 STALE_OBJECT / 8 NOT_OWNER / 2 MISSING_FILES。

数据源：
- `data/logs/journal.jsonl`：主口径。`claim_refused` 行两种形态——v2 结构化
  `EVT=claim_fail ... rc=... reason=...` 与旧文本行（`并发已满 8/8｜caller=...`）。
  解析复用 `scripts/claim_refused_audit.parse_refusal`，不另造一套口径。
- journal 里另有零散 plaintext `EVT=...` 物理行（并发写撕裂的回声）。这些行与
  JSON 记录按键 (by,id,rc,at) 去重，重复的只计数不重复入账；确属孤儿的才补一条。
- `data/logs/dispatcher_launch_*.log`：派工器会话散文，只做关键词覆盖核对，
  不作占比口径（日志里没有可机读的 claim 退出行）。

只读：不写 queue.json、不写黑板、不碰 journal；唯一的写盘是 `--out` 指定的报告。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from claim_refused_audit import normalize_actor, parse_refusal  # noqa: E402

JOURNAL_DEFAULT = ROOT / "data" / "logs" / "journal.jsonl"
LOG_DIR_DEFAULT = ROOT / "data" / "logs"

FAMILIES = [
    "REFUSE", "TAKEN_BY", "NOT_CLAIMABLE", "NOT_FOUND",
    "STALE_OBJECT", "NOT_OWNER", "MISSING_FILES", "OTHER",
]
FAMILY_LABEL = {
    "REFUSE": "REFUSE（rc=7 并发已满）",
    "TAKEN_BY": "TAKEN_BY（rc=5 被预留/持有）",
    "NOT_CLAIMABLE": "NOT_CLAIMABLE（rc=6 不可认领）",
    "NOT_FOUND": "NOT_FOUND（rc=4 任务不存在）",
    "STALE_OBJECT": "STALE_OBJECT（rc=3 产物全缺）",
    "NOT_OWNER": "NOT_OWNER（rc=8 身份闸）",
    "MISSING_FILES": "MISSING_FILES（rc=2 未带 --files）",
    "OTHER": "OTHER（未归类）",
}
_KW = {
    "REFUSE": ("REFUSE:", "并发已满"),
    "TAKEN_BY": ("TAKEN_BY", "RESERVED_BY", "已被他人持有"),
    "NOT_CLAIMABLE": ("NOT_CLAIMABLE", "文件冲突", "board_clash"),
    "NOT_FOUND": ("NOT_FOUND",),
}
_EVT_KEY = re.compile(
    r"EVT=claim(?:_fail)? by=(?P<by>\S*) id=(?P<id>\S*) rc=(?P<rc>-?\d+) at=(?P<at>\S*)"
)
_CAP = re.compile(r"并发已满 (?P<n>\d+)/(?P<cap>\d+)")


def protocol_family(rec: dict[str, Any]) -> str:
    """(rc, reason) → 协议族。rc 优先，旧文本行按 reason 推断。"""
    rc = rec.get("rc")
    reason = str(rec.get("reason") or "")
    if rc == 7 or "并发已满" in reason:
        return "REFUSE"
    if rc == 5:
        return "TAKEN_BY"
    if rc == 6:
        return "NOT_CLAIMABLE"
    if rc == 4:
        return "NOT_FOUND"
    if rc == 3:
        return "STALE_OBJECT"
    if rc == 8:
        return "NOT_OWNER"
    if "MISSING_FILES" in reason:
        return "MISSING_FILES"
    semantic = str(rec.get("category") or "")
    if semantic == "TAKEN_BY":
        return "TAKEN_BY"
    if semantic in ("OVERLAP", "NOT_YET", "CLOSED"):
        return "NOT_CLAIMABLE"
    if semantic == "NOT_FOUND":
        return "NOT_FOUND"
    return "OTHER"


def refusal_subtype(rec: dict[str, Any], family: str) -> str:
    """族内子类：槽满档位 / 预留 vs 已持有 / 冲突类型。"""
    reason = str(rec.get("reason") or "")
    if family == "REFUSE":
        cap = _CAP.search(reason) or _CAP.search(str(rec.get("detail") or ""))
        return f"cap={cap.group('n')}/{cap.group('cap')}" if cap else "cap=?"
    if family == "TAKEN_BY":
        if reason.startswith("reserved_by_other"):
            return "RESERVED_BY（派工器预占）"
        if reason.startswith("already_in_progress"):
            return "HELD（已被持有）"
        return "TAKEN_BY（未注明）"
    if family == "NOT_CLAIMABLE":
        if reason.startswith("file_conflict") or "文件冲突" in reason:
            return "FILE_CONFLICT"
        if reason.startswith("board_clash") or "撞车" in reason:
            return "BOARD_CLASH"
        if reason.startswith("undeclared_parallel_full"):
            return "UNDECLARED_FULL"
        if reason.startswith("closed:"):
            return "CLOSED:" + reason.split(":", 1)[1][:12]
        if reason.startswith("not_yet"):
            return "NOT_YET"
        return "UNSPECIFIED"
    return family


def load_journal(path: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, int]]:
    """返回（JSON 记录, plaintext EVT 物理行, 行级统计）。坏行只计数不中断。"""
    rows: list[dict[str, Any]] = []
    plain: list[str] = []
    stats = Counter(bad_json=0, other_text=0, blank=0)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows, plain, stats
    for line in text.splitlines():
        s = line.strip()
        if not s:
            stats["blank"] += 1
            continue
        if s.startswith("{"):
            try:
                obj = json.loads(s)
            except ValueError:
                stats["bad_json"] += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                stats["other_text"] += 1
        elif "EVT=claim_fail" in s:
            plain.append(s)
        elif "EVT=claim" in s:
            stats["success_evt"] += 1
        else:
            stats["other_text"] += 1
    return rows, plain, dict(stats)


def _evt_key(text: str) -> tuple[str, str, str, str] | None:
    m = _EVT_KEY.search(text)
    return (m["by"], m["id"], m["rc"], m["at"]) if m else None


def build_events(
    rows: Iterable[dict[str, Any]], plain_lines: Iterable[str]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """把 claim_refused 行统一成事件；plaintext 回声去重，孤儿补录。"""
    meta = Counter(dup_plaintext=0, orphan_plaintext=0, dup_rows=0, ignored_plaintext=0)
    refusals = [r for r in rows if str(r.get("action") or "") == "claim_refused"]
    json_keys = {k for r in refusals if (k := _evt_key(str(r.get("detail") or "")))}
    orphans: list[dict[str, Any]] = []
    for line in plain_lines:
        if "EVT=claim_fail" not in line:
            meta["ignored_plaintext"] += 1
            continue
        key = _evt_key(line)
        if key and key in json_keys:
            meta["dup_plaintext"] += 1
            continue
        if key is None:
            continue
        meta["orphan_plaintext"] += 1
        orphans.append({"ts": key[3], "actor": key[0], "target": key[1],
                        "action": "claim_refused", "detail": line})

    events: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    tagged: list[tuple[dict[str, Any], str]] = [(r, "") for r in refusals]
    tagged += [(r, "plaintext-orphan") for r in orphans]
    for row, source in tagged:
        rec = parse_refusal(row)
        family = protocol_family(rec)
        key = (rec["ts"], rec["target"], normalize_actor(rec["caller"]), str(rec["rc"]))
        if key in seen:
            meta["dup_rows"] += 1
            continue
        seen.add(key)
        if source:
            src = source
        else:
            src = "json-v2" if rec["structured"] else "json-legacy"
        events.append({
            "ts": rec["ts"],
            "day": rec["ts"][:10],
            "target": rec["target"] or "-",
            "caller": rec["caller"] or rec["actor"] or "-",
            "rc": rec["rc"],
            "reason": rec["reason"] or "（无 reason）",
            "family": family,
            "subtype": refusal_subtype(rec, family),
            "source": src,
        })
    return events, dict(meta)


def count_claims(rows: Iterable[dict[str, Any]]) -> int:
    """成功认领条数（action=claim 且 EVT rc=0，按键去重）。"""
    keys: set[tuple[str, str, str, str]] = set()
    for r in rows:
        if str(r.get("action") or "") != "claim":
            continue
        key = _evt_key(str(r.get("detail") or ""))
        if key and key[2] == "0":
            keys.add(key)
    return len(keys)


def is_noise(rec: dict[str, Any]) -> bool:
    """self-test 噪声：actor=smoke 或 target=q-selftest* 不算真实拒绝。"""
    caller = normalize_actor(str(rec.get("caller") or rec.get("actor") or ""))
    target = str(rec.get("target") or "")
    return caller.startswith("smoke") or target.startswith("q-selftest")


def summarize(events: list[dict[str, Any]], claims: int,
              include_noise: bool = False) -> dict[str, Any]:
    noise = [e for e in events if is_noise(e)]
    if not include_noise:
        events = [e for e in events if not is_noise(e)]
    by_family = Counter(e["family"] for e in events)
    by_rc = Counter(str(e["rc"]) for e in events)
    by_day = Counter(e["day"] for e in events)
    subtypes: dict[str, Counter[str]] = defaultdict(Counter)
    for e in events:
        subtypes[e["family"]][e["subtype"]] += 1
    total = len(events)
    locatable = sum(1 for e in events if e["ts"] and e["target"] != "-" and e["caller"] != "-")
    top_targets = Counter(e["target"] for e in events).most_common(8)
    top_callers = Counter(normalize_actor(e["caller"]) for e in events).most_common(8)
    ratios = {
        f: round(by_family.get(f, 0) / total, 4) if total else 0.0 for f in FAMILIES
    }
    return {
        "total_refusals": total,
        "noise": len(noise),
        "claims": claims,
        "attempts": total + claims,
        "refusal_rate": round(total / (total + claims), 4) if (total + claims) else 0.0,
        "by_family": {f: by_family.get(f, 0) for f in FAMILIES},
        "ratios": ratios,
        "by_rc": dict(by_rc),
        "by_day": dict(sorted(by_day.items())),
        "subtypes": {f: dict(subtypes[f]) for f in FAMILIES if subtypes[f]},
        "locatable": locatable,
        "locatable_ratio": round(locatable / total, 4) if total else 0.0,
        "top_targets": top_targets,
        "top_callers": top_callers,
    }


def pick_samples(events: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    """按 (族, 子类) 轮转取样：先保证每个子类有代表，再按时间补足。"""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in sorted(events, key=lambda x: x["ts"]):
        buckets[(e["family"], e["subtype"])].append(e)
    order = sorted(buckets, key=lambda k: (FAMILIES.index(k[0]), k[1]))
    out: list[dict[str, Any]] = []
    while len(out) < limit and any(buckets.values()):
        for key in order:
            if buckets.get(key) and len(out) < limit:
                out.append(buckets[key].pop(0))
    return out


def scan_dispatcher_logs(log_dir: Path) -> dict[str, Any]:
    """散文关键词覆盖核对（不作占比口径）。"""
    files = hits = 0
    fam_hits: Counter[str] = Counter()
    files_hit: set[str] = set()
    for path in sorted(log_dir.glob("dispatcher_launch_*.log")):
        files += 1
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            hits += 1
            for fam, kws in _KW.items():
                if any(k in line for k in kws):
                    fam_hits[fam] += 1
                    files_hit.add(path.name)
    return {"files": files, "lines": hits, "family_hits": dict(fam_hits),
            "files_with_hits": len(files_hit)}


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_markdown(
    summary: dict[str, Any], events: list[dict[str, Any]], samples: list[dict[str, Any]],
    journal_meta: dict[str, int], log_meta: dict[str, Any],
    *, since: str | None, until: str | None, generated: str,
) -> str:
    first_day = events[0]["day"] if events else "?"
    last_day = events[-1]["day"] if events else "?"
    window = f"{since or first_day} ~ {until or last_day}"
    lines = [
        "# claim 拒绝原因分布审计（只读）",
        "",
        f"生成时间：{generated}｜窗口：{window}｜数据源：`data/logs/journal.jsonl` 主口径，"
        "`data/logs/dispatcher_launch_*.log` 仅覆盖核对。",
        "",
        "口径：按 `ops/queue.py` 协议 v2 退出码族分类，解析复用 "
        "`scripts/claim_refused_audit.parse_refusal`；不写队列、不改黑板、不碰 journal。",
        "",
        "## 1. 总览",
        "",
        f"- 拒绝事件 **{summary['total_refusals']}** 条，同窗口成功认领 {summary['claims']} 条，"
        f"拒绝率 **{_pct(summary['refusal_rate'])}**（{summary['total_refusals']}/"
        f"{summary['attempts']} 次尝试）。",
        f"- 可定位样本（ts+target+caller 齐全）**{summary['locatable']}/"
        f"{summary['total_refusals']}（{_pct(summary['locatable_ratio'])}）**；"
        f"self-test 噪声剔除 {summary['noise']} 条（caller=smoke 或 target=q-selftest*）。",
        f"- journal 行体检：坏 JSON {journal_meta.get('bad_json', 0)} 行、其他文本 "
        f"{journal_meta.get('other_text', 0)} 行；plaintext EVT 回声 "
        f"{journal_meta.get('dup_plaintext', 0)} 行与 JSON 记录键重复已剔除，孤儿补录 "
        f"{journal_meta.get('orphan_plaintext', 0)} 行，重复记录剔除 "
        f"{journal_meta.get('dup_rows', 0)} 行。",
        "",
        "| 协议族 | 次数 | 占比 |",
        "|---|---|---|",
    ]
    for fam in FAMILIES:
        n = summary["by_family"].get(fam, 0)
        if n:
            lines.append(f"| {FAMILY_LABEL[fam]} | {n} | {_pct(summary['ratios'][fam])} |")
    lines += ["", "## 2. 族内子类", "", "| 族 | 子类 | 次数 |", "|---|---|---|"]
    for fam, subs in summary["subtypes"].items():
        for sub, n in sorted(subs.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {fam} | {sub} | {n} |")
    lines += ["", "## 3. 按日与 rc 分布", "", "| 日 | 拒绝 |", "|---|---|"]
    for day, n in summary["by_day"].items():
        lines.append(f"| {day} | {n} |")
    lines += ["", "rc 分布：" + "、".join(f"rc={k}:{v}" for k, v in summary["by_rc"].items()) + "。"]
    lines += ["", "拒绝最多的任务：" + "、".join(f"{t}({n})" for t, n in summary["top_targets"]) +
              "。", ""]
    lines += ["拒绝最多的认领方：" + "、".join(f"{c}({n})" for c, n in summary["top_callers"]) + "。", ""]
    lines += ["## 4. 样本（最多 10 条，按族/子类轮转）", "",
              "| # | 时间 | 任务 | 认领方 | rc | 族 | 原因摘要 |", "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(samples, 1):
        reason = s["reason"].replace("|", "/")[:72]
        lines.append(f"| {i} | {s['ts']} | {s['target']} | {s['caller']} | "
                     f"{s['rc']} | {s['family']}/{s['subtype']} | {reason} |")
    lines += [
        "", "## 5. dispatcher 日志交叉核对", "",
        f"- 扫描 `dispatcher_launch_*.log` **{log_meta['files']}** 个文件、{log_meta['lines']} 行；"
        f"含关键词的文件 {log_meta['files_with_hits']} 个。",
        "- 命中（行）：" + ("、".join(f"{k}:{v}" for k, v in log_meta["family_hits"].items()) or "无") + "。",
        "- 结论：日志是派工器会话散文，没有可机读的 `EVT=claim_fail` 行；"
        "占比与样本一律以 journal 为准，日志只用于确认这些拒绝确实在会话里被提到。",
        "", "## 6. 复现", "",
        "```bash",
        "python scripts/claim_refusal_audit.py --out reports/claim_refusal_2026.md",
        "python -m pytest tests/test_claim_refusal_audit.py -q",
        "```",
        "",
        "依赖：`scripts/claim_refused_audit.parse_refusal`（同一 journal 解析口径）。",
    ]
    return "\n".join(lines) + "\n"


def _filter_events(events: list[dict[str, Any]], since: str | None = None,
                   until: str | None = None) -> list[dict[str, Any]]:
    out = events
    if since:
        out = [e for e in out if e["day"] >= since]
    if until:
        out = [e for e in out if e["day"] <= until]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--journal", default=str(JOURNAL_DEFAULT))
    ap.add_argument("--log-dir", default=str(LOG_DIR_DEFAULT))
    ap.add_argument("--since", default=None, help="起始日 YYYY-MM-DD（含）")
    ap.add_argument("--until", default=None, help="结束日 YYYY-MM-DD（含）")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--out", default=None, help="写 Markdown 报告路径")
    ap.add_argument("--skip-logs", action="store_true")
    ap.add_argument("--include-noise", action="store_true",
                    help="把 smoke/q-selftest 自检拒绝也计入（默认剔除）")
    args = ap.parse_args(argv)

    journal = Path(args.journal)
    rows, plain, jstats = load_journal(journal)
    if not rows:
        print(f"INPUT_MISSING: {journal}")
        return 4
    events, emeta = build_events(rows, plain)
    events = _filter_events(events, args.since, args.until)
    if not events:
        print("NO_REFUSALS_IN_WINDOW")
        return 4
    jmeta = {**jstats, **emeta}
    claims = count_claims(rows)
    summary = summarize(events, claims, include_noise=args.include_noise)
    sample_pool = events if args.include_noise else [e for e in events if not is_noise(e)]
    samples = pick_samples(sample_pool, args.samples)
    log_meta = ({"files": 0, "lines": 0, "family_hits": {}, "files_with_hits": 0}
                if args.skip_logs else scan_dispatcher_logs(Path(args.log_dir)))
    generated = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

    print(f"REFUSALS={summary['total_refusals']} CLAIMS={claims} "
          f"RATE={summary['refusal_rate']:.3f} LOCATABLE={summary['locatable']}")
    for fam in FAMILIES:
        if summary["by_family"].get(fam):
            print(f"  {fam:<15} {summary['by_family'][fam]:>4}  {_pct(summary['ratios'][fam])}")
    if args.out:
        Path(args.out).write_text(
            render_markdown(summary, events, samples, jmeta, log_meta,
                            since=args.since, until=args.until, generated=generated),
            encoding="utf-8")
        print(f"WROTE {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
