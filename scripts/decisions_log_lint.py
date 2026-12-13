"""decisions_log 行格式 lint（只读）：每条决策记录必须带四件东西，缺项列行号。

AUTONOMY §1.4 的口径是「时间｜决策｜依据（可复现证据）｜影响范围｜回滚方式」，只追加不改旧行；
v2 之后还多了一个隐含要求：**谁干的**。没有 tick 的留痕在事后查不出归属（2026-12-07 多路并行后
「q-185 的提交吞了 q-182 的文件」这种事故只能靠 decisions_log 反查）。所以本 lint 逐条检查：

    1. 时间   —— 行首 2026-12-07 且带 HH:MM（只到日的行无法判断先后）
    2. tick   —— tick:q-1xx / q-1xx / b-1xx / m-main-* / dispatcher / manual 等归属标记
    3. 做了什么 —— 决策字段（时间之后、去掉归属标记）必须有实质内容
    4. 回滚   —— 必须有一句回滚方式（「无需回滚」也算）

为什么单独做这条：log 是 append-only 的，历史行不能改，所以只能先量清楚「哪几行缺什么」，
再给后续新行定闸门（--since 限定窗口 + --strict）。本脚本不改任何文件。

长行会被硬换行拆成几段（续行不以日期开头），因此解析时把续行并回上一条，判在合并后的文本上。

用法：
    python scripts/decisions_log_lint.py                    # 扫全文件，报告模式（始终 rc=0）
    python scripts/decisions_log_lint.py --since 2026-12-07 --strict   # 只闸 12-07 起的新行
    python scripts/decisions_log_lint.py --json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

DATE_RE = re.compile(r"^20\d\d-\d\d-\d\d")
TIME_OF_DAY_RE = re.compile(r"^20\d\d-\d\d-\d\d(?:[T ]\d\d:\d\d)")
TICK_RE = re.compile(
    r"(?:tick:[A-Za-z0-9_.:-]+|q-\d+|b-\d+|m-main[-\w]*|dispatcher[:\w]*|manual|watchdog)",
    re.IGNORECASE,
)
SEP_RE = re.compile(r"｜|\|")
TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|$")
PLACEHOLDER = {"", "-", "--", "—", "无", "n/a", "na", "tbd", "todo", "略", "同上"}
ROLLBACK_RE = re.compile(r"回滚")
ASPECTS = ("time", "tick", "what", "rollback")
ASPECT_CN = {"time": "时间", "tick": "tick/归属", "what": "做了什么", "rollback": "回滚"}


@dataclass
class Entry:
    line_no: int
    lines: List[int]
    text: str
    date: str = ""


@dataclass
class Finding:
    line_no: int
    lines: List[int]
    date: str
    missing: List[str]
    excerpt: str
    detail: str = ""


@dataclass
class EntryCheck:
    entry: Entry
    fields: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    detail: str = ""


def _normalize(line: str) -> str:
    """去掉行首的列表符号/表格竖线，便于判断这条是不是一条新记录的起点。"""
    s = line.strip().lstrip("\ufeff")
    s = re.sub(r"^(?:[-—–•]\s*)", "", s)
    s = re.sub(r"^\|\s*", "", s)
    return s


def is_entry_start(line: str) -> bool:
    s = line.strip()
    if not s or s.startswith("#") or s.startswith(">"):
        return False
    if TABLE_SEP_RE.match(s):
        return False
    return bool(DATE_RE.match(_normalize(s)))


def split_entries(text: str) -> List[Entry]:
    """把硬换行的续行并回上一条记录；返回每条记录的起始行号与合并文本。"""
    entries: List[Entry] = []
    for i, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith(">"):
            continue
        if is_entry_start(raw):
            entries.append(Entry(line_no=i, lines=[i], text=_normalize(s)))
        elif entries:
            entries[-1].lines.append(i)
            entries[-1].text = entries[-1].text + " " + s
        # 出现在第一条记录之前的孤儿行（表格表头等）直接忽略
    for e in entries:
        e.date = e.text[:10]
    return entries


def split_fields(text: str) -> List[str]:
    """按出现次数多的那种竖线切段：全角「｜」与半角「|」在历史上混用过，
    表格行里还会同时出现两种（前半段半角、结尾一句全角「｜回滚：…」）。
    统一按「主分隔符」切，避免把整行切成一两段导致后面所有判据失真。"""
    n_full, n_half = text.count("｜"), text.count("|")
    sep = "｜" if n_full >= n_half and n_full > 0 else ("|" if n_half > 0 else None)
    if sep:
        parts = text.split(sep)
    else:
        parts = [text]
    return [p.strip() for p in parts if p.strip()]


def _meaningful(s: str) -> bool:
    stripped = re.sub(r"[\s\W_]+", "", s, flags=re.UNICODE)
    return stripped.lower() not in PLACEHOLDER and len(stripped) >= 2


def check_entry(entry: Entry) -> EntryCheck:
    chk = EntryCheck(entry=entry, fields=split_fields(entry.text))

    # 1) 时间：行首有日期，且带 HH:MM
    if not TIME_OF_DAY_RE.match(entry.text):
        chk.missing.append("time")
        chk.detail = "行首只有日期、没有 HH:MM 时刻"

    # 2) tick/归属：时间字段之后的前两段里有没有归属标记
    head = "｜".join(chk.fields[1:3]) if chk.fields else entry.text
    if not TICK_RE.search(head):
        chk.missing.append("tick")

    # 3) 做了什么：定位归属段，取它后面那句「决策」判实质内容
    actor_idx: int | None = None
    for idx, part in enumerate(chk.fields[1:3], start=1):
        if TICK_RE.search(part):
            actor_idx = idx
            break
    decision = ""
    if actor_idx is not None:
        rest = TICK_RE.sub("", chk.fields[actor_idx]).strip(" ｜,，:：")
        if rest:
            decision = rest
        elif actor_idx + 1 < len(chk.fields):
            decision = chk.fields[actor_idx + 1]
    elif len(chk.fields) > 1:
        decision = chk.fields[1]
    if not _meaningful(decision):
        chk.missing.append("what")
        if not chk.detail:
            chk.detail = "时间/归属之后没有实质决策内容"

    # 4) 回滚：明写「回滚」的段必须以它为准（「无需回滚」放行，写了「回滚：」却是空的要抓）；
    #    只有一段都没提回滚时，才按 AUTONOMY §1.4 的位次认第 5 段为回滚方式
    rb_fields = [f for f in chk.fields if "回滚" in f]
    if rb_fields:
        rb_ok = any(
            ("无需回滚" in f)
            or _meaningful(f[f.rfind("回滚") + 2:].strip(" ｜,，:："))
            for f in rb_fields
        )
    else:
        rb_ok = len(chk.fields) >= 5 and _meaningful(chk.fields[4])
    if not rb_ok:
        chk.missing.append("rollback")
    return chk


def lint_text(text: str, since: str | None = None) -> tuple[List[EntryCheck], int]:
    entries = split_entries(text)
    in_scope = [e for e in entries if not since or e.date >= since]
    return [check_entry(e) for e in in_scope], len(entries)


def render(checks: Sequence[EntryCheck], total: int, since: str | None, path: str) -> str:
    findings = [c for c in checks if c.missing]
    counts: Dict[str, int] = {a: 0 for a in ASPECTS}
    for c in findings:
        for a in c.missing:
            counts[a] += 1

    lines = ["# decisions_log 行格式 lint（只读）", ""]
    lines.append(f"- 文件：`{path}`")
    lines.append(f"- 解析条目：{total} 条（含硬换行续行合并）")
    lines.append(f"- 检查窗口：{'全部' if not since else '>= ' + since}｜在窗内 {len(checks)} 条")
    lines.append(f"- 缺项条目：{len(findings)} 条")
    lines.append("- 缺项分布：" + "、".join(f"{ASPECT_CN[a]} {counts[a]}" for a in ASPECTS))
    lines.append("")
    if not findings:
        lines.append("VERDICT PASS｜每条都带 时间 / tick / 做了什么 / 回滚。")
        return "\n".join(lines)

    lines.append("VERDICT FLAG｜下列行缺字段（行号为该条记录的起始行，续行一并列出）：")
    lines.append("")
    for c in findings:
        miss = "/".join(ASPECT_CN[a] for a in c.missing)
        ln = str(c.entry.line_no) if len(c.entry.lines) == 1 else f"{c.entry.lines[0]}+{len(c.entry.lines) - 1}"
        extra = f"｜{c.detail}" if c.detail else ""
        lines.append(f"- L{ln}｜{c.entry.date}｜缺 {miss}{extra}｜{c.entry.text[:90]}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="decisions_log 行格式 lint（只读）")
    ap.add_argument("--path", default="reports/decisions_log.md")
    ap.add_argument("--since", default=None, help="只检查 date >= 该日（YYYY-MM-DD）的条目")
    ap.add_argument("--strict", action="store_true", help="窗内有缺项就 rc=1（默认报告模式始终 rc=0）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    p = Path(args.path)
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"READ_ERROR: {exc}", file=sys.stderr)
        return 2

    checks, total = lint_text(text, args.since)
    findings = [c for c in checks if c.missing]

    if args.json:
        payload = {
            "path": str(p),
            "since": args.since,
            "entries_total": total,
            "entries_in_scope": len(checks),
            "findings": [
                {
                    "line_no": c.entry.line_no,
                    "lines": c.entry.lines,
                    "date": c.entry.date,
                    "missing": c.missing,
                    "detail": c.detail,
                    "excerpt": c.entry.text[:160],
                }
                for c in findings
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render(checks, total, args.since, str(p)))

    if args.strict and findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
