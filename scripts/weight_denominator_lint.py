"""权重分母标注 lint（只读）：reports/*.md 里出现 weight/权重 + 数字的行，
必须带清楚的分母口径（1/30 成本篮、1/132 打分篮，或 1/入选数）。

为什么需要：同一个「weight」在仓库里有两套分母——成本篮按 30 只等权，打分篮按
132（策略×家族槽位）；报告里只写「权重 0.5」时，读者无法判断 0.5 是占 30 只的
一半还是占 132 槽的一半，事后也没法复算。这个 lint 不改正文，只把缺分母的行
列出来并给出建议补法。

用法：
    python scripts/weight_denominator_lint.py                 # 扫 reports/*.md
    python scripts/weight_denominator_lint.py --reports-dir X --json
退出码：0 无 FLAG / 1 有 FLAG（只读，不改任何文件）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

WEIGHT_RE = re.compile(r"(?i)\bweight\b|权重")
DIGIT_RE = re.compile(r"\d")
DENOM_RE = re.compile(r"1\s*/\s*(?:30|132)\b|1\s*/\s*入选数")

COST_HINTS = ("成本", "cost", "换手", "turnover", "bp", "滑点", "费用")
SCORE_HINTS = ("打分", "分数", "score", "consensus", "因子", "rank", "排名")


@dataclass
class Flag:
    path: str
    line_no: int
    line: str
    suggestion: str


def suggest(line: str) -> str:
    low = line.lower()
    if any(h in low for h in COST_HINTS):
        return "补「1/30（成本篮等权）」"
    if any(h in low for h in SCORE_HINTS):
        return "补「1/132（打分篮槽位）」"
    return "补「1/入选数（当前名单）」或写明 1/30 / 1/132"


def _line_for_check(line: str) -> str:
    """去掉标题、代码片段与 URL 后再判：避免「### 3.1 权重」和文件名里的数字冒充分母缺失。"""
    if line.lstrip().startswith("#"):
        return ""
    s = re.sub(r"`[^`]*`", "", line)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"https?://\S+", "", s)
    return s


def scan_text(text: str, path: str = "<text>") -> List[Flag]:
    flags: List[Flag] = []
    for i, line in enumerate(text.splitlines(), 1):
        checked = _line_for_check(line)
        if not checked or not WEIGHT_RE.search(checked) or not DIGIT_RE.search(checked):
            continue
        if DENOM_RE.search(checked):
            continue
        flags.append(Flag(path=path, line_no=i, line=line.strip()[:160],
                          suggestion=suggest(checked)))
    return flags


def scan_reports(root: str = "reports") -> List[Flag]:
    flags: List[Flag] = []
    base = Path(root)
    for p in sorted(base.glob("*.md")):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        flags.extend(scan_text(text, str(p)))
    return flags


def render(flags: Sequence[Flag], scanned: int) -> str:
    lines = ["# 权重分母标注 lint（只读）", ""]
    lines.append(f"- 扫描 reports/*.md：{scanned} 份")
    lines.append(f"- FLAG：{len(flags)} 行")
    if not flags:
        lines.append("")
        lines.append("VERDICT PASS｜没有「weight/权重 + 数字但没有分母」的行。")
        return "\n".join(lines)
    lines.append("")
    lines.append("VERDICT FLAG｜以下行出现 weight/权重 与数字，但缺 1/30、1/132 或 1/入选数：")
    lines.append("")
    for f in flags:
        lines.append(f"- `{f.path}:{f.line_no}`｜{f.line}｜建议：{f.suggestion}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="权重分母标注 lint（只读）")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    flags = scan_reports(args.reports_dir)
    if args.json:
        print(json.dumps({"flags": [f.__dict__ for f in flags],
                          "count": len(flags)}, ensure_ascii=False, indent=2))
    else:
        scanned = len(list(Path(args.reports_dir).glob("*.md")))
        print(render(flags, scanned))
    return 1 if flags else 0


if __name__ == "__main__":
    raise SystemExit(main())
