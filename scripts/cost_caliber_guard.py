#!/usr/bin/env python3
"""scripts/cost_caliber_guard.py — 成本口径单位护栏（q-828，只读巡检）。

要回答的问题：**报告里还有多少地方把 27.2bp/轮 和 13.6bp/单位 当同一个数用？**
本仓库的成本有两个轴（`reports/cost_unit_bridge_2026.md` q-233 定死）：

    bp/轮（= bp/单边 = 一轮对倒，两腿都算） = bp/单位（= bp/双边单位）× 2
    现状 1 tick：13.6bp/单位 = 27.2bp/轮

q-098 纠过的那个错（27.2 单边减 26.1 双边，得出「已越界 1.1bp」）就是这两个轴
混用。本脚本只**扫**，不改任何历史报告：把 ``reports/**/*.md`` 与 ``reports/**/*.json``
按句/表行切开，同一段里同时出现两种轴标签时判三件事：

* ``EQUAL_AXIS``：27.2bp/轮 与 27.2bp/单位 这样**同数不同轴**——两轴差 2 倍，
  数字相等只可能是把其中一边的单位写错（或漏了 ×2）；
* ``MISSING_X2``：27.2bp/轮 与 13.6bp/单位 紧挨着并列（gap ≤ 40 字），数值确实
  差 2 倍，但整段找不到 ×2 / ÷2 / 两倍 / 翻倍 / 一半 之类的换算说明——读者无从
  判断哪个是轮、哪个是单位，等于把换算藏起来；
* ``AXIS_EQUATION``：用 ``=`` / ``即`` / ``等于`` / ``就是`` 把两个不同轴的数字
  明写成相等，且比值不是 2（含上面的同数情形之外的其他错配）。

刻意不做的事：不猜「这个数到底是哪个轴」、不改历史结论、不读底稿 CSV、不重跑
回测。历史报告是证据，改正文等于改数据；新报告要卡口径时直接把 rc 当闸门。

返回码（验收口径）::

    0  扫完，无命中
    1  有命中（每条打 ``文件:行号`` + 规则名 + 片段）
    2  报告目录不存在 / 不可读

用法::

    .venv\\Scripts\\python.exe scripts/cost_caliber_guard.py
    .venv\\Scripts\\python.exe scripts/cost_caliber_guard.py --json
    .venv\\Scripts\\python.exe scripts/cost_caliber_guard.py --reports-dir X

豁免：某行是「某条具体路径的点值，正文别处已给换算」时，在该行写
``<!-- cost-caliber:ignore -->``（单独一行则豁免下一非空行，写在行尾则豁免本行）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = PROJECT_ROOT / "reports"

IGNORE_MARK = "cost-caliber:ignore"

#: 两轴标签：轮/单边/对倒 是「一轮对倒」轴；单位/双边(单位) 是 Σ|Δw| 轴
ROUND_LABELS = ("轮", "单边", "一轮", "一轮对倒", "对倒")
UNIT_LABELS = ("双边单位", "单位", "双边")

#: 一个带轴标签的 bp 数：27.2bp/轮、13.615 bp/双边单位、8.00bp/双边 …
_NUM_LABEL_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*bp\s*/\s*(" + "|".join(
        sorted(ROUND_LABELS + UNIT_LABELS, key=len, reverse=True)
    ) + r")"
)

#: 换算说明的写法（出现任意一个就认为「没藏换算」）
_CONVERT_RE = re.compile(
    r"(?:×\s*2|X\s*2|x\s*2|\*\s*2|两倍|二倍|2\s*倍|双倍|翻倍|翻一倍"
    r"|÷\s*2|/\s*2|除以\s*2|折半|一半|减半|换算|折成|折算)"
)

#: 「把两边写成相等」的连接词
_EQUAL_RE = re.compile(r"(?:=|＝|即|等于|等同于|也就是|就是)")

#: 一句的切分（表行整行算一段）
_SEGMENT_SPLIT_RE = re.compile(r"[。；;！!？?\n]")

#: 表行开头
_TABLE_ROW_RE = re.compile(r"\s*\|")

#: gap 上限（字）：两个带标签的数超过这个距离就不认定为「并列/对照」
PAIR_GAP = 40
#: 比值容差：认为「差 2 倍」的区间
RATIO_LO, RATIO_HI = 1.95, 2.05
#: 认为「同数」的相对容差（27.2 vs 27.23 也算同数）
EQUAL_REL_TOL = 0.005
EQUAL_ABS_TOL = 0.10

HIT_RULES = ("EQUAL_AXIS", "MISSING_X2", "AXIS_EQUATION")


@dataclass(frozen=True)
class Hit:
    path: str
    lineno: int
    rule: str
    detail: str
    snippet: str

    def render(self) -> str:
        return f"HIT {self.path}:{self.lineno} [{self.rule}] {self.detail}｜{self.snippet}"


def _axis(label: str) -> str:
    return "round" if label in ROUND_LABELS else "unit"


def _segments(line: str) -> list[str]:
    """表行整行一段；普通句子按 。；; 切开（保留位置靠调用方回查原文）。"""
    if _TABLE_ROW_RE.match(line):
        return [line]
    return [s for s in _SEGMENT_SPLIT_RE.split(line) if s.strip()]


def _labeled_numbers(segment: str) -> list[tuple[float, str, str, int, int]]:
    """返回 (数值, 标签, 轴, 起, 止)。"""
    out = []
    for m in _NUM_LABEL_RE.finditer(segment):
        try:
            val = float(m.group(1))
        except ValueError:  # pragma: no cover - 正则已限死数字
            continue
        label = m.group(2)
        out.append((val, label, _axis(label), m.start(), m.end()))
    return out


def _is_equal(a: float, b: float) -> bool:
    return abs(a - b) <= max(EQUAL_ABS_TOL, EQUAL_REL_TOL * max(abs(a), abs(b)))


def _ratio(a: float, b: float) -> float:
    hi, lo = max(a, b), min(a, b)
    if lo <= 0:
        return float("inf")
    return hi / lo


#: 连接词之间允许夹的噪声字符（括号、空格、引号、强调号等）
_BETWEEN_NOISE = " \t（）()「」『』《》[]【】*`_—-,，:："


def _joined(between: str) -> bool:
    """两个数之间的文字是否只是「= / 即 / 等于」这层薄连接。

    只夹几个标点才算——「16bp/单位（旧假设）与 13.615bp/单位（…= 27.2bp/轮）」
    这种中间隔着一整句的，不能因为句子后段有 ``=`` 就当等式。
    """
    core = "".join(ch for ch in between if ch not in _BETWEEN_NOISE)
    if not _EQUAL_RE.search(core):
        return False
    return len(core) <= 6


def scan_segment(segment: str) -> list[tuple[str, str]]:
    """对一段文本判规则，返回 [(rule, detail)]。纯函数，便于单测。"""
    nums = _labeled_numbers(segment)
    if len(nums) < 2:
        return []
    hits: list[tuple[str, str]] = []
    seen: set[tuple[str, int, int]] = set()

    for i, (v1, l1, ax1, s1, e1) in enumerate(nums):
        for v2, l2, ax2, s2, e2 in nums[i + 1:]:
            if ax1 == ax2:
                continue
            gap = s2 - e1
            if gap > PAIR_GAP:
                continue
            between = segment[e1:s2]
            key = ("pair", s1, s2)
            if key in seen:
                continue
            seen.add(key)

            if _is_equal(v1, v2):
                hits.append((
                    "EQUAL_AXIS",
                    f"{v1:g}bp/{l1} 与 {v2:g}bp/{l2} 同数不同轴（两轴差 2 倍，"
                    f"数字相等只可能是单边当双边写）",
                ))
                continue

            joined = _joined(between)
            if joined and not (RATIO_LO <= _ratio(v1, v2) <= RATIO_HI):
                hits.append((
                    "AXIS_EQUATION",
                    f"把 {v1:g}bp/{l1} 与 {v2:g}bp/{l2} 写成相等，"
                    f"但比值 {_ratio(v1, v2):.2f}≠2（换算只允许 ×2 / ÷2）",
                ))
                continue

            if (joined and RATIO_LO <= _ratio(v1, v2) <= RATIO_HI
                    and not _CONVERT_RE.search(segment)):
                hits.append((
                    "MISSING_X2",
                    f"{v1:g}bp/{l1} = {v2:g}bp/{l2} 差 2 倍却写成同一件事，"
                    f"整段无 ×2/÷2 换算说明（读者分不出哪个是轮、哪个是单位）",
                ))
    return hits


def scan_lines(lines: Iterable[str], path: str) -> list[Hit]:
    """逐行扫一个文件（行号 1 起）。"""
    hits: list[Hit] = []
    ignore_next = False
    for idx, raw in enumerate(lines, start=1):
        line = raw.rstrip("\n")
        if IGNORE_MARK in line:
            if line.strip().startswith("<!--") and line.strip().endswith("-->"):
                ignore_next = True
            continue
        if ignore_next and line.strip():
            ignore_next = False
            continue
        for seg in _segments(line):
            for rule, detail in scan_segment(seg):
                hits.append(Hit(
                    path=path,
                    lineno=idx,
                    rule=rule,
                    detail=detail,
                    snippet=seg.strip()[:160],
                ))
    return hits


def scan_file(path: Path, root: Path | None = None) -> list[Hit]:
    label = str(path.relative_to(root)) if root is not None else str(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ReportDirError(f"读不了 {label}：{exc}") from exc
    return scan_lines(text.splitlines(), label.replace("\\", "/"))


class ReportDirError(Exception):
    """报告目录/文件不可读——rc=2。"""


def collect(reports_dir: Path) -> list[Path]:
    if not reports_dir.is_dir():
        raise ReportDirError(f"报告目录不存在：{reports_dir}")
    files = sorted(
        p for p in reports_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".md", ".json")
    )
    return files


def scan(reports_dir: Path) -> tuple[list[Hit], int]:
    files = collect(reports_dir)
    all_hits: list[Hit] = []
    for p in files:
        all_hits.extend(scan_file(p, reports_dir))
    return all_hits, len(files)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="成本口径单位护栏：扫 bp/轮 与 bp/单位 错配（只读）"
    )
    ap.add_argument("--reports-dir", default=str(DEFAULT_REPORTS),
                    help="报告根目录（默认仓库 reports/）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args(argv)

    try:
        hits, scanned = scan(Path(args.reports_dir))
    except ReportDirError as exc:
        print(f"ERROR rc=2 {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({
            "scanned_files": scanned,
            "hits": [
                {"path": h.path, "line": h.lineno, "rule": h.rule,
                 "detail": h.detail, "snippet": h.snippet}
                for h in hits
            ],
            "rc": 1 if hits else 0,
        }, ensure_ascii=False, indent=1))
        return 1 if hits else 0

    for h in hits:
        print(h.render())
    by_rule = {r: sum(1 for h in hits if h.rule == r) for r in HIT_RULES}
    rule_txt = " / ".join(f"{k}={v}" for k, v in by_rule.items())
    files_hit = len({h.path for h in hits})
    print(f"SUMMARY scanned={scanned} files hits={len(hits)} files_with_hits={files_hit} "
          f"({rule_txt})")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
