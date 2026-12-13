#!/usr/bin/env python
"""ops/cost_column_audit.py — 成本列口径巡检（q-217）。

为什么需要：2026-12-07 q-190 把 ``CURRENT_COST`` 从「单边 27.2bp」改成
「双边 13.615bp / 单位 Σ|Δw|」，q-209 又列出 65 个历史成本列的换算表。
改完 `strategy/` 之外的代码之后，reports/ 里仍有一批表的成本列是按旧乘子
（``0.00272`` / 表头「27.2bp 后」）算的——它们看起来只是「保守一点」，
但把两份报告并排读时，会把「现状成本」算成两倍，进而把「打平点」读反。

本脚本只读，不重算、不改历史报告，回答三个问题：

1. 哪些报告的**成本列**还是旧乘子（``0.00272`` / 「27.2bp 后」）算的；
2. 哪些已经按双边口径（``0.0013615`` / 「13.615bp」/「13.62bp」）重跑过；
3. 哪些同时出现两套写法——需要人看是「口径说明」还是「两个列并存」。

判定只用文件里**能直接看到的证据**（列头字面 / JSON 里的成本常量），
一句话证据就是命中的那句原文，不推断、不拿 mtime 猜。

用法::

    .venv\\Scripts\\python.exe ops/cost_column_audit.py --report
    .venv\\Scripts\\python.exe ops/cost_column_audit.py --json
    .venv\\Scripts\\python.exe ops/cost_column_audit.py --strict   # 有未重跑则退出码 1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "reports" / "cost_column_audit_2026.md"

#: q-190 之后的唯一合法单位：双边 13.615bp / 单位 Σ|Δw| == 0.0013615。
NEW_VALUE = 0.0013615
NEW_TEXT = ("13.615", "13.62bp", "13.62 bp", "13.6bp", "0.0013615")
#: 旧乘子：单边 27.2bp 被当成「每单位」乘进 buyhold_nav（实收翻倍）。
OLD_VALUE = 0.00272
OLD_TEXT = ("27.2bp", "27.2 bp", "27.2BP", "0.00272")
#: 另一套历史假设（16bp，按每单位收，满仓对倒实收 32bp）。不是本条的票，单列不计未重跑。
LEGACY_TEXT = ("16bp 后", "16.0bp 后")

#: 本身就是「口径说明/换算表」的报告，正文必然同时出现两套写法，不算待重跑。
DOC_FILES = {
    "cost_unit_map_2026.md",
    "cost_unit_map_2026.json",
    "cost_unit_bilateral_2026.md",
    "cost_unit_bilateral_2026.json",
    "cost_reconcile_2026.md",
    "decisions_log.md",
    "files_scope_audit_2026-12-06.md",
    "cost_column_audit_2026.md",
    "cost_column_audit_2026.json",
}

#: q-226 口径注记：写在表后的一行，明确这张表的 27.2bp 列到底是
#: 「每轮买卖」（= 13.615bp/单位）还是「旧乘子」（0.00272/单位，实收翻倍）。
#: 表头只写 `27.2bp` 的表无法从字面判，注记是补上的那一句人话；正文里出现
#: `0.00272` 的硬证据优先级低于它——注记是作者显式声明，硬证据可能只是引用。
#: 注记不再只认 q-226 那一种写法（2026-12-07 q-302）：q-301 给 hl_weight 补的是
#: `口径注记（q-301，定性）`，同一句话在别的批次里可能是 `口径注记（q-NNN）`。
#: 只认固定 sentinel 会把「已经定性过的表」继续判成未重跑，所以按前缀认。
NOTE_SENTINEL = "口径注记"
NOTE_NEW = "已重跑"
NOTE_OLD_CHARGED = "未重跑"
NOTE_OLD_REF = "对照"
#: 无生成器 / 本轮不重跑：数字确实是旧乘子，但没法用脚本重算，只能按「对照」读。
#: 与 NOTE_OLD_REF 分开记，报告里要点名「不可当现状成本」的理由。
NOTE_NOGEN = "对照·不可重跑"

_COST_COLUMN = re.compile(r"bp|成本|净超额|打平|年化超额|超额", re.IGNORECASE)
_BP_IN_HEADER = re.compile(r"(?P<num>\d+(?:\.\d+)?)\s*bp", re.IGNORECASE)
#: 列头自述「这是旧列/对照列」，不算该表仍在用旧乘子。
_REFERENCE = re.compile(r"对照|旧|仅为|历史|参考")


def parse_note(text: str) -> str:
    """读 `口径注记（q-NNN…）` 那几行，返回它替「待确认」列定的判决。

    四种写法对应四种判决，**后写的注记优先**（同一份文件可能先由 q-226 定性、
    再由后来的批次补一条更新结论，比如 q-301 给 hl_weight 补的「不重跑」）：

    - ``对照基准`` / ``不可重跑`` / ``不重跑`` / ``不可当现状成本`` / ``只作…对照``
      → 按对照读（NOTE_OLD_REF 或 NOTE_NOGEN，后者说明没有生成器）；
    - ``0.00272`` + ``翻倍`` → 确实按旧乘子算，实收 54.4bp/轮，待重跑；
    - 其余提到 ``13.615`` 的 → 已按双边单位重跑。
    """
    notes = [line for line in text.splitlines() if NOTE_SENTINEL in line]
    for line in reversed(notes):
        if "不可重跑" in line or "不重跑" in line or "不可当现状成本" in line:
            return NOTE_NOGEN
        if "对照基准" in line or re.search(r"只作[^，。；]{0,10}对照", line):
            return NOTE_OLD_REF
        if "0.00272" in line and "翻倍" in line:
            return NOTE_OLD_CHARGED
        if "13.615" in line:
            return NOTE_NEW
    return ""



@dataclass
class Hit:
    """一条命中：哪张表/哪一列、判定、证据原文。"""

    file: str
    table: str
    column: str
    verdict: str  # 已重跑 / 未重跑 / 对照 / 混用
    evidence: str
    line: int = 0

    def as_dict(self) -> dict:
        return {
            "file": self.file,
            "table": self.table,
            "column": self.column,
            "verdict": self.verdict,
            "evidence": self.evidence,
            "line": self.line,
        }


@dataclass
class FileVerdict:
    file: str
    kind: str
    old: int = 0
    new: int = 0
    legacy: int = 0
    confirm: int = 0
    note: str = ""
    hits: list[Hit] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.file in DOC_FILES:
            return "说明"
        if self.old and self.new:
            return "混用"
        if self.old:
            return "未重跑"
        if self.confirm:
            return "待确认"
        if self.new:
            return "已重跑"
        if any(h.verdict in ("对照", NOTE_NOGEN) for h in self.hits):
            return "仅对照"
        return "无关"


def _count_markers(text: str, markers: tuple[str, ...]) -> int:
    low = text.lower()
    return sum(low.count(m.lower()) for m in markers)


def _header_numbers(cell: str) -> list[float]:
    return [float(m.group("num")) for m in _BP_IN_HEADER.finditer(cell)]


def classify_header(cell: str) -> str | None:
    """按列头字面判定：13.615/13.62 → 已重跑；27.2 → 未重跑；16 → 旧假设。

    两种「27.2 但其实是新单位」的写法必须认：
    `27.2bp/轮 后`（每轮买卖 27.2bp = 13.615bp/单位）、`27.2bp 归一`（已归一过的列）。
    否则会把刚按新口径重跑的表判成旧乘子（2026-12-07 freq_ladder/overrun_penalty 实测）。
    """
    nums = _header_numbers(cell)
    if not nums:
        return None
    if any(abs(n - 13.615) < 0.03 or abs(n - 13.62) < 0.03 for n in nums):
        return "已重跑"
    if any(abs(n - 27.2) < 0.05 for n in nums):
        if re.search(r"/轮|轮买卖|每轮|归一", cell):
            return "已重跑"
        return "未重跑"
    if any(abs(n - 16.0) < 0.05 for n in nums):
        return "旧假设16bp"
    return None


def _table_caption(lines: list[str], header_index: int) -> str:
    """表标题取表头之前最近的非空行（多为 `## xxx` 或 `>` 说明）。"""
    for i in range(header_index - 1, -1, -1):
        text = lines[i].strip()
        if text and not text.startswith("|"):
            return text.lstrip("#> ").strip()[:60] or "（无标题）"
    return "（无标题）"


def audit_markdown(path: Path) -> FileVerdict:
    """按「表」判，不按「列」判：同表已有 13.615/13.6 列时，27.2 列是对照列。

    2026-12-07 第一版按全文数 27.2 出现次数，把 71 份报告判成未重跑——包括
    半小时前刚按 13.615bp 重跑的 exec_sellability。第二版按表头字面判又把
    「旧 27.2bp 后（对照列）」当成旧乘子：那几列是新报告特意留下的对账列。
    所以判据收成两条：① 表头里出现 13.615/13.6 列 → 这张表已按新单位重跑，
    其余 27.2 列一律记「对照」；② 表头只有 27.2（且没写「旧/对照」字样）→ 未重跑。
    """
    name = path.name
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    verdict = FileVerdict(file=name, kind="md")
    # 口径说明类报告（含本巡检自己的报告）正文必然复述这些关键词，不参与注记定性，
    # 否则报告会把自己也登记进「已定性」表里。
    note = parse_note(text) if name not in DOC_FILES else ""
    verdict.note = note

    for i, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not any(_COST_COLUMN.search(c) for c in cells):
            continue
        # 只有当这一行像表头（下一行是分隔行）时才逐表判，避免把数据行当表头。
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if not re.fullmatch(r"\|[\s:\-|]+\|", nxt):
            continue
        caption = _table_caption(lines, i)
        new_cells = [c for c in cells if classify_header(c) == "已重跑"]
        old_cells = [c for c in cells if classify_header(c) == "未重跑"]
        legacy_cells = [c for c in cells if classify_header(c) == "旧假设16bp"]
        if new_cells:
            verdict.new += len(new_cells)
            for cell in new_cells:
                verdict.hits.append(Hit(file=name, table=caption, column=cell,
                                        verdict="已重跑", evidence=f"L{i + 1}: {cell}", line=i + 1))
            for cell in old_cells:
                verdict.hits.append(Hit(
                    file=name, table=caption, column=cell, verdict="对照",
                    evidence=f"L{i + 1}: {cell}（同表已有 13.615 列）", line=i + 1))
        elif old_cells:
            marked = [c for c in old_cells if _REFERENCE.search(c)]
            stale = [c for c in old_cells if not _REFERENCE.search(c)]
            # 硬证据：正文里写着 0.00272（旧乘子常量）→ 这列确实按旧乘子算；
            # 只有表头「27.2bp 后」→ 单位可能有歧义（新报告用它表示「每轮买卖」），
            # 不硬判，记「待确认」并附上那句表头，等人在报告里一句话核。
            # q-226 起：作者在表后写的「口径注记（q-226）」优先于 0.00272 字面——
            # 字面可能只是引用旧口径做对照，注记才是这张表自己的声明。
            hard_old = "0.00272" in text
            for cell in stale:
                if note == NOTE_OLD_REF:
                    label = NOTE_OLD_REF
                elif note == NOTE_NOGEN:
                    # 旧乘子的数字动不了（没有生成器），只能在报告里定成「对照」，
                    # 但这不是「已重跑」：结论段与注记表都会点名理由。
                    label = NOTE_NOGEN
                elif note == NOTE_NEW:
                    label = NOTE_NEW
                    verdict.new += 1
                elif note == NOTE_OLD_CHARGED:
                    label = NOTE_OLD_CHARGED
                    verdict.old += 1
                elif hard_old:
                    label = "未重跑"
                    verdict.old += 1
                else:
                    label = "待确认"
                    verdict.confirm += 1
                suffix = f"（口径注记：{label}）" if note else ""
                verdict.hits.append(Hit(file=name, table=caption, column=cell,
                                        verdict=label, evidence=f"L{i + 1}: {cell}{suffix}",
                                        line=i + 1))
            for cell in marked:
                verdict.hits.append(Hit(file=name, table=caption, column=cell,
                                        verdict="对照", evidence=f"L{i + 1}: {cell}", line=i + 1))
        else:
            if legacy_cells:
                verdict.legacy += 1
    return verdict


def _walk_json(node, path: str = "", key: str = ""):
    """产出 (路径, 键名, 值)；只关心数值与字符串。"""
    if isinstance(node, dict):
        for k, val in node.items():
            yield from _walk_json(val, f"{path}.{k}" if path else str(k), str(k))
    elif isinstance(node, list):
        for idx, val in enumerate(node):
            yield from _walk_json(val, f"{path}[{idx}]", key)
    else:
        yield path, key, node


def audit_json(path: Path) -> FileVerdict:
    """json 只认两类硬证据：cost 数值 == 0.00272 / 0.0013615，或**键名**里写着旧列。

    2026-12-07 第一版把字符串值里提到「27.2bp」的 conclusion 也算未重跑，
    结果 gap_band/hold_band 这种已经重跑、只在注释里写「旧乘子列 27.2bp 后」的报告
    被打成未重跑。叙述文字不是成本列，只有数值和列名（键）算。
    """
    name = path.name
    text = path.read_text(encoding="utf-8", errors="replace")
    verdict = FileVerdict(file=name, kind="json")
    try:
        payload = json.loads(text)
    except ValueError as exc:  # 读不出就只按字面数，不留白
        verdict.old = _count_markers(text, OLD_TEXT)
        verdict.new = _count_markers(text, NEW_TEXT)
        verdict.hits.append(Hit(file=name, table="（不可解析）", column="raw",
                                verdict="混用" if verdict.old and verdict.new else "未重跑",
                                evidence=f"JSON 解析失败: {type(exc).__name__}"))
        return verdict

    for key_path, key, value in _walk_json(payload):
        if isinstance(value, bool):
            continue
        if isinstance(value, str):
            # 叙述文字不算成本列；只有「值本身就是旧乘子常量」这种硬写法才算。
            if value.strip() in ("0.00272", "0.00272/单位", "CURRENT_COST=0.00272"):
                verdict.old += 1
                verdict.hits.append(Hit(file=name, table=key_path, column="cost 字符串",
                                        verdict="未重跑",
                                        evidence=f"{key_path}={value!r}"))
            continue
        if not isinstance(value, (int, float)):
            continue
        if abs(float(value) - OLD_VALUE) < 1e-9:
            verdict.old += 1
            verdict.hits.append(Hit(file=name, table=key_path, column="cost 常量",
                                    verdict="未重跑",
                                    evidence=f"{key_path}={value} == 0.00272（旧乘子）"))
        elif abs(float(value) - NEW_VALUE) < 1e-9:
            verdict.new += 1
            verdict.hits.append(Hit(file=name, table=key_path, column="cost 常量",
                                    verdict="已重跑",
                                    evidence=f"{key_path}={value} == 0.0013615（双边）"))
    # 列名（键）里写死旧口径的，也算那一列还在用旧乘子。
    def _keys(node, prefix=""):
        if isinstance(node, dict):
            for k, val in node.items():
                full = f"{prefix}.{k}" if prefix else str(k)
                yield full, str(k)
                yield from _keys(val, full)
        elif isinstance(node, list):
            for idx, val in enumerate(node):
                yield from _keys(val, f"{prefix}[{idx}]")

    for full, key in _keys(payload):
        if not _COST_COLUMN.search(key):
            continue
        if "27.2" in key:
            if _REFERENCE.search(key):
                verdict.hits.append(Hit(file=name, table=full, column=key,
                                        verdict="对照", evidence=f"键名={key!r}（自述旧/对照）"))
                continue
            verdict.old += 1
            verdict.hits.append(Hit(file=name, table=full, column=key,
                                    verdict="未重跑", evidence=f"键名={key!r}（旧列）"))
        elif "13.615" in key or "13.6bp" in key:
            verdict.new += 1
            verdict.hits.append(Hit(file=name, table=full, column=key,
                                    verdict="已重跑", evidence=f"键名={key!r}（双边列）"))
    if verdict.new:
        # 同一份 json 里既有新列又有旧列：旧列按「对照」计（和新单位并排保留的旧口径）。
        for hit in verdict.hits:
            if hit.verdict == "未重跑" and hit.column != "cost 常量":
                hit.verdict = "对照"
        verdict.old = sum(1 for h in verdict.hits if h.verdict == "未重跑")
    if verdict.old and verdict.new and name not in DOC_FILES:
        for hit in verdict.hits:
            if hit.verdict == "未重跑":
                hit.verdict = "混用"
    return verdict


def scan(reports_dir: Path) -> list[FileVerdict]:
    out: list[FileVerdict] = []
    for path in sorted(reports_dir.glob("*.md")):
        out.append(audit_markdown(path))
    for path in sorted(reports_dir.glob("*.json")):
        out.append(audit_json(path))
    return out


def summarize(verdicts: list[FileVerdict]) -> dict:
    counts = {"已重跑": 0, "未重跑": 0, "混用": 0, "待确认": 0, "仅对照": 0, "说明": 0, "无关": 0}
    for v in verdicts:
        counts[v.verdict] = counts.get(v.verdict, 0) + 1
    stale = sorted({v.file for v in verdicts if v.verdict in ("未重跑", "混用")})
    confirm = sorted({v.file for v in verdicts if v.verdict == "待确认"})
    return {"counts": counts, "stale_files": stale, "confirm_files": confirm}


def render_markdown(verdicts: list[FileVerdict], at: str) -> str:
    summary = summarize(verdicts)
    counts = summary["counts"]
    lines = [
        "# 成本列口径巡检（2026-12-07）",
        "",
        f"> 生成：{at}｜命令：`python ops/cost_column_audit.py --report`",
        f"> 口径：q-190 之后唯一合法单位 = 双边 **13.615bp / 单位 Σ|Δw|**（`0.0013615`）；"
        f"旧乘子 = 单边 27.2bp 当每单位用（`0.00272`，满仓对倒实收翻倍）",
        "> 只读：不重算、不改历史报告；`promotion_allowed=false`",
        "",
        "## 结论",
        "",
        f"- 扫到 {len(verdicts)} 个报告：已重跑 {counts['已重跑']}｜"
        f"**未重跑（旧乘子，实收翻倍）{counts['未重跑']}**｜混用 {counts['混用']}｜"
        f"待确认（表头写 27.2 且没有注记）{counts['待确认']}｜"
        f"仅对照 {counts['仅对照']}｜说明 {counts['说明']}｜无关 {counts['无关']}",
        f"- 旧乘子的列分布在 {len(summary['stale_files'])} 个文件："
        + ("、".join(f"`{n}`" for n in summary["stale_files"]) if summary["stale_files"] else "无"),
        "- 「未重跑」来源：文件里能直接看到 `0.00272`（旧乘子常量），或 q-226 口径注记写明"
        "`0.00272`+`翻倍`；只看表头「27.2bp 后」不硬判——新报告也用它表示"
        "「27.2bp/轮买卖 = 13.615bp/单位」，没有注记的仍记「待确认」。",
        f"- 口径注记（任意 `口径注记（q-NNN…）` 行，后写的优先）：{sum(1 for v in verdicts if v.note)} 份文件已定性"
        f"（未重跑 {sum(1 for v in verdicts if v.note == NOTE_OLD_CHARGED)}、"
        f"对照 {sum(1 for v in verdicts if v.note == NOTE_OLD_REF)}、"
        f"对照·不可重跑 {sum(1 for v in verdicts if v.note == NOTE_NOGEN)}、"
        f"已归一 {sum(1 for v in verdicts if v.note == NOTE_NEW)}）。",
        "",
        "## 逐表判定",
        "",
        "| 报告 | 表 / 块 | 列 | 判定 | 证据 |",
        "|---|---|---|---|---|",
    ]
    rows = [h for v in verdicts for h in v.hits]
    rows.sort(key=lambda h: (h.verdict not in ("未重跑", "混用"), h.verdict != "待确认", h.file, h.line))
    for hit in rows:
        ev = hit.evidence.replace("|", "\\|")[:120]
        lines.append(f"| `{hit.file}` | {hit.table} | {hit.column} | **{hit.verdict}** | {ev} |")
    if not rows:
        lines.append("| — | — | — | — | 没有命中任何成本列 |")

    lines += [
        "",
        "## 未重跑清单（登记 backlog 的依据）",
        "",
        "| # | 文件 | 判定 | 一句话证据 |",
        "|---|---|---|---|",
    ]
    idx = 0
    for v in sorted(verdicts, key=lambda x: x.file):
        if v.verdict not in ("未重跑", "混用"):
            continue
        idx += 1
        first = next((h for h in v.hits if h.verdict in ("未重跑", "混用")), None)
        ev = (first.evidence if first else "").replace("|", "\\|")[:110]
        lines.append(f"| {idx} | `{v.file}` | **{v.verdict}** | {ev} |")
    if idx == 0:
        lines.append("| — | 无 | — | 全部已按双边口径重跑 |")

    lines += [
        "",
        "## 待确认清单（表头写 27.2、且没有 `口径注记（q-226）`）",
        "",
        "| # | 文件 | 表 / 列 | 一句话证据 |",
        "|---|---|---|---|",
    ]
    idx = 0
    for v in sorted(verdicts, key=lambda x: x.file):
        if v.verdict != "待确认":
            continue
        idx += 1
        first = next((h for h in v.hits if h.verdict == "待确认"), None)
        ev = (first.evidence if first else "").replace("|", "\\|")[:110]
        cap = (first.table if first else "").replace("|", "\\|")[:60]
        lines.append(f"| {idx} | `{v.file}` | {cap} | {ev} |")
    if idx == 0:
        lines.append("| — | 无 | — | 没有歧义列 |")

    lines += [
        "",
        "## 口径注记（q-NNN，表头 27.2 的一句话定性）",
        "",
        "| # | 文件 | 定性 | 含义 |",
        "|---|---|---|---|",
    ]
    idx = 0
    for v in sorted(verdicts, key=lambda x: x.file):
        if not v.note:
            continue
        idx += 1
        meaning = {
            NOTE_NEW: "27.2bp/轮买卖 = 13.615bp/单位，已归一",
            NOTE_OLD_CHARGED: "0.00272 旧乘子，实收 54.4bp/轮（翻倍），待重跑",
            NOTE_OLD_REF: "旧单位口径的对照基准，只做差值",
            NOTE_NOGEN: "无生成器/本轮不重跑：旧乘子列只作对照，不可当现状成本",
        }.get(v.note, v.note)
        lines.append(f"| {idx} | `{v.file}` | **{v.note}** | {meaning} |")
    if idx == 0:
        lines.append("| — | 无 | — | 还没有文件补注记 |")

    lines += [
        "",
        "## 判据与边界",
        "",
        "- 只认文件里能直接看到的证据：json 里 cost 数值是否等于 `0.00272` / `0.0013615`、"
        "md 里是否写着 `0.00272`、表头是否 `13.615bp`/`13.6bp`。不按 mtime 猜、不重算净值。",
        "- 表头只写 `27.2bp 后`、文件里找不到 `0.00272` 的，一律「待确认」："
        "新报告也用它表示「27.2bp/轮买卖」，一周内新增了三份这样的表，硬判会误伤。",
        "- 「混用」不等于错：口径说明类报告（`cost_unit_map`/`cost_reconcile`/`decisions_log` 等）"
        "本来就要同时写两套写法，单独标为「说明」不计未重跑。",
        "- 表头写 `16bp 后` 的列是另一套历史假设（按每单位收、满仓对倒实收 32bp），"
        "不是本条要清的旧乘子，单列「旧假设16bp」，不并入未重跑。",
        "- 表后的一行 `口径注记（q-NNN…）` 优先于字面证据：写了 `13.615` 判已重跑、"
        "写了 `0.00272`+`翻倍` 判未重跑、写了 `对照基准` 判对照；写了"
        "`不可重跑`/`不重跑`/`不可当现状成本` 判「对照·不可重跑」——数字确实是旧乘子，"
        "但没有生成器可重算，只能当对照读，**不许当现状成本用**。同一份文件多条注记时后写的优先。"
        "没有注记的 27.2 列仍是「待确认」。",
        "- 本报告不修改任何历史报告，也不改 `scripts/` 的公式；重跑在各自脚本里做。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="成本列口径巡检（只读 reports/）")
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None)
    ap.add_argument("--json", action="store_true", help="打印机器可读结果")
    ap.add_argument("--strict", action="store_true", help="有未重跑/混用则退出码 1")
    args = ap.parse_args(argv)

    from datetime import datetime

    verdicts = scan(Path(args.reports))
    summary = summarize(verdicts)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        path.write_text(render_markdown(verdicts, stamp), encoding="utf-8")
        summary["report"] = str(path)
    if args.json:
        print(json.dumps({**summary,
                          "files": [{"file": v.file, "kind": v.kind, "verdict": v.verdict,
                                     "old": v.old, "new": v.new, "note": v.note,
                                     "hits": [h.as_dict() for h in v.hits]}
                                    for v in verdicts]},
                         ensure_ascii=False, indent=2))
    else:
        c = summary["counts"]
        print(f"已重跑 {c['已重跑']}｜未重跑 {c['未重跑']}｜混用 {c['混用']}｜"
              f"待确认 {c['待确认']}｜仅对照 {c['仅对照']}｜说明 {c['说明']}｜无关 {c['无关']}")
        for name in summary["stale_files"]:
            print(f"  未重跑: {name}")
        for name in summary["confirm_files"]:
            print(f"  待确认: {name}")
        if summary.get("report"):
            print(f"报告: {summary['report']}")
    if args.strict and summary["stale_files"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
