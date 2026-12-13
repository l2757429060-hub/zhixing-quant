#!/usr/bin/env python3
"""scripts/breakeven_claim_lint.py — 『打平点 / 安全边际』引用规范 lint（q-584 → q-621）

要回答的问题：**报告里还有多少地方把打平点/安全边际写成一个没有区间的裸数字？**

为什么这是个问题：`reports/breakeven_phase_robust_2026.md`（q-569）把 4 持有期 × 21 起始日
= 84 格打平点摆开，参照窗从 -84.9 到 +57.4bp、p25~p75 -20.0~+1.7bp。26.1bp 落在这张分布的第
95 百分位，cost_grid 报的「安全边际 -1.1bp」只有四分位宽的 5%——拿 1.1bp 的精度判「已越界」，
是在相位噪声里读小数点。同一句「打平点 63.2bp」换一条相邻构造（日历月末 +20.2 / 20 交易日
-34.8）就能差几十 bp，读者却只看到那个点。

本脚本只**扫**不改：不改历史正文、不改任何数字，只出「文件:行:原文」清单 + 一句建议改写。
历史报告是证据，改正文等于改数据；新报告拿 `--strict` 当闸门。

判据（写死在这里，报告里照抄）：

* **红（裸写单点）**：正文里 `打平点/打平/安全边际 <数字>bp`，同一句（按 。；; 切句）里既没有
  区间标记（`~ ～ 至 到 区间 分位 百分位 四分位 ± 极差 范围 带 pXX`），也没有对比/相邻构造
  （`→ vs 抬到 降到 从…到`），也没有出处（`reports/`、`q-xxx`、`读自`、`见`、`口径`、`落盘`、
  `构造`、`来源`、`依据`、`cost_grid`、`alpha_power`、`hold_band`、`breakeven`）。
* **不判红（只统计）**：标题/小标题（`#` 开头）、表格行（`|` 开头，口径责任在表头与表题）、
  对账/容差行（`容差`、`对账`、`判定`、`一致`、`锚点复现`）。
* **豁免标记**：`<!-- breakeven-lint:ignore -->` 单独一行 → 豁免**下一条非空行**；
  写在行尾 → 豁免**本行**。只用于「这一条是某条具体路径的点值、正文别处已给区间」的场合。

q-621 起建议不再硬编码：**数字先回底稿**（`data/reports/breakeven_refs_2026.csv`，q-605 产出）
按值匹配一行，再按正文里的**构造名**与**单位**判三件事：

1. 照抄底稿的 `citable_form`（数值 + 原生单位 + = 换算后的另一把尺子 + 调仓日历 + 窗口）；
2. **单位错配**：正文按 bp/轮引用、底稿这行却是 bp/单位（或反之）→ 直接给出同尺子的那个数；
3. **构造对不上**：正文说「日历月末」「买入持有」「现状口径」，底稿这行却是别的构造 →
   报「底稿里这条构造是 X / Y，不是这个数」。
4. 区间：打平点行附带 `reports/breakeven_phase_robust_2026.json` 的 84 格 p25~p75 / p5~p95，
   值落在 84 格范围内时另算它排第几百分位（数是从落盘 84 格数出来的，不插值、不外推）。

CSV 在 `data/`（被 .gitignore），克隆后可能不在 → 自动回退 `scripts/breakeven_refs_table.py`
的 `REFS` 常量，两者列名一致；都取不到就退回旧版通用建议（不编造底稿）。

用法（仓库根目录）::

    .venv\\Scripts\\python.exe scripts\\breakeven_claim_lint.py
    .venv\\Scripts\\python.exe scripts\\breakeven_claim_lint.py --report reports/breakeven_claim_lint_2026.md
    .venv\\Scripts\\python.exe scripts\\breakeven_claim_lint.py --strict    # 有裸写单点 → rc=1
    .venv\\Scripts\\python.exe scripts\\breakeven_claim_lint.py --refs data/reports/breakeven_refs_2026.csv

退出码：0=扫完（默认，清单一律不判红）；1=``--strict`` 且仍有裸写单点；2=报告目录不存在。
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = ROOT / "reports"
DEFAULT_REPORT = ROOT / "reports" / "breakeven_claim_lint_2026.md"
#: 引用底稿（q-605 生成；data/ 在 .gitignore 里，缺失时回退生成脚本的 REFS）
DEFAULT_REFS_CSV = ROOT / "data" / "reports" / "breakeven_refs_2026.csv"
REFS_TABLE_PY = ROOT / "scripts" / "breakeven_refs_table.py"
#: 84 格相位分布（q-569），区间建议的唯一来源
DEFAULT_PHASE_JSON = ROOT / "reports" / "breakeven_phase_robust_2026.json"

#: 严格相邻：关键词后面直接跟数字+bp（中间只允许空白、markdown 强调符、`:`/`=`、`为/是/约/只有/仅/达`）
#: 不做「12 字以内随便找」，否则「打平点还有多远，所以「16bp」」会把成本假设当成打平点值。
_EMP = r"[\s*`_]*"  # 空白 + markdown 强调符
CLAIM_RE = re.compile(
    r"(?P<kw>打平(?:点)?|安全边际)"
    rf"{_EMP}(?:[:：=＝]{_EMP})?"
    rf"(?:为|是|约|只有|仅|达|仍有|余量|已到|在)?{_EMP}"
    rf"(?P<val>[+\-−–]?\d+(?:\.\d+)?){_EMP}(?:bp|BP)(?!\s*的)"
)
#: 对比/前后成对写法：`打平点 20.2 → 20.2bp`、`打平点 58.2bp vs 63.2bp`
PAIR_RE = re.compile(
    rf"(?:打平(?:点)?|安全边际){_EMP}(?:[:：=＝]{_EMP})?"
    rf"(?:为|是|约)?{_EMP}(?P<a>[+\-−–]?\d+(?:\.\d+)?){_EMP}(?:bp|BP)?{_EMP}"
    r"(?:→|->|vs|VS|~|～|至|到|抬到|降到)[\s]*"
    rf"(?P<b>[+\-−–]?\d+(?:\.\d+)?){_EMP}(?:bp|BP)"
)

INTERVAL_RE = re.compile(
    r"[~～]|区间|分位|百分位|四分位|±|极差|宽度|范围|p\d{1,2}(?!\d)|[+\-−–]?\d+(?:\.\d+)?\s*[~～至到]\s*[+\-−–]?\d"
)
PAIR_MARK_RE = re.compile(r"→|->|vs|VS|抬到|降到")
SOURCE_RE = re.compile(
    r"reports/|q-\d{3}|读自|见\s?`|口径|落盘|构造|来源|详见|依据|复算|重算|互证|"
    r"cost_grid|alpha_power|hold_band|breakeven|month_end|cost_fidelity|capacity_2026"
)
#: 标注只在命中值前后这么多个字符内才算（否则一行里远处的「2025-07~2026-12」会把单点洗白）
ANNOT_WINDOW = 60
RECONCILE_RE = re.compile(r"容差|对账|判定|一致|锚点复现|复现")
MARKER_RE = re.compile(r"<!--\s*breakeven-(?:claim-)?lint\s*[:：]\s*ignore\s*-->")
MARKER = "<!-- breakeven-lint:ignore -->"

CLAUSE_SEP = re.compile(r"[。；;]")

#: 底稿单位（与 scripts/breakeven_refs_table.py 一致）
PER_UNIT = "bp/单位Σ|Δw|"
PER_ROUND = "bp/轮买卖"
#: 值匹配容差：25.8 / 26.1 差 0.3、26.1 / 27.2 差 1.1，0.15 不会把相邻口径并成一条
REF_TOL = 0.15
UNIT_PER_UNIT_RE = re.compile(r"bp\s*/\s*单位|每单位|单位\s*Σ|单位Σ|Σ\|Δw\|")
UNIT_PER_ROUND_RE = re.compile(r"bp\s*/\s*轮|每轮|轮买卖|bp\s*/\s*round")

#: 构造名 → 底稿候选。第三项是 ref_id 列表；空列表 = 「底稿里没有这条构造的落盘数」。
CONSTRUCTION_KEYS: list[tuple[str, re.Pattern[str], tuple[str, ...]]] = [
    (
        "日历月末月度",
        re.compile(r"日历月末|月末日历|month_end|月末\s*调仓"),
        ("be_alpha_power_monthly", "be_quarterly_cost_grid_monthly"),
    ),
    (
        "买入持有",
        re.compile(r"买入持有|buyhold|buy-hold|不调仓"),
        ("be_cost_grid_buyhold_zero",),
    ),
    (
        "现状口径（1 tick 滑点 + 万三佣金）",
        re.compile(r"现状口径|1\s*tick|实测成本|当前成本|万三"),
        ("cost_measured_current",),
    ),
    (
        "20 交易日计数器",
        re.compile(r"20\s*个?\s*交易日"),
        (),
    ),
]

#: 审计自己的产物不算被审计对象（否则每次重跑都把上一版列进红名单，数字自我循环）
SELF_REPORTS = frozenset({DEFAULT_REPORT.name})
#: 追加型决策日志：改它的措辞就是改历史，天然不进 lint 范围
SKIP_REPORTS = frozenset({"decisions_log.md"})

_CACHE: dict[str, object] = {}


# ---------------------------------------------------------------- 底稿 / 区间

def _load_table_module():
    spec = importlib.util.spec_from_file_location(
        "breakeven_refs_table_fallback", REFS_TABLE_PY)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_refs(path: Path | str = DEFAULT_REFS_CSV) -> list[dict[str, str]]:
    """读底稿：CSV 优先；CSV 缺失（data/ 被 gitignore）时回退生成脚本的 REFS。"""
    p = Path(path)
    if p.is_file():
        try:
            with p.open(encoding="utf-8", newline="") as fh:
                rows = [dict(r) for r in csv.DictReader(fh) if r.get("ref_id")]
        except (OSError, csv.Error):
            rows = []
        if rows:
            return rows
    try:
        mod = _load_table_module()
        return [dict(r) for r in mod.build_rows()] if mod else []
    except Exception:  # 回退也不能把 lint 打挂
        return []


def refs_source(path: Path | str = DEFAULT_REFS_CSV) -> str:
    """底稿来源的一句话，写进报告与 stdout，别让读者以为是硬编码。"""
    p = Path(path)
    if p.is_file() and load_refs(path):
        return f"CSV `{p.as_posix().replace(str(ROOT.as_posix()) + '/', '')}`（{len(load_refs(path))} 行）"
    refs = load_refs(path)
    if refs:
        return (f"**回退** `scripts/breakeven_refs_table.py` 的 REFS（{len(refs)} 行）——"
                f"CSV 缺失（data/ 在 .gitignore）")
    return "**无底稿**（CSV 与脚本 REFS 都取不到，建议退回通用句式）"


def load_phase(path: Path | str = DEFAULT_PHASE_JSON) -> dict[str, object] | None:
    """读 q-569 的 84 格相位分布：区间百分位 + 原始 84 个数（算排名用）。"""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        ref = data["stats"]["reference"]
        pooled = ref["pooled"]["anchor"]
        cells = [float(v) for tier in ref["by_tier"] for v in tier["be_bp"].values()]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not cells:
        return None
    window = ref.get("window") or []
    return {
        "n": len(cells),
        "cells": cells,
        "p5": pooled.get("p5"),
        "p25": pooled.get("p25"),
        "p75": pooled.get("p75"),
        "p95": pooled.get("p95"),
        "min": pooled.get("min"),
        "max": pooled.get("max"),
        "window": "~".join(window) if len(window) == 2 else "",
    }


def rank_pctl(phase: dict[str, object], value: float) -> float:
    """该值在 84 格里的百分位 = 小于等于它的格子占比（与 JSON 的 anchor_pctile 同口径）。"""
    cells = [float(c) for c in phase["cells"]]  # type: ignore[index]
    le = sum(1 for c in cells if c <= float(value) + 1e-9)
    return 100.0 * le / len(cells)


def phase_text(phase: dict[str, object] | None, value: float | None = None) -> str:
    if not phase or phase.get("p25") is None or phase.get("p75") is None:
        return ""
    p5, p95 = phase.get("p5"), phase.get("p95")
    text = (f"{phase['n']} 格相位分布 p25~p75 {float(phase['p25']):.1f}~{float(phase['p75']):+.1f}bp")
    if p5 is not None and p95 is not None:
        text += f"、p5~p95 {float(p5):.1f}~{float(p95):+.1f}bp"
    if phase.get("window"):
        text += f"（参照窗 {phase['window']}"
        text += "，`reports/breakeven_phase_robust_2026.md`）"
    else:
        text += "（`reports/breakeven_phase_robust_2026.md`）"
    if value is not None and phase.get("min") is not None and phase.get("max") is not None \
            and float(phase["min"]) <= float(value) <= float(phase["max"]):
        text += f"，该值排第 {rank_pctl(phase, value):.1f} 百分位"
    return text


def refs_default() -> list[dict[str, str]]:
    if "refs" not in _CACHE:
        _CACHE["refs"] = load_refs()
    return _CACHE["refs"]  # type: ignore[return-value]


def phase_default() -> dict[str, object] | None:
    if "phase" not in _CACHE:
        _CACHE["phase"] = load_phase()
    return _CACHE["phase"]  # type: ignore[return-value]


def _to_float(value: object) -> float | None:
    try:
        return float(str(value).replace("−", "-").replace("–", "-").replace("—", "-"))
    except (TypeError, ValueError):
        return None


def match_ref(value: object, refs: list[dict[str, str]] | None = None) -> dict[str, str] | None:
    """数字 → 底稿的一行（容差 REF_TOL）。成对写法（`a→b`）不匹配。"""
    if "→" in str(value):
        return None
    refs = refs_default() if refs is None else refs
    v = _to_float(value)
    if v is None:
        return None
    for r in refs:
        rv = _to_float(r.get("value"))
        if rv is not None and abs(v - rv) <= REF_TOL:
            return r
    return None


def classify_unit(text: str) -> str | None:
    """正文这句话按哪把尺子读：bp/单位Σ|Δw| / bp/轮买卖；两句都出现（或在换算句里）→ None。"""
    if not text:
        return None
    per_unit = bool(UNIT_PER_UNIT_RE.search(text))
    per_round = bool(UNIT_PER_ROUND_RE.search(text))
    if per_unit and not per_round:
        return PER_UNIT
    if per_round and not per_unit:
        return PER_ROUND
    return None


def match_construction(text: str) -> tuple[str, tuple[str, ...]] | None:
    if not text:
        return None
    for label, pattern, ids in CONSTRUCTION_KEYS:
        if pattern.search(text):
            return label, ids
    return None


# ---------------------------------------------------------------- 判定

def _clause_span(line: str, start: int, end: int) -> tuple[int, int]:
    """返回命中所在的句子（按 。；; 切）的 [left, right) 偏移。"""
    left = 0
    for m in CLAUSE_SEP.finditer(line, 0, start):
        left = m.end()
    right = len(line)
    for m in CLAUSE_SEP.finditer(line, end):
        right = m.start()
        break
    return left, right


def _annotation_window(line: str, start: int, end: int) -> str:
    """命中值前后 ANNOT_WINDOW 个字符，且不越出所在句子。"""
    left, right = _clause_span(line, start, end)
    return line[max(left, start - ANNOT_WINDOW): min(right, end + ANNOT_WINDOW)]


def extract_claims(line: str) -> list[dict[str, object]]:
    """抽一行里的打平点/安全边际数值（严格相邻 + 前后成对两种写法）。"""
    hits: list[dict[str, object]] = []
    spans: list[tuple[int, int]] = []
    for m in CLAIM_RE.finditer(line):
        hits.append({"keyword": m.group("kw"), "value": m.group("val"),
                     "raw": m.group(0), "pair": False,
                     "start": m.start(), "end": m.end()})
        spans.append((m.start(), m.end()))
    for m in PAIR_RE.finditer(line):
        # 已经被严格相邻那条吃掉的区间不重复计
        if any(s <= m.start() < e for s, e in spans):
            continue
        hits.append({"keyword": "打平点/安全边际", "value": f"{m.group('a')}→{m.group('b')}",
                     "raw": m.group(0), "pair": True,
                     "start": m.start(), "end": m.end()})
    return hits


def classify_line(line: str, next_line_marked: bool = False) -> dict[str, object]:
    """给一行定性：red / annotated / exempt / table / heading / reconcile / none。"""
    stripped = line.strip()
    hits = extract_claims(line)
    base: dict[str, object] = {
        "line": line.rstrip("\n"),
        "claims": hits,
        "tier": "none",
        "reason": "",
        "marker_inline": bool(MARKER_RE.search(line)),
        "clause": "",
    }
    if not hits:
        return base
    if next_line_marked or MARKER_RE.search(line):
        base["tier"] = "exempt"
        base["reason"] = "豁免标记"
        return base
    if stripped.startswith("#"):
        base["tier"] = "heading"
        base["reason"] = "标题/小标题"
        return base
    if stripped.startswith("|"):
        base["tier"] = "table"
        base["reason"] = "表格行（口径在表头/表题）"
        return base
    if RECONCILE_RE.search(line):
        base["tier"] = "reconcile"
        base["reason"] = "对账/容差/复现行"
        return base

    claim = hits[0]
    m = CLAIM_RE.search(line) or PAIR_RE.search(line)
    left, right = _clause_span(line, m.start(), m.end()) if m else (0, len(line))
    win = _annotation_window(line, m.start(), m.end()) if m else line
    clause = line[left:right]
    base["clause"] = clause
    head = line[:60]
    if claim["pair"]:
        base["tier"] = "annotated"
        base["reason"] = "前后成对（→/vs），已给出对比"
    elif INTERVAL_RE.search(win):
        base["tier"] = "annotated"
        base["reason"] = "同句有区间标记"
    elif PAIR_MARK_RE.search(win):
        base["tier"] = "annotated"
        base["reason"] = "同句有对比/相邻构造"
    elif SOURCE_RE.search(clause) or SOURCE_RE.search(head):
        # 出处可以写在句子开头（「同一口径下：…」）或整行行首（「`reports/xxx.json`（…）：…」）
        base["tier"] = "annotated"
        base["reason"] = "同句/行首有出处"
    else:
        base["tier"] = "red"
        base["reason"] = "裸写单点：无区间、无出处"
    return base


def _suggest_from_ref(claim: dict[str, object], ref: dict[str, str], context: str,
                      refs: list[dict[str, str]], phase: dict[str, object] | None) -> str:
    parts = [f"底稿 `{ref['ref_id']}`：照抄「{ref['citable_form']}」"]
    unit_in_text = classify_unit(context)
    if unit_in_text and unit_in_text != ref.get("unit"):
        fixed = ref.get("value_per_round_bp") if unit_in_text == PER_ROUND else ref.get("value_per_unit_bp")
        parts.append(
            f"**单位错配**：正文按「{unit_in_text}」读，底稿这行原生单位是 {ref.get('unit')}"
            f"（同尺子应为 {fixed} {unit_in_text}）")
    construction = match_construction(context)
    if construction:
        label, ids = construction
        if ids and ref.get("ref_id") not in ids:
            others = " / ".join(
                f"{r.get('value')} {r.get('unit')}" for r in refs if r.get("ref_id") in ids)
            parts.append(
                f"**构造对不上**：正文说「{label}」（底稿 {others}），"
                f"这个数是「{ref.get('rebalance_calendar')}」")
    if ref.get("kind") == "cost":
        parts.append("这是**成本**不是打平点——别和打平点直接相减，同尺子对照见底稿 note")
    value = _to_float(ref.get("value"))
    interval = phase_text(phase, value) if ref.get("kind") == "breakeven" else ""
    if interval:
        parts.append(f"区间：{interval}")
    if ref.get("note"):
        parts.append(f"底稿注：{ref['note']}")
    return "；".join(parts) + "。"


def suggest(claim: dict[str, object], context: str = "",
            refs: list[dict[str, str]] | None = None,
            phase: dict[str, object] | None = None) -> str:
    """一句话改写建议：先回底稿（值 + 构造名 + 单位），取不到才退回通用句式。"""
    refs = refs_default() if refs is None else refs
    phase = phase_default() if phase is None else phase
    value = str(claim["value"])
    ref = match_ref(value, refs)
    if ref is not None:
        return _suggest_from_ref(claim, ref, context, refs, phase)

    construction = match_construction(context)
    if construction:
        label, ids = construction
        candidates = [r for r in refs if r.get("ref_id") in ids]
        if candidates:
            vals = " / ".join(f"{r.get('value')} {r.get('unit')}" for r in candidates)
            interval = phase_text(phase)
            tail = f"对上之后再补区间（{interval}）" if interval else "对上之后再补区间"
            return (f"构造「{label}」在底稿里是 {vals}，不是 {value}bp：要么改数字、要么改构造名，"
                    f"{tail}。")
        return (f"底稿里没有构造「{label}」的落盘数——先补底稿"
                f"（`scripts/breakeven_refs_table.py` 加一行、再回读源 JSON），现在这句别引用。")

    return (f"给「{claim['keyword']} {claim['value']}bp」补三件事之一：①区间（同构造 p25~p75 或 "
            f"p5~p95）；②构造（月度/季度/持有期、哪套净值）；③出处（`reports/xxx.md`，q-xxx）；"
            f"若确实只指一条路径，写「单点，仅该路径」并给出处。")


def scan_file(path: Path, refs: list[dict[str, str]] | None = None,
              phase: dict[str, object] | None = None) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    refs = refs_default() if refs is None else refs
    phase = phase_default() if phase is None else phase
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    pending = False  # 上一条非空行是「单独一行的豁免标记」
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            continue  # 空行不消费豁免标记
        row = classify_line(line, next_line_marked=pending)
        pending = False
        if row["claims"]:
            row["file"] = path.name
            row["lineno"] = i
            row["suggest"] = [suggest(c, str(row.get("clause") or line), refs, phase)
                              for c in row["claims"]]
            ref_ids = [match_ref(c["value"], refs) for c in row["claims"]]
            row["ref_ids"] = [r["ref_id"] if r else None for r in ref_ids]
            rows.append(row)
        elif MARKER_RE.search(line) and MARKER_RE.sub("", line).strip() == "":
            pending = True  # 整行只有标记 → 管下一条非空行
    return rows


def scan(reports_dir: Path, refs: list[dict[str, str]] | None = None,
         phase: dict[str, object] | None = None,
         ) -> tuple[list[dict[str, object]], int, dict[str, list[str]]]:
    """返回 (有命中的行, 扫过的 md 文件数, 底稿每行的『全量提及』清单)。"""
    rows: list[dict[str, object]] = []
    refs = refs_default() if refs is None else refs
    files = 0
    mentions: dict[str, list[str]] = {r["ref_id"]: [] for r in refs}
    for path in sorted(reports_dir.glob("*.md")):
        if path.name in SELF_REPORTS or path.name in SKIP_REPORTS:
            continue
        files += 1
        rows.extend(scan_file(path, refs, phase))
        for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for v in _all_bp_values(line):
                ref = match_ref(v, refs)
                if ref:
                    mentions.setdefault(ref["ref_id"], []).append(f"{path.name}:{i}")
    return rows, files, mentions


def _all_bp_values(line: str) -> list[str]:
    """行内所有 `数字 bp`，用于统计「这处口径总共被提到多少行」。"""
    return re.findall(r"[+\-−–]?(\d+(?:\.\d+)?)\s?bp", line)


def summarize(rows: list[dict[str, object]], files_scanned: int,
              mentions: dict[str, list[str]] | None = None,
              refs: list[dict[str, str]] | None = None) -> dict[str, object]:
    by_tier: dict[str, int] = {}
    for r in rows:
        by_tier[str(r["tier"])] = by_tier.get(str(r["tier"]), 0) + 1
    red = [r for r in rows if r["tier"] == "red"]
    red_files = sorted({str(r["file"]) for r in red})
    mentions = mentions or {}
    refs = refs_default() if refs is None else refs
    confirmed: dict[str, dict[str, object]] = {}
    for ref in refs:
        rid = ref["ref_id"]
        claims: list[dict[str, object]] = []
        for r in rows:
            if rid in (r.get("ref_ids") or []):
                claims.append(r)
        mentioned = mentions.get(rid, [])
        confirmed[rid] = {
            "label": ref.get("value"),
            "unit": ref.get("unit"),
            "kind": ref.get("kind"),
            "citable_form": ref.get("citable_form"),
            "note": ref.get("note"),
            "lines": len(claims),
            "files": sorted({str(r["file"]) for r in claims}),
            "red_lines": len([r for r in claims if r["tier"] == "red"]),
            "mentioned_lines": len(mentioned),
            "mentioned_files": len({m.split(":")[0] for m in mentioned}),
            "positions": mentioned[:8],
        }
    return {
        "files_scanned": files_scanned,
        "lines_with_claim": len(rows),
        "by_tier": by_tier,
        "red_lines": len(red),
        "red_files": red_files,
        "confirmed": confirmed,
    }


def build_report(summary: dict[str, object], rows: list[dict[str, object]],
                 reports_dir: Path, refs_path: Path | str = DEFAULT_REFS_CSV) -> str:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    red = [r for r in rows if r["tier"] == "red"]
    by_tier = summary["by_tier"]
    lines = [
        "# 『打平点 / 安全边际』引用规范 lint（q-584 / q-621）",
        "",
        f"> 生成：{now}｜命令：`.venv\\Scripts\\python.exe scripts/breakeven_claim_lint.py "
        f"--report reports/breakeven_claim_lint_2026.md`",
        f"> 只读：扫 `{reports_dir.name}/*.md`，**不重写任何历史正文、不改任何数字**；"
        "清单只用于提醒与新报告闸门。",
        "",
        "## 一、为什么一句话要单独做 lint",
        "",
        "`reports/breakeven_phase_robust_2026.md`（q-569）把「打平点」拆成 4 持有期 × 21 起始日 = "
        "84 格：参照窗 -84.9~+57.4bp、p25~p75 -20.0~+1.7bp；26.1bp 在里头排第 95 百分位，"
        "「安全边际 -1.1bp」只有四分位宽的 5%。同一个「月度调仓」换一张日历（日历月末 +20.2 / "
        "20 交易日计数器 -34.8）就能差几十 bp。",
        "",
        "所以结论层的规范只有一条：**打平点写区间，单点必须带构造或出处**。"
        "本 lint 就是把没做到这一步的地方列出来，不替任何报告下新结论。",
        "",
        "## 二、判据（三档 + 豁免）",
        "",
        "- **红（裸写单点）**：正文 `打平点/打平/安全边际 <数字>bp`，同句（按 `。；;` 切、"
        "只看命中值前后 60 字）既无区间标记（`~ ～ 至 到 区间 分位 百分位 四分位 ± 极差 范围 带 pXX`），"
        "也无对比/相邻构造（`→ vs 抬到 降到`），也无出处（`reports/`、`q-xxx`、`读自`、"
        "`口径`、`落盘`、`构造`、`来源`、`依据`、`复算`、`重算`、`cost_grid`、`alpha_power`、`hold_band`）。",
        "- **不判红（只统计）**：标题/小标题（`#` 开头）、表格行（`|` 开头）、对账/容差/复现行"
        "（含 `容差`、`对账`、`判定`、`一致`、`锚点复现`）。表格里每个格子本来就是某个构造的一条"
        "路径，按行判会把整张表 100% 判红，口径责任在表头与表题。",
        f"- **豁免标记**：`{MARKER}` 单独一行 → 豁免下一条非空行；写行尾 → 豁免本行。"
        "只用于「正文别处已给区间、这里只是某条路径的点值」。",
        "- **建议回底稿（q-621）**：数值先按 `breakeven_refs_2026.csv` 匹配一行，再按正文的构造名与"
        "单位判单位错配/构造对不上；区间取 `breakeven_phase_robust_2026.json` 的 84 格分位。"
        f"底稿来源：{refs_source(refs_path)}。",
        "",
        "## 三、扫描实数",
        "",
        f"- 扫过 `{reports_dir.name}/*.md`：**{summary['files_scanned']}** 份"
        "（跳过 `decisions_log.md`——追加型日志，改措辞等于改历史；跳过本 lint 自己的产物）。",
        f"- 含打平点/安全边际数值的行：**{summary['lines_with_claim']}** 行。",
        f"- **裸写单点（红）：{summary['red_lines']} 行，分布在 {len(summary['red_files'])} 份报告**。",
        f"- 已标注（区间/对比/出处）：{by_tier.get('annotated', 0)} 行；"
        f"表格行：{by_tier.get('table', 0)}；标题：{by_tier.get('heading', 0)}；"
        f"对账/复现行：{by_tier.get('reconcile', 0)}；豁免标记：{by_tier.get('exempt', 0)}。",
        "",
        "## 四、红名单（文件:行 → 原文 → 建议改写）",
        "",
    ]
    if red:
        lines += ["按报告名排序；建议只给改法，**不改原文**。", ""]
        for r in red:
            text = str(r["line"]).strip()
            if len(text) > 220:
                text = text[:217] + "…"
            lines.append(f"### `{r['file']}:{r['lineno']}`")
            lines.append("")
            lines.append(f"> {text}")
            lines.append("")
            for c, s in zip(r["claims"], r["suggest"]):
                lines.append(f"- `{c['keyword']} {c['value']}bp` → {s}")
            lines.append("")
    else:
        lines += ["（无：所有正文单点都带了区间/构造/出处。）", ""]

    lines += [
        "## 五、底稿四行：每行该怎么引用",
        "",
        "下面四行直接来自引用底稿（`scripts/breakeven_refs_table.py` → "
        "`breakeven_refs_2026.csv`），括号里的数都是落盘的原值，不是本 lint 重算的。"
        "「全量提及」= 正文里出现过这个数的行（含表格/标题），「作为打平点声明」= 被 CLAIM 规则抓到的行。",
        "",
    ]
    interval = phase_text(phase_default())
    if interval:
        lines += [f"区间基线（q-569 参照窗）：{interval}。", ""]
    for rid, stat in summary["confirmed"].items():
        files = "、".join(f"`{f}`" for f in stat["files"][:6]) or "（无）"
        more = "…" if len(stat["files"]) > 6 else ""
        kind = "成本" if stat.get("kind") == "cost" else "打平点"
        lines += [
            f"### {stat['label']}bp（{kind}；全量提及 {stat['mentioned_lines']} 行 / "
            f"{stat['mentioned_files']} 份报告；作为打平点/安全边际声明 {stat['lines']} 行，"
            f"其中裸写 {stat['red_lines']} 行）",
            "",
            f"- `ref_id`：`{rid}`｜原生单位：{stat['unit']}",
            f"- 可引用串：{stat['citable_form']}",
            f"- 声明出处：{files}{more}",
            f"- 底稿注：{stat['note']}",
            "",
        ]

    lines += [
        "## 六、边界",
        "",
        "- 这是**文本口径 lint**，不重算打平点：数字对不对由 `cost_grid_2026` / `alpha_power_2026` / "
        "`breakeven_phase_robust_2026` 各自负责。",
        "- 判据是关键词 + 同句窗口，不做语义判断：一份报告把区间写在别的报告里再引用，这里仍判红——"
        "对读者而言，要跳一次链接才看得到的区间，等于没写。",
        "- 「构造名/单位」按**所在整句**近邻匹配：一句话里同时写了两种构造或两把尺子时，"
        "只报通用建议，不硬判（宁可少报不误报）。",
        "- 只扫 `reports/*.md` 顶层；`reports/*.json` 是脚本产物，不进（模板校验另说）。",
        "- 默认 rc=0（只列清单）；新报告在 CI/自检里用 `--strict`，红一条就 rc=1。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="打平点/安全边际 引用规范 lint（只读）")
    ap.add_argument("--reports", default=str(DEFAULT_REPORTS), help="报告目录，默认 reports/")
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None,
                    help="落盘 markdown（默认不落盘）")
    ap.add_argument("--refs", default=str(DEFAULT_REFS_CSV), help="引用底稿 CSV 路径")
    ap.add_argument("--phase", default=str(DEFAULT_PHASE_JSON), help="84 格相位分布 JSON 路径")
    ap.add_argument("--strict", action="store_true",
                    help="仍有裸写单点时返回 rc=1（给新报告当闸门）")
    ap.add_argument("--show", type=int, default=10, help="stdout 最多列多少条红名单，默认 10")
    args = ap.parse_args(argv)

    reports_dir = Path(args.reports)
    if not reports_dir.is_dir():
        print(f"报告目录不存在：{reports_dir}")
        return 2

    refs = load_refs(args.refs)
    phase = load_phase(args.phase)
    _CACHE["refs"] = refs
    _CACHE["phase"] = phase
    rows, files_scanned, mentions = scan(reports_dir, refs, phase)
    summary = summarize(rows, files_scanned, mentions, refs)
    print("打平点/安全边际 引用规范 lint：")
    print(f"  底稿: {refs_source(args.refs)}｜84 格相位: {'有' if phase else '无'}")
    print(f"  扫过 md: {summary['files_scanned']}"
          f"｜含数值行: {summary['lines_with_claim']}"
          f"｜裸写单点: {summary['red_lines']} 行 / {len(summary['red_files'])} 份")
    print("  分档: " + "、".join(f"{k}={v}" for k, v in sorted(summary["by_tier"].items())))
    for rid, stat in summary["confirmed"].items():
        print(f"  {stat['label']}bp（{rid}）: 全量提及 {stat['mentioned_lines']} 行"
              f"｜声明 {stat['lines']} 行（红 {stat['red_lines']}）")
    red = [r for r in rows if r["tier"] == "red"]
    for r in red[: max(args.show, 0)]:
        text = str(r["line"]).strip()
        print(f"    {r['file']}:{r['lineno']}  {text[:120]}")

    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_report(summary, rows, reports_dir, args.refs), encoding="utf-8")
        print(f"  报告: {out}")

    if args.strict and summary["red_lines"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
