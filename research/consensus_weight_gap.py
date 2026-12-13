#!/usr/bin/env python3
"""consensus 的 weight 字段缺口扫描（只读，不改代码、不改判据）。

判据（b-056/b-374）要求快照「字段齐全（…/权重）」并与 selection.json「权重逐位对账」，
但 ``predictions.consensus`` 从 producer 到台账到审计一处都不写持仓权重。脚本只做三件事：
扫出读 consensus 的消费方（文件/函数/列/是否读 weight）、抽查真实台账与归档的 weight
覆盖率、列出「加字段 / 判据删权重」两条路径各自要改的文件与风险。

用法::

    python research/consensus_weight_gap.py [--json | --md reports/consensus_weight_gap_2026.md]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]

#: 扫描范围：只扫代码，不扫 data/reports/docs（那些是产物，不是消费方）。
SCAN_DIRS: tuple[str, ...] = (
    "pipeline", "scripts", "research", "ops", "tests", "core", "backtest", "strategy_lab",
)
SKIP_PARTS: frozenset[str] = frozenset({"__pycache__", ".git", "node_modules", "data", "reports"})

#: consensus 条目已知列（含候选 weight 列名）。列名取 9 列现状 + 3 个候选权重名。
ITEM_FIELDS: tuple[str, ...] = (
    "rank", "code", "name", "composite_score", "score", "strategies",
    "macd_status", "strongest_signal", "industry", "resonance",
    "weight", "position_weight", "target_weight", "weights",
)
WEIGHT_KEYS: tuple[str, ...] = ("weight", "position_weight", "target_weight", "weights")

READ_RE = re.compile(r"""\.get\(\s*["']consensus["']|\[\s*["']consensus["']\s*\]""")
WRITE_RE = re.compile(r"""["']consensus["']\s*:""")
FIELD_RE = re.compile(r"""\.get\(\s*['"]([a-z_]+)['"]|\[\s*['"]([a-z_]+)['"]\s*\]""")
DEF_RE = re.compile(r"^(\s*)def\s+(\w+)")

WINDOW_AFTER = 45          # 从命中的 consensus 行往后看多少行找字段读取
PREDICTIONS_LOOKBACK = 15  # 往上多少行找 "predictions" 上下文


# ── 代码扫描 ─────────────────────────────────────────────────────────────────

def _iter_py(root: Path) -> Iterable[Path]:
    for name in SCAN_DIRS:
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(root)
            if any(part in SKIP_PARTS for part in rel.parts):
                continue
            yield path


def _skip_line(line: str) -> bool:
    """注释与纯文档行不参与消费方统计。"""
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _has_predictions(lines: Sequence[str], index: int) -> bool:
    same = lines[index]
    if "predictions" in same:
        return True
    start = max(0, index - PREDICTIONS_LOOKBACK)
    return any("predictions" in lines[i] for i in range(start, index))


def _enclosing_func(lines: Sequence[str], index: int) -> str:
    for j in range(index, max(-1, index - 300), -1):
        match = DEF_RE.match(lines[j])
        if match and len(match.group(1)) <= 8:
            return match.group(2)
    return ""


def _window_end(lines: Sequence[str], index: int) -> int:
    limit = min(len(lines), index + WINDOW_AFTER)
    for j in range(index + 1, limit):
        match = DEF_RE.match(lines[j])
        if match and not match.group(1):
            return j
    return limit


def _fields_in(lines: Sequence[str], start: int, end: int) -> set[str]:
    fields: set[str] = set()
    for line in lines[start:end]:
        for match in FIELD_RE.finditer(line):
            name = match.group(1) or match.group(2)
            if name in ITEM_FIELDS:
                fields.add(name)
    return fields


def scan_file(path: Path, root: Path) -> dict[str, Any] | None:
    """扫一个文件；返回 None 表示它不是 predictions.consensus 的读写方。"""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    sites: list[dict[str, Any]] = []
    roles: set[str] = set()
    fields: set[str] = set()
    for i, line in enumerate(lines):
        if _skip_line(line) or "consensus" not in line:
            continue
        if not _has_predictions(lines, i):
            continue
        read = bool(READ_RE.search(line))
        write = bool(WRITE_RE.search(line))
        if not read and not write:
            continue
        role = "read+write" if (read and write) else ("read" if read else "write")
        roles.add(role)
        sites.append({"line": i + 1, "func": _enclosing_func(lines, i), "role": role})
        if read:
            fields |= _fields_in(lines, max(0, i - 3), _window_end(lines, i))
    if not sites:
        return None
    rel = path.relative_to(root).as_posix()
    scope = "test" if rel.startswith("tests/") else "prod"
    return {
        "file": rel,
        "scope": scope,
        "roles": sorted(roles),
        "sites": sites,
        "fields": sorted(fields),
        "reads_weight": bool(fields & set(WEIGHT_KEYS)),
    }


SELF_NAME = "research/consensus_weight_gap.py"
SELF_TEST = "tests/test_consensus_weight_gap.py"


def scan_repo(root: Path = ROOT) -> list[dict[str, Any]]:
    entries = [entry for entry in (scan_file(p, root) for p in _iter_py(root)) if entry]
    # 本扫描器自己（及其单测里的合成夹具字符串）也命中 consensus——那是「量缺口的尺子」，
    # 不是消费方，不能算进清单。
    entries = [e for e in entries if e["file"] not in (SELF_NAME, SELF_TEST)]
    return sorted(entries, key=lambda e: (e["scope"] != "prod", e["file"]))


def consumers(entries: Sequence[dict[str, Any]], scope: str | None = "prod") -> list[dict[str, Any]]:
    if scope is None:
        return list(entries)
    return [e for e in entries if e["scope"] == scope]


# ── 真实数据抽查 ─────────────────────────────────────────────────────────────

def _consensus_items(record: dict[str, Any]) -> list[dict[str, Any]] | None:
    preds = record.get("predictions")
    if not isinstance(preds, dict):
        return None
    items = preds.get("consensus")
    if not isinstance(items, list):
        return None
    return [it for it in items if isinstance(it, dict)]


def ledger_coverage(path: Path) -> dict[str, Any]:
    """台账里 consensus 条目的 weight 覆盖率。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        records = []
    detail: list[dict[str, Any]] = []
    total = with_weight = 0
    key_union: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        items = _consensus_items(record) or []
        have = sum(1 for it in items if set(it) & set(WEIGHT_KEYS))
        total += len(items)
        with_weight += have
        key_union |= {k for it in items for k in it}
        detail.append({
            "trade_date": record.get("trade_date"),
            "items": len(items),
            "with_weight": have,
        })
    return {
        "path": str(path),
        "exists": True,
        "records": len([r for r in records if isinstance(r, dict)]),
        "items": total,
        "with_weight": with_weight,
        "keys": sorted(key_union),
        "detail": detail,
    }


def archive_coverage(selections: Path, limit: int = 3) -> dict[str, Any]:
    """最近若干个生产归档（跳过 guards_skipped 夹具）的 weight 覆盖率。"""
    rows: list[dict[str, Any]] = []
    total = with_weight = 0
    for directory in sorted(selections.glob("*"), reverse=True):
        if len(rows) >= limit:
            break
        payload_path = directory / "selection.json"
        if not payload_path.is_file():
            continue
        try:
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        stats = payload.get("stats") if isinstance(payload, dict) else {}
        if isinstance(stats, dict) and stats.get("guards_skipped"):
            continue  # 夹具（候选池不是全市场），不作为生产口径证据
        items = [it for it in (payload.get("consensus") or []) if isinstance(it, dict)]
        have = sum(1 for it in items if set(it) & set(WEIGHT_KEYS))
        total += len(items)
        with_weight += have
        rows.append({"archive": directory.name, "items": len(items), "with_weight": have})
    return {"dir": str(selections), "archives": rows, "items": total, "with_weight": with_weight}


# ── 判据扫描 ─────────────────────────────────────────────────────────────────

_SNAPSHOT_WORDS = ("快照", "台账", "selection", "snapshot", "SNAPSHOT")


def criteria_scan(backlog: Path) -> dict[str, Any]:
    """扫 backlog 里要求「权重」的验收项，并区分字段级 / 指标级。"""
    payload = json.loads(Path(backlog).read_text(encoding="utf-8"))
    items = payload.get("items") if isinstance(payload, dict) else payload
    matched: list[dict[str, Any]] = []
    other_weight = 0
    for task in items if isinstance(items, list) else []:
        if not isinstance(task, dict):
            continue
        title = str(task.get("title") or "")
        accepts = [str(a) for a in task.get("accept") or []]
        hits = [a for a in accepts if "权重" in a]
        if not hits and "权重" not in title:
            continue
        # b-504 自身的验收词里也带「判据删权重」——那是本报告的题目，不是对数据的要求。
        if any("判据删权重" in a for a in accepts) or "判据删权重" in title:
            other_weight += 1
            continue
        if not any(word in (title + " ".join(hits)) for word in _SNAPSHOT_WORDS):
            other_weight += 1
            continue
        for accept in hits or [title]:
            level = "字段级" if ("字段" in accept or "逐位" in accept) else "指标级"
            note = []
            if "权重和" in accept:
                note.append("「权重和」现口径是模型指纹")
            if ("降级" in accept or "WARN" in accept) and "缺失" in accept:
                note.append("weight 缺失按 WARN 降级")
            matched.append({
                "id": task.get("id"),
                "status": task.get("status"),
                "queued_as": task.get("queued_as"),
                "title": title,
                "accept": accept,
                "level": level,
                "note": "；".join(note),
            })
    return {"path": str(backlog), "matched": matched, "excluded_other_weight": other_weight}


# ── 两条路径（文件存在性运行期校验，避免报告引用已不存在的文件） ─────────────

PATH_A: dict[str, Any] = {
    "key": "A",
    "name": "加字段（consensus 条目加 weight）",
    "changes": [
        {
            "file": "pipeline/forward_ledger.py",
            "symbol": "_clean_consensus",
            "change": "9 列 → 10 列，weight = 1/len(consensus)（或未来真实目标权重）；"
                      "predictions 已在 _hash_body 正文里，新字段自动进 content_hash",
            "kind": "producer",
        },
        {
            "file": "pipeline/stages.py",
            "symbol": "snapshot_metadata / ensure_selection_contract",
            "change": "若要求「selection.json ↔ snapshot 权重逐位对账」，归档侧也得写同名 weight，"
                      "否则只有台账侧有、另一侧只能按人数推",
            "kind": "producer(可选)",
        },
        {
            "file": "scripts/snapshot_t0_check.py",
            "symbol": "CONSENSUS_KEYS（9 列白名单）",
            "change": "白名单加 weight；不加则「字段契约」把多列判 DIFF，首条快照体检反而变红",
            "kind": "validator",
        },
        {
            "file": "scripts/forward_e2e_audit.py",
            "symbol": "逐票 rank/code/composite_score 比对",
            "change": "现在只比三列；要权重比对才加，不加则字段写了也无人校",
            "kind": "validator(可选)",
        },
        {
            "file": "tests/test_forward_ledger.py",
            "symbol": "九列夹具与 assertions",
            "change": "夹具补 weight 键（test_snapshot_t0_check.py / test_forward_e2e_audit.py 同），"
                      "否则白名单/多列断言把新字段判红",
            "kind": "tests",
        },
        {
            "file": "pipeline/forward_score.py",
            "symbol": "_aggregate（等权汇总）",
            "change": "改读 item['weight'] 并校验 Σweight==1；同理 scripts/forward_settle_preview.py:111、"
                      "scripts/paper_calendar.py:77 的 1/n 推导要跟着换，否则字段是死数据",
            "kind": "consumer",
        },
    ],
    "risks": [
        "历史行不能补写：predictions 已是 content_hash 正文，回填 weight 就必须重算哈希（等于改历史记录），"
        "与 backfill=0 的 A 级证据口径直接冲突；只能对新写入行生效。",
        "1/N 不是「真权重」：q-164 已实测按打分倾斜能让单票到 5%，一旦将来晋升倾斜方案，"
        "写死的 weight 会变成过期谎言，审计拿旧字段对账会误判。",
        "命名撞车：snapshot_t0_check 的「权重」列其实是模型制品指纹（ml_factor/lora 校验和），"
        "再加持仓权重会让同一张体检单里两个「权重」并存，判据与报告必须改名区分。",
        "两张篮子两个分母：打分篮子是 1/132（全量 consensus），成本篮子是 1/30（basket 前 30），"
        "（reports/basket_alignment_2026.md）；weight 只写 30 只时容易把口径再混一次。",
        "schema 升版会连带审计冻结期望失效——b-259 就是 q-304 新闸门令 test_forward_e2e_audit_replay 过期那型事故。",
    ],
}

PATH_B: dict[str, Any] = {
    "key": "B",
    "name": "判据删/改写「权重」",
    "changes": [
        {
            "file": "ops/backlog.json",
            "symbol": "b-056 / b-374 的 accept",
            "change": "b-056 删「字段齐全（…/权重）」；b-374 删「权重逐位对账」；"
                      "若要保判据强度则改写为「持仓权重=1/入选数，核对 Σ=1 且成本篮子按 1/30 单列」",
            "kind": "criteria",
        },
        {
            "file": "reports/snapshot_t0_prep_2026.md",
            "symbol": "第 88 行「权重口径」说明",
            "change": "现文把「权重和」落成「模型制品指纹校验和」；判据删权重后这句同步改写，"
                      "否则文档间继续互相引用同一处偷换",
            "kind": "report",
        },
        {
            "file": "scripts/snapshot_t0_check.py",
            "symbol": "check_weights / 「权重」行",
            "change": "该项其实是模型制品指纹，改名「模型权重(制品)」；不删功能，只消除同名歧义",
            "kind": "label",
        },
        {
            "file": "reports/decisions_log.md",
            "symbol": "新增一行",
            "change": "判据变更必须留痕（AUTONOMY §1.4）：为什么删、删了之后用什么替代核对",
            "kind": "trace",
        },
    ],
    "risks": [
        "判据放宽正是 AUTONOMY §2 禁的「为了好过而改标准」；必须先用证据说明该字段从不存在"
        "（本报告：0 处写、3 个消费方按 1/N 推导），不是把失败藏起来。",
        "删掉后，集中度/权重倾斜类审计（q-164、b-368）没有逐票字段，只能拿人数推权重，"
        "样本外无法区分「名单对但分钱错」与「名单本身错」。",
        "成本篮子 1/30 与打分篮子 1/132 的口径差仍在（reports/basket_alignment_2026.md），"
        "删判据不等于消灭这个坑，只是不再假装对账过。",
        "b-431 已把「权重和」解释成模型指纹校验和（reports/snapshot_t0_prep_2026.md:88），"
        "只删 backlog 不纠这句，会让后来者继续以为「权重已核过」。",
    ],
}


def paths_payload(root: Path = ROOT) -> list[dict[str, Any]]:
    out = []
    for path in (PATH_A, PATH_B):
        rows = [dict(row, status="exists" if (root / row["file"]).is_file() else "STALE")
                for row in path["changes"]]
        out.append({**path, "changes": rows})
    return out


# ── 汇总与渲染 ───────────────────────────────────────────────────────────────

def collect(root: Path = ROOT, selections: Path | None = None) -> dict[str, Any]:
    entries = scan_repo(root)
    ledger = root / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
    selections = selections or (root / "data" / "reports" / "selections")
    coverage = ledger_coverage(ledger) if ledger.is_file() else {"exists": False}
    archives = archive_coverage(selections, limit=3) if selections.is_dir() else {"archives": []}
    criteria = criteria_scan(root / "ops" / "backlog.json")
    return {
        "root": str(root),
        "entries": entries,
        "prod_consumers": consumers(entries),
        "test_refs": consumers(entries, "test"),
        "weight_readers": [e["file"] for e in entries if e["reads_weight"] and e["scope"] == "prod"],
        "ledger": coverage,
        "archives": archives,
        "criteria": criteria,
        "paths": paths_payload(root),
    }


def _rel(path_str: str, root: str) -> str:
    try:
        return Path(path_str).resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return path_str


def render_md(data: dict[str, Any]) -> str:
    prod = data["prod_consumers"]
    tests = data["test_refs"]
    ledger = data["ledger"]
    archives = data["archives"]
    criteria = data["criteria"]["matched"]
    paths = {p["key"]: p for p in data["paths"]}

    lines: list[str] = []
    lines.append("# consensus 的 weight 字段缺口：消费方清单与两条补写路径（q-620 / b-504）")
    lines.append("")
    lines.append("> 一句话：**判据要「权重」，但 `predictions.consensus` 的 9 列里没有 weight；"
                 "全仓库 0 处写、0 处读持仓权重**——所有下游都是按 `1/人数` 现推。"
                 "本报告只读扫描，不改代码、不改判据。")
    lines.append("")
    lines.append("## 1. 结论先说")
    lines.append("")
    lines.append(f"- 读 `predictions.consensus` 的生产消费方 **{len(prod)} 个文件**、"
                 f"另有 {len(tests)} 个测试/夹具引用；**没有任何生产消费方读 `weight`**"
                 f"（weight_readers：{data['weight_readers'] or '空'}）。")
    if ledger.get("exists"):
        lines.append(f"- 真实台账 `{_rel(ledger['path'], data['root'])}`：{ledger['records']} 条记录、"
                     f"consensus 条目 **{ledger['items']}** 条，带 weight 的 **{ledger['with_weight']}** 条；"
                     f"实际写入列集合 = {ledger['keys']}。")
    if archives.get("archives"):
        lines.append(f"- 最近 {len(archives['archives'])} 个生产归档（按目录名倒序、跳过 guards_skipped 夹具，"
                     f"同日多跑会重复计数）：consensus 条目 **{archives['items']}** 条，"
                     f"带 weight 的 **{archives['with_weight']}** 条。")
    lines.append(f"- backlog 里命中「快照/台账 + 权重」的验收项 **{len(criteria)} 条**："
                 + "、".join(f"{c['id']}（{c['level']}）" for c in criteria) + "。")
    lines.append("- 两条路径：A 加字段（6 处改动，含白名单/夹具/消费方）／"
                 "B 判据删改写（4 处改动，含文档口径与留痕）。建议见第 7 节。")
    lines.append("")

    lines.append("## 2. 消费方清单（读 predictions.consensus 的地方）")
    lines.append("")
    lines.append("口径：命中 `.get(\"consensus\")` / `[\"consensus\"]` 且同屏或上 15 行出现 `predictions`；"
                 "字段取命中后 45 行内的 `.get(\"x\")` / `[\"x\"]`。")
    lines.append("")
    lines.append("| 文件 | 位置（函数@行） | 读到的列 | 读 weight |")
    lines.append("| --- | --- | --- | --- |")
    for entry in prod:
        sites = "、".join(f"{s['func'] or '?'}@{s['line']}" for s in entry["sites"][:4])
        if len(entry["sites"]) > 4:
            sites += f" 等 {len(entry['sites'])} 处"
        fields = "、".join(entry["fields"]) or "（未细读列）"
        lines.append(f"| `{entry['file']}` | {sites} | {fields} | "
                     f"{'是' if entry['reads_weight'] else '否'} |")
    lines.append("")
    if tests:
        lines.append(f"测试/夹具引用 {len(tests)} 个文件："
                     + "、".join(f"`{e['file']}`" for e in tests) + "（构造记录，不属消费方）。")
        lines.append("")

    lines.append("## 3. 权重目前是怎么来的（推导，不是字段）")
    lines.append("")
    lines.append("- 打分汇总：`pipeline/forward_score.py::_aggregate` 对每票净收益做**等权平均**"
                 "（`sum(realized)/len(realized)`），没有权重字段参与。")
    lines.append("- 结算预览：`scripts/forward_settle_preview.py:111` `weight = 1.0 / n`，"
                 "成本按 `ROUND_TRIP_UNITS * weight` 折算。")
    lines.append("- paper 台账：`scripts/paper_calendar.py:77` 同样 `weight = 1.0 / len(picks)`；"
                 "`data/reports/paper_ledger/paper_ledger.json` 的 picks 只有 code/name/score。")
    lines.append("- 也就是说，全系统**只有「人数」这一个权重来源**；一旦名单人数变，权重跟着变，"
                 "但台账不留痕，事后无法逐票对账「当时分的钱」。")
    lines.append("")

    lines.append("## 4. 判据现状（要权重的地方）")
    lines.append("")
    lines.append("| 待办 | 状态 | 层级 | 原文（节选） | 现口径 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for c in criteria:
        text = c["accept"].replace("|", "\\|")
        if len(text) > 120:
            text = text[:120] + "…"
        lines.append(f"| {c['id']} | {c['status']} | {c['level']} | {text} | {c['note'] or '—'} |")
    lines.append("")
    lines.append(f"另有 {data['criteria']['excluded_other_weight']} 条提到「权重」但与快照/台账无关"
                 "（权重方案、权重上限、因子权重等），不计入本缺口。")
    lines.append("")
    degraded = [c for c in criteria if c["note"].find("降级") >= 0]
    if degraded:
        refs = "、".join(f"{c['id']}（{c['queued_as'] or '未排队'}）" for c in degraded)
        lines.append(f"**B 路线已在试跑**：{refs} 的验收把「weight 缺失」定成 WARN 降级而不是判红——"
                     "另一路的准备件已经默认「字段不会有」，只差没人把这条口径写进判据本身。")
        lines.append("")
    lines.append("**已经被偷换过一次**：`reports/snapshot_t0_prep_2026.md:88` 明写「没有每股持仓权重字段，"
                 "所以『权重和』落成『模型制品指纹校验和』」。所以 b-374 的「权重逐位对账」"
                 "在现口径下并没有真的发生——体检单里的「权重」项查的是 ml_factor/lora 文件指纹。")
    lines.append("")

    for key in ("A", "B"):
        path = paths[key]
        lines.append(f"## {5 if key == 'A' else 6}. 路径 {key}：{path['name']}")
        lines.append("")
        lines.append("| 要改的文件 | 位置/符号 | 改什么 | 类型 | 文件在？ |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in path["changes"]:
            lines.append(f"| `{row['file']}` | {row['symbol']} | {row['change']} | "
                         f"{row['kind']} | {row['status']} |")
        lines.append("")
        lines.append("风险：")
        lines.append("")
        for risk in path["risks"]:
            lines.append(f"- {risk}")
        lines.append("")

    lines.append("## 7. 建议（本路不改，留给拍板）")
    lines.append("")
    lines.append("1. **短期走 B 的改写版，而不是纯删**：把 b-056/b-374 的「权重」明确成"
                 "「持仓权重 = 1/入选数，核对 Σ=1；成本篮子另按 1/30 单列」，"
                 "同时把 `snapshot_t0_check` 的「权重」项改名「模型权重（制品指纹）」。"
                 "这样既不新增字段，也不静默降低判据强度，`reports/snapshot_t0_prep_2026.md:88` 的偷换同时被纠正。")
    lines.append("2. **A 只在「权重不再等于 1/N」时才值得做**：q-164 的倾斜方案（top10 加厚、单票到 5%）"
                 "一旦进生产，1/N 的字段就立刻是假数据；届时再加 `weight` 并升 schema，"
                 "才付得起白名单/夹具/哈希那一串改动。")
    lines.append("3. 不论选哪条，**都不许回填 12-04 的历史行**：predictions 在 content_hash 正文内，"
                 "回填必须重算哈希，等于改历史记录，`backfill=0` 的 A 级证据口径会当场失效。")
    lines.append("")

    lines.append("## 8. 复现")
    lines.append("")
    lines.append("```")
    lines.append("python research/consensus_weight_gap.py            # 文本摘要")
    lines.append("python research/consensus_weight_gap.py --json     # 机器可读")
    lines.append("python research/consensus_weight_gap.py --md reports/consensus_weight_gap_2026.md")
    lines.append("python -m pytest tests/test_consensus_weight_gap.py -q")
    lines.append("```")
    lines.append("")
    lines.append("> 只读声明：本脚本不写台账、不写归档、不改 backlog/判据、不碰 strategy/。")
    lines.append("")
    return "\n".join(lines)


def summary_text(data: dict[str, Any]) -> str:
    prod = data["prod_consumers"]
    ledger = data["ledger"]
    archives = data["archives"]
    lines = [
        f"消费方（生产）: {len(prod)} 文件；测试/夹具: {len(data['test_refs'])} 文件",
        f"读 weight 的生产消费方: {data['weight_readers'] or '（无）'}",
    ]
    if ledger.get("exists"):
        lines.append(f"台账 consensus: {ledger['items']} 条，带 weight {ledger['with_weight']} 条")
    if archives.get("archives"):
        lines.append(f"生产归档 consensus: {archives['items']} 条，带 weight {archives['with_weight']} 条")
    ids = ", ".join(str(c["id"]) for c in data["criteria"]["matched"])
    lines.append(f"要求权重的判据: {ids or '（无）'}")
    stale = [r["file"] for p in data["paths"] for r in p["changes"] if r["status"] != "exists"]
    lines.append(f"路径引用文件状态: {'全部存在' if not stale else '缺失 ' + ', '.join(stale)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="consensus weight 缺口扫描（只读）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--md", type=Path, help="把完整报告写到该路径")
    parser.add_argument("--root", type=Path, default=ROOT, help="仓库根（默认本仓库）")
    args = parser.parse_args(argv)

    data = collect(args.root.resolve())
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        return 0
    markdown = render_md(data)
    if args.md:
        target = args.md if args.md.is_absolute() else args.root / args.md
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8")
        print(f"written: {target}")
    print(summary_text(data))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
