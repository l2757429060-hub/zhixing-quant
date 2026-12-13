#!/usr/bin/env python3
"""scripts/journal_evt_split_dryrun.py — journal JSON/EVT 双流拆分干跑（q-874，只读）

背景：`data/logs/journal.jsonl` 实际是**两种格式混写**的单一 append 文件：

- JSON 行：`ops/journal.py` 写的逐行 JSON 事件（ts/actor/action/detail/...）；
- EVT 行：`EVT=claim by=.. id=.. rc=.. at=..` 契约事件线，`ops/board.py` /
  `ops/cycle.py` 按冻结契约追加，`board.py::_parse_evt_line` 定读；
- 其余行：q-865 口径下的真损坏（半行残片/控制字符/空白等）。

本脚本做的是「拆分前的干跑」：只读一次文件，把三类行分桶，给出每股的行数、
字节、时间跨度、行号区间、EVT 事件构成，再结合消费方清单评估拆开后的影响面。
**不写 journal、不改 ops/journal.py / ops/board.py**；`--report` 只在显式给出时
写一份 Markdown 报告。

rc 口径：0 = 只有 JSON/EVT 两股（无损坏）；1 = 存在第三类（损坏）行；
2 = 文件读不出 / 不是普通文件。`--json` 输出结构化结果。

用法：
    python scripts/journal_evt_split_dryrun.py
    python scripts/journal_evt_split_dryrun.py --json
    python scripts/journal_evt_split_dryrun.py --report reports/journal_evt_split_dryrun_2026-12.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"

STREAMS = ("json", "evt", "damaged")
STREAM_LABEL = {
    "json": "JSON 行（ops/journal.py 写的逐行 JSON）",
    "evt": "EVT 契约事件线（EVT=<action> ... at=<iso>）",
    "damaged": "真损坏行（非 JSON、非 EVT，q-865 口径）",
}

_EVT_RE = re.compile(r"^EVT=([A-Za-z0-9_\-]+)")
_EVT_AT_RE = re.compile(r"\bat=([^\s]+)")
_JSON_TS_RE = re.compile(r'"ts"\s*:\s*"([^"]+)"')

#: 直接消费 `data/logs/journal.jsonl` 的关键路径。`evidence` 是源码里必须仍然
#: 存在的锚点，用来在干跑时发现「注册表过期」（消费方已改/已删，风险清单失真）。
CONSUMERS: tuple[dict[str, str], ...] = (
    {
        "path": "ops/journal.py",
        "role": "主账本写入端 + JSON 行读取",
        "format": "json_only",
        "evidence": "ARCHIVE =",
        "impact": "拆开后写端要按格式路由到两个文件；dedup/known_bad/corrupt 旁挂状态仍按单文件路径生成",
        "risk": "high",
    },
    {
        "path": "ops/board.py",
        "role": "黑板/协作事件读端（EVT 契约 + legacy JSONL 双读）",
        "format": "dual",
        "evidence": "_parse_evt_line",
        "impact": "board 从 journal 读 EVT=claim 行；拆分后必须显式指向 EVT 文件，否则认领/回收全部失明",
        "risk": "high",
    },
    {
        "path": "ops/handoff.py",
        "role": "交接简报的 launch/claim 统计",
        "format": "json_only",
        "evidence": "json.loads",
        "impact": "只按 JSON 动作统计，EVT 行原本就被跳过；拆开后影响低，但跨流时间线不再完整",
        "risk": "medium",
    },
    {
        "path": "ops/collab_health.py",
        "role": "协作健康度（launch/claim/done）",
        "format": "json_only",
        "evidence": "json.loads",
        "impact": "依赖 JSON 的 claim 事件；EVT claim 不在其口径，拆开后指标分母需重算",
        "risk": "medium",
    },
    {
        "path": "scripts/journal_verify.py",
        "role": "逐行 JSON 体检 / 坏行隔离",
        "format": "json_only",
        "evidence": "json.loads",
        "impact": "EVT 行会被当成坏行；拆开后它只应扫 JSON 股，EVT 股需要独立校验器",
        "risk": "high",
    },
    {
        "path": "scripts/journal_badline_scan.py",
        "role": "q-865 坏行形态分类（EVT 单列 contract_evt）",
        "format": "dual",
        "evidence": "contract_evt",
        "impact": "混排口径下 contract_evt 是合法第二格式；拆开后该计数应归零，历史报告不可直接对比",
        "risk": "low",
    },
    {
        "path": "scripts/journal_parse_coverage.py",
        "role": "JSON 解析覆盖率审计",
        "format": "dual",
        "evidence": "EVT=",
        "impact": "覆盖率分母包含 EVT 行；拆开后分母口径变化，历史序列断代",
        "risk": "medium",
    },
    {
        "path": "scripts/journal_quarantine.py",
        "role": "坏行隔离（旁挂写 corrupt 文件）",
        "format": "dual",
        "evidence": "EVT=",
        "impact": "隔离器按行号/偏移操作；拆开后行号重排，历史隔离记录对不上",
        "risk": "medium",
    },
    {
        "path": "scripts/dispatch_audit.py",
        "role": "派工审计（journal 行数/坏行计数）",
        "format": "json_only",
        "evidence": "json.loads",
        "impact": "坏行率从「含 EVT 的混排」变成「仅真损坏」，指标断代；总行数也会只算 JSON 股",
        "risk": "medium",
    },
    {
        "path": "scripts/failed_task_review.py",
        "role": "失败复盘（fail/failed 事件）",
        "format": "dual",
        "evidence": "EVT=",
        "impact": "失败事件两种格式都读；拆开后复盘器必须同时扫两股，否则漏 EVT 侧失败",
        "risk": "high",
    },
)

#: 拆分风险（与具体数字无关的结构性风险，报告里逐条展开）。
STRUCTURAL_RISKS: tuple[dict[str, str], ...] = (
    {
        "id": "single_total_order",
        "risk": "单一全序丢失",
        "detail": "两股拆开后，JSON 的 ts 与 EVT 的 at 不再共处一个物理追加序；按时间回放/对齐需额外 merge，跨格式因果（claim→done）可能错序。",
    },
    {
        "id": "dual_writer",
        "risk": "双写端仍指向同一路径",
        "detail": "ops/journal.py 写 JSON、ops/board.py 直接 append EVT；只拆读端不拆写端会产生空文件或双写，必须同时改两个写端（本任务范围外）。",
    },
    {
        "id": "line_offsets",
        "risk": "行号/字节偏移类消费方漂移",
        "detail": "quarantine / verify / 各类按物理行取证的审计脚本依赖混排行号；拆分后同一事件的行号改变，历史报告无法直接对行。",
    },
    {
        "id": "sidecar_state",
        "risk": "旁挂状态文件路径绑定单文件",
        "detail": "journal.dedup.json / journal.known_bad.json / journal.corrupt.jsonl 都按 journal 路径派生；拆成两股后需决定状态跟哪一股走，否则去重与坏行登记失效。",
    },
    {
        "id": "reader_contract",
        "risk": "读端契约分裂",
        "detail": "现有读端分三档：只读 JSON、EVT-aware、双读。拆分需要给每档显式路由；只改文件名会让 json_only 读端静默少数据而不是报错。",
    },
    {
        "id": "damaged_orphan",
        "risk": "损坏行归属不明",
        "detail": "半行残片无法判断本应属于 JSON 还是 EVT 股；拆分前必须先隔离，否则残片会跟着其中一股继续污染。",
    },
)


class SplitError(Exception):
    """文件读不出（rc=2）。"""


def _is_json(raw: bytes) -> bool:
    try:
        json.loads(raw.decode("utf-8"))
        return True
    except (UnicodeDecodeError, ValueError):
        return False


def _json_ts(raw: bytes) -> str | None:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    ts = obj.get("ts") if isinstance(obj, dict) else None
    return ts if isinstance(ts, str) and ts else None


def classify_line(raw: bytes) -> tuple[str, str | None, str | None]:
    """把一行（不含行尾 \\n）分成 json / evt / damaged，返回 (stream, ts, evt_kind)。

    口径与 q-865 一致：先按整行 JSON 解析，失败后只把 `EVT=` 开头认作契约线；
    其余（半行残片、控制字符、空白）一律 damaged。
    """
    body = raw[:-1] if raw.endswith(b"\r") else raw
    if _is_json(body):
        return "json", _json_ts(body), None
    text = body.decode("utf-8", "replace").strip()
    m = _EVT_RE.match(text)
    if m:
        at = _EVT_AT_RE.search(text)
        return "evt", (at.group(1) if at else None), m.group(1)
    m = _JSON_TS_RE.search(text)
    return "damaged", (m.group(1) if m else None), None


def split_streams(data: bytes) -> dict[str, Any]:
    """纯函数：按 q-865 口径分流，返回行数/字节/时间跨度/构成。

    字节按物理行计（含行尾换行；CRLF 的 \\r 计入），三股之和恒等于 len(data)。
    """
    lines = data.split(b"\n")
    trailing_nl = data.endswith(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()                       # 文件末尾换行不算一条空行
    total_bytes = len(data)
    buckets: dict[str, dict[str, Any]] = {
        s: {
            "lines": 0, "bytes": 0, "first_ts": None, "last_ts": None,
            "first_line": None, "last_line": None, "samples": [],
        }
        for s in STREAMS
    }
    evt_kinds: dict[str, int] = {}
    for i, raw in enumerate(lines):
        stream, ts, evt_kind = classify_line(raw)
        nbytes = len(raw) + (1 if trailing_nl or i < len(lines) - 1 else 0)
        b = buckets[stream]
        b["lines"] += 1
        b["bytes"] += nbytes
        if b["first_line"] is None:
            b["first_line"] = i + 1
            b["first_ts"] = ts
        b["last_line"] = i + 1
        if ts:
            b["last_ts"] = ts
        if evt_kind:
            evt_kinds[evt_kind] = evt_kinds.get(evt_kind, 0) + 1
        if stream == "damaged" and len(b["samples"]) < 5:
            text = raw.decode("utf-8", "replace")
            b["samples"].append({"line": i + 1, "bytes": nbytes, "sample": text[:160]})

    total_lines = len(lines)
    for s in STREAMS:
        b = buckets[s]
        b["line_share"] = round(b["lines"] / total_lines, 4) if total_lines else 0.0
        b["byte_share"] = round(b["bytes"] / total_bytes, 4) if total_bytes else 0.0
    return {
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "sha256_16": hashlib.sha256(data).hexdigest()[:16],
        "streams": buckets,
        "evt_kinds": dict(sorted(evt_kinds.items(), key=lambda kv: (-kv[1], kv[0]))),
        "byte_accounting_complete": sum(b["bytes"] for b in buckets.values()) == total_bytes,
        "rc": 1 if buckets["damaged"]["lines"] else 0,
    }


def scan(path: Path | str) -> dict[str, Any]:
    """只读一次文件并分流；不写、不截断、不改 journal。"""
    p = Path(path)
    if not p.exists():
        raise SplitError(f"文件不存在：{p}")
    if p.is_dir():
        raise SplitError(f"不是普通文件：{p}")
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise SplitError(f"文件读不出：{exc}") from None
    res = split_streams(data)
    res["path"] = str(p)
    return res


def discover_consumers(root: Path | str, self_path: Path | str | None = None) -> dict[str, Any]:
    """扫 ops/ scripts/ research/ 下引用 `journal.jsonl` 的 .py，按源码特征分档。

    只给事实分档：`evt_aware`（源码含 `EVT=` 或 `_parse_evt_line`）、
    `json_reader`（源码含 `json.loads`）。两者都无 = 仅提路径/转发，未知。
    """
    root = Path(root)
    self_resolved = Path(self_path).resolve() if self_path else None
    files: list[dict[str, Any]] = []
    for sub in ("ops", "scripts", "research"):
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            if self_resolved is not None and p.resolve() == self_resolved:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "journal.jsonl" not in text:
                continue
            evt_aware = ("EVT=" in text) or ("_parse_evt_line" in text)
            json_reader = "json.loads" in text
            if evt_aware and json_reader:
                mode = "dual"
            elif evt_aware:
                mode = "evt_aware"
            elif json_reader:
                mode = "json_only"
            else:
                mode = "unknown"
            files.append({
                "path": p.relative_to(root).as_posix(),
                "mode": mode,
                "evt_aware": evt_aware,
                "json_reader": json_reader,
            })
    counts = {m: 0 for m in ("dual", "evt_aware", "json_only", "unknown")}
    for f in files:
        counts[f["mode"]] += 1
    return {"candidates": len(files), "counts": counts, "files": files}


def validate_registry(root: Path | str) -> dict[str, Any]:
    """校验 CURATED 消费方清单：文件还在、evidence 锚点还在。"""
    root = Path(root)
    stale: list[dict[str, str]] = []
    checked: list[dict[str, str]] = []
    for c in CONSUMERS:
        p = root / c["path"]
        exists = p.is_file()
        evidence_ok = False
        if exists:
            try:
                evidence_ok = c["evidence"] in p.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                evidence_ok = False
        if not (exists and evidence_ok):
            stale.append({**c, "exists": str(exists), "evidence_ok": str(evidence_ok)})
        checked.append({**c, "exists": exists, "evidence_ok": evidence_ok})
    return {"checked": checked, "stale": stale, "ok": not stale}


def _fmt_span(b: dict[str, Any]) -> str:
    if b["first_ts"] is None and b["last_ts"] is None:
        return "—（无可用时间戳）"
    return f"{b['first_ts'] or '?'} → {b['last_ts'] or '?'}"


def collect(path: Path | str, root: Path | str = PROJECT_ROOT) -> dict[str, Any]:
    res = scan(path)
    inv = discover_consumers(root, self_path=Path(__file__))
    reg = validate_registry(root)
    res["consumer_inventory"] = inv
    res["consumer_registry"] = reg
    res["structural_risks"] = list(STRUCTURAL_RISKS)
    res["split_feasible"] = (
        res["streams"]["json"]["lines"] > 0
        and res["streams"]["evt"]["lines"] > 0
        and res["byte_accounting_complete"]
        and not res["consumer_registry"]["stale"]
    )
    return res


def build_markdown(res: dict[str, Any]) -> str:
    j, e, d = (res["streams"][s] for s in STREAMS)
    reg = res["consumer_registry"]
    inv = res["consumer_inventory"]
    try:
        shown_path = Path(res["path"]).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        shown_path = res["path"]
    out: list[str] = []
    out.append("# journal JSON/EVT 流拆分干跑报告（2026-12）\n")
    out.append(
        f"任务：`q-874`（只读干跑，不写 journal、不改 `ops/journal.py`/`ops/board.py`）。"
        f"工具：`scripts/journal_evt_split_dryrun.py`；单测：`tests/test_journal_evt_split_dryrun.py`。\n"
    )
    out.append("## 1. 结论先说\n")
    out.append(
        f"`{shown_path}` 共 **{res['total_lines']} 行 / {res['total_bytes']} 字节**"
        f"（sha256[:16] `{res['sha256_16']}`），按 q-865 口径可干净分成两股："
        f"JSON **{j['lines']} 行**、EVT **{e['lines']} 行**；真损坏 **{d['lines']} 行**。"
        f"三股字节守恒：{'是' if res['byte_accounting_complete'] else '**否**'}。"
        f"拆分可行性判定：**{'可行（有风险需先处置）' if res['split_feasible'] else '暂不可行'}**。\n"
    )
    out.append("## 2. 两股占比与时间跨度\n")
    out.append("| 流 | 行数 | 行占比 | 字节 | 字节占比 | 行号区间 | 时间跨度 |")
    out.append("|---|---:|---:|---:|---:|---|---|")
    for s in STREAMS:
        b = res["streams"][s]
        out.append(
            f"| {STREAM_LABEL[s]} | {b['lines']} | {b['line_share']:.2%} | {b['bytes']} | "
            f"{b['byte_share']:.2%} | {b['first_line']}–{b['last_line']} | {_fmt_span(b)} |"
        )
    out.append("")
    out.append("## 3. EVT 股构成\n")
    if res["evt_kinds"]:
        out.append("| EVT 动作 | 条数 |")
        out.append("|---|---:|")
        for kind, n in res["evt_kinds"].items():
            out.append(f"| `{kind}` | {n} |")
    else:
        out.append("（无 EVT 行）")
    out.append("")
    out.append("## 4. 真损坏行样本（应先隔离再拆）\n")
    if d["samples"]:
        for s in d["samples"]:
            out.append(f"- 行 {s['line']}（{s['bytes']} 字节）：`{s['sample']!r}`")
    else:
        out.append("无。")
    out.append("")
    out.append("## 5. 消费方清单（关键路径）\n")
    out.append("| 消费方 | 角色 | 读法 | 拆分影响 | 风险 |")
    out.append("|---|---|---|---|---|")
    for c in reg["checked"]:
        out.append(
            f"| `{c['path']}` | {c['role']} | `{c['format']}` | {c['impact']} | {c['risk']} |"
        )
    out.append("")
    if reg["stale"]:
        out.append("**注册表过期（文件或 evidence 锚点已变）：**\n")
        for c in reg["stale"]:
            out.append(f"- `{c['path']}`：evidence `{c['evidence']}` 不存在")
        out.append("")
    out.append("## 6. 代码面消费方普查（供人工收口）\n")
    out.append(
        f"扫 `ops/`、`scripts/`、`research/` 下引用 `journal.jsonl` 的 .py："
        f"**{inv['candidates']} 个**（不含本脚本）。按源码特征分档："
        f"双读/EVT-aware **{inv['counts']['dual'] + inv['counts']['evt_aware']}**、"
        f"只读 JSON 且无 EVT 处理 **{inv['counts']['json_only']}**、"
        f"仅提路径 **{inv['counts']['unknown']}**。\n"
    )
    out.append(
        "> 只读 JSON 的那一档是拆分的高风险面：拆完它们不会报错，只会**静默少数据**。"
        "完整文件列表用 `--json` 取 `consumer_inventory.files`，不要在报告里复制近百行清单。\n"
    )
    out.append("## 7. 拆分风险\n")
    for r in res["structural_risks"]:
        out.append(f"- **{r['risk']}**（`{r['id']}`）：{r['detail']}")
    out.append("")
    out.append("## 8. 工具口径\n")
    out.append(
        "- 分流：整行先按 JSON 解析；失败后 `EVT=` 开头认作契约线；其余按 q-865 口径算真损坏。"
        "文件末尾换行不算空行。\n"
        "- 字节：按物理行计，含行尾换行（CRLF 的 `\\r` 计入），三股之和必须等于文件字节数。\n"
        "- rc：0 无损坏；1 有损坏行；2 文件读不出。`--report` 只在显式给出时写 Markdown。\n"
    )
    return "\n".join(out)


def print_result(res: dict[str, Any]) -> None:
    print(f"journal {res['path']}：{res['total_lines']} 行 / {res['total_bytes']} 字节"
          f"（sha256[:16] {res['sha256_16']}）")
    for s in STREAMS:
        b = res["streams"][s]
        print(f"  {STREAM_LABEL[s]}：{b['lines']} 行（{b['line_share']:.2%}）/ "
              f"{b['bytes']} 字节（{b['byte_share']:.2%}）｜行 {b['first_line']}–{b['last_line']}"
              f"｜{_fmt_span(b)}")
    if res["evt_kinds"]:
        print("  EVT 构成：" + "、".join(f"{k}×{n}" for k, n in res["evt_kinds"].items()))
    inv = res["consumer_inventory"]
    reg = res["consumer_registry"]
    print(f"消费方：关键路径 {len(reg['checked'])} 个（注册表过期 {len(reg['stale'])}）；"
          f"代码面候选 {inv['candidates']} 个 "
          f"(dual+evt={inv['counts']['dual'] + inv['counts']['evt_aware']}, "
          f"json_only={inv['counts']['json_only']}, unknown={inv['counts']['unknown']})")
    print(f"字节守恒：{'是' if res['byte_accounting_complete'] else '否'}｜"
          f"拆分可行性：{'可行（有风险）' if res['split_feasible'] else '暂不可行'}")
    if res["streams"]["damaged"]["lines"]:
        print(f"WARN rc=1：真损坏 {res['streams']['damaged']['lines']} 行，拆分前先隔离：",
              file=sys.stderr)
        for s in res["streams"]["damaged"]["samples"]:
            print(f"  行 {s['line']}：{s['sample']!r}", file=sys.stderr)
    else:
        print("PASS rc=0：只有 JSON/EVT 两股，无损坏行")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal JSON/EVT 双流拆分干跑（只读）")
    ap.add_argument("--path", default=str(DEFAULT_JOURNAL), help="journal 路径")
    ap.add_argument("--root", default=str(PROJECT_ROOT), help="消费方普查根目录")
    ap.add_argument("--json", action="store_true", help="输出结构化 JSON")
    ap.add_argument("--report", default=None, help="显式指定时写 Markdown 报告")
    args = ap.parse_args(argv)
    try:
        res = collect(args.path, args.root)
    except SplitError as exc:
        print(f"JOURNAL_SPLIT_ABORT rc=2：{exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    else:
        print_result(res)
    if args.report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(build_markdown(res), encoding="utf-8")
        print(f"report: {report}")
    return res["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
