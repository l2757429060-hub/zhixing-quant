#!/usr/bin/env python3
"""scripts/queue_evidence_scan.py — queue done 证据强度巡检（q-833，只读）。

要回答的问题：**802 条 done 里，还有多少条的 note 根本撑不起「这条真做完了」？**

`queue.py done --note` 是任务收口的唯一承诺；q-598 已经审过一次「有没有提交号/
测试数」（`ops/done_evidence_audit.py`，559 条里弱 4 条）。本脚本不重造那套分类，
而是把同一把尺子搬到**队列闸门**上，补两件 q-598 没管的事：

1. **逐条点名缺哪类证据**：accept 口径的五类关键词——提交号（commit/sha）、返回码
   （rc=/exit=）、测试证据（passed/单测/collected）、证据措辞（证据/验收/复现/对账）、
   数字型指标（bp/pp/%/条、t=/p=/CI）——每一条缺了哪几类都打出来，不汇总成一句
   「弱 4 条」；
2. **note 长度下限**：关键词齐但只有一两句话的 note（「37 例；全量 1507 passed」）
   仍然说不清改了哪个文件、推没推。默认 80 字以下记 weak，可用 `--min-chars` 调。

分类口径不另立：提交号/测试证据/数字指标直接复用 `ops.done_evidence_audit.classify()`
（q-598 的单测锁着它），本脚本只加 rc/证据措辞两类正则与长度闸门——两个工具对同一条
note 的「有没有提交号/测试数」判断必然一致，不会出现两份互相打架的真值。

**q-849 追加 `--journal` 反查**：`queue.json` 里只留最后一次 note，note 被后来的
覆盖写冲掉时，`data/logs/journal.jsonl` 的 done detail 里往往还留着完整版本。所以
weak 条目不是一律「真弱」——按 id 取 journal 里**最后一次 done** 的 detail，用同一个
`classify()` 判档：档不是 weak/empty 的记「可反查恢复」（证据文本还在，未丢），
没有 journal 行或 detail 本身也弱的记「真弱」。只读，不写 journal、不改历史。

返回码（验收口径）::

    0  扫完，无 weak
    1  有 weak（逐条打 id + 长度 + 缺哪几类 + 原 note，不静默截断）
    2  queue.json 读不出 / 不是预期结构 / 参数非法

    `--journal` 只改变列与统计，不改变 rc：weak 仍 1（哪怕全都能反查恢复）。

用法::

    .venv\\Scripts\\python.exe scripts/queue_evidence_scan.py
    .venv\\Scripts\\python.exe scripts/queue_evidence_scan.py --journal
    .venv\\Scripts\\python.exe scripts/queue_evidence_scan.py --journal data/logs/journal.jsonl --json
    .venv\\Scripts\\python.exe scripts/queue_evidence_scan.py --min-chars 100
    .venv\\Scripts\\python.exe scripts/queue_evidence_scan.py --since 2026-12-07
    .venv\\Scripts\\python.exe scripts/queue_evidence_scan.py --report reports/x.md

刻意不做的：不改 `ops/queue.py`、不改任何历史 note、不回填历史结论、不写 journal、
不猜某条 note「其实想说什么」——只按写下来的字面判。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # 脚本模式（python scripts/xxx.py）也能 import ops
    sys.path.insert(0, str(PROJECT_ROOT))

from ops.done_evidence_audit import classify  # noqa: E402
from ops.done_evidence_audit import _journal_done_details, _read_jsonl  # noqa: E402

QUEUE_PATH = PROJECT_ROOT / "ops" / "queue.json"
JOURNAL_PATH = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "queue_evidence_strength_2026-12.md"

#: journal detail 之 classify 档不是这两档时，才算「有证据可反查」
_JOURNAL_EMPTY_GRADES = ("none", "weak", "empty")

#: 五类证据字段（accept 里点名的关键词族），顺序即输出顺序
EVIDENCE_CLASSES = ("commit", "rc", "test", "evidence", "metric")

#: 字段图例：给人读输出时一眼对上 accept 的措辞
FIELD_LEGEND = {
    "commit": "commit=提交号/sha",
    "rc": "rc=返回码/退出码",
    "test": "test=passed·单测·collected",
    "evidence": "evidence=证据/验收/复现/对账",
    "metric": "metric=数字型指标(bp/pp/%/条/t=/p=/CI)",
}

#: 提交号/测试/数字三类复用 q-598 的分类，这里只补「字面词」与另外两类
_COMMIT_WORD_RE = re.compile(r"\bcommit\b|提交|\bsha\b|\btree\b|\bHEAD\b", re.I)
_RC_RE = re.compile(
    r"\brc\s*[:=：]\s*-?\d+|\bRC\s*[:=：]\s*-?\d+|返回码|退出码"
    r"|\bexit(?:\s*code)?\s*[:=：]?\s*-?\d+\b",
    re.I,
)
_EVIDENCE_RE = re.compile(r"证据|验收|复现|留证|留痕|对账|可核验|证明")
_STAT_RE = re.compile(
    r"\bt\s*=\s*-?\d|\bp\s*=\s*0?\.\d|CI\s*\[|置信区间|显著", re.I
)

#: 默认长度下限（字）：一般 note 中位数 408 字；80 字以内基本写不下
#: 「改了什么 + 验证命令/rc + 提交号」三段，所以按 80 记 weak。
DEFAULT_MIN_CHARS = 80


def evidence_coverage(note: str) -> dict[str, list[str]]:
    """按五类证据字段拆 note，返回 {字段: [命中的原文片段]}；空列表即该字段缺失。"""
    text = (note or "").strip()
    cls = classify(text)
    cov: dict[str, list[str]] = {k: [] for k in EVIDENCE_CLASSES}
    cov["commit"].extend(cls["commit"])
    cov["commit"].extend(m.group(0) for m in _COMMIT_WORD_RE.finditer(text))
    cov["test"].extend(cls["test"])
    cov["test"].extend(cls["test_claim"])
    cov["metric"].extend(cls["number"])
    cov["metric"].extend(m.group(0) for m in _STAT_RE.finditer(text))
    cov["rc"].extend(m.group(0) for m in _RC_RE.finditer(text))
    cov["evidence"].extend(m.group(0) for m in _EVIDENCE_RE.finditer(text))
    return {k: sorted({s.strip() for s in v if s.strip()}) for k, v in cov.items()}


def judge(note: str, min_chars: int = DEFAULT_MIN_CHARS) -> dict:
    """判一条 done note。返回 id 之外的全部判定材料（纯函数，便于单测）。"""
    text = (note or "").strip()
    length = len(text)
    cov = evidence_coverage(text)
    missing = [k for k in EVIDENCE_CLASSES if not cov[k]]
    short = length < min_chars
    no_keyword = bool(missing) and len(missing) == len(EVIDENCE_CLASSES)
    if length == 0:
        why = "empty"
    elif short and no_keyword:
        why = "both"
    elif short:
        why = "short"
    elif no_keyword:
        why = "no_keyword"
    else:
        why = ""
    return {
        "length": length,
        "min_chars": min_chars,
        "coverage": cov,
        "missing": missing,
        "why": why,
        "weak": bool(why),
    }


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def journal_check(note_id: str, details: dict[str, str] | None,
                  note: str = "") -> dict:
    """按 id 反查 journal 最后一次 done detail，返回 {journal_grade, journal_len, recovery}。

    `details is None` = 没开 --journal，recovery 留空（不猜）。
    journal 无该行 → grade=none → 真弱；detail 本身 classify 仍 weak/empty → 真弱。
    `journal_same_as_note`：detail 与 queue note 逐字相同（说明没被覆盖，只触发长度闸门）。
    """
    if details is None:
        return {"journal_grade": "", "journal_len": 0, "recovery": "", "journal_detail": ""}
    jdetail = (details.get(note_id) or "").strip()
    jgrade = classify(jdetail)["grade"] if jdetail else "none"
    recovered = jgrade not in _JOURNAL_EMPTY_GRADES
    return {
        "journal_grade": jgrade,
        "journal_len": len(jdetail),
        "recovery": "recoverable" if recovered else "true_weak",
        "journal_detail": _collapse(jdetail),
        "journal_same_as_note": bool(jdetail) and _collapse(jdetail) == _collapse(note),
    }


def scan(items: list[dict], min_chars: int = DEFAULT_MIN_CHARS,
         since: str | None = None,
         journal_details: dict[str, str] | None = None) -> dict:
    """扫队列条目里的 done，返回 {totals, weak_items, missing_totals}。

    `journal_details`（id -> 最后一次 done detail）非 None 时，每条 weak 多带
    journal_grade / recovery 两列：recoverable = 证据文本还在 journal，true_weak = 真没证据。
    """
    done = [it for it in items if str(it.get("status")) == "done"]
    if since:
        done = [it for it in done if str(it.get("closed_at") or "") >= since]
    weak: list[dict] = []
    why_counts = {"empty": 0, "short": 0, "no_keyword": 0, "both": 0}
    grade_counts: dict[str, int] = {}
    recovery_counts = {"recoverable": 0, "true_weak": 0, "same": 0, "longer": 0}
    missing_totals = {k: 0 for k in EVIDENCE_CLASSES}
    for it in done:
        note = it.get("note")
        note = note if isinstance(note, str) else ("" if note is None else str(note))
        j = judge(note, min_chars)
        if not j["weak"]:
            continue
        why_counts[j["why"]] += 1
        for k in j["missing"]:
            missing_totals[k] += 1
        # q-598 分档（不含长度闸门）：用来把「本巡检多出来的」与「q-598 也判弱」分开
        g = classify(note.strip())["grade"]
        grade_counts[g] = grade_counts.get(g, 0) + 1
        qid = str(it.get("id") or "?")
        jc = journal_check(qid, journal_details, note=note)
        if jc["recovery"]:
            recovery_counts[jc["recovery"]] += 1
            if jc["recovery"] == "recoverable":
                same = "same" if jc["journal_same_as_note"] else "longer"
                recovery_counts[same] += 1
        weak.append({
            "id": qid,
            "title": _collapse(str(it.get("title") or ""))[:80],
            "closed_at": str(it.get("closed_at") or ""),
            "length": j["length"],
            "why": j["why"],
            "missing": j["missing"],
            "q598_grade": g,
            "note": _collapse(note),
            **jc,
        })
    return {
        "total_done": len(done),
        "weak": len(weak),
        "why_counts": why_counts,
        "q598_grade_counts": grade_counts,
        "recovery_counts": recovery_counts,
        "journal_enabled": journal_details is not None,
        "missing_totals": missing_totals,
        "weak_items": weak,
        "min_chars": min_chars,
        "since": since,
    }


def format_text(result: dict) -> str:
    lines = []
    for row in result["weak_items"]:
        missing = ",".join(row["missing"]) if row["missing"] else "-"
        note = row["note"] if row["note"] else "(空 note)"
        revert = ""
        if result.get("journal_enabled"):
            if row["recovery"] == "recoverable":
                same = "与note同文" if row.get("journal_same_as_note") else "覆盖后更全"
                revert = (f" 反查=可反查恢复(journal档={row['journal_grade']} "
                          f"{same} len={row['journal_len']})")
            else:
                revert = f" 反查=真弱(journal档={row['journal_grade'] or 'none'})"
        lines.append(
            f"WEAK {row['id']} len={row['length']} why={row['why']} "
            f"missing={missing}{revert}｜{note}"
        )
    w = result["why_counts"]
    mt = result["missing_totals"]
    gc = result.get("q598_grade_counts", {})
    summary = (
        f"SUMMARY done={result['total_done']} weak={result['weak']} "
        f"(empty={w['empty']} short={w['short']} no_keyword={w['no_keyword']} "
        f"both={w['both']}) q598_weak={gc.get('weak', 0) + gc.get('empty', 0)} "
        f"min_chars={result['min_chars']} "
        f"missing_totals={'/'.join(f'{k}={mt[k]}' for k in EVIDENCE_CLASSES)}"
    )
    if result.get("journal_enabled"):
        rc = result["recovery_counts"]
        summary += (
            f"｜journal=on 真弱={rc['true_weak']} 可反查恢复={rc['recoverable']}"
            f"(同文={rc.get('same', 0)} 覆盖后更全={rc.get('longer', 0)})"
            f" journal_bad_lines={result.get('journal_bad_lines', 0)}"
        )
    lines.append(summary)
    lines.append("字段图例：" + "｜".join(FIELD_LEGEND[k] for k in EVIDENCE_CLASSES))
    return "\n".join(lines)


def _load_queue(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise QueueUnreadable(f"读不出队列 {path}：{exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise QueueUnreadable(f"队列结构不是 {{'items': [...]}}：{path}")
    items = data["items"]
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            raise QueueUnreadable(f"第 {idx} 条不是对象（类型 {type(it).__name__}），拒绝对残缺结构下判")
    return items


class QueueUnreadable(Exception):
    """queue.json 读不出/结构不对——rc=2。"""


def write_report(result: dict, path: Path) -> None:
    w = result["why_counts"]
    mt = result["missing_totals"]
    gc = result.get("q598_grade_counts", {})
    q598_weak = gc.get("weak", 0) + gc.get("empty", 0)
    scope = f"（`--since {result['since']}`）" if result.get("since") else ""
    journal_on = bool(result.get("journal_enabled"))
    rc = result.get("recovery_counts", {"recoverable": 0, "true_weak": 0})
    md = [
        "# queue done 证据强度巡检（2026-12-08，q-833 首版 / q-849 加 journal 反查）",
        "",
        "> 只读：只读 `ops/queue.json` 的 done note 与 `data/logs/journal.jsonl` 的 done detail，"
        "不改 `ops/queue.py`、不写 journal、不改历史 note、不回填历史结论。",
        "> 分类复用 `ops/done_evidence_audit.classify()`（q-598 已锁单测），新增的只有 rc/证据措辞两类与长度闸门。",
        "",
        "## 结论",
        "",
        f"- 已收口任务 **{result['total_done']}** 条{scope}，weak **{result['weak']}** 条。",
        f"- 分因：空 note {w['empty']}、太短（<{result['min_chars']} 字）{w['short']}、"
        f"五类关键词全无 {w['no_keyword']}、又短又无词 {w['both']}。",
        f"- 按 q-598 口径（不含长度闸门）：weak/empty **{q598_weak}** 条、"
        f"medium {gc.get('medium', 0)}、strong {gc.get('strong', 0)}——"
        f"差额 {result['weak'] - q598_weak} 条是「关键词齐但字数不够」，属本巡检新增的长度闸门。",
        f"- 缺字段合计：{'、'.join(f'{k} {mt[k]}' for k in EVIDENCE_CLASSES)}（一条可同时缺多类，故合计 > weak）。",
    ]
    if journal_on:
        md.append(
            f"- **journal 反查**：{result['weak']} 条 weak 里，可反查恢复 **{rc['recoverable']}** 条"
            f"（其中 journal 与 note 同文 {rc.get('same', 0)} 条、覆盖后更长 {rc.get('longer', 0)} 条）、"
            f"真弱 **{rc['true_weak']}** 条；journal 坏行 {result.get('journal_bad_lines', 0)} 行（跳过不计数）。"
        )
        md.append(
            "- 口径：按 id 取 journal 里**最后一次** `action=done` 的 detail，用同一份 `classify()` 判档；"
            "档不是 weak/empty 即「可反查恢复」（note 被后来的覆盖写冲掉了，证据文本仍在 journal）。"
            "没有该 id 的 done 行，或 detail 本身也弱，才算**真弱**。"
        )
        md.append(
            "- 「同文」= journal detail 与 queue note 逐字相同：说明 note 没被覆盖，只是短到触发长度闸门，"
            "反查并不能补出新证据；「更长」才是真正的覆盖恢复。"
        )
    md += [
        "",
        "## 口径",
        "",
        "| 证据字段 | 判据 |",
        "| --- | --- |",
        "| commit | `classify()` 的 7~40 位 commit hash（含数字与 a-f，排除纯日期）；或字面 `commit`/`提交`/`sha`/`tree`/`HEAD` |",
        "| rc | `rc=0/1/2`、`返回码`、`退出码`、`exit=0` |",
        "| test | `N passed`、`N 单测`、`N collected`、`pytest`、`全绿`、`通过` |",
        "| evidence | `证据`、`验收`、`复现`、`留证`、`对账`、`可核验`、`证明` |",
        "| metric | `bp/pp/%/条/例/文件` 等带单位数字，或 `t=`、`p=0.x`、`CI[`、`显著` |",
        "",
        f"weak = 五类全缺 **或** note 去空白后 < {result['min_chars']} 字（默认 80，可 `--min-chars` 调）。",
        "",
        "## weak 清单（全部，不截断）",
        "",
    ]
    if result["weak_items"]:
        head = "| 任务 | 收口 | 字数 | 因 | 缺字段 | q-598档 |"
        sep = "| --- | --- | --- | --- | --- | --- |"
        if journal_on:
            head += " 反查 | journal档 | journal字数 |"
            sep += " --- | --- | --- |"
        head += " note |"
        sep += " --- |"
        md += [head, sep]
        for row in result["weak_items"]:
            note = row["note"].replace("|", "\\|") or "（空）"
            line = (
                f"| {row['id']} | {row['closed_at'][:16]} | {row['length']} | {row['why']} "
                f"| {','.join(row['missing']) or '-'} | {row.get('q598_grade', '?')} |"
            )
            if journal_on:
                if row.get("recovery") == "recoverable":
                    same = "同文" if row.get("journal_same_as_note") else "更长"
                    label = f"可反查恢复（{same}）"
                else:
                    label = "真弱"
                jgrade = row.get("journal_grade") or "none"
                line += f" {label} | {jgrade} | {row.get('journal_len', 0)} |"
            md.append(line + f" {note} |")
    else:
        md.append("（无）")
    md += [
        "",
        "## 与 q-598 审计的关系",
        "",
        "- q-598（`reports/done_evidence_audit_2026.md`）在 2026-12-07 审的是 **559 条**，弱 4 条；",
        "  本巡检验的是**当时的全量**（含 12-07 之后新增的收口），且多了 80 字下限。",
        "- 「提交号 / 测试数 / 数字指标」三类逐条复用同一份 `classify()`，同一条 note 的判定必然一致；",
        "  weak 数的差不是口径互相打架，而是本巡检把「关键词齐但一句话带过」（如 70 字的"
        "「37 例；全量 1507 passed」）也算弱——q-598 的 medium 在这里是 weak，表里 `q-598档` 列可逐条对上。",
        "- q-598 的 `weak_recoverable_in_journal` 只覆盖「classify 判弱/空」的那一小撮；"
        " q-849 的 `--journal` 把这层反查铺到全部 weak（含长度闸门判出来的），两边的 journal 读法同源。",
        "",
        "## 可执行的下一步",
        "",
        "- `queue.py done --note` 按三段写：`改了什么文件` + `验证命令与 rc/测试数` + `提交号`；",
        "  本脚本的 rc 可直接当闸门（有 weak 即 1），挂在周审计里，弱占比不降级成日报赞美。",
        "- 历史 note 不回填（历史是证据）；长度闸门只对之后的收口生效。",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="queue done 证据强度巡检（只读）")
    ap.add_argument("--queue", default=str(QUEUE_PATH), help="queue.json 路径")
    ap.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS,
                    help=f"note 长度下限（默认 {DEFAULT_MIN_CHARS} 字）")
    ap.add_argument("--since", help="只看 closed_at >= 该日期（YYYY-MM-DD）")
    ap.add_argument("--json", action="store_true", help="机器可读输出（含 weak 全量与原 note）")
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None,
                    help="写 Markdown 报告（不带路径时写默认报告路径）")
    ap.add_argument("--journal", nargs="?", const=str(JOURNAL_PATH), default=None,
                    help="journal.jsonl 路径；给了就按 id 反查最后一次 done detail，"
                         "weak 拆成「真弱/可反查恢复」（不带路径时读默认 journal）")
    args = ap.parse_args(argv)

    if args.min_chars < 0:
        print(f"ERROR rc=2 --min-chars 不能为负：{args.min_chars}", file=sys.stderr)
        return 2
    if args.since:
        try:
            from datetime import date
            date.fromisoformat(args.since)
        except ValueError:
            print(f"ERROR rc=2 --since 不是 YYYY-MM-DD：{args.since}", file=sys.stderr)
            return 2
    try:
        items = _load_queue(Path(args.queue))
    except QueueUnreadable as exc:
        print(f"ERROR rc=2 {exc}", file=sys.stderr)
        return 2

    journal_details = None
    journal_bad = 0
    if args.journal:
        jpath = Path(args.journal)
        if not jpath.is_file():
            print(f"WARN journal 不存在，反查列全按「真弱」计：{jpath}", file=sys.stderr)
            journal_details = {}
        else:
            rows, journal_bad = _read_jsonl(jpath)
            journal_details = _journal_done_details(rows)
            if journal_bad and not args.json:
                print(f"WARN journal 有 {journal_bad} 行坏行（并发追加半行），已跳过不计数",
                      file=sys.stderr)

    result = scan(items, min_chars=args.min_chars, since=args.since,
                  journal_details=journal_details)
    result["journal_bad_lines"] = journal_bad

    if args.json:
        print(json.dumps({**result, "rc": 1 if result["weak"] else 0},
                         ensure_ascii=False, indent=1))
    else:
        print(format_text(result))
    if args.report:
        write_report(result, Path(args.report))
        if not args.json:
            print(f"报告：{args.report}")
    return 1 if result["weak"] else 0


if __name__ == "__main__":
    sys.exit(main())
