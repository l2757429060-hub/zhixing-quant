#!/usr/bin/env python3
"""scripts/journal_origin_probe.py — 早期 done 在 journal 里没有行的成因核对（q-867，只读）。

要回答的问题：**q-007/008/009/010/011/013 六条 12-05 收口的 done，为什么在
`data/logs/journal.jsonl` 里一行都搜不到——是「机制未启用」，还是「写了但写丢了」？**

两者的事后含义完全不同：前者是历史遗留、补不回来也不必补；后者是留痕系统的
可靠性缺陷，之后每一条 done 都可能悄悄消失。所以这里不靠印象，只用四个可核对的事实对撞：

1. 每条任务在 journal 里按 `target` / `task` 搜**任何** action 行 → 有无行、最早/最晚 ts、action 分布；
2. journal 全量最早 ts（=留痕机制的出生时间，文件第一行就是 `add q-073 留痕系统自检`）、
   最早 `action=done` 行 ts；
3. `ops/queue.json` 里该任务的 `closed_at`（=这条收口**实际发生**的时间）：
   `closed_at` 早于 journal 出生 → 当时根本没有可写的通道，属「机制未启用」；
   `closed_at` 晚于 journal 出生却仍无行 → 才够格算「写入丢失（疑似）」；
4. 不只看这六条：整体对照——journal 出生前收口的任务共几条、其中有行的几条；
   出生后 `status=done` 的任务共几条、缺 `done` 行的几条。
   只有「出生前全空 + 出生后零缺口」同时成立，才敢把结论写成机制问题而不是丢行问题。

返回码（验收口径）：

    0  六条全部判为「有行」或「机制未启用」（结论收敛）
    1  出现「写入丢失（疑似）」或「队列无 closed_at 无法定时」
    2  journal / queue.json 读不出，或不是预期结构

**匹配口径**：只在 `target` / `task` 两个字段上认任务号，**不进 `detail`**——别人在
自己的 done detail 里提一句 q-007（如「note 含 q-007」）不是这条任务的行，算进去就会
把「0 行」的结论做假。想核对「原文到底有没有提到过」用 `--mentions`：它把每一处命中
标成 `row`（字段就是它）/ `foreign`（别人 detail 提及）/ `bad_line`（坏行残片），
只作旁证，不改判词、不改 rc。

用法::

    python scripts/journal_origin_probe.py
    python scripts/journal_origin_probe.py --json
    python scripts/journal_origin_probe.py --mentions
    python scripts/journal_origin_probe.py --ids q-007,q-008 --journal data/logs/journal.jsonl

刻意不做的事：不改 journal、不改 queue.json、不改任何历史 note/报告、不回填历史行。
只读现有字节，按写下来的字面判。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # 脚本模式（python scripts/xxx.py）也能 import
    sys.path.insert(0, str(PROJECT_ROOT))

JOURNAL_PATH = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
QUEUE_PATH = PROJECT_ROOT / "ops" / "queue.json"

#: accept 点名的六条（12-05 收口、journal 里搜不到）
DEFAULT_IDS = ("q-007", "q-008", "q-009", "q-010", "q-011", "q-013")

#: 判词
HAS_LINES = "有行"
NOT_ENABLED = "机制未启用（收口早于 journal 出生）"
SUSPECT_LOSS = "写入丢失（疑似：收口晚于 journal 出生却无行）"
UNKNOWN = "无法定（队列里没有 closed_at）"


# ---------------------------------------------------------------- 读取

def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int, int]:
    """读 jsonl：返回 (合法行, 坏行数, 空行数)。坏行跳过，不抛不静默丢——只计数。"""
    rows: list[dict[str, Any]] = []
    bad = 0
    blank = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                blank += 1
                continue
            try:
                rec = json.loads(line)
            except (ValueError, TypeError):
                bad += 1
                continue
            if isinstance(rec, dict):
                rows.append(rec)
            else:
                bad += 1
    return rows, bad, blank


def read_queue_items(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("queue.json 不是对象")
    items = data.get("items")
    if not isinstance(items, list):
        raise ValueError("queue.json 缺 items 列表")
    return [it for it in items if isinstance(it, dict)]


# ---------------------------------------------------------------- 核心

def index_journal(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """按 target 与 task 两个字段建索引（任一命中都算这条任务的行）。"""
    idx: dict[str, list[dict[str, Any]]] = {}
    for rec in rows:
        for key in ("target", "task"):
            val = str(rec.get(key) or "").strip()
            if val:
                idx.setdefault(val, []).append(rec)
    return idx


def journal_birth(rows: Iterable[dict[str, Any]]) -> dict[str, str]:
    """journal 出生时间：全量最早 ts、最早 done 行 ts、最早 claim 行 ts。

    注意不能取「文件第一行」：并发追加时行序不保证是时间序（q-356 之后也仍可能
    排序漂移），所以按 ts 最小值算。
    """
    first_ts = ""
    first_done = ""
    first_claim = ""
    for rec in rows:
        ts = str(rec.get("ts") or "")
        if not ts:
            continue
        if not first_ts or ts < first_ts:
            first_ts = ts
        action = rec.get("action")
        if action == "done" and (not first_done or ts < first_done):
            first_done = ts
        elif action == "claim" and (not first_claim or ts < first_claim):
            first_claim = ts
    return {"first_ts": first_ts, "first_done_ts": first_done, "first_claim_ts": first_claim}


def judge(entry: dict[str, Any], birth_ts: str) -> str:
    """单条判词：有行优先；无行时用 closed_at 与 journal 出生时间对撞。"""
    if entry["count"] > 0:
        return HAS_LINES
    closed = entry.get("closed_at") or ""
    if not closed:
        return UNKNOWN
    if not birth_ts or closed <= birth_ts:
        return NOT_ENABLED
    return SUSPECT_LOSS


def probe(ids: Iterable[str], rows: list[dict[str, Any]], items: list[dict[str, Any]]) -> dict[str, Any]:
    idx = index_journal(rows)
    birth = journal_birth(rows)
    tasks = {str(it.get("id")): it for it in items}
    birth_ts = birth["first_ts"]

    out_entries: list[dict[str, Any]] = []
    for qid in ids:
        task = tasks.get(qid, {})
        recs = idx.get(qid, [])
        actions: dict[str, int] = {}
        for rec in recs:
            a = str(rec.get("action") or "")
            actions[a] = actions.get(a, 0) + 1
        tses = sorted(str(rec.get("ts") or "") for rec in recs if rec.get("ts"))
        entry = {
            "id": qid,
            "title": task.get("title", ""),
            "status": task.get("status", ""),
            "claimed_at": task.get("claimed_at"),
            "closed_at": task.get("closed_at"),
            "count": len(recs),
            "first_ts": tses[0] if tses else None,
            "last_ts": tses[-1] if tses else None,
            "actions": actions,
        }
        entry["verdict"] = judge(entry, birth_ts)
        out_entries.append(entry)

    # ---- 整体对照：出生前收口的任务 / 出生后 done 的任务
    pre_birth = [it for it in items if it.get("closed_at") and birth_ts and it["closed_at"] <= birth_ts]
    pre_with_lines = [it["id"] for it in pre_birth if idx.get(str(it.get("id")))]
    post_done = [it for it in items if it.get("status") == "done" and it.get("closed_at")
                 and birth_ts and it["closed_at"] > birth_ts]
    post_missing_done = [
        it["id"] for it in post_done
        if not any(str(rec.get("action")) == "done" for rec in idx.get(str(it.get("id")), []))
    ]

    aggregate = {
        "pre_birth_closed": len(pre_birth),
        "pre_birth_with_any_line": len(pre_with_lines),
        "pre_birth_with_any_line_ids": sorted(pre_with_lines),
        "post_birth_done": len(post_done),
        "post_birth_done_missing_done_line": len(post_missing_done),
        "post_birth_missing_ids": sorted(post_missing_done),
    }

    verdicts = [e["verdict"] for e in out_entries]
    if any(v == SUSPECT_LOSS for v in verdicts):
        headline = "至少一条判为「写入丢失（疑似）」——留痕系统当时已有通道却漏了这条，需继续查"
    elif any(v == UNKNOWN for v in verdicts):
        headline = "有条目在队列里没有 closed_at，无法定时——先补时间再下结论"
    elif (all(v == NOT_ENABLED for v in verdicts) and not pre_with_lines):
        headline = ("%d 条均无行且收口全部早于 journal 出生；出生前收口的任务共 %d 条、有行 %d 条；"
                    "出生后 done %d 条、缺 done 行 %d 条 → 机制未启用，不是写入丢失"
                    % (len(verdicts), len(pre_birth), len(pre_with_lines),
                       len(post_done), len(post_missing_done)))
    else:
        headline = "结论未收敛：六条判定不一致，见逐条明细"

    return {
        "ids": list(ids),
        "journal_birth": birth,
        "entries": out_entries,
        "aggregate": aggregate,
        "headline": headline,
    }


def exit_code(result: dict[str, Any]) -> int:
    verdicts = [e["verdict"] for e in result["entries"]]
    if any(v in (SUSPECT_LOSS, UNKNOWN) for v in verdicts):
        return 1
    return 0


def find_mentions(ids: Iterable[str], journal_path: Path) -> dict[str, list[dict[str, Any]]]:
    """原文里提到这些 id 的每一处（含坏行）：只作旁证，不改判词、不改 rc。

    为什么要做这一步：按 `target`/`task` 字段搜是 0 行，但原文里可能还有别的地方
    写到过这个号（别人的 detail 里提一嘴、或并发撕裂的坏行残片）。如果不过一遍原文，
    「0 行」就可能把「有一行但坏了」也算成「没有」，结论会偏。
    """
    import re as _re

    patterns = {qid: _re.compile(r"(?<![0-9])" + _re.escape(qid) + r"(?![0-9])") for qid in ids}
    found: dict[str, list[dict[str, Any]]] = {qid: [] for qid in patterns}
    with journal_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            for qid, pat in patterns.items():
                if not pat.search(line):
                    continue
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        raise ValueError("非对象")
                    own = qid in (str(rec.get("target") or "").strip(), str(rec.get("task") or "").strip())
                    found[qid].append({
                        "own": own,
                        "kind": "row" if own else "foreign",
                        "ts": rec.get("ts"),
                        "action": rec.get("action"),
                        "actor": rec.get("actor"),
                        "target": rec.get("target"),
                        "task": rec.get("task"),
                        "snippet": str(rec.get("detail") or "")[:80],
                    })
                except ValueError:
                    found[qid].append({"own": False, "kind": "bad_line",
                                       "ts": None, "action": None, "actor": None,
                                       "target": None, "task": None,
                                       "snippet": line[:80]})
    return found


# ---------------------------------------------------------------- 输出

def format_human(result: dict[str, Any], journal_path: Path, queue_path: Path) -> str:
    birth = result["journal_birth"]
    lines = [
        "journal=%s" % journal_path,
        "queue  =%s" % queue_path,
        "journal 全量最早 ts=%s｜最早 done 行 ts=%s｜最早 claim 行 ts=%s"
        % (birth["first_ts"] or "-", birth["first_done_ts"] or "-", birth["first_claim_ts"] or "-"),
        "",
        "%-7s %-30s %-6s %-22s %-22s %s" % ("id", "判词", "行数", "最早 ts", "最晚 ts", "closed_at"),
    ]
    for e in result["entries"]:
        lines.append("%-7s %-30s %-6d %-22s %-22s %s"
                     % (e["id"], e["verdict"], e["count"], e["first_ts"] or "-",
                        e["last_ts"] or "-", e["closed_at"] or "-"))
        if e["actions"]:
            lines.append("        action 分布：%s" % json.dumps(e["actions"], ensure_ascii=False))
    agg = result["aggregate"]
    lines += [
        "",
        "整体对照：出生前收口 %d 条（有行 %d 条）｜出生后 done %d 条（缺 done 行 %d 条）"
        % (agg["pre_birth_closed"], agg["pre_birth_with_any_line"],
           agg["post_birth_done"], agg["post_birth_done_missing_done_line"]),
    ]
    if result.get("mentions"):
        lines += ["", "原文提及（旁证，含坏行残片；只有 kind=row 才算该任务自己的行）："]
        for qid, hits in result["mentions"].items():
            kinds: dict[str, int] = {}
            for h in hits:
                kinds[h["kind"]] = kinds.get(h["kind"], 0) + 1
            lines.append("  %s 原文命中 %d 处：%s" % (qid, len(hits), json.dumps(kinds, ensure_ascii=False)))
            for h in hits:
                lines.append("    [%s] ts=%s action=%s actor=%s target=%s ｜ %s"
                             % (h["kind"], h["ts"] or "-", h["action"] or "-", h["actor"] or "-",
                                h["target"] or "-", h["snippet"]))
    lines.append("")
    lines.append("结论：%s" % result["headline"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="早期 done 无 journal 行的成因核对（只读）")
    ap.add_argument("--ids", default=",".join(DEFAULT_IDS), help="逗号分隔的任务号")
    ap.add_argument("--journal", default=str(JOURNAL_PATH), help="journal.jsonl 路径")
    ap.add_argument("--queue", default=str(QUEUE_PATH), help="queue.json 路径")
    ap.add_argument("--json", action="store_true", help="输出 JSON（便于对账/落报告）")
    ap.add_argument("--mentions", action="store_true",
                    help="额外扫原文提到这些 id 的每一处（含坏行），只作旁证、不改 rc")
    args = ap.parse_args(argv)

    ids = [s.strip() for s in str(args.ids).split(",") if s.strip()]
    if not ids:
        print("参数非法：--ids 为空", file=sys.stderr)
        return 2

    jp = Path(args.journal)
    qp = Path(args.queue)
    try:
        rows, bad, blank = read_jsonl(jp)
        items = read_queue_items(qp)
    except (OSError, ValueError) as exc:
        print("读不出 journal/queue：%s" % exc, file=sys.stderr)
        return 2

    result = probe(ids, rows, items)
    result["journal_file"] = str(jp)
    result["journal_lines"] = {"ok": len(rows), "bad": bad, "blank": blank}
    if args.mentions:
        result["mentions"] = find_mentions(ids, jp)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_human(result, jp, qp))
    return exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
