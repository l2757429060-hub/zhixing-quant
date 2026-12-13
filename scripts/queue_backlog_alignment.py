"""scripts/queue_backlog_alignment.py — 队列 refill_key 与 backlog 源条目的只读漂移对账（q-546）

为什么要有这个脚本：

`ops/plan.py::plan_supply` 从 backlog 灌任务时，队列条目的 `refill_key` 写成
`backlog:<id>`，title / files 是从 backlog **当时**那一版抄过来的。抄完以后两侧都可能
被改：backlog 的 title 改词、files 增删，或者队列条目被换成另一件事（历史上有过手工
改标题、拆并任务的先例）。于是同一个 `refill_key` 指向的「标题+文件」和源条目对不上。

危害有两层：

1. **照错标题干**：tick 只看队列条目的 title / files / accept，标题异源时接活的人会
   按错的验收口径开工；q-146 就是活例子——队列条目『首条 A 级前瞻记录的端到端审计』
   挂着 `backlog:b-103`（『哨兵写入/恢复补 actor 留痕』），files 是 forward 审计的三件套，
   与 b-103 的 night_train/queue 完全无关。
2. **源条目永不落地**：`plan.mark_queued` 按 `refill_key` 把 b-103 标成 queued(queued_as=q-146)，
   `plan.sync` 只在 q-146 关闭时回写 b-103——而 q-146 做的是另一件事，b-103 的真实工作
   没有任何一条队列条目在跑，等于账面上「已排队」，实际永久压住。

这个脚本只读对比，不给任何一侧写盘：

- 逐条取 `refill_key` 形如 `backlog:b-NNN` 的队列条目，与 backlog 源条目比 title（忽略空白）
  与 files（排序后集合比较）；
- **live（pending / in_progress）** 判定不一致 → MISMATCH，并给处置建议（改 refill_key /
  源条目退回 open / 丢弃条目），源条目状态一并打印，能看出「标了 queued 但活没落地」；
- 指向不存在的 backlog id（id 复用/删除后的残留）→ ORPHAN，同样对 live 报错；
- **历史（done / failed / dropped）** 漂移只统计、不报错——窗口已关闭，照错标题干的
   风险不再存在，报错只会制造噪音。

退出码：
    0  没有 live 漂移（历史漂移只进统计）
    2  存在 live 漂移 / 无源条目（需要处置）
    3  queue.json / backlog.json 读不了或结构不对
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
QUEUE_PATH = ROOT / "ops" / "queue.json"
BACKLOG_PATH = ROOT / "ops" / "backlog.json"

LIVE_STATUSES = {"pending", "in_progress"}
HISTORY_STATUSES = {"done", "failed", "dropped"}

VERDICT_LABEL = {
    "OK": "一致",
    "TITLE_MISMATCH": "标题异源",
    "FILES_DRIFT": "files 漂移",
    "TITLE_AND_FILES": "标题与 files 都漂移",
    "NO_SOURCE": "无源条目",
}

_SUGGEST = {
    "TITLE_MISMATCH": (
        "队列条目与源条目不是同一件事：清空/改写该条 refill_key，并把源条目退回 open（或按 "
        "backlog 最新标题同步队列）；确认前不要按队列标题开工"
    ),
    "FILES_DRIFT": (
        "files 与源条目不一致：以实际要动的文件为准——队列条目已认领就回写源条目 files，未认领"
        "就按源条目更新队列；两侧都别盲改，先看 pod/看板声明的文件集"
    ),
    "TITLE_AND_FILES": (
        "标题与 files 都不同源：几乎可以确定这条 refill_key 是陈旧键（条目被换过内容）。"
        "清空/改写 refill_key 保留真实工作，并把源条目退回 open 重新排队"
    ),
    "NO_SOURCE": (
        "refill_key 指向的 backlog 条目不存在（id 被删或复用）：手工条目应清空该键，"
        "从 backlog 灌入的条目应改指向现存源，否则 plan.mark_queued / sync 永远找不到另一侧"
    ),
}


def _norm_title(value: Any) -> str:
    """标题比较口径：去掉全部空白后逐字比（只差空格不算漂移）。"""
    return re.sub(r"\s+", "", str(value or ""))


def _norm_files(value: Any) -> list[str]:
    """files 比较口径：逐个 strip 后排序，顺序不同不算漂移。"""
    return sorted(str(x).strip() for x in (value or []) if str(x).strip())


def _files_diff(queue_files: list[str], backlog_files: list[str]) -> tuple[list[str], list[str]]:
    qs, bs = set(queue_files), set(backlog_files)
    return sorted(qs - bs), sorted(bs - qs)


def classify_item(item: dict[str, Any], backlog_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """单条队列条目的对账结果。纯函数，不读写盘。"""
    key = str(item.get("refill_key") or "")
    status = str(item.get("status") or "")
    if not key.startswith("backlog:"):
        return {"applies": False}
    backlog_id = key.split(":", 1)[1].strip()
    src = backlog_by_id.get(backlog_id)
    q_files = _norm_files(item.get("files"))
    result: dict[str, Any] = {
        "applies": True,
        "queue_id": str(item.get("id") or ""),
        "backlog_id": backlog_id,
        "queue_status": status,
        "scope": "live" if status in LIVE_STATUSES else ("history" if status in HISTORY_STATUSES else "other"),
        "queue_title": str(item.get("title") or ""),
        "queue_accept": list(item.get("accept") or []),
        "queue_files": q_files,
        "source_status": None,
        "source_queued_as": None,
        "source_title": None,
        "source_files": [],
        "only_in_queue": [],
        "only_in_backlog": [],
        "verdict": "",
        "label": "",
        "suggestion": "",
    }
    if src is None:
        result.update(verdict="NO_SOURCE", label=VERDICT_LABEL["NO_SOURCE"])
        result["suggestion"] = _SUGGEST["NO_SOURCE"]
        return result

    s_files = _norm_files(src.get("files"))
    title_same = _norm_title(item.get("title")) == _norm_title(src.get("title"))
    files_same = q_files == s_files
    if title_same and files_same:
        verdict = "OK"
    elif not title_same and files_same:
        verdict = "TITLE_MISMATCH"
    elif title_same and not files_same:
        verdict = "FILES_DRIFT"
    else:
        verdict = "TITLE_AND_FILES"
    only_q, only_b = _files_diff(q_files, s_files)
    result.update(
        source_status=src.get("status"),
        source_queued_as=src.get("queued_as"),
        source_title=str(src.get("title") or ""),
        source_files=s_files,
        only_in_queue=only_q,
        only_in_backlog=only_b,
        verdict=verdict,
        label=VERDICT_LABEL[verdict],
    )
    if verdict != "OK":
        result["suggestion"] = _SUGGEST[verdict]
    return result


def audit(queue_data: dict[str, Any], backlog_data: dict[str, Any]) -> dict[str, Any]:
    """对账入口：返回统计 + 逐条结果。queue/backlog 都是已解析的 dict。"""
    items = list(queue_data.get("items") or [])
    backlog_items = list(backlog_data.get("items") or [])
    backlog_by_id = {str(b.get("id") or ""): b for b in backlog_items}
    rows = [r for r in (classify_item(i, backlog_by_id) for i in items) if r.get("applies")]

    stats: dict[str, Any] = {
        "queue_items": len(items),
        "backlog_items": len(backlog_items),
        "backlog_keyed": len(rows),
        "live": sum(1 for r in rows if r["scope"] == "live"),
        "history": sum(1 for r in rows if r["scope"] == "history"),
        "other": sum(1 for r in rows if r["scope"] == "other"),
        "by_verdict": {},
        "live_by_verdict": {},
        "history_by_verdict": {},
    }
    for scope_key, scope in (("by_verdict", None), ("live_by_verdict", "live"), ("history_by_verdict", "history")):
        bucket: dict[str, int] = {}
        for r in rows:
            if scope and r["scope"] != scope:
                continue
            bucket[r["verdict"]] = bucket.get(r["verdict"], 0) + 1
        stats[scope_key] = bucket

    live_issues = [r for r in rows if r["scope"] == "live" and r["verdict"] != "OK"]
    # 同一 backlog 键被多个 live 条目同时占用：refill 的去重挡不住人工改键，单列提醒。
    seen: dict[str, list[str]] = {}
    for r in rows:
        if r["scope"] == "live":
            seen.setdefault(r["backlog_id"], []).append(r["queue_id"])
    duplicates = {k: v for k, v in seen.items() if len(v) > 1}
    return {"stats": stats, "rows": rows, "live_issues": live_issues, "duplicate_live_keys": duplicates}


def _fmt_files_diff(row: dict[str, Any], limit: int = 3) -> str:
    parts = []
    if row["only_in_queue"]:
        parts.append("队列多 " + ",".join(row["only_in_queue"][:limit])
                     + ("…" if len(row["only_in_queue"]) > limit else ""))
    if row["only_in_backlog"]:
        parts.append("源多 " + ",".join(row["only_in_backlog"][:limit])
                     + ("…" if len(row["only_in_backlog"]) > limit else ""))
    return "；".join(parts) or "—"


def _source_note(row: dict[str, Any]) -> str:
    """源条目状态的一句话：重点抓「标了 queued 但队列做的是别的事」。"""
    if row["verdict"] == "NO_SOURCE":
        return "源条目不存在"
    st, qa = row["source_status"], row["source_queued_as"]
    note = f"源条目 {row['backlog_id']} 状态={st}"
    if qa:
        note += f"(queued_as={qa})"
    if st == "queued" and row["scope"] == "live" and row["verdict"] != "OK":
        note += "：账面已入队，但队列条目做的是另一件事 → 该活不会落地"
    return note


def render_text(result: dict[str, Any], show_history: bool = False) -> str:
    s = result["stats"]
    lines = ["队列 refill_key↔backlog 漂移对账（只读，不写 queue.json / backlog.json）"]
    lines.append(
        f"队列 {s['queue_items']} 条｜带 backlog 键 {s['backlog_keyed']} 条"
        f"（live {s['live']} / 历史 {s['history']} / 其他 {s['other']}）｜backlog {s['backlog_items']} 条"
    )
    lines.append("判定分布：" + "｜".join(
        f"{VERDICT_LABEL[k]} {v}" for k, v in sorted(s["by_verdict"].items())))
    lines.append("")
    issues = result["live_issues"]
    if issues:
        lines.append(f"live 问题 {len(issues)} 条（需处置）：")
        for r in issues:
            sev = "MISMATCH" if r["verdict"] != "NO_SOURCE" else "ORPHAN"
            lines.append(f"  [{sev}] {r['queue_id']} → {r['backlog_id']}（{r['queue_status']}）{r['label']}")
            lines.append(f"    队列标题：{r['queue_title']}")
            if r["verdict"] != "NO_SOURCE":
                lines.append(f"    源条目标题：{r['source_title']}")
            lines.append(f"    files：{_fmt_files_diff(r)}")
            lines.append(f"    {_source_note(r)}")
            lines.append(f"    建议：{r['suggestion']}")
            lines.append("")
    else:
        lines.append("live 问题 0 条（历史漂移只统计）")
        lines.append("")

    hist = [r for r in result["rows"] if r["scope"] == "history" and r["verdict"] != "OK"]
    if hist:
        lines.append(f"历史（已关闭）漂移 {len(hist)} 条，只统计不报错："
                     + "｜".join(f"{VERDICT_LABEL[k]} {v}" for k, v in sorted(s["history_by_verdict"].items())
                                  if k != "OK"))
        if show_history:
            for r in hist:
                lines.append(f"  {r['queue_id']}→{r['backlog_id']} {r['queue_status']} {r['label']}：{_fmt_files_diff(r)}")
    if result["duplicate_live_keys"]:
        lines.append("live 同键多条目：" + "；".join(
            f"{k} ← {','.join(v)}" for k, v in result["duplicate_live_keys"].items()))
    return "\n".join(lines)


def _load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError(f"{path} 结构不对：缺 items 列表")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="队列 refill_key 与 backlog 漂移对账（只读）")
    parser.add_argument("--queue", type=Path, default=QUEUE_PATH)
    parser.add_argument("--backlog", type=Path, default=BACKLOG_PATH)
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--live-only", action="store_true", help="只列 live 问题，不打印历史统计")
    parser.add_argument("--show-history", action="store_true", help="逐条打印历史漂移明细")
    parser.add_argument("--limit", type=int, default=0, help="live 问题最多打印几条（0=全部）")
    args = parser.parse_args(argv)

    try:
        result = audit(_load(args.queue), _load(args.backlog))
    except (OSError, ValueError, json.JSONDecodeError) as exc:  # noqa: BLE001 - 读不了就是读不了
        print(f"FAIL 读取对账输入失败：{exc}", file=sys.stderr)
        return 3

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        text = render_text(result, show_history=args.show_history)
        if args.limit and len(result["live_issues"]) > args.limit:
            head = text.split("\nlive 问题", 1)[0]
            print(head)
            for r in result["live_issues"][: args.limit]:
                print(f"  {r['queue_id']} → {r['backlog_id']} {r['label']}")
            print(f"…其余 {len(result['live_issues']) - args.limit} 条省略（--limit 0 看全部）")
        else:
            print(text)
    return 2 if result["live_issues"] else 0


if __name__ == "__main__":
    sys.exit(main())
