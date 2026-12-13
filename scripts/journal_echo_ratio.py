#!/usr/bin/env python3
"""scripts/journal_echo_ratio.py — journal done detail 与 queue note 的逐字一致性（q-868，只读）

问题：`data/logs/journal.jsonl` 里的 `action=done` 行**能不能当 queue note 的第二份副本**？
如果能，`--journal` 反查就能恢复被覆盖的 note；如果不能（只是回声/截断），
那所有「用 journal 反查 note」的办法都只能覆盖同文的那一部分。

做法（只读，不改 journal / queue / ops/queue.py）：
1. 以 queue item id 为键，取**该 id 最后一条** `done` journal 行（target 优先，回退 task；
   target 与 task 不一致的行按 target 归属，这是 q-857 那类「本 tick 做了别的号」的形态）；
2. 把 queue `status=done` 的 note 与该行 `detail` 比，分四类：
   `逐字相同` / `journal 更长` / `journal 更短` / `无 journal 行`，各类给条数与占比与样例；
3. 对 `journal 更短` 再判一次成因：是**截断在长度上限**（detail 恰为全库最长、且是 note 前缀），
   还是**真分歧**（长度没到顶却对不上）。这一步是回答「独立副本」的关键：
   截断说明 journal 是 note 的**前缀回声**，不是独立采集的第二副本。

判据（写进报告，不用形容词）：
- `独立第二副本` 需要三条同时成立：无截断、无真分歧、≤上限的 note 同文率 = 100%；
- 只要有一条不成立，`--journal` 反查的覆盖范围就只有「同文那部分」，尾部丢失不可恢复。

用法：
    python scripts/journal_echo_ratio.py                 # 出报告 + 打印判定
    python scripts/journal_echo_ratio.py --json          # 机器读
    python scripts/journal_echo_ratio.py --no-report      # 只打印
rc：0 = 算完；2 = 输入缺失/结构不对。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE = PROJECT_ROOT / "ops" / "queue.json"
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "journal_echo_2026-12.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "journal_echo_2026-12.json"

K_IDENTICAL = "逐字相同"
K_LONGER = "journal更长"
K_SHORTER = "journal更短"
K_NONE = "无journal行"
KINDS = (K_IDENTICAL, K_LONGER, K_SHORTER, K_NONE)
SUB_TRUNCATED = "截断在上限（前缀回声）"
SUB_DIVERGENT = "真分歧（未到上限却对不上）"
SAMPLE_N = 5


class InputError(Exception):
    """输入判不了（rc=2）：文件缺失 / 读不动 / 结构不对。"""


def _rel(path: Path) -> str:
    """仓库内路径显示成相对路径；仓库外（测试用临时文件）原样显示。"""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except (ValueError, OSError):
        return str(path)


# ---------------------------------------------------------------- 读取

def load_queue(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise InputError(f"队列不存在：{path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"读不动 {path}：{exc}") from exc
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise InputError("queue 结构不对：缺 items 列表")
    for item in items:
        if not isinstance(item, dict) or "id" not in item:
            raise InputError("queue item 缺 id")
    return items


def load_journal(path: Path) -> tuple[list[dict[str, Any]], int]:
    """读 jsonl；坏行（半行/拼接行）跳过并计数（q-865 的领域，这里只当噪声处理）。"""
    if not path.exists():
        raise InputError(f"journal 不存在：{path}")
    rows: list[dict[str, Any]] = []
    bad = 0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise InputError(f"读不动 {path}：{exc}") from exc
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows, bad


def index_last_done(rows: Iterable[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], int]:
    """按 id 取最后一条 done：target 优先、task 回退；同 id 取 ts 最大的一条。"""
    last: dict[str, dict[str, Any]] = {}
    seen = 0
    for row in rows:
        if row.get("action") != "done":
            continue
        detail = row.get("detail")
        if not isinstance(detail, str):
            continue
        key = row.get("target") or row.get("task")
        if not isinstance(key, str) or not key:
            continue
        seen += 1
        prev = last.get(key)
        if prev is None or str(row.get("ts") or "") >= str(prev.get("ts") or ""):
            last[key] = row
    return last, seen


# ---------------------------------------------------------------- 分类

def classify(note: str, detail: str | None) -> str:
    if detail is None:
        return K_NONE
    if note == detail:
        return K_IDENTICAL
    if len(detail) > len(note):
        return K_LONGER
    return K_SHORTER


def shorter_subtype(note: str, detail: str, cap: int) -> str:
    """`journal 更短` 的成因：截断在长度上限且是前缀 → 回声；否则 → 真分歧。"""
    if len(detail) == cap and note.startswith(detail):
        return SUB_TRUNCATED
    return SUB_DIVERGENT


def _share(count: int, total: int) -> float:
    return count / total if total else 0.0


def build_analysis(queue_path: Path, journal_path: Path) -> dict[str, Any]:
    items = load_queue(queue_path)
    rows, bad = load_journal(journal_path)
    last, done_rows = index_last_done(rows)

    done = [x for x in items if x.get("status") == "done"]
    if not done:
        raise InputError("队列里没有 done 条目")
    done_with_note = [x for x in done if isinstance(x.get("note"), str) and x["note"].strip()]

    details = [r.get("detail") or "" for r in last.values()]
    cap = max((len(d) for d in details), default=0)
    at_cap = sum(1 for d in details if len(d) == cap)

    counts = {k: 0 for k in KINDS}
    subs = {SUB_TRUNCATED: 0, SUB_DIVERGENT: 0}
    samples: dict[str, list[dict[str, Any]]] = {k: [] for k in KINDS}
    subs_samples: dict[str, list[dict[str, Any]]] = {SUB_TRUNCATED: [], SUB_DIVERGENT: []}
    tail_loss = 0
    note_chars = 0
    whitespace_only = 0
    per_kind_ids: dict[str, list[str]] = {k: [] for k in KINDS}
    cap_within: list[tuple[int, bool]] = []   # (note 长度, 是否同文)

    for item in done:
        note = item.get("note") if isinstance(item.get("note"), str) else ""
        row = last.get(item["id"])
        detail = row.get("detail") if isinstance(row, dict) else None
        kind = classify(note, detail)
        counts[kind] += 1
        per_kind_ids[kind].append(item["id"])
        if detail is not None:
            note_chars += len(note)
            tail_loss += max(0, len(note) - len(detail))
            if len(note) <= cap:
                cap_within.append((len(note), kind == K_IDENTICAL))
            if note.strip() == detail.strip() and note != detail:
                whitespace_only += 1
            if kind == K_SHORTER:
                sub = shorter_subtype(note, detail, cap)
                subs[sub] += 1
                if len(subs_samples[sub]) < SAMPLE_N:
                    subs_samples[sub].append({
                        "id": item["id"], "note_len": len(note), "detail_len": len(detail),
                        "note_head": note[:60], "detail_head": detail[:60]})
        if len(samples[kind]) < SAMPLE_N:
            samples[kind].append({
                "id": item["id"],
                "note_len": len(note),
                "detail_len": (len(detail) if detail is not None else None),
                "note_head": (note[:60] if note else ""),
                "detail_head": ((detail or "")[:60]),
            })

    total = len(done)
    with_journal = total - counts[K_NONE]
    exact_in_cap = sum(1 for _, same in cap_within if same)
    exact_rate_all = _share(counts[K_IDENTICAL], with_journal)
    exact_rate_in_cap = _share(exact_in_cap, len(cap_within))
    notes_over_cap = sum(1 for item in done
                         if isinstance(item.get("note"), str) and len(item["note"]) > cap)
    truncated = subs[SUB_TRUNCATED]
    divergent = subs[SUB_DIVERGENT]
    independent = (truncated == 0 and divergent == 0 and len(cap_within) > 0
                   and exact_rate_in_cap >= 0.999)
    reasons = []
    if truncated:
        reasons.append(f"{truncated} 条 detail 恰为全库最长 {cap} 字且是 note 前缀 → journal 是截断回声")
    if divergent:
        reasons.append(f"{divergent} 条未到上限却对不上 → 与 note 真分歧")
    if cap_within and exact_rate_in_cap < 0.999:
        reasons.append(f"≤{cap} 字的 note 同文率只有 {exact_rate_in_cap:.1%}，不是 100%")

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "queue": _rel(queue_path),
            "journal": _rel(journal_path),
            "journal_lines": len(rows) + bad,
            "journal_ok": len(rows),
            "journal_bad": bad,
            "done_rows": done_rows,
            "queue_done": total,
            "queue_done_with_note": len(done_with_note),
            "detail_cap": cap,
            "detail_at_cap": at_cap,
            "current_cost_bp": 13.615,
            "legacy_cost_bp": 27.2,
            "read_only": True,
        },
        "counts": counts,
        "shares": {k: round(_share(v, total), 4) for k, v in counts.items()},
        "shares_with_journal": {k: round(_share(counts[k], with_journal), 4)
                                for k in (K_IDENTICAL, K_LONGER, K_SHORTER)},
        "shorter_subtype": {"counts": subs,
                            "shares": {k: round(_share(v, max(counts[K_SHORTER], 1)), 4)
                                       for k, v in subs.items()},
                            "samples": subs_samples},
        "samples": samples,
        "metrics": {
            "done_total": total,
            "with_journal": with_journal,
            "notes_over_cap": notes_over_cap,
            "note_chars_total": note_chars,
            "tail_loss_chars": tail_loss,
            "tail_loss_share": round(_share(tail_loss, note_chars), 4),
            "exact_rate_all": round(exact_rate_all, 4),
            "exact_rate_in_cap": round(exact_rate_in_cap, 4),
            "notes_in_cap": len(cap_within),
            "whitespace_only_diff": whitespace_only,
        },
        "verdict": {
            "independent_copy": independent,
            "reasons": reasons,
            "summary": ("journal 是 note 的独立第二副本" if independent
                        else "journal 不是 note 的独立第二副本"),
            "reverse_lookup_scope": ("可覆盖全部 done note" if independent
                                     else f"只能覆盖同文的 {counts[K_IDENTICAL]}/{total} 条"),
        },
    }


def render_md(res: dict[str, Any]) -> str:
    meta, metrics, verdict = res["meta"], res["metrics"], res["verdict"]
    lines: list[str] = []
    add = lines.append

    add("# journal done detail 与 queue note 的逐字一致性（2026-12）")
    add("")
    add("> 自动生成，勿手改。重跑：`python scripts/journal_echo_ratio.py`")
    add(f"> 生成时间：{meta['run_at']}｜只读 `{meta['queue']}`（{meta['queue_done']} 条 done）"
        f"与 `{meta['journal']}`（{meta['journal_ok']} 行可解析 / {meta['journal_bad']} 行坏行跳过）")
    add("> 不改 journal、不改历史 note、不改 `ops/queue.py`。")
    add("")
    add("## 一句话")
    add("")
    add(f"- **结论：{verdict['summary']}。** 逐字相同 {res['counts'][K_IDENTICAL]} 条"
        f"（{res['shares'][K_IDENTICAL]:.1%}），journal 更短 {res['counts'][K_SHORTER]} 条"
        f"（{res['shares'][K_SHORTER]:.1%}），journal 更长 {res['counts'][K_LONGER]} 条，"
        f"无 journal 行 {res['counts'][K_NONE]} 条（{res['shares'][K_NONE]:.1%}）。")
    add(f"- detail 全库最长恰好 {meta['detail_cap']} 字，有 {meta['detail_at_cap']} 条卡在这个长度上；"
        f"「journal 更短」里 {res['shorter_subtype']['counts'][SUB_TRUNCATED]} 条是"
        f"**截断在上限且正好是 note 前缀**，只有 {res['shorter_subtype']['counts'][SUB_DIVERGENT]} 条是真分歧。")
    add(f"- ≤{meta['detail_cap']} 字的 note 有 {metrics['notes_in_cap']} 条，其中同文 "
        f"{metrics['exact_rate_in_cap']:.1%}；>上限的 note {metrics['notes_over_cap']} 条，"
        f"尾部共丢 {metrics['tail_loss_chars']} 字（占 note 总字数 {metrics['tail_loss_share']:.1%}）。")
    add(f"- 所以 `--journal` 反查的覆盖范围是：{verdict['reverse_lookup_scope']}；"
        "**超过上限的尾部不可从 journal 恢复**，这不是「副本坏了」，是这个字段本来就没有存全。")
    add("")
    add("## 四类分布")
    add("")
    add("| 类别 | 条数 | 占全部 done | 占「有 journal 行」 |")
    add("|---|---|---|---|")
    for kind in KINDS:
        col2 = res["shares"][kind]
        col3 = ("—" if kind == K_NONE else f"{res['shares_with_journal'][kind]:.1%}")
        add(f"| {kind} | {res['counts'][kind]} | {col2:.1%} | {col3} |")
    add("")
    add(f"分母：全部 done {metrics['done_total']} 条；有 journal 行 {metrics['with_journal']} 条"
        f"（差 {res['counts'][K_NONE]} 条没写过 done 行）。")
    add("")
    add("## 样例（每类最多 5 条）")
    add("")
    for kind in KINDS:
        add(f"**{kind}**")
        add("")
        add("| id | note 字数 | detail 字数 | note 开头 |")
        add("|---|---|---|---|")
        for s in res["samples"][kind]:
            dlen = "—" if s["detail_len"] is None else str(s["detail_len"])
            head = (s["note_head"] or "").replace("|", "/")
            add(f"| {s['id']} | {s['note_len']} | {dlen} | {head} |")
        add("")
    add("## 「journal 更短」的两种成因")
    add("")
    add("| 成因 | 条数 | 占更短 | 含义 |")
    add("|---|---|---|---|")
    add(f"| {SUB_TRUNCATED} | {res['shorter_subtype']['counts'][SUB_TRUNCATED]} | "
        f"{res['shorter_subtype']['shares'][SUB_TRUNCATED]:.1%} | 上限截断，前缀一致，尾部丢失 |")
    add(f"| {SUB_DIVERGENT} | {res['shorter_subtype']['counts'][SUB_DIVERGENT]} | "
        f"{res['shorter_subtype']['shares'][SUB_DIVERGENT]:.1%} | 长度没到顶却对不上，属真分歧 |")
    add("")
    for sub in (SUB_TRUNCATED, SUB_DIVERGENT):
        items = res["shorter_subtype"]["samples"][sub]
        if not items:
            continue
        add(f"**{sub}** 样例：")
        add("")
        for s in items:
            add(f"- `{s['id']}`｜note {s['note_len']} 字 / detail {s['detail_len']} 字｜"
                f"note：{s['note_head'].replace('|', '/')}")
        add("")
    add("## 判据与结论")
    add("")
    add("判「独立第二副本」要求三条同时成立：① detail 没有被长度上限截断；"
        "② 没有未到上限却对不上的真分歧；③ ≤上限的 note 同文率 100%。")
    add("")
    for r in verdict["reasons"]:
        add(f"- 不成立：{r}。")
    if not verdict["reasons"]:
        add("- 三条全部成立。")
    add("")
    add(f"- 逐字相同率（全部 done，含无 journal 行）：{metrics['exact_rate_all']:.1%}；"
        f"限定 ≤{meta['detail_cap']} 字的 note：{metrics['exact_rate_in_cap']:.1%}。")
    add(f"- 只差首尾空白（strip 后相同）的还有 {metrics['whitespace_only_diff']} 条，"
        "不改变上面的判定，但会让「逐字」比「语义」更严一点。")
    add("")
    add("## 局限")
    add("")
    add("- 只读两个已落盘文件；journal 里有坏行（本脚本跳过并计数），坏行本身的成因不归本任务。")
    add(f"- detail 上限 {meta['detail_cap']} 字是从数据里实测的最大值（{meta['detail_at_cap']} 条卡在此），"
        "不是从代码里读的常量；若代码里的上限改过，历史行会呈混合上限，本脚本只看当前最大值。")
    add("- 同一 id 有多条 done 行时取 ts 最大的一条；拿 queue note 比的是「最后一次 done」，"
        "不代表 queue note 曾经被覆盖过。")
    add("- 结论只涉及「能不能用 journal 恢复 note」这一件事，不评价 journal 作为事件流水是否够用。")
    add(f"- 本报告与成本口径无关；为 md/json 巡检兼容标注现状单位成本 13.615bp 与旧双计 27.2bp，"
        "两者在本任务里都不参与计算。")
    add("")
    return "\n".join(lines)


def _print_summary(res: dict[str, Any]) -> None:
    c = res["counts"]
    print("四类：" + "｜".join(f"{k}={c[k]}" for k in KINDS))
    print("占比：" + "｜".join(f"{k}={res['shares'][k]:.1%}" for k in KINDS))
    print(f"判定：{res['verdict']['summary']}｜反查覆盖：{res['verdict']['reverse_lookup_scope']}")
    for r in res["verdict"]["reasons"]:
        print("  - " + r)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="journal done detail vs queue note 逐字一致率（只读）")
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--journal", type=Path, default=DEFAULT_JOURNAL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args(argv)

    try:
        res = build_analysis(args.queue, args.journal)
    except InputError as exc:
        print(f"INPUT_ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        _print_summary(res)

    if not args.no_report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_md(res), encoding="utf-8")
        args.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"写出 {args.report} / {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
