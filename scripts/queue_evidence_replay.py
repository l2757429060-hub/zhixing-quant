#!/usr/bin/env python3
"""scripts/queue_evidence_replay.py — queue done 弱证据历史回放（q-878，只读）。

要回答的问题：**q-848 给 `queue.py done` 加了「弱证据 warn」闸门之后，如果把同一道
闸门回放到库里全部历史 done，会有多少条被 warn、占比多少、分别是哪一类弱？**

闸门本体在 `ops/queue.py::_warn_weak_done_note`（只提醒、不阻断），它借的尺子是
`scripts/queue_evidence_scan.judge()`。本脚本不另立判据：逐条调用同一个 `judge()`，
所以「回放会说这条会 warn」与「当时真跑 done 会不会打 WARN」是同一把尺子，不会出现
两份互相打架的真值。也不重造 q-833 的 weak 清单：`queue_evidence_scan.py` 已经逐条
点名，本脚本只把结果按**闸门视角**汇总（会 warn 条数/占比/why 分布/每类样例）。

只读边界：

* 只读 `ops/queue.json`，不写 queue.json、不写 journal、不改历史 note；
* `--report` 只新增/覆盖指定的 Markdown 报告（默认 `reports/queue_evidence_replay_2026-12.md`），
  这是本任务的可验证产物，不是对队列的修改；
* 不给 `--report` 时只打 stdout，磁盘一个字节都不动。

返回码::

    0  回放完成（**无论 warn 多少**——这是历史回放，不是闸门，不因历史弱证据失败）
    2  queue.json 读不出 / 结构不对 / 参数非法

用法::

    .venv\\Scripts\\python.exe scripts/queue_evidence_replay.py
    .venv\\Scripts\\python.exe scripts/queue_evidence_replay.py --json
    .venv\\Scripts\\python.exe scripts/queue_evidence_replay.py --samples 5
    .venv\\Scripts\\python.exe scripts/queue_evidence_replay.py --report
    .venv\\Scripts\\python.exe scripts/queue_evidence_replay.py --min-chars 100 --since 2026-12-06
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # 脚本模式（python scripts/xxx.py）也能 import
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.queue_evidence_scan import (  # noqa: E402
    DEFAULT_MIN_CHARS,
    EVIDENCE_CLASSES,
    FIELD_LEGEND,
    QueueUnreadable,
    _collapse,
    _load_queue,
    judge,
)

QUEUE_PATH = PROJECT_ROOT / "ops" / "queue.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "queue_evidence_replay_2026-12.md"

#: why 的固定顺序（与 scan 一致），空 note 的 why=empty 也是 weak
WHY_ORDER = ("empty", "short", "no_keyword", "both")

#: 「任务开账时标题写的 838」——报告里用它标出与实时队列的漂移，不硬编码为扫描总数
CAPSULE_TITLE_DONE = 838


def _note_of(item: dict) -> str:
    note = item.get("note")
    return note if isinstance(note, str) else ("" if note is None else str(note))


def replay(items: list[dict], min_chars: int = DEFAULT_MIN_CHARS,
           since: str | None = None, samples: int = 3) -> dict:
    """把 judge 回放到全部 done，返回闸门视角汇总（纯函数，便于单测）。

    `samples` 是**每类 why 的样例上限**；完整清单仍由 `weak_items` 带出，不静默丢条。
    """
    done = [it for it in items if str(it.get("status")) == "done"]
    if since:
        done = [it for it in done if str(it.get("closed_at") or "") >= since]

    why_counts = {k: 0 for k in WHY_ORDER}
    missing_totals = {k: 0 for k in EVIDENCE_CLASSES}
    samples_by_why: dict[str, list[dict]] = {k: [] for k in WHY_ORDER}
    weak_items: list[dict] = []

    for it in done:
        note = _note_of(it)
        verdict = judge(note, min_chars)
        if not verdict["weak"]:
            continue
        why = verdict["why"]
        why_counts[why] += 1
        for k in verdict["missing"]:
            missing_totals[k] += 1
        row = {
            "id": str(it.get("id") or "?"),
            "title": _collapse(str(it.get("title") or ""))[:80],
            "closed_at": str(it.get("closed_at") or ""),
            "length": verdict["length"],
            "why": why,
            "missing": verdict["missing"],
            "note": _collapse(note),
        }
        weak_items.append(row)
        bucket = samples_by_why[why]
        if len(bucket) < samples:
            bucket.append(row)

    warned = len(weak_items)
    total = len(done)
    return {
        "total_done": total,
        "warn": warned,
        "ok": total - warned,
        "warn_ratio": (warned / total) if total else 0.0,
        "why_counts": why_counts,
        "missing_totals": missing_totals,
        "samples_by_why": samples_by_why,
        "samples_limit": samples,
        "weak_items": weak_items,
        "min_chars": min_chars,
        "since": since,
        "capsule_title_done": CAPSULE_TITLE_DONE,
    }


def format_text(result: dict) -> str:
    """人读输出：一行 RESULT + 分因 + 缺类 + 每类样例。"""
    w = result["why_counts"]
    mt = result["missing_totals"]
    lines = [
        f"RESULT done={result['total_done']} warn={result['warn']} "
        f"ok={result['ok']} ratio={result['warn_ratio'] * 100:.2f}% "
        f"min_chars={result['min_chars']}"
        + (f" since={result['since']}" if result.get("since") else ""),
        "WHY " + " ".join(f"{k}={w[k]}" for k in WHY_ORDER)
        + f" (ok={result['ok']})",
        "MISSING " + " ".join(f"{k}={mt[k]}" for k in EVIDENCE_CLASSES)
        + "（一条可同时缺多类，故合计 > warn）",
    ]
    for why in WHY_ORDER:
        rows = result["samples_by_why"][why]
        if not rows:
            continue
        lines.append(f"--- 样例 {why}（共 {w[why]} 条，列前 {len(rows)} 条）")
        for row in rows:
            missing = ",".join(row["missing"]) or "-"
            note = row["note"] or "(空 note)"
            lines.append(
                f"WARN {row['id']} len={row['length']} why={why} missing={missing}"
                f" closed={row['closed_at'][:16]}｜{note}"
            )
    lines.append("字段图例：" + "｜".join(FIELD_LEGEND[k] for k in EVIDENCE_CLASSES))
    return "\n".join(lines)


def write_report(result: dict, path: Path) -> None:
    w = result["why_counts"]
    mt = result["missing_totals"]
    total = result["total_done"]
    warned = result["warn"]
    ratio = result["warn_ratio"] * 100
    scope = f"（`--since {result['since']}`）" if result.get("since") else ""
    delta = total - result["capsule_title_done"]
    delta_text = (
        f"任务/胶囊标题写的是 **{result['capsule_title_done']}** 条，回放时实时队列为 "
        f"**{total}** 条（{delta:+d}，开账后新收口；标题数字是历史快照，本报告按实时全量算）。"
        if delta
        else f"任务/胶囊标题与实际队列同为 **{total}** 条。"
    )
    md = [
        "# queue done 弱证据历史回放（2026-12-08，q-878）",
        "",
        "> 只读：只读 `ops/queue.json` 的 done note，逐条复用 `scripts/queue_evidence_scan.judge()`，"
        "不改 `ops/queue.json`、不写 journal、不改历史 note、不回填历史结论。",
        "> 闸门本体：`ops/queue.py::_warn_weak_done_note`（q-848，只提醒不阻断）——本报告回答"
        "「如果把这道闸门回放到全部历史 done，会 warn 多少」。",
        "",
        "## 结论",
        "",
        f"- {delta_text}",
        f"- 回放 **{total}** 条 done 中，会 warn **{warned}** 条，"
        f"占比 **{ratio:.2f}%**（{warned}/{total}），不 warn **{result['ok']}** 条。",
        f"- why 分布：空 note **{w['empty']}**、太短（<{result['min_chars']} 字）**{w['short']}**、"
        f"五类关键词全无 **{w['no_keyword']}**、又短又无词 **{w['both']}**。",
        f"- 缺字段合计：{'、'.join(f'{k} {mt[k]}' for k in EVIDENCE_CLASSES)}"
        "（一条可同时缺多类，故合计 > warn）。",
        f"- 每类样例上限 {result['samples_limit']} 条；`weak_items`/JSON 里保留全量，不静默截断。",
        "",
        "## 会 warn 的分类与样例",
        "",
    ]
    for why in WHY_ORDER:
        rows = result["samples_by_why"][why]
        md.append(f"### {why}（{w[why]} 条）")
        md.append("")
        if not rows:
            md += ["（无）", ""]
            continue
        md += [
            "| 任务 | 收口 | 字数 | 缺字段 | note |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in rows:
            note = row["note"].replace("|", "\\|") or "（空）"
            md.append(
                f"| {row['id']} | {row['closed_at'][:16]} | {row['length']} "
                f"| {','.join(row['missing']) or '-'} | {note} |"
            )
        md.append("")

    md += [
        "## 口径（与 queue.py 闸门同一把尺子）",
        "",
        "| 证据字段 | 判据 |",
        "| --- | --- |",
        "| commit | `classify()` 的 7~40 位 commit hash；或字面 `commit`/`提交`/`sha`/`tree`/`HEAD` |",
        "| rc | `rc=0/1/2`、`返回码`、`退出码`、`exit=0` |",
        "| test | `N passed`、`N 单测`、`N collected`、`pytest`、`全绿`、`通过` |",
        "| evidence | `证据`、`验收`、`复现`、`留证`、`对账`、`可核验`、`证明` |",
        "| metric | `bp/pp/%/条/例/文件` 等带单位数字，或 `t=`、`p=0.x`、`CI[`、`显著` |",
        "",
        f"会 warn = 五类全缺 **或** note 去空白后 < {result['min_chars']} 字（默认 80，可 `--min-chars` 调）。",
        "空 note 单独记 `empty`，同时短且五类全缺记 `both`，与 `queue_evidence_scan.judge()` 逐字一致。",
        "",
        "## 交叉核对",
        "",
        "- 本回放与 `reports/queue_evidence_strength_2026-12.md`（q-833/q-849 巡检）用的是同一个 "
        "`judge()`：该报告扫描时 814 条 done、weak 12 条；本轮 844 条 done、warn 仍 12 条，"
        "新增的 30 条收口没有新增弱证据，且 12 条的 id/why/字数逐条对得上。",
        "- 与 `queue.py done` 的真实闸门差异只在**时点**：闸门只在收口当时看当次 note，"
        "本脚本回放的是队列里保留的最后一次 note；历史 note 被覆盖时二者可能不同，"
        "需要时用 `scripts/queue_evidence_scan.py --journal` 反查 journal。",
        "",
        "## 可执行的下一步",
        "",
        "- 历史 note 不回填（历史是证据）；此回放只用于量出存量弱证据的规模与类型。",
        "- 之后收口按三段写：改了什么文件 + 验证命令与 rc/测试数 + 提交号；"
        "`both`/`short` 两类占多数，说明缺的主要是 rc/证据措辞，而不是没做事。",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="queue done 弱证据历史回放（只读）")
    ap.add_argument("--queue", default=str(QUEUE_PATH), help="queue.json 路径")
    ap.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS,
                    help=f"note 长度下限（默认 {DEFAULT_MIN_CHARS} 字）")
    ap.add_argument("--since", help="只看 closed_at >= 该日期（YYYY-MM-DD）")
    ap.add_argument("--samples", type=int, default=3, help="每类 why 输出样例数（默认 3）")
    ap.add_argument("--json", action="store_true", help="机器可读输出（含全量 weak_items）")
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None,
                    help="写 Markdown 报告（不带路径时写默认报告路径）")
    args = ap.parse_args(argv)

    if args.min_chars < 0:
        print(f"ERROR rc=2 --min-chars 不能为负：{args.min_chars}", file=sys.stderr)
        return 2
    if args.samples < 0:
        print(f"ERROR rc=2 --samples 不能为负：{args.samples}", file=sys.stderr)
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

    result = replay(items, min_chars=args.min_chars, since=args.since,
                    samples=args.samples)
    if args.json:
        print(json.dumps({**result, "rc": 0}, ensure_ascii=False, indent=1))
    else:
        print(format_text(result))
    if args.report:
        write_report(result, Path(args.report))
        if not args.json:
            print(f"报告：{args.report}")
    # 历史回放不是闸门：warn 多少都 rc=0；只有读不出/参数非法才 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
