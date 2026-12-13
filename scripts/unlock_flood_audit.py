#!/usr/bin/env python3
"""scripts/unlock_flood_audit.py — 「解锁洪水」审计（q-632）

问题：`ops/plan.py refill` 一次把这批 `not_before` 到点的 open 条目灌进队列。
12-07 22:35 之后集中挂着 12 条 open（多数是同一件事：12-07 22:30 首条前瞻快照的核验/对账），
一次解锁就是多路同时改同一批文件、抢同一份 selection.json——白干比空转更贵。

做法（只读）：读 `ops/backlog.json`，把 `not_before >= 阈值` 的 open 条目按标题/验收里的
**实体**聚类，算出「一次 refill 会灌入 N 条、其中同题 M 条」；再给一个**分批建议**：
同实体每批 <= `--max-same`（默认 2）条、按 not_before 先后轮转，跨日条目单列不进同批统计。

不改 backlog、不改队列、不改计划；只输出清单与建议。

用法（仓库根目录）::

    .venv\\Scripts\\python.exe scripts/unlock_flood_audit.py
    .venv\\Scripts\\python.exe scripts/unlock_flood_audit.py --threshold 2026-12-07T22:35 \\
        --report reports/unlock_flood_audit_2026.md

退出码：0=扫完；2=backlog 文件不存在。
"""
from __future__ import annotations

import argparse
import json
import re
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKLOG = ROOT / "ops" / "backlog.json"
DEFAULT_REPORT = ROOT / "reports" / "unlock_flood_audit_2026.md"
DEFAULT_THRESHOLD = "2026-12-07T22:35"

#: 实体关键词 -> 聚类名。顺序即优先级（先命中的算这个实体）。
ENTITY_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "首条前瞻快照（12-07 22:30）",
        re.compile(r"首条.{0,12}快照|22:30.{0,10}(快照|落盘)|A 级证据开张|首个前瞻快照"),
    ),
    ("基准价 <-> selection.json", re.compile(r"基准价|selection\.json")),
    ("T+0 体检（selection <-> snapshot）", re.compile(r"T\+0|snapshot 名单|名单/权重")),
    ("cadence 观测", re.compile(r"cadence_obs|cadence")),
    ("2027 休市表", re.compile(r"休市表|节假日")),
    ("holdout 密封", re.compile(r"holdout|密封")),
]


def entity_of(item: dict[str, object]) -> str:
    text = " ".join(
        str(x) for x in (item.get("title", ""), " ".join(map(str, item.get("accept") or [])))
    )
    for label, pat in ENTITY_RULES:
        if pat.search(text):
            return label
    return "其他"


def _day(ts: str) -> str:
    return str(ts)[:10]


def collect(backlog: dict[str, object], threshold: str) -> dict[str, list[dict[str, object]]]:
    """按 not_before 切两桶：同批（当天 >= 阈值）、跨日；更早或非 open 不计。"""
    same_day = _day(threshold)
    buckets: dict[str, list[dict[str, object]]] = {"same_day": [], "cross_day": []}
    for item in backlog.get("items") or []:  # type: ignore[union-attr]
        if item.get("status") != "open":
            continue
        nb = str(item.get("not_before") or "")
        if not nb or nb < threshold:
            continue
        bucket = "same_day" if _day(nb) == same_day else "cross_day"
        buckets[bucket].append({
            "id": item.get("id"),
            "title": item.get("title"),
            "not_before": nb,
            "entity": entity_of(item),
        })
    for b in buckets.values():
        b.sort(key=lambda r: (str(r["not_before"]), str(r["id"])))
    return buckets


def cluster_stats(rows: list[dict[str, object]]) -> dict[str, int]:
    clusters: dict[str, int] = OrderedDict()
    for r in rows:
        clusters[str(r["entity"])] = clusters.get(str(r["entity"]), 0) + 1
    return clusters


def plan_batches(rows: list[dict[str, object]], max_same: int = 2) -> list[dict[str, object]]:
    """同实体每批 <= max_same，按 not_before 轮转（每批尽量各类都推进一条）。"""
    by_entity: dict[str, list[dict[str, object]]] = OrderedDict()
    for r in rows:
        by_entity.setdefault(str(r["entity"]), []).append(r)
    batches: list[dict[str, object]] = []
    batch_no = 0
    while any(by_entity.values()):
        batch_no += 1
        take: list[dict[str, object]] = []
        for entity in list(by_entity):
            for _ in range(max_same):
                if by_entity[entity]:
                    take.append(by_entity[entity].pop(0))
                else:
                    break
        batches.append({"batch": batch_no, "items": take})
    return batches


def summarize(backlog: dict[str, object], threshold: str, max_same: int = 2) -> dict[str, object]:
    buckets = collect(backlog, threshold)
    same = buckets["same_day"]
    clusters = cluster_stats(same)
    max_cluster = max(clusters.values()) if clusters else 0
    flooded = {e: n for e, n in clusters.items() if n > max_same}
    return {
        "threshold": threshold,
        "same_day_total": len(same),
        "same_day_entities": len(clusters),
        "max_same_entity": max_cluster,
        "flood_entities": flooded,
        "flood_extra": sum(n - max_same for n in flooded.values()),
        "cross_day_total": len(buckets["cross_day"]),
        "clusters": clusters,
        "buckets": buckets,
        "batches": plan_batches(same, max_same),
    }


def build_report(summary: dict[str, object], max_same: int) -> str:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    clusters = summary["clusters"]
    flood_text = ("、" .join(f"{e}={n}" for e, n in summary["flood_entities"].items())
                  if summary["flood_entities"] else "（不超过每批上限）")
    lines = [
        "# 解锁洪水审计：not_before >= 阈值的 open 条目聚类（q-632）",
        "",
        f"> 生成：{now}｜命令：`.venv\\Scripts\\python.exe scripts/unlock_flood_audit.py "
        f"--threshold {summary['threshold']} --max-same {max_same}`",
        "> 只读：读 `ops/backlog.json`，不改条目、不改队列、不改计划。",
        "",
        "## 一、一句话",
        "",
        f"阈值 `{summary['threshold']}` 之后**同批有 {summary['same_day_total']} 条 open**，"
        f"分 {summary['same_day_entities']} 个实体；最大同题簇 **{summary['max_same_entity']} 条**"
        f"（{flood_text}）；跨日另有 {summary['cross_day_total']} 条。",
        "",
        f"按「同实体每批 <= {max_same} 条」拆，共 **{len(summary['batches'])} 批**；"
        f"一次 refill 全灌的话，多出 {summary['flood_extra']} 条同题会同时开跑。",
        "",
        "## 二、按实体聚类（同批）",
        "",
        "| 实体 | 条数 | 条目（id · not_before） |",
        "|---|---|---|",
    ]
    for entity, n in clusters.items():
        ids = [f"`{r['id']}` · {r['not_before']}" for r in summary["buckets"]["same_day"]
               if r["entity"] == entity]
        lines.append(f"| {entity} | {n} | {'<br>'.join(ids)} |")
    lines += ["", "## 三、分批建议（同实体每批 <= 上限，按 not_before 轮转）", ""]
    for b in summary["batches"]:
        lines.append(f"**第 {b['batch']} 批**（{len(b['items'])} 条）")
        lines.append("")
        for r in b["items"]:
            lines.append(f"- `{r['id']}`｜{r['entity']}｜{r['not_before']}｜{r['title']}")
        lines.append("")
    if summary["cross_day_total"]:
        lines += ["## 四、跨日条目（单列，不进同批统计）", ""]
        for r in summary["buckets"]["cross_day"]:
            lines.append(f"- `{r['id']}`｜{r['entity']}｜{r['not_before']}｜{r['title']}")
        lines.append("")
    head = "五" if summary["cross_day_total"] else "四"
    lines += [
        f"## {head}、边界",
        "",
        "- 实体按标题/验收的关键词聚类，不做语义理解：一条同时提到「快照」与「基准价」时归**先命中**的那簇。",
        "- 「洪水」只算同批同题超上限；跨日条目本来就该分开跑，单列不报警。",
        "- 建议只到分批：同题串行不是性能问题，是**同一份 selection.json / 同一张体检单**不能多路同时改。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="解锁洪水审计（只读）")
    ap.add_argument("--backlog", default=str(DEFAULT_BACKLOG))
    ap.add_argument("--threshold", default=DEFAULT_THRESHOLD,
                    help="not_before 阈值，默认 2026-12-07T22:35")
    ap.add_argument("--max-same", type=int, default=2, help="每批同实体上限，默认 2")
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None)
    args = ap.parse_args(argv)

    path = Path(args.backlog)
    if not path.is_file():
        print(f"backlog 不存在：{path}")
        return 2
    backlog = json.loads(path.read_text(encoding="utf-8"))
    summary = summarize(backlog, args.threshold, args.max_same)
    print("解锁洪水审计：")
    print(f"  阈值 {summary['threshold']}｜同批 open {summary['same_day_total']} 条 / "
          f"{summary['same_day_entities']} 实体｜最大同题 {summary['max_same_entity']} 条｜"
          f"跨日 {summary['cross_day_total']} 条")
    for entity, n in summary["clusters"].items():
        flag = "  <- 超上限" if n > args.max_same else ""
        print(f"  {entity}: {n}{flag}")
    print(f"  分批建议 {len(summary['batches'])} 批（每批同实体 <= {args.max_same}）")
    for b in summary["batches"]:
        print(f"    第 {b['batch']} 批: " + "、".join(str(r["id"]) for r in b["items"]))
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_report(summary, args.max_same), encoding="utf-8")
        print(f"  报告: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
