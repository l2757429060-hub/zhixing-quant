"""scripts/collab_refire_rate.py — 协作六指标之「复燃率」量化（q-586，只读）

复燃率的口径（ops/agent_collab.md §2 第 6 项）：**同一个 backlog 条目 failed→open→queued
的复燃次数与间隔**，目标 0——「修一次就修到有单测」。

现有 `ops/collab_health.reopen_count` 只有一层的启发式：拿还在开的任务去比所有已关闭
任务，标题二元组 Jaccard ≥ 0.55 就算一条。它答不出本指标真正要的三件事：

1) **次数**：同一个问题被重开了几次（一个簇里可能有 1 条失败 + 2 条重复补货 + 1 条复活）；
2) **间隔**：从废弃关闭到重开花了多久（39 秒的立即重开和 1.8 小时的隔轮重开，成因不同）；
3) **身份**：靠什么认定「这是同一条」。标题相似度只是兜底，本脚本优先用确定性证据：
   - `fileset`：两条任务声明的文件集合指纹相同（复用 refill 的 sha1-8 口径，先剔除
     高共现的枢纽文件，否则「都碰过 ops/queue.py」就能把两件不相干的活并成一簇）；
   - `refill_key`：refill 的去重键相同且归一化标题相同（只认 key 会把 b-117 这种
     「key 复用、说的不是一件事」误算成复燃，refill 文档已记过这个坑）；
   - `title`：标题二元组 Jaccard ≥ floor（默认 0.30；0.55 是 queue.dupe_hint 的严格线，
     0.30 才抓得到 q-502→q-553 这种「同一件事换个标题」的复燃，生产实测无新增误报）。

另外单独报一类**同号重开**：journal 里同一个任务号出现两次 `add`（重复派发），
以及 failed 之后同号被 reclaim 回 pending——这类不是新任务，但同样是账目复燃。

只读口径：不写 queue.json、不改 journal、不动 ops/ 下任何模块。
rc=0 未发现复燃；rc=1 发现复燃（超过 --max-refires）；rc=2 输入读不到/样本不足，不冒充健康。

用法：
    python scripts/collab_refire_rate.py                      # 全量
    python scripts/collab_refire_rate.py --since 2026-12-07   # 只看该日之后的废弃
    python scripts/collab_refire_rate.py --floor 0.55         # 严格标题口径（对照敏感性）
    python scripts/collab_refire_rate.py --json               # 机器可读
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:          # `python scripts/xxx.py` 时 sys.path[0] 是 scripts/
    sys.path.insert(0, str(ROOT))

DEFAULT_QUEUE = ROOT / "ops" / "queue.json"
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

ABANDONED = ("failed", "dropped")      # 「failed→open」里的关闭态：失败与被剔除都算放弃
OPEN = ("pending", "in_progress")
HUB_DF = 4                             # 声明次数 ≥4 的文件算枢纽文件，不参与身份判定
DEFAULT_FLOOR = 0.30                   # 生产实测：0.30 抓 3 条、0.55 只抓 2 条，且 0.30 无新增误报
STRICT_FLOOR = 0.55                    # queue.dupe_hint / collab_health 用的严格线
ID_RE = re.compile(r"[（(]\s*q-\d+\s*[）)]")
# journal 里把这批「重新入队」写成的事件：add=新任务、reclaim=死租约还回 pending
REOPEN_ACTIONS = ("add", "reclaim", "undefer", "release", "relinquish")


# ---------------------------------------------------------------- 基础口径


def parse_ts(value) -> dt.datetime | None:
    """queue.json 的时间是本地 naive ISO；带时区的先换成上海本地再去掉 tz。"""
    if not value:
        return None
    try:
        ts = dt.datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if ts.tzinfo is not None:
        ts = ts.astimezone().replace(tzinfo=None)
    return ts


def strip_id(title) -> str:
    return ID_RE.sub("", str(title or ""))


def grams(text) -> set[str]:
    s = re.sub(r"[^\w\u4e00-\u9fff]", "", str(text or ""))
    if len(s) > 1:
        return {s[i:i + 2] for i in range(len(s) - 1)}
    return {s} if s else set()


def title_sim(a, b) -> float:
    ga, gb = grams(strip_id(a)), grams(strip_id(b))
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def norm_title(text) -> str:
    """去空白/数字/首尾标点后的前 24 字，与 refill 的 _norm_title 同口径。"""
    s = re.sub(r"\d+", "", "".join(str(text or "").split()))
    return s.strip("。.;；,，:：()（）")[:24]


def file_df(items) -> Counter:
    df = Counter()
    for item in items:
        for f in {str(x) for x in (item.get("files") or []) if str(x).strip()}:
            df[f] += 1
    return df


def fileset_key(item, df: Counter, hub_df: int = HUB_DF) -> str:
    """剔枢纽文件后的文件集合指纹（sha1 前 8 位，与 refill._file_set_fingerprint 同构）。

    剩下的文件全被剔掉（整条活只碰枢纽文件）时返回空串：这种文件集判不出身份。
    """
    files = {str(x) for x in (item.get("files") or []) if str(x).strip()}
    keep = sorted(f for f in files if df.get(f, 0) < hub_df)
    if not keep:
        return ""
    return hashlib.sha1("\n".join(keep).encode("utf-8")).hexdigest()[:8]


def link_reason(a: dict, b: dict, df: Counter, floor: float, hub_df: int = HUB_DF) -> str | None:
    """两条件是否指向同一件事；返回证据名，不是同一件事返回 None。确定性证据优先。"""
    key_a, key_b = fileset_key(a, df, hub_df), fileset_key(b, df, hub_df)
    if key_a and key_a == key_b:
        return "fileset"
    ra, rb = a.get("refill_key"), b.get("refill_key")
    if ra and ra == rb:
        ta, tb = norm_title(a.get("title")), norm_title(b.get("title"))
        if ta and ta == tb:                     # key 复用但说的不是同一件事 → 不算
            return "refill_key"
    sim = title_sim(a.get("title"), b.get("title"))
    if sim >= floor:
        return f"title:{sim:.2f}"
    return None


# ---------------------------------------------------------------- 读盘


def load_items(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"{path} 里没有 items 列表")
    return [i for i in items if isinstance(i, dict) and i.get("id")]


def load_journal(path: Path) -> tuple[list[dict], int]:
    """逐行读 journal.jsonl，坏行（torn write）只计数不抛：生产实测 1.6 万行里有 89 行坏了。"""
    recs, bad = [], 0
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [], 0
    for line in lines:
        line = line.strip().lstrip("\ufeff")
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return recs, bad


# ---------------------------------------------------------------- 复燃识别


def build_clusters(items, df, floor: float, hub_df: int = HUB_DF) -> tuple[dict, Counter]:
    """按「同一件事」的边做并查集。返回 {root: [items]} 与边证据计数。"""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for item in items:
        find(item["id"])
    edges = Counter()
    for i in range(len(items)):
        a = items[i]
        for j in range(i + 1, len(items)):
            b = items[j]
            reason = link_reason(a, b, df, floor, hub_df)
            if reason:
                union(a["id"], b["id"])
                edges[reason.split(":")[0]] += 1
    clusters = defaultdict(list)
    for item in items:
        clusters[find(item["id"])].append(item)
    return dict(clusters), edges


def find_refires(items, df, floor: float, since: dt.datetime | None = None,
                 hub_df: int = HUB_DF) -> dict:
    """簇内「废弃关闭 → 之后新建」的方向配对；同一复活任务只记一次，取最近一次关闭。"""
    clusters, edges = build_clusters(items, df, floor, hub_df)
    abandoned = [i for i in items if i.get("status") in ABANDONED]
    # 窗口口径：--since 之后关闭的废弃才算分母，否则「窗口=今日」的分母里混着昨天的失败，
    # 复燃率会被老账稀释（生产实测：全量 6 条 → 今日 5 条，同一批复燃率 50% vs 60%）。
    in_window = [i for i in abandoned
                 if not since or (parse_ts(i.get("closed_at")) or dt.datetime.min) >= since]
    events, pairs = [], []
    for members in clusters.values():
        members.sort(key=lambda x: (parse_ts(x.get("created_at")) or dt.datetime.min, x["id"]))
        for idx, reborn in enumerate(members):
            created = parse_ts(reborn.get("created_at"))
            if created is None:
                continue
            priors = [m for m in members[:idx]
                      if m.get("status") in ABANDONED
                      and (parse_ts(m.get("closed_at")) or dt.datetime.max) < created]
            if not priors:
                continue
            priors.sort(key=lambda m: parse_ts(m.get("closed_at")) or dt.datetime.min)
            nearest = priors[-1]
            closed = parse_ts(nearest.get("closed_at"))
            if since and closed and closed < since:
                continue
            interval_h = round((created - closed).total_seconds() / 3600, 2)
            direct = link_reason(nearest, reborn, df, floor, hub_df)
            claim = parse_ts(reborn.get("claimed_at"))
            done = parse_ts(reborn.get("closed_at"))
            work_min = (round((done - claim).total_seconds() / 60, 1)
                        if claim and done and done >= claim else None)
            events.append({
                "reborn": reborn["id"],
                "reborn_status": reborn.get("status"),
                "title": strip_id(reborn.get("title")),
                "from": nearest["id"],
                "from_status": nearest.get("status"),
                "closed_at": nearest.get("closed_at"),
                "created_at": reborn.get("created_at"),
                "interval_hours": interval_h,
                "evidence": direct or "cluster(transitive)",
                "also_from": [m["id"] for m in priors[:-1]],
                "work_minutes": work_min,
            })
            for prior in priors:
                pairs.append({"from": prior["id"], "to": reborn["id"],
                              "interval_hours": interval_h,
                              "evidence": direct or "cluster(transitive)"})
    intervals = sorted(e["interval_hours"] for e in events)
    return {
        "items": len(items),
        "abandoned": len(in_window),
        "abandoned_all": len(abandoned),
        "abandoned_ids": [i["id"] for i in in_window],
        "open": sum(1 for i in items if i.get("status") in OPEN),
        "clusters": len(clusters),
        "multi_clusters": sum(1 for v in clusters.values() if len(v) > 1),
        "edges": dict(edges),
        "events": events,
        "pairs": pairs,
        "refires": len(events),
        "rate": (round(len(events) / len(in_window), 4) if in_window else None),
        "intervals": {
            "median_h": _median(intervals),
            "min_h": intervals[0] if intervals else None,
            "max_h": intervals[-1] if intervals else None,
            "same_hour": sum(1 for h in intervals if h < 1),
            "same_day": sum(1 for h in intervals if 1 <= h < 24),
            "later": sum(1 for h in intervals if h >= 24),
        },
        "work_minutes": round(sum(e["work_minutes"] for e in events if e["work_minutes"]), 1),
    }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    n = len(values)
    mid = n // 2
    return values[mid] if n % 2 else round((values[mid - 1] + values[mid]) / 2, 2)


def journal_signals(recs: list[dict]) -> dict:
    """journal 侧的同号复燃：同一 id 两次 add（重复派发）、废弃关闭后再出现入队事件。"""
    by_task = defaultdict(list)
    for rec in recs:
        target = str(rec.get("target") or "").strip()
        if target:
            by_task[target].append(rec)

    dup_add, reopen_after_fail = [], []
    for tid, evs in by_task.items():
        adds = [r for r in evs if r.get("action") == "add"]
        closes = [r for r in evs if r.get("action") in ("failed", "drop")]
        if len(adds) > 1:
            dup_add.append({"task": tid, "adds": len(adds),
                            "times": sorted(str(r.get("ts")) for r in adds)})
        for close in closes:
            cts = parse_ts(close.get("ts"))
            for ev in evs:
                if ev.get("action") not in REOPEN_ACTIONS:
                    continue
                ets = parse_ts(ev.get("ts"))
                if cts and ets and ets > cts:
                    reopen_after_fail.append({"task": tid, "closed": close.get("ts"),
                                              "action": ev.get("action"), "reopened": ev.get("ts"),
                                              "gap_min": round((ets - cts).total_seconds() / 60, 1)})
    return {
        "tasks_with_events": len(by_task),
        "dup_add": dup_add,
        "reopen_after_fail": reopen_after_fail,
    }


# ---------------------------------------------------------------- 渲染


def render(result: dict, journal: dict, bad_lines: int, floor: float, window: str) -> str:
    all_note = (f"（全量 {result['abandoned_all']} 条，窗口外不计入分母）"
                if result["abandoned_all"] != result["abandoned"] else "")
    lines = [f"# 复燃率审计（q-586，只读）  窗口={window}  floor={floor}",
             f"输入：queue items {result['items']} 条（在开 {result['open']}）、"
             f"journal 可解析 {journal['tasks_with_events']} 个任务号，坏行 {bad_lines}",
             f"废弃关闭（failed+dropped）：{result['abandoned']} 条{all_note}"
             f" → 复燃任务 {result['refires']} 个"
             + (f"，复燃率 {result['rate'] * 100:.1f}%" if result["rate"] is not None else "，样本不足")]
    iv = result["intervals"]
    if result["refires"]:
        lines.append(f"间隔：中位 {iv['median_h']}h / 最短 {iv['min_h']}h / 最长 {iv['max_h']}h；"
                     f"<1h {iv['same_hour']} 条、1–24h {iv['same_day']} 条、≥24h {iv['later']} 条；"
                     f"复活任务已投入 {result['work_minutes']} 分钟")
        for ev in result["events"]:
            extra = f"（另有 {', '.join(ev['also_from'])}）" if ev["also_from"] else ""
            work = f"，复活后干了 {ev['work_minutes']}min" if ev["work_minutes"] else ""
            lines.append(f"- {ev['reborn']} ← {ev['from']} {ev['from_status']} @{ev['closed_at']}"
                         f"：间隔 {ev['interval_hours']}h，证据 {ev['evidence']}{extra}{work}"
                         f"｜{ev['title'][:46]}")
    else:
        lines.append("未发现「废弃关闭后又开了同一件事」的方向配对。")
    lines.append(f"簇：{result['clusters']} 个（多成员 {result['multi_clusters']}），"
                 f"边证据 {result['edges']}")
    j = journal
    if j["dup_add"] or j["reopen_after_fail"]:
        lines.append(f"journal 同号复燃：重复 add {len(j['dup_add'])} 个任务号、"
                     f"废弃后同号再入队 {len(j['reopen_after_fail'])} 次")
        for row in j["dup_add"][:5]:
            lines.append(f"  - {row['task']} add×{row['adds']}：{', '.join(row['times'])}")
        for row in j["reopen_after_fail"][:5]:
            lines.append(f"  - {row['task']} {row['closed']} → {row['action']} "
                         f"{row['reopened']}（{row['gap_min']} 分钟）")
    else:
        lines.append("journal 同号复燃：无")
    lines.append("口径：fileset=剔除枢纽文件后文件集合指纹相同；refill_key=键与归一化标题都相同；"
                 "title=标题二元组 Jaccard≥floor。标题证据是启发式，报告里必须写成估算。")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="协作六指标：复燃率（failed→open→queued 次数与间隔）")
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE))
    parser.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    parser.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    parser.add_argument("--hub-df", type=int, default=HUB_DF)
    parser.add_argument("--since", default="", help="只看该时间之后的废弃关闭（YYYY-MM-DD 或 ISO）")
    parser.add_argument("--max-refires", type=int, default=0, help="超过这个数就 rc=1（默认 0）")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        items = load_items(Path(args.queue))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"UNREADABLE_QUEUE {args.queue}：{exc}")
        return 2
    if not items:
        print(f"EMPTY_QUEUE {args.queue}：没有可审计的条目")
        return 2
    recs, bad = load_journal(Path(args.journal))

    since = None
    if args.since:
        since = parse_ts(args.since if len(args.since) > 10 else args.since + "T00:00:00")
        if since is None:
            print(f"BAD_SINCE {args.since}")
            return 2

    df = file_df(items)
    result = find_refires(items, df, args.floor, since=since, hub_df=args.hub_df)
    journal = journal_signals(recs)
    window = args.since or "all"

    if args.json:
        print(json.dumps({"window": window, "floor": args.floor, "hub_df": args.hub_df,
                          "result": result, "journal": journal,
                          "bad_journal_lines": bad}, ensure_ascii=False, indent=1))
    else:
        print(render(result, journal, bad, args.floor, window))

    if not items:
        return 2
    return 1 if result["refires"] > args.max_refires else 0


if __name__ == "__main__":
    sys.exit(main())
