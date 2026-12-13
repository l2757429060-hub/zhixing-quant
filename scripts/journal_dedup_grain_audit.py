"""scripts/journal_dedup_grain_audit.py — journal 降噪「粒度」体检（q-585，只读）

ops/journal.py 的冷却键是 `actor_family + action + target`；target 为空时退到 detail
的首个分类词（数字归一成 #，见 detail_prefix）。对 dispatcher 家族（每轮重启的短进程，
refs q-498）来说，一整天所有 `reconcile｜q-xxx 已 done，移除陈旧槽位…` 与
`slot_task_mismatch｜派出 q-xxx，实际认领 无` 都落在**同一个键**上：
40 个不同任务的问题被压成一行，只留首条那个任务号，其余任务号从 journal 里消失。

本脚本只读地回答四件事：
1) 生产现场已经吞了多少：扫 journal.jsonl 的「同一问题窗内共 N 条」收口行，
   Σ(N-1) = 被吞事件数，按 actor 家族 / action / 分类词分组；
2) 一个粗键到底覆盖多少个**不同问题实例**：粗键基数 vs 细键基数
   （细键 = actor 家族 + action + target/分类词 + detail 里出现的任务号集合）；
3) 吞下去的是「同一条反复」还是「不同问题」：按 ops/journal.py 的窗口语义重放
   （窗口从首条起算、到期补 xN 收口行），把每个合并组分成
   dup_only（组内只有一种细键）与 mixed（组内有多种细键）——
   mixed 组的 `不同细键数 - 1` 就是被并掉的独立问题；
4) 生产证据与重放证据分开报：生产是硬账，重放是反事实估计（标明为下界/上界）。

只读口径：不改 journal.jsonl、不写 dedup.json、不碰 ops/journal.py。
rc=1 只在「生产现场有收口行 + 同一键下确有多种不同 detail + 被吞事件数 ≥ --alarm」
三条同时成立时返回；重放只是证据，不单独报警。

用法：
    python scripts/journal_dedup_grain_audit.py            # 全量体检
    python scripts/journal_dedup_grain_audit.py --since 2026-12-07 --top 8
    python scripts/journal_dedup_grain_audit.py --json     # 机器可读
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:          # `python scripts/xxx.py` 时 sys.path[0] 是 scripts/
    sys.path.insert(0, str(ROOT))

from scripts.journal_dedup_audit import load_journal_module  # noqa: E402

DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

SUMMARY_RE = re.compile(r"^同一问题窗内共\s*(\d+)\s*条")
TASK_RE = re.compile(r"q-\d+")
DEFAULT_ALARM = 50        # 生产被吞事件数到这个量级，粗键就该当成故障面而不是降噪
TOP_N = 5


def fine_key(rec: dict, mod) -> str:
    """细键：同一个「问题实例」的指纹。

    粗键里的 detail_prefix 只取分类词，`reconcile` 会把 40 个不同任务并成一条。
    这里把分类词和 detail 里出现的任务号一起带上：任务号不同的，就是不同的问题实例；
    只差秒数/pid 的同一条消息（`stop 文件陈旧 1200s` 这类没有任务号）仍算同一条，
    不把「真的重复」误记成「吞行」。
    """
    detail = str(rec.get("detail") or "")
    target = str(rec.get("target") or "").strip()
    prefix = target if target else mod.detail_prefix(detail)
    tasks = ",".join(sorted(set(TASK_RE.findall(detail))))
    return "\x1f".join([mod.actor_family(str(rec.get("actor") or "")),
                        str(rec.get("action") or ""), prefix, tasks])


def parse_summary(detail: str) -> tuple[int, str, str] | None:
    """拆收口行：返回 (被合并条数, 首条时间戳, 首条原始 detail)；不是收口行返回 None。

    收口行形如 `同一问题窗内共 40 条（期间又 39 次｜x40）已合并｜首条 <ts>｜<原始 detail>`，
    统计句里自己也带一个 ｜，所以不能按 ｜ 分段取下标，只能找 `｜首条 ` 这个锚点。
    """
    m = SUMMARY_RE.match(detail)
    if not m:
        return None
    anchor = "｜首条 "
    idx = detail.find(anchor)
    if idx < 0:
        return int(m.group(1)), "", ""
    rest = detail[idx + len(anchor):]
    first_ts, sep, inner = rest.partition("｜")
    if not sep:
        return int(m.group(1)), first_ts.strip(), ""
    return int(m.group(1)), first_ts.strip(), inner


def load_events(journal: Path, mod, since: str = "") -> dict:
    """只读抽取 journal 的 warn/error，附带粗键与细键。坏行只计数，不中断。"""
    events: list[dict] = []
    summaries: list[dict] = []
    bad_lines = 0
    if not journal.exists():
        return {"events": [], "summaries": [], "bad_lines": 0}
    with journal.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad_lines += 1
                continue
            if not isinstance(row, dict):
                continue
            ts = str(row.get("ts") or "")
            if since and ts[:10] < since:
                continue
            if row.get("action") not in mod.DEDUP_ACTIONS:
                continue
            try:
                epoch = dt.datetime.fromisoformat(ts[:19]).timestamp()
            except ValueError:
                bad_lines += 1
                continue
            detail = str(row.get("detail") or "")
            parsed = parse_summary(detail)
            if parsed:
                count, first_ts, first_detail = parsed
                inner = dict(row)
                inner["detail"] = first_detail
                summaries.append({
                    "ts": ts, "epoch": epoch, "actor": str(row.get("actor") or ""),
                    "action": str(row.get("action") or ""), "count": count,
                    "first_ts": first_ts, "first_detail": first_detail,
                    "coarse": mod.dedup_key(inner),
                    "family": mod.actor_family(str(row.get("actor") or "")),
                })
                continue
            events.append({
                "ts": ts, "epoch": epoch, "actor": str(row.get("actor") or ""),
                "action": str(row.get("action") or ""),
                "detail": detail,
                "coarse": mod.dedup_key(row),
                "fine": fine_key(row, mod),
            })
    return {"events": events, "summaries": summaries, "bad_lines": bad_lines}


def grain_profile(events: list[dict], top_n: int = TOP_N) -> dict:
    """粗键 vs 细键基数：一个粗键平均/最多盖住多少个不同问题实例。"""
    coarse_fine: dict[str, set[str]] = {}
    coarse_events = Counter()
    for ev in events:
        coarse_fine.setdefault(ev["coarse"], set()).add(ev["fine"])
        coarse_events[ev["coarse"]] += 1
    rows = []
    for key, fines in coarse_fine.items():
        rows.append({"coarse": key.replace("\x1f", "|"), "events": coarse_events[key],
                     "distinct": len(fines)})
    rows.sort(key=lambda r: (-r["distinct"], -r["events"]))
    return {
        "events": len(events),
        "coarse_keys": len(coarse_fine),
        "fine_keys": len({ev["fine"] for ev in events}),
        "max_distinct": rows[0]["distinct"] if rows else 0,
        "top": rows[:top_n],
    }


def replay(events: list[dict], window: float, mod) -> dict:
    """按 dedup_decide 的窗口语义重放，按「合并组里有没有多种细键」分辨真重复与吞行。

    窗口从首条起算（固定窗口），到期 count>1 补一条 xN 收口行；count==1 静默丢弃。
    每个合并组记下组内出现过的细键：只有一种 = 同一条反复（真降噪）；
    多种 = 不同问题被并进同一行（吞行），`len(fines) - 1` 就是被并掉的独立问题数。
    """
    state: dict[str, dict] = {}
    lines = 0
    firsts: set[str] = set()
    groups: list[dict] = []

    def flush(key: str) -> None:
        nonlocal lines
        entry = state.pop(key)
        if entry["count"] > 1:
            lines += 1
            groups.append(entry)

    for ev in sorted(events, key=lambda e: (e["epoch"], e["fine"])):
        for key in [k for k, v in state.items() if ev["epoch"] - v["first"] >= window]:
            flush(key)
        key = ev["coarse"]
        if key in state:
            state[key]["count"] += 1
            state[key]["fines"].add(ev["fine"])
        else:
            state[key] = {"coarse": key, "first": ev["epoch"], "count": 1,
                          "first_detail": ev["detail"], "fines": {ev["fine"]}}
            firsts.add(ev["fine"])
            lines += 1
    for key in list(state.keys()):
        flush(key)

    dup_only = [g for g in groups if len(g["fines"]) == 1]
    mixed = [g for g in groups if len(g["fines"]) > 1]
    lost_distinct = sum(len(g["fines"]) - 1 for g in mixed)
    never_first = 0
    for g in mixed:
        never_first += sum(1 for f in g["fines"] if f not in firsts)
    rows = []
    for g in sorted(mixed, key=lambda g: -len(g["fines"]))[:TOP_N]:
        rows.append({
            "coarse": g["coarse"].replace("\x1f", "|"),
            "merged_events": g["count"],
            "distinct": len(g["fines"]),
            "lost": len(g["fines"]) - 1,
            "sample": g["first_detail"][:90],
        })
    return {
        "events": len(events),
        "window": window,
        "lines": lines,
        "suppressed": len(events) - len(firsts),
        "groups": len(groups),
        "dup_only_groups": len(dup_only),
        "dup_only_events": sum(g["count"] for g in dup_only),
        "mixed_groups": len(mixed),
        "mixed_events": sum(g["count"] for g in mixed),
        "lost_distinct": lost_distinct,
        "lost_never_first": never_first,
        "top": rows,
    }


def production_view(events: list[dict], summaries: list[dict]) -> dict:
    """生产硬账：收口行说吞了多少，以及同一键在当天是否真的承载了多种 detail。"""
    day_fines: dict[str, set[str]] = {}
    for ev in events:
        day_fines.setdefault(ev["coarse"], set()).add(ev["fine"])
    swallowed = sum(s["count"] - 1 for s in summaries)
    rows = []
    for s in summaries:
        rows.append({
            "ts": s["ts"], "actor": s["actor"], "count": s["count"],
            "coarse": s["coarse"].replace("\x1f", "|"),
            "key_distinct": len(day_fines.get(s["coarse"], set())),
            "first_detail": s["first_detail"][:90],
        })
    mixed_proof = [r for r in rows if r["key_distinct"] >= 2]
    loss_keys = Counter(r["coarse"] for r in mixed_proof)
    return {
        "summaries": len(summaries),
        "swallowed": swallowed,
        "mixed_proof": len(mixed_proof),
        "loss_keys": loss_keys.most_common(),
        "rows": rows,
    }


def audit(journal: Path, mod, since: str = "", window: float | None = None,
          top_n: int = TOP_N) -> dict:
    win = mod.dedup_window() if window is None else float(window)
    loaded = load_events(journal, mod, since=since)
    prof = grain_profile(loaded["events"], top_n)
    prod = production_view(loaded["events"], loaded["summaries"])
    rp = replay(loaded["events"], win, mod)
    return {"journal": str(journal), "since": since, "window": win,
            "bad_lines": loaded["bad_lines"], "profile": prof,
            "production": prod, "replay": rp}


def render(stat: dict, alarm: int = DEFAULT_ALARM) -> str:
    prof, prod, rp = stat["profile"], stat["production"], stat["replay"]
    out = []
    out.append(f"# journal 降噪粒度体检（q-585）\n")
    out.append(f"- 日志：`{stat['journal']}`" + (f"（since {stat['since']}）" if stat["since"] else ""))
    out.append(f"- 冷却窗口：{stat['window']:.0f}s｜坏行：{stat['bad_lines']}")
    out.append(f"- 口径：粗键 = actor 家族 + action + target/分类词（journal.py 原样）；"
               f"细键再加 detail 里的任务号集合\n")
    out.append("## 1. 生产硬账（journal 里真实落下的 xN 收口行）")
    out.append(f"- 收口行 {prod['summaries']} 条，被吞事件 **{prod['swallowed']}** 条")
    out.append(f"- 同一键在当天还承载了 ≥2 种不同 detail 的收口行：{prod['mixed_proof']} 条（说明确实并了不同问题）")
    for r in prod["rows"]:
        out.append(f"  - {r['ts']} {r['actor']} x{r['count']}｜键 `{r['coarse']}`｜"
                   f"该键当天不同细键 {r['key_distinct']}｜首条 {r['first_detail']}")
    out.append("\n## 2. 粒度：一个粗键盖住多少问题实例")
    out.append(f"- warn/error 事件 {prof['events']} 条｜粗键 {prof['coarse_keys']} 个｜"
               f"细键（问题实例）{prof['fine_keys']} 个｜单键最多盖 {prof['max_distinct']} 个")
    for r in prof["top"]:
        out.append(f"  - `{r['coarse']}`：{r['events']} 条事件 / {r['distinct']} 个不同问题")
    out.append("\n## 3. 重放（反事实：把这批已落盘事件按当前键再压一遍）")
    out.append(f"- 落盘 {rp['lines']} 行，可压掉 {rp['suppressed']} 条；合并组 {rp['groups']} 个")
    out.append(f"- 纯重复组 {rp['dup_only_groups']} 个（{rp['dup_only_events']} 条，属正常降噪）")
    out.append(f"- 混合组 {rp['mixed_groups']} 个（{rp['mixed_events']} 条），"
               f"并掉不同问题 **{rp['lost_distinct']}** 个（其中 {rp['lost_never_first']} 个从未单独落盘）")
    for r in rp["top"]:
        out.append(f"  - `{r['coarse']}`：{r['merged_events']} 条并成 1 行，不同问题 {r['distinct']} 个"
                   f"（丢 {r['lost']}）｜首条 {r['sample']}")
    verdict = (prod["summaries"] > 0 and prod["mixed_proof"] > 0
               and prod["swallowed"] >= alarm)
    out.append("\n## 4. 判定")
    out.append(f"- {'**已吞行**：生产现场被吞 ' + str(prod['swallowed']) + ' 条，且同键下确有多种不同 detail，'
               '粗键把不同问题并进了同一窗口（rc=1）' if verdict else '未达报警线：被吞事件 < ' + str(alarm) + ' 或未见混合证据'}")
    out.append("- 可接受的降噪：合并组里只有一种细键（同一条消息反复刷屏）")
    out.append("- 不可接受的降噪：合并组里出现多种细键——一条 xN 收口行只剩下首条任务号，"
               "其余任务号在 journal 里再也查不到（排障要看「哪个任务」时无法回答）")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal 降噪粗键吞行体检（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--since", default="", help="只看 ts[:10] >= 该日期的记录，如 2026-12-07")
    ap.add_argument("--window", type=float, default=None, help="冷却窗口秒数，默认取 journal.py 口径")
    ap.add_argument("--top", type=int, default=TOP_N)
    ap.add_argument("--alarm", type=int, default=DEFAULT_ALARM, help="生产被吞事件数报警线")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    mod = load_journal_module()
    stat = audit(Path(args.journal), mod, since=args.since, window=args.window, top_n=args.top)
    if args.json:
        print(json.dumps(stat, ensure_ascii=False, indent=2))
    else:
        print(render(stat, alarm=args.alarm))
    prod = stat["production"]
    return 1 if (prod["summaries"] > 0 and prod["mixed_proof"] > 0
                 and prod["swallowed"] >= args.alarm) else 0


if __name__ == "__main__":
    sys.exit(main())
