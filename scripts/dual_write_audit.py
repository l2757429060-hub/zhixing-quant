#!/usr/bin/env python
"""scripts/dual_write_audit.py — 双写/双派归因审计（只读，q-563）

回答一个问题：**同一个任务号，在短窗内被两个 actor 各自 claim 成功、各自写盘，
到底发生了多少次、浪费多少工时。** 只读 journal/queue/handoff/git，不改队列、
不改 journal、不碰任何在跑进程。

与既有两把尺子的分工（别重复数）：
- `scripts/claim_steal_audit.py`（q-469）数的是「派给 A 的号被 B 抢走」，B 认领成功、
  A 空转——**一个任务只有一个认领者**。
- 本脚本数的是「同一条号先后/同时被两个认领者都拿到 rc=0」——**两个认领者并存**，
  这才是「双写」：两路可能各写一遍同一份文件，或一路写完另一路再验一遍。
  两者的共同前提是 `queue.py claim` 在某些路径返回了 rc=0（`_same_lease` 的 pid 兜底、
  租约判死但进程活着、已完成任务被重新认领），所以双写率是 q-555/q-548 修复前后的对照基线。

口径（全部可由 journal 行号/时间戳复核，不猜不补）：
1. 认领事件 `action=claim`、`target=q-NNN`；认领方身份取 `actor`（tick:q-164），
   取不到再退 `detail` 里的 `（by ...）`；两者都没有 → 记 `unknown`，不硬猜。
2. 任务号归一：`q-171`/`q171`/`tick-q171`/`tick:q-0171` → `q-171`，避免同一条号
   因分隔符/前导零被数成两个 actor（这种「身份漂移」单独统计，不混进双写）。
3. 每个认领开一个 episode（租约持有区间），收口取最早发生的：
   下一个不同 actor 的 claim（被接管）→ 同 actor 的 done/failed/drop/defer/release
   → 任何 actor 的终态收口 → 该路 tick 的 handoff 运行结束。都没有 → 开区间（记为未知）。
4. **双写对** = 同一任务相邻两个不同 actor 的 claim，间隔 ≤ `--window`（默认 30 分钟）。
   间隔更长的单独记 `stale_reclaim`（租约回收/换班），不算双写。
5. 浪费工时给两档，别混：
   - `overlap_min`（客观下界）：两个 episode 同时持有 claim 的重叠分钟；
   - `lost_min`（可证损失）：被接管/被重复执行的那一份 episode 持有分钟；
     双做且双收口取较短那一路（重复副本的下界）。
   agent 的思考时间不在日志里，所以这是**下界**，报告里不许说成「总损失」。
6. 双写文件证据：`git log` 里提及同一任务号的提交 ≥2 条且分属两路 episode 时间窗 →
   `double_commit`；git 不可用记 `null`（不是 0）。

用法：
    python scripts/dual_write_audit.py                 # 全历史，人读表
    python scripts/dual_write_audit.py --day 2026-12-07 --json
    python scripts/dual_write_audit.py --window 10 --top 20
    python scripts/dual_write_audit.py --no-git        # 跳过提交证据

rc：0 无短窗双写；2 发现双写；3 数据不可用（journal 缺失/空）。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_QUEUE = ROOT / "ops" / "queue.json"
DEFAULT_HANDOFF = ROOT / "data" / "logs" / "handoff.jsonl"

CLOSE_ACTIONS = {"done", "failed", "task_done", "drop", "defer", "release", "relinquish"}
FINAL_CLOSE = {"done", "failed", "task_done", "drop"}
RACE_SECONDS = 120.0        # ≤2 分钟视为同一拍：派工器双起 / 并发窗口
MAX_GAP_CAP = 24 * 60.0     # 超过一天不算「短窗」，连 stale 也不列
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
_TASK_RE = re.compile(r"q[-_]?\s*(\d+)", re.IGNORECASE)
_BY_RE = re.compile(r"（by ([^）]+)）")


def load_jsonl(path: Path) -> tuple[list[dict], int]:
    """读 jsonl；坏行/半截行只计数跳过（journal 有历史撕裂行，不为它中断审计）。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], 0
    rows: list[dict] = []
    bad = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("{"):
            bad += 1
            continue
        try:
            item = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(item, dict):
            rows.append(item)
        else:
            bad += 1
    return rows, bad


def norm_task(raw: str) -> str:
    """q-171 / q171 / tick-q171 / tick:q-0171 → q-171；非任务号返回空串。"""
    s = str(raw or "").strip()
    m = _TASK_RE.search(s)
    if not m:
        return ""
    return "q-%03d" % int(m.group(1))


def lane_of(rec: dict) -> str:
    """认领方身份：actor 优先（只认 tick/q 开头），再退 detail 的（by ...）。"""
    actor = str(rec.get("actor") or "").strip()
    if actor.lower().startswith(("tick", "q-")):
        return norm_task(actor)
    by = _BY_RE.search(str(rec.get("detail") or ""))
    return norm_task(by.group(1)) if by else ""


def _ts(rec: dict) -> dt.datetime | None:
    raw = str(rec.get("ts") or "")
    if not _TS_RE.match(raw):
        return None
    try:
        return dt.datetime.fromisoformat(raw[:19])
    except ValueError:
        return None


def actor_drift(rows: list[dict]) -> dict:
    """同样一条 tick 被写成不同拼法：tick:q-437 / tick-q437 / q437。
    不归一就会把「一条号自己」数成两个 actor → 双写虚高。"""
    variants: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if str(r.get("action")) != "claim":
            continue
        raw = str(r.get("actor") or "").strip()
        task = norm_task(raw)
        if task and raw != task:
            variants[task].add(raw)
    drift = {task: sorted(v) for task, v in variants.items() if len(v) > 1}
    return {"tasks_with_multiple_spellings": len(drift), "detail": drift}


def run_windows(handoff_rows: list[dict]) -> dict[str, list[tuple[dt.datetime, dt.datetime | None]]]:
    """lane → 该路 tick 的运行窗口（hint == 任务号；有 start 无 finish 记开区间）。"""
    starts: dict[int, dict] = {}
    finishes: dict[int, dict] = {}
    for r in handoff_rows:
        pid = r.get("pid")
        if not isinstance(pid, int) or not pid:
            continue
        if r.get("event") == "start" and r.get("hint"):
            starts[pid] = r
        elif r.get("event") == "finish":
            finishes[pid] = r
    out: dict[str, list[tuple[dt.datetime, dt.datetime | None]]] = defaultdict(list)
    for pid, st in starts.items():
        lane = norm_task(st.get("hint"))
        t0 = _ts({"ts": st.get("ts_start") or st.get("ts")})
        if not lane or not t0:
            continue
        fin = finishes.get(pid) or {}
        t1 = _ts({"ts": fin.get("ts_end")}) if fin else None
        out[lane].append((t0, t1))
    return dict(out)


def _run_end(lane: str, start: dt.datetime,
             runs: dict[str, list[tuple[dt.datetime, dt.datetime | None]]]) -> dt.datetime | None:
    for t0, t1 in runs.get(lane, []):
        if t1 and t0 <= start <= t1:
            return t1
    return None


def _episode(lane: str, start: dt.datetime, next_diff: dt.datetime | None,
             next_same: dt.datetime | None, closes: list[tuple[str, dt.datetime, str]],
             evidence: list[tuple[dt.datetime, str, str]],
             runs: dict[str, list[tuple[dt.datetime, dt.datetime | None]]]) -> dict:
    """一个认领租约区间 + 该路真实干了多久（两件事分开量）。

    lease_end：这条 claim 名义上被谁顶掉/何时收口（taken_over 说明第二条 claim 拿到 rc=0）；
    work_end ：这一路在任务上最后一次留下证据（progress/decision/note/收口）。
    双写只认 work_end 越过后来那条的 claim 时刻——**认领重叠不等于双写**。
    """
    lease_cands: list[tuple[dt.datetime, str]] = []
    if next_diff:
        lease_cands.append((next_diff, "taken_over"))
    for action, ts, who in closes:
        if ts < start:
            continue
        if who == lane and action in CLOSE_ACTIONS:
            lease_cands.append((ts, action))
        elif action in FINAL_CLOSE:
            lease_cands.append((ts, "closed_by_" + who))
    run_end = _run_end(lane, start, runs)
    if run_end:
        lease_cands.append((run_end, "run_end"))
    lease_end, lease_reason = (min(lease_cands, key=lambda x: x[0]) if lease_cands else (None, "open"))

    hi = next_same
    mine = [(ts, act) for ts, who, act in evidence
            if who == lane and ts >= start and (hi is None or ts < hi)]
    work_end = max(ts for ts, _ in mine) if mine else start
    closed = any(act in FINAL_CLOSE for _, act in mine)
    lease_min = (lease_end - start).total_seconds() / 60.0 if lease_end else None
    work_min = (work_end - start).total_seconds() / 60.0
    return {"lane": lane or "unknown", "start": start, "lease_end": lease_end,
            "lease_reason": lease_reason,
            "lease_min": round(lease_min, 1) if lease_min is not None else None,
            "work_end": work_end, "work_min": round(work_min, 1), "closed": closed}


def audit(rows: list[dict], *, window_min: float = 30.0, day: str | None = None,
          handoff_rows: list[dict] | None = None,
          commit_times: dict[str, list[dt.datetime]] | None = None) -> dict:
    """核心：把 claim 切成 episode，找短窗双写对，量重叠与可证损失。"""
    claims: list[dict] = []
    closes: dict[str, list[tuple[str, dt.datetime, str]]] = defaultdict(list)
    activities: dict[str, list[tuple[dt.datetime, str]]] = defaultdict(list)
    for r in rows:
        action = str(r.get("action") or "")
        ts = _ts(r)
        if not ts or (day and ts.strftime("%Y-%m-%d") != day):
            continue
        task = norm_task(r.get("target")) or norm_task(r.get("task"))
        if not task:
            continue
        if action == "claim":
            claims.append({"task": task, "lane": lane_of(r), "ts": ts,
                           "actor": str(r.get("actor") or ""), "detail": str(r.get("detail") or "")})
        elif action in CLOSE_ACTIONS:
            closes[task].append((action, ts, lane_of(r)))
        elif action in {"progress", "decision", "note"}:
            activities[task].append((ts, lane_of(r), action))

    runs = run_windows(handoff_rows or [])

    # ── 每个任务按时间切 episode ─────────────────────────────────────────
    evidence: dict[str, list[tuple[dt.datetime, str, str]]] = defaultdict(list)
    for task, acts in activities.items():
        for ts, who, act in acts:
            evidence[task].append((ts, who, act))
    for task, cl in closes.items():
        for action, ts, who in cl:
            evidence[task].append((ts, who, action))
    by_task: dict[str, list[dict]] = defaultdict(list)
    for c in claims:
        by_task[c["task"]].append(c)
    # 提交时间当证据：同任务一次提交，归到「此刻持有租约」的那一路（journal 缺 progress 时补上）。
    # 任务首个终态收口之后的提交算收尾（可能跨到别的 tick），不再计入「双持期间的工作」。
    for task, times in (commit_times or {}).items():
        cs = sorted(by_task.get(task, []), key=lambda c: c["ts"])
        finals = [ts for act, ts, _ in closes.get(task, []) if act in FINAL_CLOSE]
        first_final = min(finals) if finals else None
        for ts in times:
            if first_final and ts >= first_final:
                continue
            prior = [c for c in cs if c["ts"] <= ts]
            if prior:
                evidence[task].append((ts, prior[-1]["lane"], "commit"))
    episodes: list[dict] = []
    pairs: list[dict] = []
    out_of_window: list[dict] = []
    for task, cs in by_task.items():
        cs.sort(key=lambda c: c["ts"])
        for i, c in enumerate(cs):
            next_diff = next((x["ts"] for x in cs[i + 1:] if x["lane"] != c["lane"]), None)
            next_same = next((x["ts"] for x in cs[i + 1:] if x["lane"] == c["lane"]), None)
            ep = {"task": task}
            ep.update(_episode(c["lane"], c["ts"], next_diff, next_same, closes[task],
                               evidence[task], runs))
            episodes.append(ep)
            if i == 0 or cs[i - 1]["lane"] == c["lane"]:
                continue
            prev = episodes[-2]
            gap = (c["ts"] - prev["start"]).total_seconds() / 60.0
            gap_close = ((c["ts"] - prev["lease_end"]).total_seconds() / 60.0
                         if prev["lease_end"] else None)
            overlap = max(0.0, (prev["work_end"] - c["ts"]).total_seconds() / 60.0)
            pair = {"task": task, "from": prev, "to": ep, "gap_min": round(gap, 1),
                    "gap_since_close_min": round(gap_close, 1) if gap_close is not None else None,
                    "overlap_min": round(overlap, 1)}
            if gap > window_min and not (prev["closed"] and gap_close is not None
                                         and gap_close <= window_min):
                if gap <= MAX_GAP_CAP:
                    out_of_window.append(pair)
                continue
            if not prev["lane"] or ep["lane"] == "unknown" or prev["lane"] == "unknown":
                kind = "unknown_actor"
            elif prev["lease_reason"] == "defer":
                kind = "deferred_reclaim"
            elif prev["closed"] and overlap == 0:
                kind = "after_close"
            elif gap <= RACE_SECONDS / 60.0:
                kind = "race"
            elif overlap > 0:
                kind = "concurrent"
            else:
                kind = "takeover"
            pair["kind"] = kind
            pairs.append(pair)

    # ── 浪费工时两档 ─────────────────────────────────────────────────────
    overlap_min = sum(p["overlap_min"] for p in pairs)
    lost_min = 0.0
    unknown_dur = 0
    for p in pairs:
        d1, d2 = p["from"]["work_min"], p["to"]["work_min"]
        closed1, closed2 = p["from"]["closed"], p["to"]["closed"]
        if p["kind"] in ("race", "concurrent"):
            if closed1 and closed2:
                lost_min += min(d1, d2)          # 双做：重复副本取较短那路（下界）
            elif closed1:
                lost_min += d2
            elif closed2:
                lost_min += d1
            else:
                lost_min += d1
        elif p["kind"] == "takeover":
            lost_min += d1                       # 干了活又被顶掉
        elif p["kind"] == "after_close":
            lost_min += d2                       # 重做已收口的任务
        elif p["kind"] == "unknown_actor":
            lost_min += d1                       # 被顶掉那一路干了多少（归属只是记不全，不等于没损失）
            unknown_dur += 1
        # deferred_reclaim：活放回了队列，工作没丢，不计损失

    counts = Counter(p["kind"] for p in pairs)
    return {
        "window_min": window_min,
        "day": day or "all",
        "claims": len(claims),
        "tasks_claimed": len(by_task),
        "tasks_multi_lane": len({p["task"] for p in pairs}),
        "pairs": pairs,
        "out_of_window": out_of_window,
        "counts": dict(counts),
        "waste": {"overlap_min": round(overlap_min, 1),
                  "lost_min": round(lost_min, 1),
                  "lost_hours": round(lost_min / 60.0, 2),
                  "unknown_duration": unknown_dur},
        "actor_drift": actor_drift(rows),
        "queue_evidence": {"checked": False, "tasks": [], "claimed_by_missing": 0},
    }


def queue_crosscheck(queue_path: Path, pairs: list[dict]) -> dict:
    """队列账本只留最后一次 claimed_at，claimed_by 收口即清空。
    双写任务里，前一位认领者在 queue.json 完全不可见——证据只活在 journal。"""
    try:
        data = json.loads(queue_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"checked": False, "reason": "queue.json 读不到"}
    items = {str(it.get("id")): it for it in (data.get("items") or []) if isinstance(it, dict)}
    tasks = []
    missing = 0
    for p in pairs:
        it = items.get(p["task"])
        if not it:
            continue
        who = it.get("claimed_by")
        if not who:
            missing += 1
        tasks.append({"task": p["task"], "status": it.get("status"),
                      "claimed_by": who, "claimed_at": it.get("claimed_at"),
                      "closed_at": it.get("closed_at")})
    return {"checked": True, "tasks": tasks, "claimed_by_missing": missing,
            "note": "claimed_by 在收口后被清空；claimed_at 只保留最后一次 claim"}


def git_commits_by_task(paths_root: Path, tasks: list[str], *, since: str = "2026-12-06T00:00:00") -> dict:
    """提交证据：同一任务号被 ≥2 条提交提及。git 不可用返回 None（不是 0）。"""
    if not tasks:
        return {}
    try:
        out = subprocess.run(
            ["git", "-C", str(paths_root), "log", "--all", f"--since={since}", "--format=%h|%at|%s"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        if out.returncode != 0:
            return {}
        lines = [ln for ln in (out.stdout or "").splitlines() if ln.count("|") >= 2]
    except (OSError, subprocess.SubprocessError):
        return {}
    res: dict[str, list[dict]] = defaultdict(list)
    for task in tasks:
        pat = re.compile(re.escape(task) + r"(\D|$)")
        for ln in lines:
            sha, at, subj = ln.split("|", 2)
            if pat.search(subj):
                try:
                    t = dt.datetime.fromtimestamp(int(at))
                except ValueError:
                    continue
                res[task].append({"sha": sha, "ts": t.isoformat(timespec="seconds"), "subject": subj[:80]})
    return dict(res)


def dispatch_dupes(rows: list[dict], *, window_min: float = 30.0,
                   dual_tasks: set[str] | None = None) -> list[dict]:
    """派工器口径：同一任务在短窗内被 launch 给两个不同 pid，且该任务确有双认领对。

    注意别读成「派工器每次都双起」：同 pid 重复 launch 是子进程退出后的正常重试，
    不同 pid 的短窗 launch 也可能是重试；只有随后真的出现两条 claim 都 rc=0 才记。
    """
    launches = [r for r in rows if str(r.get("action")) == "launch" and norm_task(r.get("target"))]
    out = []
    last: dict[str, dict] = {}
    for r in launches:
        task = norm_task(r.get("target"))
        ts = _ts(r)
        if not ts:
            continue
        pid_m = re.search(r"pid\s+(\d+)", str(r.get("detail") or ""))
        pid = int(pid_m.group(1)) if pid_m else 0
        prev = last.get(task)
        if (prev and prev["ts"] and pid and prev["pid"] and pid != prev["pid"]
                and (ts - prev["ts"]).total_seconds() / 60.0 <= window_min
                and dual_tasks and task in dual_tasks):
            out.append({"task": task, "first_ts": prev["ts"].isoformat(timespec="seconds"),
                        "first_pid": prev["pid"], "second_ts": ts.isoformat(timespec="seconds"),
                        "second_pid": pid,
                        "gap_min": round((ts - prev["ts"]).total_seconds() / 60.0, 1),
                        "evidence": "同任务存在双认领"})
        last[task] = {"ts": ts, "pid": pid}
    return out


def render(res: dict, journal: Path, top: int = 15) -> str:
    w = res["waste"]
    lines = [
        f"双写(双派)归因审计 — {res['day']}｜journal: {journal}",
        f"认领 {res['claims']} 次 / 任务 {res['tasks_claimed']} 条｜短窗(≤{res['window_min']:.0f}min)双写任务 "
        f"{res['tasks_multi_lane']} 条｜双写对 {len(res['pairs'])} 个",
        f"分类：{res['counts'] or '无'}",
        f"浪费工时（下界，不含 agent 思考时间）：真重叠 {w['overlap_min']} 分钟｜"
        f"可证损失 {w['lost_min']} 分钟 ≈ {w['lost_hours']} 小时｜归属未知 {w['unknown_duration']} 对",
    ]
    drift = res["actor_drift"]["tasks_with_multiple_spellings"]
    if drift:
        lines.append(f"身份漂移：{drift} 条任务存在多种 actor 拼法（已归一，未混入双写计数）")
    if res["pairs"]:
        lines.append(f"明细（列前 {min(top, len(res['pairs']))} 条）：")
        for p in res["pairs"][:top]:
            f, t = p["from"], p["to"]
            lines.append(
                f"  {p['task']}｜{p['kind']}｜{f['lane']}@{f['start'].strftime('%m-%d %H:%M:%S')}"
                f" → {t['lane']}@{t['start'].strftime('%H:%M:%S')}（隔 {p['gap_min']}min，"
                f"真重叠 {p['overlap_min']}min）｜前一路干了 {f['work_min']}min"
                f"(租约止于 {f['lease_reason']})，后一路干 {t['work_min']}min"
                f"(租约止于 {t['lease_reason']})"
            )
    if res["out_of_window"]:
        lines.append(f"窗外（>窗且 ≤24h，按换班/回收处理，不计双写）：{len(res['out_of_window'])} 对")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="双写/双派归因审计（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--queue", default=str(DEFAULT_QUEUE))
    ap.add_argument("--handoff", default=str(DEFAULT_HANDOFF))
    ap.add_argument("--window", type=float, default=30.0, help="短窗分钟（默认 30）")
    ap.add_argument("--day", default="", help="只审计某天（YYYY-MM-DD）")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--no-git", action="store_true", help="跳过提交证据")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    journal = Path(args.journal)
    rows, bad = load_jsonl(journal)
    if not rows:
        print(f"NO_JOURNAL {journal}（或全为坏行）", file=sys.stderr)
        return 3
    handoff, _ = load_jsonl(Path(args.handoff))
    res = audit(rows, window_min=max(0.1, args.window), day=args.day or None, handoff_rows=handoff)
    res["journal_bad_lines"] = bad
    res["queue_evidence"] = queue_crosscheck(Path(args.queue), res["pairs"])
    if not args.no_git:
        commits = git_commits_by_task(ROOT, sorted({p["task"] for p in res["pairs"]}))
        res["commits"] = commits
        times = {t: [dt.datetime.fromisoformat(c["ts"]) for c in cs] for t, cs in commits.items()}
        res = audit(rows, window_min=max(0.1, args.window), day=args.day or None,
                    handoff_rows=handoff, commit_times=times)
        res["journal_bad_lines"] = bad
        res["queue_evidence"] = queue_crosscheck(Path(args.queue), res["pairs"])
        res["commits"] = commits
    else:
        res["commits"] = None
    res["dispatch_dupes"] = dispatch_dupes(rows, window_min=max(0.1, args.window),
                                            dual_tasks={p["task"] for p in res["pairs"]})

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    else:
        print(render(res, journal, max(1, args.top)))
        if res["dispatch_dupes"]:
            print(f"派工器双起（同任务短窗两个 pid）：{len(res['dispatch_dupes'])} 次")
            for d in res["dispatch_dupes"][:5]:
                print(f"  {d['task']} {d['first_ts']}(pid {d['first_pid']}) → "
                      f"{d['second_ts']}(pid {d['second_pid']}) 隔 {d['gap_min']}min")
        commits = res.get("commits")
        if commits:
            print("双写文件证据（同任务 ≥2 提交）：")
            for task, cs in commits.items():
                if len(cs) >= 2:
                    print(f"  {task}：{len(cs)} 条 → " + "、".join(c["sha"] for c in cs[:4]))
    return 2 if res["pairs"] else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
