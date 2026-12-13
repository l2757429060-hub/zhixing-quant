"""scripts/dispatcher_noise_audit.py — 派工器 warn 噪声归因（只读）

为什么需要它（q-529）：
    `ops/journal.py stats` 只会告诉你「今天 warn 5097 条」，说不清哪些是真问题、
    哪些是同一句话被重复刷了几百遍。派工器的 warn 又没有 target（它是全局体检，
    不是某个任务），于是 `tail` 里全是一模一样的行，排障时反而要被洪流埋住。

它回答三个问题（全部只读，绝不写 journal、不改槽位、不碰锁）：
    ① 谁在刷：按 pid（=哪个派工器实例）分，谁死了、谁在跑、各自发了多少；
    ② 为什么刷：按 detail 分类词分（reconcile 的四个子类 / slot_task_mismatch /
       stop 清壳 / 冷却收口行 / 其它一次性事件），并给出「总行数 ÷ 去重后行数」
       的放大倍数——放大倍数就是噪声的本质；
    ③ 还在不在刷：滑窗内的最大重复次数、同秒重复、以及「reconcile 补登 →
       reap 判死 → 再补登」的成对证据（这是 2026-12-07 那次 5 秒一轮的真因）。

判定口径（写死在常量里，方便复测）：
    - 洪泛：空 target 的 warn ≥ FLOOD_MIN_LINES，且峰值速率 ≥ FLOOD_RPM 条/分；
    - 已平息：最近 RECENT_WINDOW_SEC 内速率 < QUIET_RPM，但历史上有洪泛；
    - 活跃：最近窗口内速率 ≥ FLOOD_RPM。
    退出码：0 无活跃洪泛（含已平息）｜1 仍在洪泛（需要人看）｜2 journal 读不出。

用法：
    python scripts/dispatcher_noise_audit.py
    python scripts/dispatcher_noise_audit.py --json
    python scripts/dispatcher_noise_audit.py --since 2026-12-07T11:00 --until 2026-12-07T13:00
    python scripts/dispatcher_noise_audit.py --top 5 --journal data/logs/journal.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
JOURNAL_DEFAULT = ROOT / "data" / "logs" / "journal.jsonl"

# 判定常量：改这些就是改口径，报告里的数字要跟着重算。
FLOOD_MIN_LINES = 100          # 空 target 的 warn 少于这个数，谈不上洪泛
FLOOD_RPM = 20.0               # 条/分：一个 5 秒轮询的派工器约 12 条/分，20 才算异常叠加
QUIET_RPM = 5.0                # 条/分：低于它算「没在刷」
RECENT_WINDOW_SEC = 1800       # 「现在还在不在刷」看最近 30 分钟
BURST_WINDOW_SEC = 120         # 同一句话 2 分钟内重复几次算一次爆发
LOOP_GAP_SEC = 10              # reconcile 补登与 reap 回收间隔多少秒内算同一轮打架
TOP_N = 8

DISPATCHER_ACTOR = "dispatcher"

# 分类词 → 人话解释。顺序有意义：先匹配到的赢。
KIND_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("reconcile.backfill_null", ("reconcile", "槽位缺记")),
    ("reconcile.keep_pending_claim", ("reconcile", "暂留 pending_claim")),
    ("reconcile.drop_stale_slot", ("reconcile", "移除陈旧槽位")),
    ("reconcile.dead_pid", ("reconcile", "已不存活")),
    ("reconcile.other", ("reconcile",)),
    ("slot_task_mismatch", ("slot_task_mismatch",)),
    ("slots.stop_housekeeping", ("stop ",)),
    ("journal.merged_marker", ("已合并｜首条",)),
    ("slots.account_refused", ("槽位账目",)),
    ("claim.refused", ("claim",)),
    ("gitlock", ("gitlock",)),
    ("push", ("push", "微信")),
)

KIND_LABEL = {
    "reconcile.backfill_null": "对账补登（pid=null，判不了死活）",
    "reconcile.keep_pending_claim": "对账暂留 pending_claim",
    "reconcile.drop_stale_slot": "对账摘陈旧槽位",
    "reconcile.dead_pid": "对账发现 pid 不存活",
    "reconcile.other": "对账其它留痕",
    "slot_task_mismatch": "派出任务≠实际认领",
    "slots.stop_housekeeping": "槽位文件清理（空壳/陈旧/假 pid）",
    "journal.merged_marker": "冷却层收口行（xN 已合并）",
    "slots.account_refused": "槽位账目拒写",
    "claim.refused": "认领被拒",
    "gitlock": "写锁相关",
    "push": "推送失败",
    "other": "其它一次性事件",
}

TASK_RE = re.compile(r"q-\d+")
MERGED_X_RE = re.compile(r"x(\d+)")


# ---------------------------------------------------------------- 基础读取


def parse_ts(raw: object) -> datetime | None:
    """journal 的 ts 是 `YYYY-MM-DDTHH:MM:SS`；坏值一律 None，不抛异常。"""
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def load_rows(path: Path | str) -> tuple[list[dict], int]:
    """读 journal，坏行（历史残片）计入第二个返回值，绝不让一条坏行打断整批审计。"""
    rows: list[dict] = []
    bad = 0
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if isinstance(rec, dict):
                    rows.append(rec)
                else:
                    bad += 1
    except OSError as exc:
        raise SystemExit(f"journal 读不出：{exc}")
    return rows, bad


def filter_window(rows: list[dict], since: str | None, until: str | None) -> list[dict]:
    """按 ts 前后缀过滤；边界含端点。没 ts 的行在过滤时丢弃（没法定位）。"""
    lo = parse_ts(since) if since else None
    hi = parse_ts(until) if until else None
    if lo is None and hi is None:
        return list(rows)
    out: list[dict] = []
    for rec in rows:
        ts = parse_ts(rec.get("ts"))
        if ts is None:
            continue
        if lo is not None and ts < lo:
            continue
        if hi is not None and ts > hi:
            continue
        out.append(rec)
    return out


# ---------------------------------------------------------------- 分类口径


def is_empty_target(rec: dict) -> bool:
    """派工器的 warn 没有 target。空串、纯空白、None 都算空。"""
    return not str(rec.get("target") or "").strip()


def is_merged_marker(text: object) -> bool:
    """冷却层收口行。两个版本的措辞都认：
    `窗口内共 N 条（xN）已合并｜…`（线上存量）与
    `同一问题窗内共 N 条（…｜xN）已合并｜首条 …`（journal.py 现用写法）。"""
    body = str(text or "")
    return body.startswith("窗口内共") or "已合并｜首条" in body


def classify_detail(detail: object) -> str:
    """detail → 分类词。先看前缀，再看关键词，都不中归 other。"""
    text = str(detail or "").strip()
    if is_merged_marker(text):
        return "journal.merged_marker"
    for kind, needles in KIND_RULES:
        head_needle = needles[0]
        if len(needles) == 1:
            if text.startswith(head_needle):
                return kind
            continue
        if text.startswith(head_needle) and needles[1] in text:
            return kind
    return "other"


def task_of_detail(detail: object) -> str:
    m = TASK_RE.search(str(detail or ""))
    return m.group(0) if m else ""


def is_dispatcher_row(rec: dict) -> bool:
    return str(rec.get("actor") or "").startswith(DISPATCHER_ACTOR)


# ---------------------------------------------------------------- 统计


def pid_label(rec: dict) -> str:
    pid = rec.get("pid")
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return "unknown"
    return str(pid_int) if pid_int > 0 else "unknown"


def per_pid_table(rows: list[dict]) -> list[dict]:
    """按 pid 汇总：区间、速率、去重放大、主因、主任务。"""
    by_pid: dict[str, list[dict]] = defaultdict(list)
    for rec in rows:
        by_pid[pid_label(rec)].append(rec)

    table: list[dict] = []
    for pid, group in by_pid.items():
        stamps = [t for t in (parse_ts(r.get("ts")) for r in group) if t]
        span = (max(stamps) - min(stamps)).total_seconds() if stamps else 0.0
        n = len(group)
        kinds = Counter(classify_detail(r.get("detail")) for r in group)
        tasks = Counter(task_of_detail(r.get("detail")) for r in group)
        tasks.pop("", None)
        distinct = len({str(r.get("detail") or "") for r in group})
        actor = Counter(str(r.get("actor") or "") for r in group).most_common(1)
        table.append({
            "pid": pid,
            "actor": actor[0][0] if actor else "",
            "lines": n,
            "distinct": distinct,
            "amplification": round(n / distinct, 2) if distinct else 0.0,
            "first": min(stamps).isoformat(timespec="seconds") if stamps else "",
            "last": max(stamps).isoformat(timespec="seconds") if stamps else "",
            "span_sec": int(span),
            "lines_per_min": round(n / span * 60, 1) if span >= 60 else None,
            "top_kinds": [[k, c] for k, c in kinds.most_common(3)],
            "top_tasks": [[t, c] for t, c in tasks.most_common(3)],
        })
    table.sort(key=lambda r: r["lines"], reverse=True)
    return table


def burst_table(rows: list[dict], window_sec: int = BURST_WINDOW_SEC) -> list[dict]:
    """同一句话在 window_sec 滑动窗内的最大重复次数 + 相邻间隔中位数。"""
    groups: dict[tuple[str, str], list[datetime]] = defaultdict(list)
    for rec in rows:
        ts = parse_ts(rec.get("ts"))
        if ts is None:
            continue
        groups[(pid_label(rec), str(rec.get("detail") or ""))].append(ts)

    out: list[dict] = []
    for (pid, detail), stamp_list in groups.items():
        stamp_list.sort()
        best = 1
        left = 0
        for right in range(len(stamp_list)):
            while (stamp_list[right] - stamp_list[left]).total_seconds() > window_sec:
                left += 1
            best = max(best, right - left + 1)
        gaps = [(stamp_list[i + 1] - stamp_list[i]).total_seconds()
                for i in range(len(stamp_list) - 1)]
        out.append({
            "pid": pid,
            "lines": len(stamp_list),
            "max_repeat_in_window": best,
            "window_sec": window_sec,
            "gap_median_sec": round(statistics.median(gaps), 1) if gaps else None,
            "detail": detail[:120],
            "task": task_of_detail(detail),
        })
    out.sort(key=lambda r: (r["max_repeat_in_window"], r["lines"]), reverse=True)
    return out


def loop_pairs(rows: list[dict], gap_sec: int = LOOP_GAP_SEC) -> dict[str, int]:
    """同一任务「reconcile 补登 → reap 回收」在 gap_sec 内成对出现的次数。

    这是 2026-12-07 那轮洪泛的指纹：补登写 pid=null 的槽位判不了死活 → 被 reap
    判死回收 → 下一轮又补登，5 秒一圈。只有成对计数才说明是循环，单看条数分不清。
    """
    reaps: dict[str, list[datetime]] = defaultdict(list)
    for rec in rows:
        if str(rec.get("action") or "") != "reap":
            continue
        task = task_of_detail(rec.get("detail"))
        ts = parse_ts(rec.get("ts"))
        if task and ts:
            reaps[task].append(ts)

    counts: Counter = Counter()
    for rec in rows:
        if str(rec.get("action") or "") != "warn":
            continue
        if classify_detail(rec.get("detail")) != "reconcile.backfill_null":
            continue
        task = task_of_detail(rec.get("detail"))
        ts = parse_ts(rec.get("ts"))
        if not task or not ts:
            continue
        end = ts + timedelta(seconds=gap_sec)
        if any(ts <= r <= end for r in reaps.get(task, ())):
            counts[task] += 1
    return dict(counts)


def merged_suppressed(rows: list[dict]) -> dict[str, int]:
    """冷却层收口行里的 xN 之和 = 被压掉没落盘的重复条数（不是噪音条数，是省下的盘）。"""
    total = 0
    per_kind: Counter = Counter()
    for rec in rows:
        detail = str(rec.get("detail") or "")
        if not is_merged_marker(detail):
            continue
        m = MERGED_X_RE.search(detail)
        if not m:
            continue
        x = int(m.group(1))
        total += x
        # 收口行正文是「…已合并｜首条 <ts>｜<原 detail>」：从后往前拼，
         # 第一个能分类的整段当原类（原文里可能还有 ｜，所以按后缀拼而不是切段）
        inner = "other"
        segs = detail.split("｜")
        for i in range(len(segs)):
            kind = classify_detail("｜".join(segs[i:]))
            if kind not in ("other", "journal.merged_marker"):
                inner = kind
                break
        per_kind[inner] += x
    return {"total": total, "by_kind": dict(per_kind)}


def rate_per_min(rows: list[dict]) -> float | None:
    stamps = [t for t in (parse_ts(r.get("ts")) for r in rows) if t]
    if len(stamps) < 2:
        return None
    span = (max(stamps) - min(stamps)).total_seconds()
    if span <= 0:
        return None
    return round(len(stamps) / span * 60, 1)


# ---------------------------------------------------------------- 汇总 + 判定


def summarize(rows: list[dict], *, bad_lines: int = 0, journal_bytes: int = 0,
              noise_bytes: int = 0) -> dict:
    warns = [r for r in rows if str(r.get("action") or "") == "warn"]
    empty = [r for r in warns if is_empty_target(r)]
    dispatcher_empty = [r for r in empty if is_dispatcher_row(r)]

    stamps = [t for t in (parse_ts(r.get("ts")) for r in empty) if t]
    as_of = max(stamps) if stamps else None
    recent = []
    if as_of is not None:
        lo = as_of - timedelta(seconds=RECENT_WINDOW_SEC)
        recent = [r for r in empty if (parse_ts(r.get("ts")) or lo) >= lo]

    peak: dict[str, float] = {}
    for rec in empty:
        ts = parse_ts(rec.get("ts"))
        if ts is None:
            continue
        peak.setdefault(ts.strftime("%Y-%m-%dT%H:%M"), 0.0)
        peak[ts.strftime("%Y-%m-%dT%H:%M")] += 1
    peak_minute = max(peak.items(), key=lambda kv: kv[1]) if peak else ("", 0)

    summary = {
        "schema": 1,
        "journal": {
            "rows": len(rows),
            "bad_lines": bad_lines,
            "bytes": journal_bytes,
            "noise_bytes": noise_bytes,
            "noise_share_pct": round(noise_bytes / journal_bytes * 100, 1) if journal_bytes else None,
        },
        "warn": {
            "total": len(warns),
            "empty_target": len(empty),
            "dispatcher_empty_target": len(dispatcher_empty),
            "dispatcher_share_pct": round(len(dispatcher_empty) / len(empty) * 100, 1) if empty else None,
            "empty_target_rate_per_min": rate_per_min(empty),
            "peak_minute": {"at": peak_minute[0], "lines": int(peak_minute[1])},
            "recent_window_sec": RECENT_WINDOW_SEC,
            "recent_lines": len(recent),
            "recent_rate_per_min": rate_per_min(recent),
        },
        "by_kind": dict(Counter(classify_detail(r.get("detail")) for r in empty).most_common()),
        "by_pid": per_pid_table(empty),
        "bursts": burst_table(empty)[:TOP_N],
        "loop_pairs": dict(sorted(loop_pairs(rows).items(), key=lambda kv: kv[1], reverse=True)[:TOP_N]),
        "merged_suppressed": merged_suppressed(rows),
        "verdict": "quiet",
        "advice": [],
    }
    summary["verdict"] = verdict(summary)
    summary["advice"] = advice_for(summary)
    return summary


def verdict(snap: dict) -> str:
    """三态：active（还在刷）｜resolved（刷过，已停）｜quiet（本来就没噪声）。"""
    empty_n = snap["warn"]["empty_target"]
    recent_rpm = snap["warn"]["recent_rate_per_min"] or 0.0
    peak_per_min = snap["warn"]["peak_minute"]["lines"]  # 峰值那一分钟的条数 = 该分钟速率
    if empty_n < FLOOD_MIN_LINES:
        return "quiet"
    if recent_rpm >= FLOOD_RPM or (peak_per_min >= FLOOD_RPM and recent_rpm >= QUIET_RPM):
        return "active"
    if peak_per_min >= FLOOD_RPM:
        return "resolved"
    return "quiet" if recent_rpm < QUIET_RPM else "active"


def advice_for(snap: dict) -> list[str]:
    out: list[str] = []
    kinds = snap["by_kind"]
    total = snap["warn"]["empty_target"] or 1
    loop_kinds = ("reconcile.backfill_null", "slot_task_mismatch", "reconcile.keep_pending_claim")
    loop_n = sum(kinds.get(k, 0) for k in loop_kinds)
    if loop_n / total >= 0.8:
        out.append(f"主因是对账↔回收互打（{loop_n}/{total}，{loop_n / total:.0%}）："
                   f"补登 pid=null 槽位 → 判不了死活 → 被 reap 回收 → 下轮再补登")
    if snap["loop_pairs"]:
        top = next(iter(snap["loop_pairs"].items()))
        out.append(f"成对证据：{top[0]} 在 {LOOP_GAP_SEC}s 内 reconcile→reap 循环 {top[1]} 次")
    if snap["by_pid"]:
        p = snap["by_pid"][0]
        out.append(f"主要来源 pid={p['pid']}（{p['actor']}）{p['lines']} 条，"
                   f"{p['first'][11:]}→{p['last'][11:]}，{fmt_rpm(p['lines_per_min'])}")
    share = snap["warn"]["dispatcher_share_pct"]
    if share and share >= 90:
        out.append("空 target 的 warn 几乎全来自 dispatcher 实例（不是 tick）：要看派工器，不是看任务")
    ms = snap["merged_suppressed"]
    if ms["total"]:
        out.append(f"冷却层已压掉 {ms['total']} 条重复（xN 收口行），"
                   f"这类条数从 journal 上已经看不到，只能从收口行反推")
    if snap["verdict"] == "resolved":
        out.append("已在最近窗口平息：修复后速率低于安静线，历史存量不需要回填")
    return out


# ---------------------------------------------------------------- 输出


def fmt_rpm(v: float | None) -> str:
    return "—" if v is None else f"{v:.1f}/分"


def render_text(sum: dict, top: int = TOP_N) -> str:
    j = sum["journal"]
    w = sum["warn"]
    lines = [
        f"journal：{j['rows']} 行 / {j['bytes'] / 1e6:.2f} MB（坏行 {j['bad_lines']}）",
        f"  warn 共 {w['total']} 条，其中 target 为空 {w['empty_target']} 条"
        f"（{j['noise_share_pct']}% 字节），dispatcher 占 {w['dispatcher_share_pct']}%",
        f"  整体速率 {fmt_rpm(w['empty_target_rate_per_min'])}；峰值 {w['peak_minute']['at']} "
        f"{w['peak_minute']['lines']} 条/分；近 {w['recent_window_sec'] // 60} 分钟 "
        f"{w['recent_lines']} 条（{fmt_rpm(w['recent_rate_per_min'])}）",
        "",
        "按原因：",
    ]
    for kind, n in sum["by_kind"].items():
        lines.append(f"  {n:6d}  {kind:32s} {KIND_LABEL.get(kind, kind)}")
    lines.append("")
    lines.append("按 pid：")
    for p in sum["by_pid"][:top]:
        lines.append(
            f"  pid={p['pid']:<8s} {p['lines']:5d} 条 / 去重 {p['distinct']:3d} 条"
            f"（放大 {p['amplification']:.1f}x，{fmt_rpm(p['lines_per_min'])}) "
            f"{p['first'][11:]}→{p['last'][11:]} 主因 {p['top_kinds'][0][0] if p['top_kinds'] else '—'}"
        )
    lines.append("")
    lines.append(f"最凶的重复（{BURST_WINDOW_SEC}s 窗内最大重复）：")
    for b in sum["bursts"][:min(5, top)]:
        lines.append(f"  pid={b['pid']:<8s} {b['max_repeat_in_window']:4d} 次/{BURST_WINDOW_SEC}s "
                     f"间隔中位 {b['gap_median_sec']}s  {b['detail'][:60]}")
    if sum["loop_pairs"]:
        lines.append("")
        lines.append(f"循环指纹（{LOOP_GAP_SEC}s 内 reconcile 补登 → reap 回收）：")
        for task, n in list(sum["loop_pairs"].items())[:5]:
            lines.append(f"  {task}: {n} 对")
    ms = sum["merged_suppressed"]
    if ms["total"]:
        lines.append("")
        lines.append(f"冷却层压掉的重复：{ms['total']} 条（{ms['by_kind']}）")
    lines.append("")
    lines.append(f"判定：{sum['verdict']}")
    for a in sum["advice"]:
        lines.append(f"  · {a}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="派工器 warn 噪声归因（只读）")
    ap.add_argument("--journal", default=str(JOURNAL_DEFAULT), help="journal.jsonl 路径")
    ap.add_argument("--since", help="起始 ts（含），如 2026-12-07T11:00")
    ap.add_argument("--until", help="结束 ts（含）")
    ap.add_argument("--top", type=int, default=TOP_N, help="表格最多列几行")
    ap.add_argument("--json", action="store_true", help="输出 JSON（schema=1）")
    args = ap.parse_args(argv)

    path = Path(args.journal)
    if not path.exists():
        print(f"journal 不存在：{path}", file=sys.stderr)
        return 2
    rows, bad = load_rows(path)
    rows = filter_window(rows, args.since, args.until)

    journal_bytes = 0
    noise_bytes = 0
    try:
        journal_bytes = path.stat().st_size
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if str(rec.get("action") or "") == "warn" and is_empty_target(rec):
                    noise_bytes += len(line.encode("utf-8"))
    except OSError:
        pass

    summary = summarize(rows, bad_lines=bad, journal_bytes=journal_bytes, noise_bytes=noise_bytes)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(render_text(summary, top=args.top))
    return 1 if summary["verdict"] == "active" else 0


if __name__ == "__main__":
    raise SystemExit(main())
