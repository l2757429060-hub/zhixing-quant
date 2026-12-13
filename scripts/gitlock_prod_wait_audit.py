"""scripts/gitlock_prod_wait_audit.py — 生产侧 git 写锁到底等了多久、拿了多久（q-518）

压测（tests/test_gitlock_contend.py）里每路只持锁 1s，量出来 P95 只有 ~10s，容易被读成
「8 路挤一把锁不疼」。真实 tick 的持锁段是 add+commit+push，几十秒到几分钟；8 路排队
自然能顶到 STALE 线。这个脚本把生产数据摊开，回答两个数字问题：

1) 真实我等了多久：ops/.git_write.lock.history.json（gitlock.acquire 自己记的环形缓冲，
   含 wait / ok / collisions）的 P50/P95/最大，以及 >= STALE 的条数；
2) 真实拿了多久：journal 里 gitlock（拿到，detail 带 holder pid）与 gitunlock
   （释放，detail 第一段是 holder pid、第二段代放者）配对后的持锁时长分布。

口径限制（照实写，不美化成结论）：
- journal 是追加日志，被杀掉的 tick 不会补 unlock，配对不上的 lock 记为 leaked；
  leaked 里既有真泄漏，也有「代放者 pid 对不上」的释放，所以只报数量，不解释因果。
- 配对只认「同一 holder pid 且在 3600s 内」的 lock→unlock，跨进程号复用的一律不配
  （不做 FIFO，FIFO 在 pid 复用下会把几小时的空档算成持锁，max 虚高到 12 小时）。

只读：不碰 ops/.git_write.lock，不写 journal。rc 恒 0，由调用方自己判阈值。
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_HISTORY = ROOT / "ops" / ".git_write.lock.history.json"
PAIR_CAP_SECONDS = 3600.0   # 超过一小时的 lock→unlock 不配对（多为泄漏后 pid 复用）

_PID_RE = re.compile(r"pid (\d+)")


def load_thresholds() -> tuple[int, int, str]:
    """取生产阈值，读不到就退回 300/600 并显式标注，绝不静默用别的数。"""
    try:
        spec = importlib.util.spec_from_file_location("gl_thresholds", ROOT / "ops" / "gitlock.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return int(mod.WARN_AT), int(mod.STALE), "ops/gitlock.py"
    except Exception:
        return 300, 600, "fallback"


def _pid_of(detail: str) -> int | None:
    m = _PID_RE.search(detail or "")
    return int(m.group(1)) if m else None


def _ts(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(str(text)[:19])


def percentile(values: list[float], frac: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * frac
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    if lo == hi:                     # 单样本时 k=0，不特判会算出 0.0（第一版就踩了）
        return xs[lo]
    return xs[lo] * (hi - k) + xs[hi] * (k - lo)


def hold_durations(journal: Path, cap: float = PAIR_CAP_SECONDS) -> dict:
    """lock/unlock 按 holder pid 配对，算每次真实持锁秒数。"""
    pending: dict[int, list[dt.datetime]] = {}
    holds: list[float] = []
    unlock_without_lock = 0
    over_cap = 0
    bad_lines = 0
    if not journal.exists():
        return {"pairs": 0, "holds": [], "leaked": 0, "over_cap": 0,
                "unlock_without_lock": 0, "bad_lines": 0}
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
            action = row.get("action")
            pid = _pid_of(row.get("detail", ""))
            if pid is None:
                continue
            t = _ts(row.get("ts", ""))
            if action == "gitlock":
                pending.setdefault(pid, []).append(t)
            elif action == "gitunlock":
                candidates = [x for x in pending.get(pid, []) if x < t and (t - x).total_seconds() <= cap]
                if candidates:
                    start = max(candidates)      # 最近的一次拿到，避免把陈年泄漏算进来
                    pending[pid].remove(start)
                    holds.append((t - start).total_seconds())
                    continue
                older = [x for x in pending.get(pid, []) if x < t]
                if older:                        # 超过上限的同 pid 释放：不配时长，也不留成泄漏
                    pending[pid].remove(max(older))
                    over_cap += 1
                else:
                    unlock_without_lock += 1
    leaked = sum(len(v) for v in pending.values())
    return {"pairs": len(holds), "holds": holds, "leaked": leaked, "over_cap": over_cap,
            "unlock_without_lock": unlock_without_lock, "bad_lines": bad_lines}


def wait_history(path: Path) -> dict:
    """acquire 侧历史：每次拿锁实际等了多久、有没有超时放弃。"""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rows = []
    waits = [float(r.get("wait", 0.0)) for r in rows if isinstance(r, dict)]
    oks = [bool(r.get("ok")) for r in rows if isinstance(r, dict)]
    return {"samples": len(waits), "waits": waits,
            "ok": sum(1 for x in oks if x), "failed": sum(1 for x in oks if not x)}


_WAIT_RE = re.compile(r"等锁 (\d+)s")


def wait_events(journal: Path) -> dict:
    """journal 里的 gitlock_wait：等满上限让位 / 到 120s 被提示，这些不受环形缓冲轮换影响。"""
    events, yields_at_cap, hints_120, max_wait = 0, [], 0, 0
    if not journal.exists():
        return {"events": 0, "yield_at_cap": 0, "hint_120": 0, "max_wait": 0, "cap": []}
    with journal.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("action") != "gitlock_wait":
                continue
            detail = str(row.get("detail", ""))
            m = _WAIT_RE.search(detail)
            if not m:
                continue
            seconds = int(m.group(1))
            events += 1
            max_wait = max(max_wait, seconds)
            if "建议让位" in detail:
                hints_120 += 1
            elif "让位" in detail:              # 等满上限后放弃（--wait 600 / 120）
                yields_at_cap.append(seconds)
    return {"events": events, "yield_at_cap": len(yields_at_cap),
            "hint_120": hints_120, "max_wait": max_wait,
            "cap": sorted({s for s in yields_at_cap})}


def summarize(journal: Path, history: Path) -> dict:
    warn_at, stale, source = load_thresholds()
    hold = hold_durations(journal)
    wait = wait_history(history)
    events = wait_events(journal)
    hs, ws = hold["holds"], wait["waits"]
    return {
        "thresholds": {"warn_at": warn_at, "stale": stale, "source": source},
        "hold": {
            "pairs": hold["pairs"],
            "p50": round(percentile(hs, 0.50), 1),
            "p95": round(percentile(hs, 0.95), 1),
            "p99": round(percentile(hs, 0.99), 1),
            "max": round(max(hs), 1) if hs else 0.0,
            "over_60": sum(1 for h in hs if h > 60),
            "over_120": sum(1 for h in hs if h > 120),
            "over_warn_at": sum(1 for h in hs if h > warn_at),
            "at_or_over_stale": sum(1 for h in hs if h >= stale),
            "leaked": hold["leaked"],
            "over_cap": hold["over_cap"],
            "unlock_without_lock": hold["unlock_without_lock"],
            "bad_lines": hold["bad_lines"],
        },
        "wait": {
            "samples": wait["samples"],
            "p50": round(percentile(ws, 0.50), 1),
            "p95": round(percentile(ws, 0.95), 1),
            "max": round(max(ws), 1) if ws else 0.0,
            "ok": wait["ok"],
            "failed": wait["failed"],
            "at_or_over_stale": sum(1 for w in ws if w >= stale),
        },
        "wait_events": events,
    }


def render(stat: dict) -> str:
    th, h, w = stat["thresholds"], stat["hold"], stat["wait"]
    ev = stat["wait_events"]
    lines = [
        f"阈值 WARN_AT={th['warn_at']}s STALE={th['stale']}s（{th['source']}）",
        f"持锁时长（journal 配对 {h['pairs']} 次）：P50 {h['p50']}s / P95 {h['p95']}s / P99 {h['p99']}s / 最大 {h['max']}s",
        f"  >60s {h['over_60']} 次，>120s {h['over_120']} 次，>WARN_AT {h['over_warn_at']} 次，>=STALE {h['at_or_over_stale']} 次",
        f"  配对不上：泄漏 lock {h['leaked']} 条，超 1h 才释放 {h['over_cap']} 条，孤立 unlock {h['unlock_without_lock']} 条（被杀 tick 不补 unlock，数量只作参考）",
        f"等锁时长（history {w['samples']} 次）：P50 {w['p50']}s / P95 {w['p95']}s / 最大 {w['max']}s，超时放弃 {w['failed']} 次，>=STALE {w['at_or_over_stale']} 次",
        f"等锁事件（journal {ev['events']} 条）：等满上限让位 {ev['yield_at_cap']} 次（上限 {ev['cap']}s），120s 被提示 {ev['hint_120']} 次，最长 {ev['max_wait']}s",
    ]
    if w["p95"] >= max(30.0, th["warn_at"] / 2):
        lines.append("判读：生产等锁 P95 已到 STALE 线的量级——压测的 1s 持锁口径不适用于结论，"
                     "真实代价是排队，不是撞锁。方向是提示 + 让位（--wait 120 后 YIELD），不是收 STALE。")
    else:
        lines.append("判读：生产等锁 P95 仍明显低于 STALE，无收紧 STALE 的证据。")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--journal", type=Path, default=DEFAULT_JOURNAL)
    ap.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    ap.add_argument("--json", action="store_true", help="输出 JSON（供看板/测试读）")
    args = ap.parse_args()
    stat = summarize(args.journal, args.history)
    print(json.dumps(stat, ensure_ascii=False, indent=1) if args.json else render(stat))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
