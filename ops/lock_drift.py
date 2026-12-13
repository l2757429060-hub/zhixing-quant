"""ops/lock_drift.py — 锁归属漂移巡检：残留锁的 owner 与 journal 最近一次 gitlock/gitunlock 对不对得上。

为什么需要（2026-12-07 实测过两类事故的面子）：
    `ops/.git_write.lock` 是文本记录 `<pid> [epoch] <iso> [owner]`，journal 里同时有
    `gitlock` / `gitunlock` / `gitlock_reclaim` 三条归属事件。两边都写才算「谁拿的、谁放的」可复盘；
    只要有一边漏写/写失败（`_jlog` 是 best-effort，异常直接吞掉），事后就只剩一个说不清的锁：
      - 锁在、journal 最近一次却是 gitunlock/gitlock_reclaim → 要么残留锁，要么漏记了一次 acquire；
      - 锁在、owner 是 q-508、journal 最近一次 gitlock 却是 q-509 → 归属对不上，谁都不敢放（
        13:03 就出现过「锁属 q-487、请求者 q-474 代放被拒」的 warn，那还是两边都记上的情况）；
      - 锁不在、journal 却说有人刚拿到 → 审计链断一环，谁都以为别人在提交。
    这些都不阻塞当下（锁本身可能早就没了），但把「并发事故能不能复盘」直接打穿。

判定口径（只看最近一次归属事件，不做历史考古）：
    held  + last=gitlock        + owner 一致        → OK
    held  + last=gitlock        + owner 不一致      → RED  owner_mismatch
    held  + last=gitlock        + 锁无 owner        → RED  lock_owner_missing
    held  + last=gitlock        + journal 无署名    → WARN journal_owner_unlogged
    held  + last=gitunlock/reclaim                  → RED  residual_after_release
    held  + 窗口内没有任何归属事件                   → WARN no_journal_evidence
    free  + last=gitlock                            → WARN journal_dangling
    free  + last=gitunlock/reclaim / 无事件          → OK
    另：owner 一致但 holder pid 与 journal 记的 pid 不同 → WARN pid_mismatch（多半漏记了一次 acquire）

只读：不删锁、不写 journal（`--log` 才写一条 RED 事件），绝不改 `ops/.git_write.lock`。
真实巡检由 `python ops/handoff.py brief` 每轮开工时调用 `inspect()` 顺带跑（简报里多一行「写锁」），
也可以单独 `python ops/lock_drift.py [--json]`。退出码：0 OK｜1 WARN｜2 RED。

测试注入口：直接给 `lock_path=` / `journal_path=`（或 CLI `--lock/--journal`），不碰生产文件。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
OPS = Path(__file__).resolve().parent

MAX_BYTES = 1_500_000        # journal 只读尾部：10 万行也不为了查一条锁事件读全文件
SKEW = 120                   # 锁记录的 at 与 acquire journal 的 ts 允许相差多少秒（正常同秒写入）
DANGLING_MIN_AGE = 30        # 未配对的 acquire 至少这么老才判「release 漏记」，避开正常的秒级持有
DANGLING_MAX_AGE = 900       # 更老的不再报：可能只是 journal 尾部截断，报出来是噪声
OWNERSHIP_ACTIONS = ("gitlock", "gitunlock", "gitlock_reclaim")
UNKNOWN_OWNERS = {"", "manual", "none", "patrol", "dispatcher", "tick", "?"}
LOCK_DETAIL_PID = re.compile(r"holder pid (\d+)")
RED, WARN = "red", "warn"


def lock_path() -> Path:
    """真实锁路径（与 gitlock 同一个环境变量注入点，压测/单测不会碰生产锁）。"""
    raw = (os.environ.get("ASTOCK_GITLOCK_PATH") or "").strip()
    return Path(raw) if raw else OPS / ".git_write.lock"


def journal_path() -> Path:
    raw = (os.environ.get("ASTOCK_JOURNAL_PATH") or "").strip()
    return Path(raw) if raw else ROOT / "data" / "logs" / "journal.jsonl"


def parse_lock(path: Path | None = None) -> dict | None:
    """解析锁文件；不存在/空文件返回 None。

    兼容 `<pid> <epoch> <iso> [owner]` 与旧的两/三字段格式；utf-8-sig 吃掉 PowerShell 的 BOM
    （BOM 会让首字段变成 ``\\ufeff424242``，pid 解析失败——gitlock 那边已经踩过一次）。
    """
    path = path or lock_path()
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    except OSError:
        return None
    parts = text.split()
    if not parts:
        return None
    pid = int(parts[0]) if parts[0].isdigit() else -1
    epoch: float | None = None
    rest: list[str] = []
    if len(parts) >= 2:
        try:
            epoch = float(parts[1])
            rest = parts[2:]
        except ValueError:
            rest = parts[1:]
    at = rest[0] if rest else ""
    owner = rest[1] if len(rest) > 1 else ""
    return {"path": str(path), "pid": pid, "epoch": epoch, "at": at, "owner": owner, "raw": text}


def _age_seconds(at: str, now: datetime) -> float | None:
    try:
        return round((now - datetime.fromisoformat(at)).total_seconds(), 1)
    except (TypeError, ValueError):
        return None


def _tail_lines(path: Path, max_bytes: int) -> tuple[list[str], bool]:
    """读文件尾部 max_bytes 的整行。返回 (lines, truncated)；文件不存在返回 ([], False)。"""
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            truncated = size > max_bytes
            if truncated:
                fh.seek(size - max_bytes)
            chunk = fh.read()
    except OSError:
        return [], False
    lines = chunk.decode("utf-8", errors="replace").splitlines()
    if truncated and lines:
        lines = lines[1:]      # 第一行多半被切断，丢掉，宁可少一条也不解析半截 JSON
    return lines, truncated


def _is_lock_target(ev: dict) -> bool:
    raw = str(ev.get("target") or ev.get("path") or "").replace("\\", "/")
    return "git_write.lock" in raw


def journal_evidence(path: Path | None = None, max_bytes: int = MAX_BYTES) -> dict:
    """journal 尾部里与本锁相关的「归属事件」（gitlock/gitunlock/gitlock_reclaim）。

    `coverage_from/to` 是这次实际扫到的时间范围：锁记录的 at 比 coverage_from 还早时，
    说明证据已经掉出尾部窗口，只能判「未知」而不是「没有记录」。
    """
    path = path or journal_path()
    lines, truncated = _tail_lines(path, max_bytes)
    items: list[dict] = []
    parsed_ts: list[datetime] = []
    bad = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if not isinstance(ev, dict):
            bad += 1
            continue
        ts = _parse_ts(ev.get("ts"))
        if ts is not None:
            parsed_ts.append(ts)
        if str(ev.get("action") or "") not in OWNERSHIP_ACTIONS:
            continue
        if not _is_lock_target(ev):
            continue
        items.append({k: ev.get(k) for k in ("ts", "action", "actor", "task", "target", "detail")})
    return {
        "path": str(path),
        "exists": path.exists(),
        "scanned": len(lines),
        "truncated": truncated,
        "unparsable": bad,
        "events": len(items),
        "last": items[-1] if items else None,
        "coverage_from": min(parsed_ts).isoformat(timespec="seconds") if parsed_ts else None,
        "coverage_to": max(parsed_ts).isoformat(timespec="seconds") if parsed_ts else None,
        "items": items,
    }


def owner_of(ev: dict | None) -> str:
    """事件里的归属：`tick:q-508` → `q-508`；`manual`/空 → 空串（视为未署名）。"""
    if not ev:
        return ""
    actor = str(ev.get("actor") or "").strip()
    if actor.startswith("tick:"):
        actor = actor[5:]
    if actor.lower() in UNKNOWN_OWNERS:
        actor = ""
    if actor:
        return actor
    task = str(ev.get("task") or "").strip()
    return "" if task.lower() in UNKNOWN_OWNERS else task


def _parse_ts(value: object) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def _journal_pid(ev: dict | None) -> int | None:
    match = LOCK_DETAIL_PID.search(str((ev or {}).get("detail") or ""))
    return int(match.group(1)) if match else None


def _mentions_pid(ev: dict, pid: int) -> bool:
    """release/reclaim 的 detail 里带着被放的锁 pid（`代放者 pid 7016 → 38880` / `强制回收写锁（pid 7016`）。"""
    return pid > 0 and f"pid {pid}" in str(ev.get("detail") or "")


def inspect(lock: Path | None = None, journal: Path | None = None,
            max_bytes: int = MAX_BYTES, now: datetime | None = None,
            skew: int = SKEW) -> dict:
    """对比「锁文件现状」与「journal 里的归属证据」，返回结构化报告。

    归属证据按「同一进程 + 同一时刻」对齐（acquire 的 journal detail 带 holder pid，
    锁记录里也有 pid），而不是简单取「最后一条事件」：12:10 之后 journal 里混进过
    压测产生的成批 gitlock（actor=tick、pid 各不同），按最后一条比对会误报归属漂移。
    """
    now = now or datetime.now()
    rec = parse_lock(lock)
    ev = journal_evidence(journal, max_bytes)
    items = ev["items"]
    findings: list[dict] = []

    def add(code: str, severity: str, message: str) -> None:
        findings.append({"code": code, "severity": severity, "message": message})

    def gap(a: datetime | None, b: datetime | None) -> float | None:
        return abs((a - b).total_seconds()) if (a and b) else None

    held = bool(rec and rec.get("pid", -1) > 0)
    coverage_from = _parse_ts(ev.get("coverage_from"))
    lock_view: dict = {"held": False, "path": str(lock or lock_path())}

    if held:
        pid = rec["pid"]
        owner = (rec.get("owner") or "").strip()
        if owner.lower() in UNKNOWN_OWNERS:
            owner = ""
        at = _parse_ts(rec.get("at"))
        age = _age_seconds(rec.get("at") or "", now)
        lock_view = {"held": True, "path": rec["path"], "pid": pid, "owner": owner,
                     "at": rec.get("at"), "age": age}
        who = f"pid {pid} owner {owner or '未署名'}，持 {('%.0fs' % age) if age is not None else '?'}"

        # 1) 这把锁自己写下之后，journal 里有没有它的释放/回收？
        released = None
        for e in items:
            if str(e.get("action")) not in ("gitunlock", "gitlock_reclaim"):
                continue
            ets = _parse_ts(e.get("ts"))
            if not at or not ets or ets <= at:
                continue
            if _mentions_pid(e, pid) or (owner and f"owner {owner}" in str(e.get("detail") or "")):
                released = e
                break
        if released is not None:
            add("residual_after_release", RED,
                f"journal 在锁记录之后记录了 {released.get('action')} @{released.get('ts')}"
                f"（{str(released.get('detail') or '')[:70]}），锁文件却还在（{who}）——"
                f"要么是残留锁，要么那次 acquire 没记 journal")

        # 2) 这次持有本身有没有 acquire 证据（同 pid + 相近时刻）
        acq = None
        for e in items:
            if str(e.get("action")) != "gitlock":
                continue
            delta = gap(_parse_ts(e.get("ts")), at)
            if delta is not None and delta <= skew and _journal_pid(e) == pid:
                if acq is None or gap(_parse_ts(e.get("ts")), at) < gap(_parse_ts(acq.get("ts")), at):
                    acq = e
        if acq is not None:
            jowner = owner_of(acq)
            stamp = f"gitlock @{acq.get('ts')} by {jowner or '未署名'}"
            if owner and jowner and owner != jowner:
                add("owner_mismatch", RED,
                    f"锁记录 owner={owner}，journal 同一进程（pid {pid}）的 acquire 归属是 {jowner}"
                    f"（{stamp}）——归属对不上，谁都判不出该不该放")
            elif owner and not jowner:
                add("journal_owner_unlogged", WARN,
                    f"锁记录 owner={owner}，但 journal 的 acquire 未署名（{stamp}）——事后无法自证是同一路拿的")
            elif not owner and jowner:
                add("lock_owner_missing", RED,
                    f"锁记录没有 owner 列，journal 同一进程（pid {pid}）的 acquire 却写着 {jowner}"
                    f"（{stamp}）——残留锁无法归属")
        else:
            same_owner = None
            if owner:
                for e in items:
                    delta = gap(_parse_ts(e.get("ts")), at)
                    if (str(e.get("action")) == "gitlock" and delta is not None and delta <= skew
                            and owner_of(e) == owner):
                        same_owner = e
                        break
            if same_owner is not None:
                add("pid_mismatch", WARN,
                    f"锁记录 pid={pid}，journal 同一时刻附近有 {owner} 的 acquire 但 holder pid="
                    f"{_journal_pid(same_owner) or '?'}（@{same_owner.get('ts')}）——"
                    f"owner 一致、进程不同，多半漏记了一次 acquire")
            elif at is not None and coverage_from is not None and at < coverage_from:
                add("evidence_out_of_window", WARN,
                    f"锁记录 @{rec.get('at')} 早于 journal 尾部覆盖起点 {ev.get('coverage_from')}"
                    f"（{'已截断' if ev.get('truncated') else '窗口外'}）——无法核对归属，只能交给 STALE 超时")
            else:
                tail = "（journal 尾部被截断，证据不全）" if ev.get("truncated") else ""
                add("no_journal_evidence", WARN,
                    f"锁由 {who} 持有，但最近 {ev['scanned']} 行 journal 没有同 pid 的 acquire 记录{tail}")
    else:
        # 3) 锁不在：找「拿过但没配对释放」的最近 acquire（30s~900s 内），说明 release 漏记
        for e in reversed(items):
            if str(e.get("action")) != "gitlock":
                continue
            ets = _parse_ts(e.get("ts"))
            if ets is None:
                continue
            age = (now - ets).total_seconds()
            if age < DANGLING_MIN_AGE or age > DANGLING_MAX_AGE:
                continue
            pid = _journal_pid(e)
            if pid is None:
                continue
            paired = any(_mentions_pid(u, pid) and (_parse_ts(u.get("ts") or "") or ets) >= ets
                         and str(u.get("action")) in ("gitunlock", "gitlock_reclaim") for u in items)
            if not paired:
                add("journal_dangling", WARN,
                    f"journal 说 {owner_of(e) or '未署名'} 在 {e.get('ts')} 拿到锁（pid {pid}），"
                    f"{int(age)}s 内没有它的 gitunlock/gitlock_reclaim，锁文件也不存在——"
                    f"release 那半边 journal 可能漏写，审计链断了一环（不阻塞别人）")
                break

    rc = 0
    if any(f["severity"] == RED for f in findings):
        rc = 2
    elif findings:
        rc = 1
    verdict = {0: "OK", 1: "WARN", 2: "RED"}[rc]
    meta = {k: v for k, v in ev.items() if k != "items"}
    return {"at": now.isoformat(timespec="seconds"), "rc": rc, "verdict": verdict,
            "lock": lock_view, "journal": meta, "findings": findings}


def render(rep: dict) -> str:
    lock = rep["lock"]
    ev = rep["journal"]
    lines = [f"LOCK_DRIFT {rep['at']}"]
    if lock.get("held"):
        age = lock.get("age")
        lines.append(f"  锁       持有：pid {lock.get('pid')} owner {lock.get('owner') or '未署名'}"
                     f" 持 {('%.0fs' % age) if age is not None else '?'}")
    else:
        lines.append(f"  锁       空闲（{Path(lock.get('path') or '').name or 'ops/.git_write.lock'} 不存在）")
    last = ev.get("last")
    if last:
        lines.append(f"  journal  最近 {last.get('action')} @{str(last.get('ts') or '')[11:19]}"
                     f" by {owner_of(last) or '未署名'}｜扫 {ev.get('scanned')} 行"
                     f"{'（已截断）' if ev.get('truncated') else ''}")
    else:
        lines.append(f"  journal  最近 {ev.get('scanned')} 行无本锁归属事件"
                     f"{'（已截断）' if ev.get('truncated') else ''}")
    for f in rep["findings"]:
        mark = "✗" if f["severity"] == RED else "⚠"
        lines.append(f"  {mark} {f['message']}")
    lines.append(f"  结论     {rep['verdict']}"
                 + (" 归属一致" if rep["rc"] == 0 else ""))
    return "\n".join(lines)


def summary_line(rep: dict) -> str:
    """一行摘要（给 handoff brief / 看板用）：锁现状｜journal 最近归属｜结论。"""
    lock = rep["lock"]
    ev = rep["journal"]
    last = ev.get("last")
    if lock.get("held"):
        age = lock.get("age")
        head = (f"持有 pid {lock.get('pid')} owner {lock.get('owner') or '未署名'}"
                f" 持 {('%.0fs' % age) if age is not None else '?'}")
    else:
        head = "空闲"
    tail = (f"journal 最近 {last.get('action')} @{str(last.get('ts') or '')[11:19]}"
            f" by {owner_of(last) or '未署名'}") if last else "journal 无归属事件"
    line = f"{head}｜{tail}｜{rep['verdict']}"
    reds = [f["message"] for f in rep["findings"] if f["severity"] == RED]
    if reds:
        line += "｜" + reds[0][:90]
    return line


def _log_red(rep: dict) -> None:
    """RED 时补一条 journal 事件（巡检自己的留痕；测试用 ASTOCK_JOURNAL_PATH 隔离）。"""
    if rep["rc"] < 2:
        return
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_journal_from_lock_drift", OPS / "journal.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        detail = "；".join(f["message"] for f in rep["findings"] if f["severity"] == RED)[:400]
        mod.log("lock_drift_red", detail, "ops/.git_write.lock", actor_id="tick:lock_drift")
    except Exception:  # noqa: BLE001 —— 巡检的留痕失败不能反过来让巡检崩
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="锁归属漂移巡检：残留锁 owner vs journal 最近 gitlock/gitunlock")
    ap.add_argument("--lock", help="锁文件路径（默认 ops/.git_write.lock）")
    ap.add_argument("--journal", help="journal 路径（默认 data/logs/journal.jsonl）")
    ap.add_argument("--max-bytes", type=int, default=MAX_BYTES, help="journal 只读尾部字节数")
    ap.add_argument("--json", action="store_true", help="机器可读")
    ap.add_argument("--log", action="store_true", help="RED 时补一条 journal 留痕")
    args = ap.parse_args(argv)

    rep = inspect(Path(args.lock) if args.lock else None,
                  Path(args.journal) if args.journal else None,
                  args.max_bytes)
    if args.log:
        _log_red(rep)
    print(json.dumps(rep, ensure_ascii=False, indent=2) if args.json else render(rep))
    return rep["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
