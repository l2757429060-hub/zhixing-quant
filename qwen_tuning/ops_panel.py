r"""作业看板数据：现在谁在干活、队列走到哪、派工器还活着吗。

只读——不写队列、不启停进程、不改任何配置。
数据源全部在仓库内：ops/queue.json、ops/.dispatcher_state.json、ops/.dispatcher.lock，
再补一次 wmic 快照看真实进程。

用法：
    .\.venv\Scripts\python.exe -m qwen_tuning.ops_panel
    .\.venv\Scripts\python.exe -m qwen_tuning.ops_panel --json
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = PROJECT_ROOT / "ops" / "queue.json"
DISPATCH_STATE = PROJECT_ROOT / "ops" / ".dispatcher_state.json"
DISPATCH_LOCK = PROJECT_ROOT / "ops" / ".dispatcher.lock"
DISPATCH_OFF = PROJECT_ROOT / "ops" / ".dispatcher_off"

MIN_INTERVAL_S = 600     # 与 ops/dispatcher.py 的默认节流保持一致
MAX_PER_DAY = 0          # 0=自适应：派工器每轮把当日预算写进 state["budget_today"]
BASE_PER_DAY = 24
CEILING_PER_DAY = 48
CRON_MINUTES: tuple[int, ...] = ()  # 两条巡检 cron 已于 2026-12-06 删除；要恢复填 (25, 55)
HEARTBEAT_STALE_S = 180  # 派工器每 60s 写一次心跳，超过 3 拍算掉线
LAUNCH_TIMEOUT_S = 3600  # dispatcher --timeout：唤起 tick 后阻塞等它返回，最多一小时
RECENT_LIMIT = 8


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:  # noqa: BLE001
        return None


def age_s(stamp: Any, now: datetime) -> float | None:
    dt = parse_dt(stamp)
    if dt is None:
        return None
    return round((now - dt).total_seconds(), 1)


def parse_wmic_datetime(raw: str | None) -> datetime | None:
    """`20261206182403.123456+480` → 本地 naive datetime（基准是 UTC，尾部是偏移分钟）。"""
    if not raw:
        return None
    text = str(raw).strip()
    try:
        base = datetime.strptime(text[:14], "%Y%m%d%H%M%S")
    except Exception:  # noqa: BLE001
        return None
    offset_min = 0
    tail = text[14:]
    if "." in tail:
        tail = tail.split(".", 1)[1]
    if len(tail) >= 4 and tail[0] in "+-":
        try:
            offset_min = (-1 if tail[0] == "-" else 1) * int(tail[1:])
        except ValueError:
            offset_min = 0
    return base + timedelta(minutes=offset_min)


def parse_wmic_csv(raw: str) -> list[dict[str, Any]]:
    """解析 `wmic process ... /format:csv`；按表头取列，不依赖列序。"""
    rows = [ln for ln in str(raw).splitlines() if ln.strip()]
    if len(rows) < 2:
        return []
    header = [h.strip().lower() for h in next(csv.reader([rows[0]]))]
    if "commandline" not in header:
        return []
    out: list[dict[str, Any]] = []
    for line in rows[1:]:
        try:
            cells = next(csv.reader([line]))
        except Exception:  # noqa: BLE001
            continue
        if len(cells) != len(header):
            continue
        row = dict(zip(header, cells))
        pid = str(row.get("processid") or "").strip()
        out.append({
            "name": row.get("name") or "",
            "pid": int(pid) if pid.isdigit() else 0,
            "created": parse_wmic_datetime(row.get("creationdate")),
            "cmdline": row.get("commandline") or "",
        })
    return out


def _decode(raw: bytes) -> str:
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def list_sessions(repo: Path | str = PROJECT_ROOT, timeout: float = 6.0) -> dict[str, Any]:
    """挑出命令行里带 `-C <repo>` 的 doubao CLI 进程——一个就是一路正在干活的会话。"""
    repo_key = str(repo).replace("/", "\\").rstrip("\\").lower()
    try:
        proc = subprocess.run(
            ["wmic", "process", "where", "name='doubao.exe'", "get",
             "ProcessId,CreationDate,CommandLine", "/format:csv"],
            capture_output=True, timeout=timeout, check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "sessions": []}

    sessions: list[dict[str, Any]] = []
    for row in parse_wmic_csv(_decode(proc.stdout or b"")):
        cmd = row["cmdline"].lower()
        if "-c" not in cmd or repo_key not in cmd:
            continue
        sessions.append({
            "pid": row["pid"],
            "created_at": row["created"].isoformat(timespec="seconds") if row["created"] else None,
            "role": "派工器 tick" if "dispatcher.py" in cmd else "会话",
            "cmd": row["cmdline"][:140],
        })
    sessions.sort(key=lambda s: s["created_at"] or "")
    return {"ok": True, "error": None, "sessions": sessions}


def next_cron_gap(now: datetime) -> int | None:
    """距下一个 cron 窗口还有多少秒；没配 cron 时返回 None。"""
    if not CRON_MINUTES:
        return None
    best: float | None = None
    for shift in (0, 1):
        for minute in CRON_MINUTES:
            cand = (now + timedelta(hours=shift)).replace(minute=minute, second=0, microsecond=0)
            delta = (cand - now).total_seconds()
            if delta > 0 and (best is None or delta < best):
                best = delta
    return int(best) if best is not None else None


def queue_snapshot(path: Path = QUEUE_PATH, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now()
    items = (_read_json(path) or {}).get("items") or []
    counts: dict[str, int] = {}
    today = now.date().isoformat()
    today_done = today_failed = 0
    live: dict[str, Any] | None = None
    recent: list[dict[str, Any]] = []

    for item in items:
        status = str(item.get("status") or "pending")
        counts[status] = counts.get(status, 0) + 1
        closed = str(item.get("closed_at") or "")
        if closed.startswith(today):
            if status == "failed":
                today_failed += 1
            elif status == "done":
                today_done += 1
        if status == "in_progress" and live is None:
            live = {
                "id": item.get("id"),
                "title": item.get("title"),
                "claimed_by": item.get("claimed_by") or "—",
                "claimed_at": item.get("claimed_at"),
                "elapsed_s": age_s(item.get("claimed_at"), now),
                "accept": (item.get("accept") or [])[:2],
            }
        if status in {"done", "failed"} and closed:
            started = parse_dt(item.get("claimed_at"))
            ended = parse_dt(closed)
            recent.append({
                "id": item.get("id"),
                "title": item.get("title") or "",
                "status": status,
                "closed_at": closed,
                "duration_s": round((ended - started).total_seconds(), 1) if started and ended else None,
            })

    recent.sort(key=lambda r: r["closed_at"], reverse=True)
    deferred = sum(
        1 for it in items
        if str(it.get("status")) == "pending" and str(it.get("defer_until") or "") > now.isoformat(timespec="seconds")
    )
    return {
        "counts": counts,
        "pending": counts.get("pending", 0),
        "deferred": deferred,
        "today": {"done": today_done, "failed": today_failed},
        "in_progress": live,
        "recent": recent[:RECENT_LIMIT],
    }


def dispatcher_snapshot(
    state_path: Path = DISPATCH_STATE,
    lock_path: Path = DISPATCH_LOCK,
    off_path: Path = DISPATCH_OFF,
    now: datetime | None = None,
) -> dict[str, Any]:
    now = now or datetime.now()
    state = _read_json(state_path) or {}
    pid = 0
    try:
        pid = int(lock_path.read_text(encoding="utf-8").strip() or 0)
    except Exception:  # noqa: BLE001
        pid = 0

    beat: float | None = None
    try:
        beat = round(now.timestamp() - lock_path.stat().st_mtime, 1)
    except Exception:  # noqa: BLE001
        beat = None

    today = now.date().isoformat()
    launches_today = int((state.get("launches") or {}).get(today, 0))
    last_launch = parse_dt(state.get("last_launch_at"))
    next_allowed: int | None = None
    if last_launch:
        next_allowed = int(max(0, MIN_INTERVAL_S - (now - last_launch).total_seconds()))

    # 三态：idle=在轮询；working=正阻塞等它唤起的 tick 返回（心跳会停，属正常）；
    # offline=既没心跳也不在等 tick。
    launched_for = age_s(state.get("last_launch_at"), now)
    if beat is not None and beat <= HEARTBEAT_STALE_S:
        state_name = "idle"
    elif (state.get("last_action") == "launching" and launched_for is not None
          and launched_for <= LAUNCH_TIMEOUT_S):
        state_name = "working"
    else:
        state_name = "offline"

    return {
        "alive": state_name != "offline",
        "state": state_name,
        "waiting_for_s": launched_for if state_name == "working" else None,
        "pid": pid,
        "heartbeat_age_s": beat,
        "switch_off": off_path.exists(),
        "last_action": state.get("last_action"),
        "last_reason": state.get("last_reason"),
        "last_check_at": state.get("last_check_at"),
        "last_launch_at": state.get("last_launch_at"),
        "last_launch_rc": state.get("last_launch_rc"),
        "launches_today": launches_today,
        "max_per_day": int(state.get("budget_today") or MAX_PER_DAY or BASE_PER_DAY),
        "adaptive_budget": MAX_PER_DAY == 0,
        "min_interval_s": MIN_INTERVAL_S,
        "next_allowed_in_s": next_allowed,
        "revive": state.get("revive") or {},
    }


def build(repo: Path | str = PROJECT_ROOT, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now()
    sessions = list_sessions(repo)
    queue = queue_snapshot(now=now)
    disp = dispatcher_snapshot(now=now)
    for ses in sessions["sessions"]:
        ses["age_s"] = age_s(ses.get("created_at"), now)
    return {
        "asof": now.isoformat(timespec="seconds"),
        "workers": {
            "count": len(sessions["sessions"]),
            "sessions": sessions["sessions"],
            "probe_ok": sessions["ok"],
            "probe_error": sessions["error"],
            "slots": 1,
        },
        "queue": queue,
        "dispatcher": disp,
        "next": {
            "cron_in_s": next_cron_gap(now),
            "dispatcher_in_s": disp.get("next_allowed_in_s"),
        },
    }


def render(data: dict[str, Any]) -> str:
    q = data["queue"]
    w = data["workers"]
    d = data["dispatcher"]
    c = q["counts"]
    lines = [f"作业看板 · {data['asof']}  " + "─" * 40]
    lines.append(f"活跃会话 {w['count']} 路（队列槽位 {w['slots']}）")
    for ses in w["sessions"]:
        lines.append(f"  · pid {ses['pid']} {ses['role']} 已跑 {ses.get('age_s')}s")
    if not w["probe_ok"]:
        lines.append(f"  ! 进程探针失败：{w['probe_error']}")
    if q["in_progress"]:
        it = q["in_progress"]
        lines.append(f"在跑 {it['id']}（{it['elapsed_s']}s）：{it['title']}")
    else:
        lines.append("在跑：无（空转）")
    lines.append(f"队列 完成 {c.get('done', 0)} / 待办 {q['pending']}（延期 {q['deferred']}）/ 失败 {c.get('failed', 0)}")
    lines.append(f"今日 完成 {q['today']['done']} / 失败 {q['today']['failed']}")
    budget_tag = "（自适应 24→48）" if d.get("adaptive_budget") else ""
    lines.append(f"派工器 {'活着' if d['alive'] else '离线'}（{d['state']}）pid={d['pid']}"
                 f" 心跳 {d['heartbeat_age_s']}s 今日唤起 {d['launches_today']}/{d['max_per_day']}{budget_tag}")
    cron_in = data["next"].get("cron_in_s")
    lines.append(f"下次 cron 窗口 {cron_in}s 后" if cron_in is not None else "无 cron（纯派工器驱动）")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="作业看板数据")
    ap.add_argument("--json", action="store_true", help="输出原始 JSON")
    args = ap.parse_args()
    data = build()
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else render(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
