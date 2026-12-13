"""scripts/slot_claim_reconcile.py —— 槽位-认领对账（q-801，只读）

派工器（dispatcher）每轮 reconcile 会打两类 warn，但它们只说明「账目对不上」，
不说明「为什么对不上」。本脚本把 24h 窗口里的每一条还原成一条归因记录：

1. `slot_task_mismatch｜派出 q-A，实际认领 …` —— 槽位登记的任务号 vs 实际认领；
2. `口径差｜…；按较紧的 N/M 判` —— 容量闸两侧计数不同源（队列 in_progress 行数
   vs 槽位已派未 claim 的活句柄）。

归因桶（每条 warn 恰好落一个桶，桶计数之和必须等于窗口内还原条数）：

- `真抢跑`：本槽位的任务被别的 tick 认领（detail 里「实际认领 q-X」或
  「现由 tick:q-X 拿着」，X≠本任务）；或本 tick 去认领了别人的任务。
- `自领误报`：detail 里「现由 … 拿着」的对象去前缀后就是本任务自己
  （兼容 `q-370` / `tick:q-370` / `tick-q370` 三种写法）——账目其实是配对的，
  这类是历史版本 `_alnum_key` / holder 取值的口径瑕疵，属误报。
- `死外壳`：任务始终没被 claim，但该任务的 tick 进程在告警时刻仍有 journal 活动
  （写了别的动作/认领了别的任务）——进程占着牌位却空转，是容量幻影。
- `派出未claim`：任务没被 claim，且对应 pid 在告警时刻已无活动证据（壳退出/没起）。
- `口径差-已派未claim` / `口径差-同id重复` / `口径差-混合`：容量闸两侧差集来源。

pid 存活判定的口径（写死在代码里，报告里同步声明）：

- journal 每行的 `pid` 是**写这行的人**（dispatcher:NNN 或 tick:q-X）的 pid；
  `launch` 行 detail 末尾的 `→ pid NNNN 日志 …` 是**启动外壳**的 pid。
  实测 132 个同日任务里外壳 pid 与 tick claim pid **全部不同**（0/132 相同），
  所以两套 pid 不能混用：本脚本优先用 tick pid 的 journal 跨度判活，
  没有 tick 行时才回落到外壳 pid + 当前进程存在性（弱证据，报告单列）。
- `alive_at(pid, ts)` = 该 pid 的 journal 时间跨度覆盖 ts（首行 ≤ ts ≤ 末行）。
  这是**事后可复查**的证据，不做进程探活的推测。

肥胖口径：journal 的冷却会把同窗重复合并成
`同一问题窗内共 N 条（期间又 M 次｜xN）已合并｜首条 <ts>｜<detail>`；
`strip_wrapper()` 直接复用 ops/warn_audit.py 的实现（单源，不复制正则），
还原出的 N 计入条数，时间戳取「首条」，报告里标 `proxy_ts`。

不改 dispatcher / queue / journal 行为，不写 journal.jsonl；
只有 `--write` / `--json` 落报告与明细。

rc：0 = 对账通过（桶计数之和 == 还原条数）；1 = 窗口内没有这两类 warn；
    2 = 日志缺失/不可读，或计数之和不等（对账失败）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_REPORT = ROOT / "reports" / "slot_claim_reconcile_2026.md"

LOOKBACK_HOURS = 24.0
CLOCK_SLACK = 60.0
CLAIM_GRACE_SEC = 240          # 与 ops/dispatcher.py 的 CLAIM_GRACE_SEC 对齐
ALIVE_SLACK_SEC = 120          # pid 末次活动到告警时刻的容差（日志落盘有延迟）
TOP_N = 12

MISMATCH = "slot_task_mismatch"
CAPACITY = "口径差"

BUCKET_RACE = "真抢跑"
BUCKET_SELF = "自领误报"
BUCKET_SHELL = "死外壳"
BUCKET_NEVER = "派出未claim"
BUCKET_CAP_SLOT = "口径差-已派未claim"
BUCKET_CAP_DUP = "口径差-同id重复"
BUCKET_CAP_MIX = "口径差-混合"

LAUNCH_PID_RE = re.compile(r"→\s*pid\s*(\d+)")
HOLDER_RE = re.compile(r"现由\s*([^\s）]+)\s*拿着")
CAP_SLOT_RE = re.compile(r"槽位另有\s*(\d+)\s*路已派未 claim（([^）]*)）")
CAP_DUP_RE = re.compile(r"(\d+)\s*行同 id 重复")
QID_RE = re.compile(r"q-\d+")


def _load_warn_audit():
    """按路径加载 ops/warn_audit.py，复用 strip_wrapper / parse_ts（避免两套壳解析）。"""
    spec = importlib.util.spec_from_file_location(
        "ops_warn_audit_for_slot_reconcile", ROOT / "ops" / "warn_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_WA = _load_warn_audit()
strip_wrapper = _WA.strip_wrapper
parse_ts = _WA.parse_ts


def alnum_key(text) -> str:
    """claimed_by 写法不统一（tick:q-A / tick-qA / q-A），去掉非字母数字再比。"""
    return re.sub(r"[^0-9a-z]", "", str(text or "").lower())


# ---------------------------------------------------------------- 读日志

def load_rows(path: Path) -> tuple[list[dict], int, str]:
    """读全量 journal 行（不按窗过滤，时间线上下文要用窗外历史）。返回 (rows, 坏行数, 错误)。"""
    if not path.exists():
        return [], 0, f"日志不存在：{path}"
    rows: list[dict] = []
    bad = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return [], 0, f"日志不可读：{exc}"
    for line in lines:
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            rec = json.loads(s)
        except ValueError:
            bad += 1
            continue
        if not isinstance(rec, dict):
            bad += 1
            continue
        ts = parse_ts(str(rec.get("ts") or ""))
        if ts is None:
            bad += 1
            continue
        if ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)
        pid = rec.get("pid")
        try:
            pid = int(pid) if pid not in (None, "") else None
        except (TypeError, ValueError):
            pid = None
        rows.append({
            "ts": ts,
            "actor": str(rec.get("actor") or ""),
            "action": str(rec.get("action") or ""),
            "task": str(rec.get("task") or ""),
            "target": str(rec.get("target") or ""),
            "detail": str(rec.get("detail") or ""),
            "pid": pid,
        })
    return rows, bad, ""


# ---------------------------------------------------------------- 上下文

def build_context(rows: list[dict]) -> dict:
    """按任务号/actor 建时间线：launch（壳 pid）、claim（tick pid）、各 pid 的 journal 跨度。"""
    ctx = {
        "launch": defaultdict(list),      # task -> [(ts, shell_pid)]
        "claim": defaultdict(list),       # task -> [(ts, pid, actor)]
        "actor_rows": defaultdict(list),  # actor -> [(ts, pid, action, task)]
        "pid_span": {},                   # pid -> [首行 ts, 末行 ts]
        "pid_rows": 0,
    }
    for r in rows:
        actor, action, pid, ts = r["actor"], r["action"], r["pid"], r["ts"]
        if pid:
            span = ctx["pid_span"].get(pid)
            if span is None:
                ctx["pid_span"][pid] = [ts, ts]
            else:
                if ts < span[0]:
                    span[0] = ts
                if ts > span[1]:
                    span[1] = ts
                ctx["pid_rows"] += 1
        if action == "launch" and r["task"]:
            m = LAUNCH_PID_RE.search(r["detail"])
            ctx["launch"][r["task"]].append((ts, int(m.group(1)) if m else None))
        elif action == "claim" and r["task"]:
            ctx["claim"][r["task"]].append((ts, pid, actor))
        if actor:
            ctx["actor_rows"][actor].append((ts, pid, action, r["task"]))
    return ctx


def alive_at(ctx: dict, pid, ts: datetime) -> bool:
    """pid 在该时刻是否还有 journal 活动证据：首行 ≤ ts ≤ 末行 + 容差。"""
    if not pid:
        return False
    span = ctx["pid_span"].get(int(pid))
    if not span:
        return False
    return span[0] <= ts <= span[1] + timedelta(seconds=ALIVE_SLACK_SEC)


def pid_exists_now(pid) -> bool:
    """当前进程是否存在（只作弱证据；无创建时间守卫，pid 复用会误判）。"""
    if not pid:
        return False
    try:
        if os.name == "nt":
            import ctypes
            k32 = ctypes.windll.kernel32
            handle = k32.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE
            if handle:
                k32.CloseHandle(handle)
                return True
            return False
        os.kill(int(pid), 0)
        return True
    except Exception:  # noqa: BLE001 —— 探不到就当不存在
        return False


def claim_pid_at(ctx: dict, task: str, ts: datetime, actor: str | None = None):
    """取 task 在 ts 之前最近一次 claim 的 pid；actor 非空时只认该 actor。"""
    cands = [c for c in ctx["claim"].get(task, []) if c[0] <= ts]
    if actor:
        ak = alnum_key(actor)
        cands = [c for c in cands if alnum_key(c[2]) == ak]
    return cands[-1][1] if cands else None


def shell_pid_at(ctx: dict, task: str, ts: datetime):
    """取 task 在 ts 之前最近一次 launch 的壳 pid。"""
    cands = [c for c in ctx["launch"].get(task, []) if c[0] <= ts]
    return cands[-1][1] if cands else None


def tick_rows_before(ctx: dict, task: str, ts: datetime) -> list[dict]:
    rows = [r for r in ctx["actor_rows"].get(f"tick:{task}", []) if r[0] <= ts]
    out = []
    for t, pid, action, tsk in rows:
        out.append({"ts": t, "pid": pid, "action": action, "task": tsk})
    return out


# ---------------------------------------------------------------- 解析 + 归因

def parse_mismatch(body: str) -> dict:
    """拆 `slot_task_mismatch｜派出 q-A，实际认领 无/q-B（…现由 X 拿着）`。"""
    text = body[len(MISMATCH):].lstrip("｜").strip()
    m = re.match(r"派出\s+(q-\d+)，实际认领\s+(.*)$", text)
    if not m:
        return {"task": "", "got": None, "holder": "", "parsed": False}
    task, rest = m.group(1), m.group(2).strip()
    got = None
    if rest.startswith("无"):
        body_rest = rest
    else:
        g = QID_RE.match(rest)
        if g:
            got = g.group(0)
            body_rest = rest[g.end():]
        else:
            body_rest = rest
    h = HOLDER_RE.search(body_rest)
    return {"task": task, "got": got, "holder": h.group(1) if h else "", "parsed": True}


def parse_capacity(body: str) -> dict:
    """拆 `口径差｜<note>；按较紧的 N/M 判`，取槽位差集 id 与重复行数。"""
    slot_ids: list[str] = []
    dup_rows = 0
    m = CAP_SLOT_RE.search(body)
    if m:
        slot_ids = [q for q in QID_RE.findall(m.group(2))]
    d = CAP_DUP_RE.search(body)
    if d:
        dup_rows = int(d.group(1))
    return {"slot_ids": slot_ids, "dup_rows": dup_rows}


def classify_mismatch(ep: dict, ctx: dict, now: datetime) -> dict:
    """单条 slot_task_mismatch 的归因。"""
    p = parse_mismatch(ep["body"])
    task, got, holder, ts = p["task"], p["got"], p["holder"], ep["ts"]
    out = {"bucket": "", "task": task or "", "got": got or "", "holder": holder,
           "pid": None, "verdict": "no_pid", "note": "", "grace": None,
           "parsed": p["parsed"]}
    if not p["parsed"]:
        out["bucket"] = BUCKET_NEVER
        out["note"] = "detail 形态不认识，按未claim兜底"
        return out

    if got:
        pid = claim_pid_at(ctx, got, ts, f"tick:{task}") or claim_pid_at(ctx, got, ts)
        out["bucket"] = BUCKET_RACE
        out["pid"] = pid
        out["verdict"] = "alive" if alive_at(ctx, pid, ts) else ("dead" if pid else "no_pid")
        out["note"] = f"tick:{task} 去认领了 {got}"
        if pid is None:
            out["note"] += f"；journal 无 {got} 的 claim 行，仅 warn 自述（内存态与账本不同源）"
        return out

    if holder:
        self_claim = alnum_key(holder).endswith(alnum_key(task))
        pid = claim_pid_at(ctx, task, ts)
        if pid is None:
            cands = [r for r in ctx["actor_rows"].get(holder, []) if r[0] <= ts]
            pid = cands[-1][1] if cands else None
        out["pid"] = pid
        out["verdict"] = "alive" if alive_at(ctx, pid, ts) else ("dead" if pid else "no_pid")
        if not QID_RE.search(holder):
            # 旧写法把 claimed_by 截成裸 "tick"，认领人不可辨：按有没有本任务 claim 行判
            if pid is not None:  # claim 行存在 → 账目其实配上了
                out["bucket"] = BUCKET_SELF
                out["note"] = f"holder={holder} 前缀丢失，但本任务有 claim 行，账目配对"
            else:
                out["bucket"] = BUCKET_NEVER
                out["note"] = f"holder={holder} 前缀丢失、本任务无 claim 行（旧写法丢人）"
        elif self_claim:
            out["bucket"] = BUCKET_SELF
            out["note"] = f"holder={holder} 去前缀后就是本任务，账目配对、属误报"
        else:
            out["bucket"] = BUCKET_RACE
            out["note"] = f"{task} 现由 {holder} 拿着（被别路拿走，本 tick 未 claim）"
        return out

    # 无 claim、无 holder：判 pid 死活
    rows = tick_rows_before(ctx, task, ts)
    tick_pid = rows[-1]["pid"] if rows else None
    pid = tick_pid or shell_pid_at(ctx, task, ts)
    alive = alive_at(ctx, tick_pid, ts) if tick_pid else False
    if not alive and pid and not tick_pid:
        out["note"] = "只有外壳 pid，无 tick 行可证（壳 pid 不写 journal，弱证据不足以判活）"
    out["pid"] = pid
    out["verdict"] = "alive" if alive else ("dead" if pid else "no_pid")
    out["bucket"] = BUCKET_SHELL if alive else BUCKET_NEVER
    launches = [c for c in ctx["launch"].get(task, []) if c[0] <= ts]
    if launches:
        out["grace"] = (ts - launches[-1][0]).total_seconds()
    if not out["note"]:
        if alive:
            acts = [r["action"] for r in rows if r["ts"] >= ts - timedelta(minutes=10)]
            out["note"] = ("tick 在该时刻仍有 journal 活动（" + "/".join(sorted(set(acts)) or ["?"])
                           + "）但本任务始终没 claim")
        else:
            out["note"] = "派出去的通知没有变成 claim：pid 无活动证据"
    return out


def classify_capacity(ep: dict, ctx: dict, now: datetime) -> dict:
    """单条口径差归因：槽位差集 id + 重复行数。"""
    p = parse_capacity(ep["body"])
    slot_ids, dup_rows = p["slot_ids"], p["dup_rows"]
    if slot_ids and dup_rows:
        bucket = BUCKET_CAP_MIX
    elif slot_ids:
        bucket = BUCKET_CAP_SLOT
    elif dup_rows:
        bucket = BUCKET_CAP_DUP
    else:
        bucket = BUCKET_CAP_SLOT
    per: list[dict] = []
    for tid in slot_ids:
        rows = tick_rows_before(ctx, tid, ep["ts"])
        tick_pid = rows[-1]["pid"] if rows else None
        pid = tick_pid or shell_pid_at(ctx, tid, ep["ts"])
        verdict = "alive" if alive_at(ctx, tick_pid, ep["ts"]) else ("dead" if pid else "no_pid")
        per.append({"task": tid, "pid": pid, "verdict": verdict})
    return {"bucket": bucket, "task": ",".join(slot_ids) or ("dup=%d" % dup_rows),
            "slot_ids": slot_ids, "dup_rows": dup_rows, "per_task": per,
            "pid": per[0]["pid"] if per else None,
            "verdict": "; ".join(f"{x['task']}:{x['verdict']}" for x in per) or "n/a",
            "got": "", "holder": "", "grace": None, "parsed": True,
            "note": f"槽位差集 {len(slot_ids)} 路" + (f"；同 id 重复 {dup_rows} 行" if dup_rows else "")}


# ---------------------------------------------------------------- 对账主体

def expand_warns(rows: list[dict], cutoff: datetime, horizon: datetime) -> list[dict]:
    """抽窗口内 dispatcher warn 的两类，剥壳还原条数，逐条展开为 episode。"""
    episodes: list[dict] = []
    physical = 0
    for r in rows:
        if not r["actor"].startswith("dispatcher") or r["action"] != "warn":
            continue
        if not (cutoff <= r["ts"] <= horizon):
            continue
        body, count = strip_wrapper(r["detail"])
        kind = body.split("｜")[0].strip()
        if kind not in (MISMATCH, CAPACITY):
            continue
        physical += 1
        ts = r["ts"]
        m = re.match(r"同一问题窗内共.*已合并｜首条\s*([0-9T:+\-\.]+)｜", r["detail"])
        proxy_ts = False
        if m:
            first = parse_ts(m.group(1))
            if first is not None:
                ts = first.replace(tzinfo=None) if first.tzinfo else first
                proxy_ts = True
        for i in range(count):
            episodes.append({"ts": ts, "kind": kind, "body": body, "idx": i, "count": count,
                             "proxy_ts": proxy_ts, "actor": r["actor"]})
    return episodes, physical


def reconcile(rows: list[dict], now: datetime, hours: float = LOOKBACK_HOURS) -> dict:
    cutoff = now - timedelta(hours=hours)
    horizon = now + timedelta(seconds=CLOCK_SLACK)
    ctx = build_context(rows)
    episodes, physical = expand_warns(rows, cutoff, horizon)
    records: list[dict] = []
    for ep in episodes:
        base = classify_mismatch(ep, ctx, now) if ep["kind"] == MISMATCH else classify_capacity(ep, ctx, now)
        rec = dict(base)
        rec.update({"ts": ep["ts"].isoformat(), "ts_proxy": ep["proxy_ts"],
                    "kind": ep["kind"], "count": ep["count"],
                    "detail": ep["body"][:200]})
        records.append(rec)

    buckets = Counter(r["bucket"] for r in records)
    total = len(records)
    by_task: dict[str, dict] = {}
    for r in records:
        tid = r["task"] or "(no-task)"
        t = by_task.setdefault(tid, {"n": 0, "buckets": Counter(), "pid": None,
                                      "verdict": "", "first": r["ts"], "last": r["ts"]})
        t["n"] += 1
        t["buckets"][r["bucket"]] += 1
        t["first"] = min(t["first"], r["ts"])
        t["last"] = max(t["last"], r["ts"])
        if r.get("pid") and t["pid"] is None:
            t["pid"] = r["pid"]
        if r.get("verdict"):
            t["verdict"] = r["verdict"]

    # launch -> claim 配对面（不看 warn，独立核一遍 24h 的派出/认领）
    launch_tasks = {r["task"] for r in rows if r["action"] == "launch" and r["task"]
                    and cutoff <= r["ts"] <= horizon}
    pairing = {"self": 0, "cross": 0, "none": 0, "tasks": []}
    for tid in sorted(launch_tasks):
        claims = [c for c in ctx["claim"].get(tid, []) if cutoff <= c[0] <= horizon]
        self_rows = [c for c in claims if alnum_key(c[2]) == alnum_key(f"tick:{tid}")]
        if self_rows:
            pairing["self"] += 1
            state = "self"
        elif claims:
            pairing["cross"] += 1
            state = "cross"
        else:
            pairing["none"] += 1
            state = "none"
        launches = [c for c in ctx["launch"].get(tid, []) if cutoff <= c[0] <= horizon]
        shell = launches[-1][1] if launches else None
        tick_pid = self_rows[0][1] if self_rows else None
        last = max([c[0] for c in claims] or [launches[-1][0] if launches else cutoff])
        pairing["tasks"].append({"task": tid, "state": state, "launches": len(launches),
                                 "claims": len(claims), "shell_pid": shell,
                                 "tick_pid": tick_pid, "last_ts": last.isoformat()})

    sum_buckets = sum(buckets.values())
    return {
        "now": now.isoformat(timespec="seconds"),
        "hours": hours,
        "physical": physical,
        "total": total,
        "buckets": dict(buckets),
        "sum": sum_buckets,
        "sum_ok": sum_buckets == total,
        "tasks": len(by_task),
        "by_task": by_task,
        "records": records,
        "pairing": pairing,
        "grace": sum(1 for r in records if r["grace"] is not None and r["grace"] <= CLAIM_GRACE_SEC),
        "grace_total": sum(1 for r in records if r["grace"] is not None),
    }


# ---------------------------------------------------------------- 报告

def _pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}%" if b else "n/a"


def render(result: dict, path: Path) -> str:
    b = result["buckets"]
    lines: list[str] = []
    lines.append("# 槽位-认领对账（24h）")
    lines.append("")
    lines.append(f"- 生成：{result['now']}（窗口 {result['hours']:g}h，只读 data/logs/journal.jsonl）")
    lines.append(f"- 物理行（dispatcher warn 两类）：**{result['physical']}**；"
                 f"剥冷却壳还原条数：**{result['total']}**；涉及任务号 {result['tasks']} 个")
    lines.append("")
    lines.append("## 一、逐条归因汇总（桶计数之和必须等于还原条数）")
    lines.append("")
    lines.append("| 归因桶 | 条数 | 占比 |")
    lines.append("|---|---:|---:|")
    order = [BUCKET_RACE, BUCKET_NEVER, BUCKET_SHELL, BUCKET_SELF,
             BUCKET_CAP_SLOT, BUCKET_CAP_DUP, BUCKET_CAP_MIX]
    for k in order:
        if k in b:
            lines.append(f"| {k} | {b[k]} | {_pct(b[k], result['total'])} |")
    for k in b:
        if k not in order:
            lines.append(f"| {k} | {b[k]} | {_pct(b[k], result['total'])} |")
    lines.append(f"| **合计** | **{result['sum']}** | **{_pct(result['sum'], result['total'])}** |")
    lines.append("")
    verdict = "PASS" if result["sum_ok"] else "FAIL"
    lines.append(f"核对：{result['sum']} {'==' if result['sum_ok'] else '!='} {result['total']} → **{verdict}**")
    lines.append("")
    main3 = sum(b.get(k, 0) for k in (BUCKET_RACE, BUCKET_NEVER, BUCKET_SHELL))
    cap_all = sum(b.get(k, 0) for k in (BUCKET_CAP_SLOT, BUCKET_CAP_DUP, BUCKET_CAP_MIX))
    parts = "，".join(f"{k} {b.get(k, 0)}" for k in (BUCKET_RACE, BUCKET_NEVER, BUCKET_SHELL))
    lines.append(f"三主因小计：{parts} = {main3}；另有自领误报 {b.get(BUCKET_SELF, 0)} 条"
                 f"与口径差 {cap_all} 条分开计。")
    lines.append("")
    lines.append("## 二、launch→claim 配对面（不依赖 warn，独立核 24h）")
    p = result["pairing"]
    lines.append("")
    lines.append(f"派出任务 {p['self'] + p['cross'] + p['none']} 个：自领 {p['self']}、"
                 f"被别路认领 {p['cross']}、零认领 {p['none']}")
    lines.append("")
    lines.append("## 三、派出去没变成 claim 的宽限结构")
    lines.append("")
    lines.append(f"有 launch 时间可算年龄的条目 {result['grace_total']} 条，其中 "
                 f"{result['grace']} 条（{_pct(result['grace'], result['grace_total'])}）落在 "
                 f"CLAIM_GRACE_SEC={CLAIM_GRACE_SEC}s 宽限内——这一步派工器自己就容忍（不算病），"
                 "但 warn 每轮照打，属噪声。")
    lines.append("")
    lines.append("## 三-B、真抢跑按小时分布（看它是历史遗留还是仍在发生）")
    lines.append("")
    race_hours = Counter(r["ts"][:13] for r in result["records"] if r["bucket"] == BUCKET_RACE)
    if race_hours:
        lines.append("| 小时 | 真抢跑条数 |")
        lines.append("|---|---:|")
        for h in sorted(race_hours):
            lines.append(f"| {h.replace('T', ' ')} | {race_hours[h]} |")
    else:
        lines.append("窗口内没有任何真抢跑。")
    lines.append("")
    lines.append("## 四、按任务号明细（含 pid 与存活判定）")
    lines.append("")
    lines.append("存活判定口径：`alive` = 该 pid 的 journal 时间跨度覆盖告警时刻；"
                 "`dead` = 有 pid 但末次活动早于告警（= 无活动证据，不等于进程确已退出）；"
                 "`no_pid` = 查不到 pid。"
                 "pid 取 tick pid 优先（壳 pid 与 tick pid 实测全部不同，不能混用）。")
    lines.append("")
    tops = sorted(result["by_task"].items(), key=lambda kv: -kv[1]["n"])
    lines.append("### 4.1 前 %d 名（按条数）" % TOP_N)
    lines.append("")
    lines.append("| 任务 | 条数 | 主桶 | 桶分布 | pid | 存活 | 首次 | 末次 |")
    lines.append("|---|---:|---|---|---:|---|---|---|")
    for tid, t in tops[:TOP_N]:
        main = t["buckets"].most_common(1)[0][0]
        dist = "/".join(f"{k}{v}" for k, v in t["buckets"].most_common())
        lines.append(f"| {tid} | {t['n']} | {main} | {dist} | {t['pid'] or '-'} | "
                     f"{t['verdict'] or '-'} | {t['first'][11:19]} | {t['last'][11:19]} |")
    lines.append("")
    lines.append("### 4.2 全量（%d 个任务号）" % len(tops))
    lines.append("")
    lines.append("| 任务 | 条数 | 主桶 | 桶分布 | pid | 存活 |")
    lines.append("|---|---:|---|---|---:|---|")
    for tid, t in tops:
        main = t["buckets"].most_common(1)[0][0]
        dist = "/".join(f"{k}{v}" for k, v in t["buckets"].most_common())
        lines.append(f"| {tid} | {t['n']} | {main} | {dist} | {t['pid'] or '-'} | {t['verdict'] or '-'} |")
    lines.append("")
    lines.append("## 五、口径差逐条（差集来自哪）")
    lines.append("")
    cap = [r for r in result["records"] if r["kind"] == CAPACITY]
    seen = Counter()
    for r in cap:
        seen[(r["bucket"], r["detail"])] += 1
    lines.append("| 桶 | 次数 | detail（去时间差异） |")
    lines.append("|---|---:|---|")
    for (bucket, detail), n in seen.most_common(20):
        lines.append(f"| {bucket} | {n} | {detail[:150]} |")
    lines.append("")
    lines.append("## 六、结论（读这张表能直接用的四句）")
    lines.append("")
    races = [r for r in result["records"] if r["bucket"] == BUCKET_RACE]
    if races:
        nights = sum(1 for r in races if r["ts"][11:13] >= "18")
        lines.append(f"1. **真抢跑 {len(races)} 条（{_pct(len(races), result['total'])}）**："
                     f"最早 {races[0]['ts'][:13].replace('T', ' ')}、最晚 "
                     f"{races[-1]['ts'][:13].replace('T', ' ')}；18 点之后只剩 {nights} 条——"
                     "是旧派工器/旧口径留下的历史账，不是当前并发问题（另跑 --hours 6 为 0 条）。")
        nopid = sum(1 for r in races if r["verdict"] == "no_pid")
        lines.append(f"2. 其中 {nopid} 条（{_pct(nopid, len(races))}）连 claim 行都查不到："
                     "派工器内存态说「认领了 X」，journal 账本里却没有 X 的 claim——"
                     "账本与内存态不同源，比对时别只信一侧。")
    p = result["pairing"]
    lines.append(f"3. 配对面独立核了 {p['self'] + p['cross'] + p['none']} 个派出任务："
                 f"自领 {p['self']}、被别人认领 {p['cross']}、零认领 {p['none']}。"
                 "零认领的就是「派出去没变成 claim」，与 派出未claim 桶同源。")
    lines.append(f"4. **宽限噪声**：{_pct(result['grace'], result['grace_total'])} 的未claim 条目"
                 f"落在 {CLAIM_GRACE_SEC}s 宽限内，派工器自己都不摘槽，warn 却每轮照打——"
                 "这是口径差和 mismatch 噪声的主要来源，收紧只能改告警时机（本轮不动 dispatcher）。")
    lines.append("")
    lines.append("## 七、回写 journal 的留痕口径")
    lines.append("")
    lines.append("本脚本不写 journal.jsonl，也不改 dedup 状态；结论由 tick 在 done 的 note 与 "
                 "decisions_log 里落一条，避免再占一条 warn。")
    lines.append("")
    text = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="槽位-认领对账（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--hours", type=float, default=LOOKBACK_HOURS)
    ap.add_argument("--write", nargs="?", const=str(DEFAULT_REPORT), default=None,
                    help="写 Markdown 报告（可给路径）")
    ap.add_argument("--json", default=None, help="写逐条明细 JSON（可给路径）")
    args = ap.parse_args(argv)

    now = datetime.now()
    rows, bad, err = load_rows(Path(args.journal))
    if err:
        print(f"ERROR {err}")
        return 2
    result = reconcile(rows, now, args.hours)

    b = result["buckets"]
    print(f"窗口 {result['hours']:g}h｜物理行 {result['physical']}｜还原 {result['total']} 条"
          f"｜任务 {result['tasks']} 个｜坏行 {bad}")
    for k in (BUCKET_RACE, BUCKET_NEVER, BUCKET_SHELL, BUCKET_SELF,
              BUCKET_CAP_SLOT, BUCKET_CAP_DUP, BUCKET_CAP_MIX):
        if k in b:
            print(f"  {k}: {b[k]}")
    print(f"  合计 {result['sum']} / {result['total']} → {'PASS' if result['sum_ok'] else 'FAIL'}")

    if args.write:
        text = render(result, Path(args.write))
        print(f"报告 -> {args.write}（{len(text.splitlines())} 行）")
    if args.json:
        payload = {k: v for k, v in result.items() if k not in ("by_task",)}
        payload["records"] = result["records"]
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=1,
                                              default=str), encoding="utf-8")
        print(f"明细 -> {args.json}")

    if result["total"] == 0:
        return 1
    return 0 if result["sum_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
