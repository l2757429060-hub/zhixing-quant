#!/usr/bin/env python3
"""ops/swarm.py — 跨平台多智能体的「安全最大并发」与单点审计。

## 它解决的问题

派工器会问「还有几个空槽」，但空槽不等于能开几路：

1. **通道单点**：所有活都压在 doubao:main 上，开 8 路只会把 429 提前触发；
2. **文件互踩**：8 条待办里有 5 条改同一个文件，真并行只会互相覆盖；
3. **接手断点**：上一路被限流踢掉，下一路只有一句「继续」，不知道改到哪、测过什么；
4. **单树依赖**：统筹/派工器/一条平台任意一个挂掉，整队停摆。

本模块只做**纯计算**，不启动进程、不写队列、不抢锁。它给派工器和人回答四个问题：

    python ops/swarm.py capacity        # 现在安全能开几路？为什么不是 8？
    python ops/swarm.py plan            # 按文件/车道/通道算这一轮最多派哪些活
    python ops/swarm.py audit           # 有没有 bus-factor=1 的单点？
    python ops/swarm.py manifest        # 给每路生成「接手胶囊 + 检查点」清单

设计原则：
- **宁少勿假**：算不出就写「未知」，不拿 0 冒充；
- **只读**：不改 `queue.json`、不碰 `strategy/`、不启进程；
- **可解释**：每个被挡住的候选都带 reason，方便下一轮复盘；
- **平台无关**：输出是纯 JSON/文本，doubao/dsh/qwen/codebuddy 谁接手都能读。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "ops" / "queue.json"
POLICY = ROOT / "ops" / "slot_policy.json"
HANDOFF = ROOT / "data" / "rounds" / "latest_handoff.json"
STATE = ROOT / "ops" / ".dispatcher_state.json"
WORKLOG = ROOT / "data" / "worklog"
MANIFEST_OUT = ROOT / "data" / "logs" / "swarm_manifest.json"

DEFAULT_POLICY: dict[str, Any] = {
    "version": 2,
    "max_parallel": 8,
    "lanes": {"orchestrate": 1, "research": 3, "ops": 2, "data": 0, "audit": 0, "docs": 0},
    "elastic": 1,
    "elastic_priority": ["research", "ops", "data", "audit", "docs"],
}
UNDECLARED_PARALLEL_MAX = 2


def _now() -> datetime:
    return datetime.now()


def _iso(dt: datetime | None = None) -> str:
    return (dt or _now()).isoformat(timespec="seconds")


def _parse(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    # 统一成 naive 本地时间：state 里可能写 +08:00，naive now 相减会 TypeError。
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load_policy(root: Path = ROOT) -> dict[str, Any]:
    data = _load_json(root / "ops" / "slot_policy.json", {})
    if not isinstance(data, dict):
        data = {}
    base = json.loads(json.dumps(DEFAULT_POLICY))
    base.update({k: v for k, v in data.items() if k in (
        "version", "max_parallel", "lanes", "elastic", "elastic_priority",
        "orchestrate_hold_timeout_s", "round_max_duration_s")})
    lanes = base.get("lanes") or {}
    if not isinstance(lanes, dict):
        lanes = {}
    base["lanes"] = {str(k): max(0, int(v)) for k, v in lanes.items() if str(k)}
    return base


def supply_plan(root: Path = ROOT) -> dict[str, Any]:
    """读上一轮交接的生效配额；文件缺失/结构坏返回空，不冒充默认值。"""
    data = _load_json(root / "data" / "rounds" / "latest_handoff.json", {})
    if not isinstance(data, dict):
        return {}
    plan = data.get("supply_plan")
    if not isinstance(plan, list) or not plan:
        return {}
    out: dict[str, int] = {}
    try:
        for row in plan:
            lane = str((row or {}).get("lane") or "").strip()
            count = int((row or {}).get("count") or 0)
            if lane:
                out[lane] = max(0, count)
    except (TypeError, ValueError):
        return {}
    return out


def _items(root: Path = ROOT) -> list[dict[str, Any]]:
    data = _load_json(root / "ops" / "queue.json", {})
    rows = (data.get("items") if isinstance(data, dict) else None) or []
    return [i for i in rows if isinstance(i, dict)]


def _running(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in items if str(i.get("status") or "") == "in_progress"]


def _pending(items: list[dict[str, Any]], now: datetime | None = None) -> list[dict[str, Any]]:
    stamp = _iso(now)
    out = []
    for i in items:
        if str(i.get("status") or "") != "pending":
            continue
        if str(i.get("defer_until") or "") > stamp:
            continue
        if str(i.get("not_before") or "") > stamp:
            continue
        out.append(i)
    return out


def _files(item: dict[str, Any]) -> set[str]:
    return {str(f).strip() for f in (item.get("files") or []) if str(f).strip()}


def _lane(item: dict[str, Any]) -> str:
    raw = str(item.get("lane") or "").strip()
    if raw:
        return raw
    goal = str(item.get("goal") or "").strip().lower()
    if goal.startswith("t4") or goal in ("ops", "infra"):
        return "ops"
    if goal.startswith(("t1", "t2")) or goal in ("research", "factor", "evidence"):
        return "research"
    return "unassigned"


def _priority(item: dict[str, Any]) -> int:
    try:
        return int(item.get("priority", 3))
    except (TypeError, ValueError):
        return 3


def lane_capacity(policy: dict[str, Any], running: list[dict[str, Any]],
                  supply: dict[str, int] | None = None) -> dict[str, Any]:
    """按车道算空位；unassigned 不占固定配额，只受总并发约束。"""
    lanes = dict(policy.get("lanes") or {})
    if supply:
        # 交接里的生效配额优先；缺的车道保留 policy 原值
        for lane, count in supply.items():
            lanes[lane] = max(0, int(count))
    counts: dict[str, int] = {}
    for item in running:
        lane = _lane(item)
        counts[lane] = counts.get(lane, 0) + 1
    free: dict[str, int] = {}
    for lane, quota in lanes.items():
        free[lane] = max(0, int(quota) - counts.get(lane, 0))
    elastic = max(0, int(policy.get("elastic") or 0))
    priority = [str(x) for x in (policy.get("elastic_priority") or [])]
    elastic_to = ""
    if elastic:
        for lane in priority:
            if free.get(lane, 0) > 0:
                free[lane] = free.get(lane, 0) + elastic
                elastic_to = lane
                break
    return {
        "quota": lanes,
        "running": counts,
        "free": free,
        "elastic": elastic,
        "elastic_to": elastic_to,
        "unassigned_running": counts.get("unassigned", 0),
    }


def _dispatcher_max(root: Path = ROOT) -> int:
    """派工器当前实际 max_parallel；读不到返回 0（未知，不冒充 policy 值）。"""
    st = _load_json(root / "ops" / ".dispatcher_state.json", {})
    try:
        return max(0, int((st or {}).get("max_parallel") or 0))
    except (TypeError, ValueError):
        return 0


def _rate_guard(root: Path = ROOT, now: datetime | None = None) -> dict[str, Any]:
    """限流避险闸：最近 2 小时撞过 429 / 退避未结束，就不许把并发拉满。"""
    now = now or _now()
    st = _load_json(root / "ops" / ".dispatcher_state.json", {})
    if not isinstance(st, dict):
        st = {}
    until = _parse((st.get("rate_backoff") or {}).get("until"))
    probe = st.get("quota_probe") or {}
    probe_at = _parse(probe.get("at"))
    recent = probe_at is not None and (now - probe_at) <= timedelta(hours=2)
    limited = str(probe.get("verdict") or "") == "rate_limited"
    active = bool(until and until > now)
    cap = None
    why = ""
    if active:
        cap = max(1, int(st.get("max_parallel") or 2))
        why = f"rate_backoff 到 {_iso(until)}，沿用当前 max_parallel={cap}"
    elif recent and limited:
        cap = max(1, min(int(st.get("max_parallel") or 2), 2))
        why = f"{probe_at.isoformat(timespec='seconds')} 配额探针=rate_limited，2 小时内压到 {cap} 路"
    return {"cap": cap, "why": why, "backoff_until": _iso(until) if until else "",
            "probe_at": _iso(probe_at) if probe_at else "", "probe_verdict": str(probe.get("verdict") or "")}


def _channel_health() -> dict[str, Any]:
    """通道健康与容量；hub 不可用就返回 unknown，不拿 0 冒充。"""
    try:
        from ops import platform_hub as H
    except Exception:  # noqa: BLE001
        try:
            sys.path.insert(0, str(ROOT / "ops"))
            import platform_hub as H  # type: ignore
        except Exception:  # noqa: BLE001
            return {"ok": False, "why": "platform_hub 不可用", "healthy": [], "blocked": []}
    try:
        rows = H.matrix_rows()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "why": f"{type(exc).__name__}: {exc}", "healthy": [], "blocked": []}
    healthy = [r for r in rows if r.get("enabled") and str(r.get("status")).startswith("可用")]
    blocked = [r for r in rows if r.get("enabled") and not str(r.get("status")).startswith("可用")]
    caps = sum(int(r.get("cap") or 0) for r in healthy)
    top = max((int(r.get("cap") or 0) for r in healthy), default=0)
    share = (top / caps) if caps else 0.0
    # 代码任务还要能跑 shell/pytest；只有 write 的通道（qwen）不能算完整可承接。
    shell_capable: list[str] = []
    try:
        cands = H.evaluate(H.load_config(), H.load_state(), ("write", "shell"))
        shell_capable = [str(c.id) for c in cands if not c.blocked]
    except Exception:  # noqa: BLE001
        shell_capable = []
    return {
        "ok": True,
        "healthy": [{"id": r.get("id"), "cap": r.get("cap"), "used": r.get("used")} for r in healthy],
        "blocked": [{"id": r.get("id"), "why": r.get("status")} for r in blocked],
        "healthy_count": len(healthy),
        "shell_capable": shell_capable,
        "shell_capable_count": len(shell_capable),
        "daily_cap_sum": caps,
        "top_cap_share": round(share, 3),
    }


def independent_set(items: list[dict[str, Any]], running: list[dict[str, Any]],
                    limit: int, *, undeclared_max: int = UNDECLARED_PARALLEL_MAX,
                    lane_free: dict[str, int] | None = None) -> dict[str, Any]:
    """按文件冲突、无声明上限与车道空位，挑出最多 limit 条可并行的候选。"""
    busy: set[str] = set()
    for item in running:
        busy |= _files(item)
    undeclared = sum(1 for i in running if not _files(i))
    free = dict(lane_free or {})
    selected: list[dict[str, Any]] = []
    holds: list[dict[str, str]] = []
    for item in sorted(items, key=lambda i: (_priority(i), str(i.get("created_at") or ""))):
        if len(selected) >= max(0, int(limit)):
            break
        lane = _lane(item)
        if lane_free is not None and lane not in ("", "unassigned"):
            if free.get(lane, 0) <= 0:
                holds.append({"id": str(item.get("id")), "reason":
                              f"车道 {lane} 已满（free={free.get(lane, 0)}）"})
                continue
        files = _files(item)
        if files and files & busy:
            holds.append({"id": str(item.get("id")), "reason":
                          f"文件与在跑/已选任务冲突：{','.join(sorted(files & busy))}"})
            continue
        if not files and undeclared >= undeclared_max:
            holds.append({"id": str(item.get("id")), "reason":
                          f"无 files 声明的任务已达 {undeclared_max} 路上限"})
            continue
        selected.append(item)
        busy |= files
        if not files:
            undeclared += 1
        if lane_free is not None and lane not in ("", "unassigned"):
            free[lane] = max(0, free.get(lane, 0) - 1)
    return {"selected": selected, "holds": holds, "busy_files": sorted(busy)}


def capacity(root: Path = ROOT, *, max_parallel: int | None = None) -> dict[str, Any]:
    """安全并发：policy 上限 ∩ 限流闸 ∩ 车道空位 ∩ 独立候选数。

    返回的 ``safe_width`` 是**总在跑上限**；``free_slots`` 是现在还能补几路。
    这两个数必须分开：在跑 2、限流闸 2 时 safe_width=2 但 free_slots=0，
    再派就是超发。
    """
    policy = load_policy(root)
    cap = int(max_parallel or policy.get("max_parallel") or 8)
    items = _items(root)
    running = _running(items)
    supply = supply_plan(root)
    lanes = lane_capacity(policy, running, supply)
    rate = _rate_guard(root)
    total_cap = cap
    reasons: list[str] = []
    disp_max = _dispatcher_max(root)
    if disp_max and disp_max < total_cap:
        total_cap = disp_max
        reasons.append(f"派工器当前 max_parallel={disp_max} < policy {cap}；"
                       "算法再算得高，不重启/调参也派不出去")
    allocated = sum(int(v) for v in (policy.get("lanes") or {}).values()) + int(policy.get("elastic") or 0)
    if allocated < cap:
        reasons.append(f"车道配额合计 {allocated} < policy.max_parallel {cap}，"
                       f"有 {cap - allocated} 路没有车道归属（不会自动派活）")
    if rate.get("cap"):
        total_cap = min(total_cap, int(rate["cap"]))
        reasons.append(str(rate["why"]))
    headroom = max(0, total_cap - len(running))
    free_total = sum(v for k, v in (lanes.get("free") or {}).items()
                     if k not in ("unassigned", "orchestrate"))
    if free_total < headroom:
        reasons.append(f"可派车道空位合计 {free_total} < 当前余量 {headroom}")
    free_total = min(free_total, headroom)
    # 独立候选数只作为「这一轮实际能补几路」的依据；orchestrate 槽位留给统筹。
    lane_free = dict(lanes.get("free") or {})
    lane_free["orchestrate"] = 0
    cand = independent_set(_pending(items), running, free_total, lane_free=lane_free)
    free_slots = len(cand["selected"])
    if free_total and free_slots < free_total:
        reasons.append(f"无冲突候选只有 {free_slots} 条（余量 {free_total}）")
    channels = _channel_health()
    if channels.get("ok") and channels.get("healthy_count") == 0:
        reasons.append("没有健康通道：任何并发都会空转")
        total_cap = 0
        headroom = 0
        free_slots = 0
    safe_width = min(len(running) + free_slots, total_cap) if total_cap else 0
    return {
        "at": _iso(),
        "policy_max": cap,
        "dispatcher_max": disp_max,
        "policy_allocated": allocated,
        "policy_gap": max(0, cap - allocated),
        "safe_width": safe_width,
        "free_slots": free_slots,
        "headroom": headroom,
        "running": len(running),
        "lanes": lanes,
        "rate_guard": rate,
        "channels": channels,
        "candidates": {
            "selected": [_brief_item(i) for i in cand["selected"]],
            "holds": cand["holds"],
        },
        "reasons": reasons,
        "queue": {"pending": len(_pending(items)), "in_progress": len(running),
                  "done": sum(1 for i in items if str(i.get("status") or "") == "done")},
    }


def _brief_item(item: dict[str, Any]) -> dict[str, Any]:
    raw_accept = item.get("accept")
    if isinstance(raw_accept, (list, tuple)):
        accept = "；".join(str(x) for x in raw_accept)
    else:
        accept = str(raw_accept or "")
    return {
        "id": str(item.get("id") or ""),
        "title": str(item.get("title") or "")[:80],
        "lane": _lane(item),
        "priority": _priority(item),
        "files": sorted(_files(item)),
        "accept": accept[:300],
        "created_at": str(item.get("created_at") or ""),
    }


def _worklog_gaps(root: Path = ROOT) -> list[dict[str, Any]]:
    """在跑任务里，哪些没有可接手的胶囊（缺账/缺下一步/缺验收）。"""
    try:
        from ops import worklog as W
    except Exception:  # noqa: BLE001
        try:
            sys.path.insert(0, str(root / "ops"))
            import worklog as W  # type: ignore
        except Exception:  # noqa: BLE001
            return [{"task": "*", "gap": "worklog 模块不可用"}]
    gaps: list[dict[str, Any]] = []
    for item in _running(_items(root)):
        task = str(item.get("id") or "")
        if not task:
            continue
        packet = W.resume_packet(task, root=root)
        missing = []
        if not packet.get("goal"):
            missing.append("goal")
        if not packet.get("accept"):
            missing.append("accept")
        if not packet.get("next_actions"):
            missing.append("next_actions")
        if missing:
            gaps.append({"task": task, "missing": missing,
                         "worklog": packet.get("worklog_json") or "",
                         "title": str(item.get("title") or "")[:80]})
    return gaps


def audit(root: Path = ROOT) -> dict[str, Any]:
    """单点审计：通道、统筹、文件热点、owner、接手缺口。"""
    items = _items(root)
    running = _running(items)
    pending = _pending(items)
    channels = _channel_health()
    lanes = lane_capacity(load_policy(root), running, supply_plan(root))
    gaps = _worklog_gaps(root)
    risks: list[dict[str, Any]] = []

    # 1) 通道单点
    if channels.get("ok"):
        if channels.get("healthy_count", 0) <= 1:
            risks.append({
                "kind": "channel_single_point", "severity": "critical",
                "detail": f"只有 {channels.get('healthy_count', 0)} 条健康通道；"
                          f"健康={[r['id'] for r in channels.get('healthy') or []]}，"
                          f"受阻={[(r['id'], r['why']) for r in channels.get('blocked') or []]}",
                "mitigation": "先恢复第二条通道（换号/暂停解除/装 codebuddy），或把 max_parallel 压到 1-2",
            })
        elif float(channels.get("top_cap_share") or 0) >= 0.6:
            risks.append({
                "kind": "channel_load_concentration", "severity": "warn",
                "detail": f"最大通道占日额度 {channels.get('top_cap_share'):.0%}，"
                          "一条通道 429 会拖垮大半并发",
                "mitigation": "把长任务分流到低成本通道，或给主通道设 slots 上限",
            })
        if channels.get("shell_capable_count", 0) <= 1:
            risks.append({
                "kind": "shell_capability_gap", "severity": "critical",
                "detail": f"只有 {channels.get('shell_capable_count', 0)} 条能跑 shell/pytest 的健康通道；"
                          "代码任务并行时仍是单点（红队实测：qwen 只有 write，不算完整承接）",
                "mitigation": "恢复 doubao/dsh 的 shell 能力，或给 qwen 补 shell 权限后再派代码任务",
            })

    # 2) 统筹/轮次单点
    current = _load_json(root / "data" / "rounds" / "current.json", {})
    status = str((current or {}).get("status") or "") if isinstance(current, dict) else ""
    active_states = ("open", "running", "active", "converged", "closing")
    if status not in active_states:
        risks.append({
            "kind": "coordinator_absent", "severity": "warn",
            "detail": f"没有进行中的轮次（current.json status={status or '缺失'}）："
                     "车道配额只是纸面约束，任何 agent 都可以接管，"
                     "但也意味着没人对供给/交接负责",
            "mitigation": "开轮时用 ops/round.py open；若长期不开轮，至少每小时跑 swarm audit",
        })

    # 3) 文件热点
    counts: dict[str, int] = {}
    for item in pending + running:
        for f in _files(item):
            counts[f] = counts.get(f, 0) + 1
    hot = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
    if hot and hot[0][1] >= max(3, int(len(pending + running) * 0.3)):
        risks.append({
            "kind": "file_hotspot", "severity": "warn",
            "detail": f"{hot[0][0]} 被 {hot[0][1]} 条任务引用，文件级串行会把并发压扁",
            "mitigation": "拆文件/拆目录，或把同文件任务合并成一条",
        })

    # 4) owner 集中
    owners: dict[str, int] = {}
    for item in running:
        owner = str(item.get("claimed_by") or item.get("by") or item.get("owner") or "").strip()
        if owner:
            owners[owner] = owners.get(owner, 0) + 1
    if owners and max(owners.values()) >= max(2, len(running) // 2 + 1):
        top = max(owners.items(), key=lambda kv: kv[1])
        risks.append({
            "kind": "owner_concentration", "severity": "warn",
            "detail": f"{top[0]} 同时持有 {top[1]}/{len(running)} 路，单 agent 崩了这批全断",
            "mitigation": "把任务按文件边界拆给不同 owner；owner 只做协调，不独占实现",
        })

    # 5) 接手缺口
    if gaps:
        risks.append({
            "kind": "resume_gap", "severity": "critical",
            "detail": f"{len(gaps)} 条在跑任务缺少接手胶囊字段："
                      + "；".join(f"{g['task']} 缺 {','.join(g.get('missing') or [])}" for g in gaps[:6]),
            "mitigation": "立即补 `python ops/worklog.py checkpoint <task> --phase ... --next ...`；"
                          "未补齐前不许再开新路",
        })

    # 6) 交接单点
    rounds = sorted((root / "data" / "rounds").glob("round-*")) if (root / "data" / "rounds").exists() else []
    latest = root / "data" / "rounds" / "latest_handoff.json"
    latest_data = _load_json(latest, {}) if latest.exists() else {}
    if rounds and not latest.exists():
        risks.append({
            "kind": "handoff_single_point", "severity": "warn",
            "detail": f"存在 {len(rounds)} 个轮次目录，但没有 latest_handoff.json；"
                     "下一轮无法自动承接",
            "mitigation": "补写交接，或确认当前确实没有开轮",
        })
    elif isinstance(latest_data, dict) and latest_data.get("partial"):
        # 预交接只解决「跨 tick 承接」单点，不等于本轮已定稿；别让它把收敛缺口盖掉。
        risks.append({
            "kind": "handoff_partial", "severity": "warn",
            "detail": f"latest_handoff.json 只是 round-{latest_data.get('round')} 的预交接"
                     "（未定稿，定稿门槛四项未跑）；轮次收敛后仍须 close+handoff 出正式交接",
            "mitigation": "`python ops/round.py close` 收敛后 `round.py handoff --from-json ...`；"
                          "预交接只用于跨 tick/跨设备承接",
        })

    critical = [r for r in risks if r.get("severity") == "critical"]
    return {
        "at": _iso(),
        "verdict": "critical" if critical else ("warn" if risks else "ok"),
        "risks": risks,
        "channels": channels,
        "lanes": lanes,
        "resume_gaps": gaps,
        "running": len(running),
        "pending": len(pending),
    }


def manifest(root: Path = ROOT, *, max_parallel: int | None = None) -> dict[str, Any]:
    """给本轮最多 N 路生成派工清单；每路都带接手/检查点命令。"""
    cap = capacity(root, max_parallel=max_parallel)
    out = []
    for i, item in enumerate((cap.get("candidates") or {}).get("selected") or []):
        tid = item.get("id") or ""
        out.append({
            "slot": i + 1,
            "task": tid,
            "title": item.get("title") or "",
            "lane": item.get("lane"),
            "files": item.get("files") or [],
            "capsule_cmd": f"python ops/worklog.py capsule {tid}",
            "checkpoint_cmd": (f"python ops/worklog.py checkpoint {tid} --phase <phase> "
                               f"--did \"<done>\" --next \"<next action>\""),
            "accept": item.get("accept") or "",
        })
    return {
        "at": _iso(),
        "safe_width": cap.get("safe_width"),
        "max_agents": len(out),
        "workers": out,
        "audit": audit(root),
        "capacity": cap,
    }


def write_manifest(payload: dict[str, Any], path: Path = MANIFEST_OUT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _render_capacity(payload: dict[str, Any]) -> str:
    ch = payload.get("channels") or {}
    lanes = payload.get("lanes") or {}
    lines = [
        f"安全并发 {payload.get('safe_width')}/{payload.get('policy_max')}"
        f"｜在跑 {payload.get('running')}｜可补 {payload.get('free_slots')}"
        f"｜待办 {payload.get('queue', {}).get('pending')}",
    ]
    if payload.get("reasons"):
        lines.append("压并发原因：" + "；".join(payload["reasons"]))
    lines.append("车道空位：" + "、".join(
        f"{k}={v}" for k, v in (lanes.get("free") or {}).items()) or "未知")
    if ch.get("ok"):
        lines.append(f"通道：健康 {ch.get('healthy_count')}｜可跑 shell {ch.get('shell_capable_count', 0)}"
                     "｜受阻 " + ("、".join(f"{r['id']}({r['why']})" for r in ch.get("blocked") or []) or "无"))
    else:
        lines.append(f"通道：{ch.get('why')}")
    for item in (payload.get("candidates") or {}).get("selected") or []:
        lines.append(f"  + {item['id']} [{item['lane']}] {item['title'][:40]}")
    return "\n".join(lines)


def _render_audit(payload: dict[str, Any]) -> str:
    lines = [f"单点审计：{payload.get('verdict')}｜在跑 {payload.get('running')}｜待办 {payload.get('pending')}"]
    if not payload.get("risks"):
        lines.append("- 未发现 bus-factor=1")
    for r in payload.get("risks") or []:
        lines.append(f"- [{r.get('severity')}] {r.get('kind')}：{r.get('detail')}")
        if r.get("mitigation"):
            lines.append(f"  处置：{r['mitigation']}")
    return "\n".join(lines)


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="跨平台多智能体：安全并发、单点审计、接手清单")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--max-parallel", type=int, default=None)
        p.add_argument("--json", action="store_true")
        p.add_argument("--out", default="", help="manifest 落盘路径")
        p.add_argument("--exit-zero", action="store_true",
                       help="只读巡检用：verdict=critical 也返回 0（payload 仍如实写 critical）")

    for name in ("capacity", "plan", "audit", "check", "manifest"):
        p = sub.add_parser(name)
        _common(p)
    args = ap.parse_args(argv)

    if args.cmd in ("capacity", "plan"):
        payload = capacity(ROOT, max_parallel=args.max_parallel)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else _render_capacity(payload))
        return 0
    if args.cmd in ("audit", "check"):
        try:
            payload = audit(ROOT)
        except Exception as exc:  # noqa: BLE001 —— 只读巡检：异常=执行失败(1)，不冒充 critical(2)
            print(f"swarm audit 执行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else _render_audit(payload))
        if payload.get("verdict") == "critical":
            return 0 if args.exit_zero else 2
        return 0
    payload = manifest(ROOT, max_parallel=args.max_parallel)
    if args.out:
        path = write_manifest(payload, Path(args.out))
        print(f"已写 {path}（{payload.get('max_agents')} 路）")
    elif args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"安全并发 {payload.get('safe_width')}｜本轮可派 {payload.get('max_agents')} 路")
        for w in payload.get("workers") or []:
            print(f"  {w['slot']}. {w['task']} [{w['lane']}] {w['title'][:40]}｜{w['capsule_cmd']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
