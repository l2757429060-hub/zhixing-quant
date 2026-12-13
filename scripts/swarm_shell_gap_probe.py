#!/usr/bin/env python3
"""只读盘点 swarm 通道的 shell/pytest 能力与 429 风险。

背景：``python ops/swarm.py audit`` 只报「只有 1 条健康通道 / 1 条能跑 shell」，
不告诉你**是哪条、其余通道缺什么、各自离 429 有多近**。本探针把四份只读事实
拼成一张逐通道表：

    ops/platforms.json         配置：caps / enabled / paused / daily_cap / note
    ops/.platform_state.json   运行账：ok / fail / limited / cooldown / 今日用量
    ops/swarm.py audit --json  健康、受阻原因、shell 候选、单点结论
    ops/.dispatcher_state.json 全局 429 退避与探针（仅展示，不据此改并发）

输出 schema ``swarm_shell_gap/v1``；``--json`` 给机器读，默认给人读。
**只读**：不写配置、不改 slot_policy、不动 dispatcher 状态；只有显式 ``--out``
才写一个 JSON 产物。退出码：critical=2，其余=0，运行故障=1。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "ops" / "platforms.json"
STATE = ROOT / "ops" / ".platform_state.json"
DISPATCHER_STATE = ROOT / "ops" / ".dispatcher_state.json"
POLICY = ROOT / "ops" / "slot_policy.json"
AUDIT_SCRIPT = ROOT / "ops" / "swarm.py"
SCHEMA = "swarm_shell_gap/v1"

# 与 ops/cli_adapter.py 同口径：裸 "429" 会误伤 q-429 / 1429 行数，必须带状态码语义。
_429_PATTERNS = (
    re.compile(r"\b(?:http|status|code|error)[ :_-]*429\b", re.IGNORECASE),
    re.compile(r"\b429\s*(?:too many|rate limit)", re.IGNORECASE),
    re.compile(r"too many requests", re.IGNORECASE),
    re.compile(r"710022004"),
    re.compile(r"\brate[ _-]?limit", re.IGNORECASE),
)


def _now() -> datetime:
    return datetime.now()


def _iso(dt: datetime | None = None) -> str:
    return (dt or _now()).isoformat(timespec="seconds")


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    # state 可能带 +08:00；统一转成本地 naive，避免和 now 相减 TypeError。
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt


def _load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def _mentions_429(text: Any) -> bool:
    raw = str(text or "")
    return any(p.search(raw) for p in _429_PATTERNS)


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _caps(value: Any) -> list[str] | None:
    if not isinstance(value, (list, tuple)):
        return None
    return [str(x) for x in value]


def _tri(flag: bool | None) -> bool | str | None:
    return flag


def _capability(caps: list[str] | None, need: set[str]) -> str:
    if caps is None:
        return "unknown"
    return "yes" if need <= set(caps) else "no"


def _cooldown_s(ch: dict[str, Any] | None, now: datetime) -> int:
    if not isinstance(ch, dict):
        return 0
    until = _parse_dt(ch.get("cooldown_until"))
    if not until:
        return 0
    return max(0, int((until - now).total_seconds()))


def _used_today(ch: dict[str, Any] | None, now: datetime) -> int:
    if not isinstance(ch, dict):
        return 0
    used = ch.get("used")
    if not isinstance(used, dict):
        return 0
    return max(0, _int(used.get(now.date().isoformat())) or 0)


def rate_limit_risk(ch: dict[str, Any] | None, *, used: int, cap: int | None,
                    note: str, now: datetime) -> tuple[str, list[str]]:
    """单通道 429 风险：high / medium / low / unknown + 人话理由。

    判据（宁可说 unknown，不拿 0 冒充）：
    - high：冷却未结束 / last_reason 命中 429 / 今日额度 >=90% / 历史限流 >=5 且占比 >=20%
    - medium：有历史限流 / 今日额度 >=70% / 配置备注写明撞过 429
    - low：有运行账且无以上信号
    - unknown：没有任何运行账，配置备注也没提 429
    """
    reasons: list[str] = []
    if not isinstance(ch, dict):
        return ("medium", ["配置备注写明曾撞 429"]) if _mentions_429(note) else (
            "unknown", ["无运行时记录，无法判断 429 史"])
    limited = _int(ch.get("limited")) or 0
    ok = _int(ch.get("ok")) or 0
    fail = _int(ch.get("fail")) or 0
    timeout = _int(ch.get("timeout")) or 0
    auth = _int(ch.get("auth_bad")) or 0
    attempts = ok + fail + timeout + auth + limited
    limited_share = (limited / attempts) if attempts else 0.0
    used_ratio = (used / cap) if cap and cap > 0 else None
    cooldown = _cooldown_s(ch, now)
    last_reason = str(ch.get("last_reason") or "")

    if cooldown > 0:
        reasons.append(f"冷却中（剩 {cooldown}s）")
    if _mentions_429(last_reason):
        reasons.append("last_reason 命中 429 特征")
    if used_ratio is not None and used_ratio >= 0.9:
        reasons.append(f"今日额度已用 {used}/{cap}（{used_ratio:.0%}）")
    if limited >= 5 and limited_share >= 0.2:
        reasons.append(f"历史限流 {limited}/{attempts}（{limited_share:.0%}）")
    if reasons:
        return "high", reasons

    if limited > 0:
        reasons.append(f"历史限流 {limited} 次")
    if used_ratio is not None and used_ratio >= 0.7:
        reasons.append(f"今日额度已用 {used}/{cap}（{used_ratio:.0%}）")
    if _mentions_429(note):
        reasons.append("配置备注写明曾撞 429")
    if reasons:
        return "medium", reasons
    return "low", []


def _health(ch: dict[str, Any], cid: str, audit: dict[str, Any] | None,
            now: datetime) -> tuple[bool | None, str, str]:
    """返回 (healthy, status, health_source)。healthy=None 表示未知，不冒充 False。"""
    enabled = ch.get("enabled")
    if enabled is None:
        return None, "配置缺 enabled", "unknown"
    if not enabled:
        return False, "未启用", "disabled"
    if ch.get("paused"):
        return False, "已暂停", "paused"
    channels = (audit or {}).get("channels") if isinstance(audit, dict) else None
    if not isinstance(channels, dict) or not channels.get("ok"):
        return None, "健康未知（audit 不可用）", "unknown"
    healthy_ids = {str(r.get("id") or "") for r in (channels.get("healthy") or [])
                   if isinstance(r, dict)}
    blocked = {str(r.get("id") or ""): str(r.get("why") or "")
               for r in (channels.get("blocked") or []) if isinstance(r, dict)}
    if cid in healthy_ids:
        return True, "可用", "audit"
    if cid in blocked:
        return False, blocked[cid] or "受阻", "audit"
    return None, "audit 未列出", "unknown"


def _global_context(dispatcher: dict[str, Any] | None, now: datetime) -> dict[str, Any]:
    d = dispatcher if isinstance(dispatcher, dict) else {}
    probe = d.get("quota_probe") if isinstance(d.get("quota_probe"), dict) else {}
    probe_at = _parse_dt(probe.get("at"))
    recent = bool(probe_at and (now - probe_at) <= timedelta(hours=2))
    backoff = _parse_dt((d.get("rate_backoff") or {}).get("until"))
    active = bool(backoff and backoff > now)
    disp_max = _int(d.get("max_parallel"))
    probe_verdict = str(probe.get("verdict") or "")
    guard_cap = None
    if active:
        guard_cap = max(1, disp_max or 2)
    elif recent and probe_verdict == "rate_limited":
        guard_cap = max(1, min(disp_max or 2, 2))
    return {
        "dispatcher_max_parallel": disp_max,
        "rate_backoff_until": _iso(backoff) if backoff else "",
        "rate_backoff_active": active,
        "quota_probe_verdict": probe_verdict,
        "quota_probe_at": _iso(probe_at) if probe_at else "",
        "quota_probe_recent_2h": recent,
        "rate_guard_would_cap": guard_cap,
        "note": "全局限流闸只影响派工器；本探针只读，不改 slot_policy、不降并发",
    }


def build_report(config: dict[str, Any] | None, state: dict[str, Any] | None,
                 audit: dict[str, Any] | None, dispatcher: dict[str, Any] | None = None,
                 policy: dict[str, Any] | None = None, *,
                 now: datetime | None = None,
                 sources: dict[str, Any] | None = None) -> dict[str, Any]:
    """纯计算：把四份快照拼成逐通道表 + 单点结论，不读盘、不写盘。"""
    now = now or _now()
    cfg = config if isinstance(config, dict) else {}
    st = state if isinstance(state, dict) else {}
    state_channels = st.get("channels") if isinstance(st.get("channels"), dict) else {}
    raw_channels = cfg.get("channels") if isinstance(cfg.get("channels"), list) else []
    audit_ok = bool(isinstance(audit, dict) and ((audit.get("channels") or {}).get("ok")))
    audit_channels = (audit or {}).get("channels") if isinstance(audit, dict) else {}
    audit_channels = audit_channels if isinstance(audit_channels, dict) else {}
    shell_audit_ids = {str(x) for x in (audit_channels.get("shell_capable") or [])}
    config_incomplete = not isinstance(cfg.get("channels"), list) or not raw_channels

    rows: list[dict[str, Any]] = []
    for raw in raw_channels:
        ch = raw if isinstance(raw, dict) else {}
        cid = str(ch.get("id") or "<missing:id>")
        caps = _caps(ch.get("caps"))
        missing = [f for f in ("id", "platform", "caps", "enabled", "daily_cap")
                   if ch.get(f) in (None, "")]
        if missing:
            config_incomplete = True
        enabled = ch.get("enabled")
        if enabled is not None:
            enabled = bool(enabled)
        paused = bool(ch.get("paused") or False)
        cap = _int(ch.get("daily_cap"))
        runtime = state_channels.get(cid)
        runtime = runtime if isinstance(runtime, dict) else None
        used = _used_today(runtime, now)
        healthy, status, health_source = _health(ch, cid, audit, now)
        risk, risk_reasons = rate_limit_risk(
            runtime, used=used, cap=cap, note=str(ch.get("note") or ""), now=now)
        rows.append({
            "id": cid,
            "platform": ch.get("platform"),
            "account": ch.get("account"),
            "enabled": enabled,
            "paused": paused,
            "status": status,
            "healthy": _tri(healthy),
            "health_source": health_source,
            "caps": caps,
            "caps_known": caps is not None,
            "shell": _capability(caps, {"shell"}),
            "pytest": _capability(caps, {"write", "shell"}),
            "shell_audit": (cid in shell_audit_ids) if audit_ok else None,
            "used_today": used,
            "daily_cap": cap,
            "used_ratio": round(used / cap, 4) if cap and cap > 0 else None,
            "ok": (_int((runtime or {}).get("ok")) or 0) if runtime else None,
            "fail": (_int((runtime or {}).get("fail")) or 0) if runtime else None,
            "limited": (_int((runtime or {}).get("limited")) or 0) if runtime else None,
            "cooldown_s": _cooldown_s(runtime, now),
            "last_reason": str((runtime or {}).get("last_reason") or ""),
            "rate_limit_risk": risk,
            "rate_limit_reasons": risk_reasons,
            "note": str(ch.get("note") or ""),
            "missing_fields": missing,
        })

    healthy_ids = [r["id"] for r in rows if r["healthy"] is True]
    shell_ids = [r["id"] for r in rows if r["healthy"] is True and r["shell"] == "yes"]
    pytest_ids = [r["id"] for r in rows if r["healthy"] is True and r["pytest"] == "yes"]
    gaps: list[dict[str, Any]] = []
    if len(healthy_ids) == 0:
        gaps.append({"code": "no_healthy_channel", "severity": "critical",
                     "detail": "0 条健康通道：任何代码任务都会空转"})
    elif len(healthy_ids) == 1:
        gaps.append({"code": "channel_single_point", "severity": "critical",
                     "detail": f"只有 1 条健康通道：{healthy_ids[0]}"})
    if len(shell_ids) == 0:
        gaps.append({"code": "shell_capability_gap", "severity": "critical",
                     "detail": "0 条健康通道能跑 shell/pytest"})
    elif len(shell_ids) == 1:
        gaps.append({"code": "shell_capability_gap", "severity": "critical",
                     "detail": f"只有 1 条健康通道能跑 shell/pytest：{shell_ids[0]}"})
    if len(pytest_ids) == 0:
        gaps.append({"code": "pytest_capability_gap", "severity": "critical",
                     "detail": "0 条健康通道同时具备 write+shell，无法跑 pytest"})
    elif len(pytest_ids) == 1 and len(shell_ids) != 1:
        gaps.append({"code": "pytest_capability_gap", "severity": "critical",
                     "detail": f"只有 1 条健康通道能跑 pytest：{pytest_ids[0]}"})

    warnings: list[dict[str, Any]] = []
    if config_incomplete:
        warnings.append({"code": "config_incomplete", "severity": "warn",
                         "detail": "platforms.json 有通道缺 id/platform/caps/enabled/daily_cap 或 channels 缺失"})
    if not audit_ok:
        warnings.append({"code": "audit_unavailable", "severity": "warn",
                         "detail": "swarm.py audit 输出不可用，健康字段为 unknown"})
    cap_values = [r["daily_cap"] for r in rows
                  if r["healthy"] is True and isinstance(r["daily_cap"], int) and r["daily_cap"] > 0]
    top_share = (max(cap_values) / sum(cap_values)) if cap_values else 0.0
    if len(healthy_ids) > 1 and top_share >= 0.6:
        warnings.append({"code": "channel_load_concentration", "severity": "warn",
                         "detail": f"最大健康通道占健康额度 {top_share:.0%}，单通道 429 会拖垮大半并发"})
    global_ctx = _global_context(dispatcher, now)
    if global_ctx["quota_probe_recent_2h"] and global_ctx["quota_probe_verdict"] == "rate_limited":
        warnings.append({"code": "global_rate_limit_backoff", "severity": "warn",
                         "detail": "2 小时内配额探针=rate_limited；派工器限流闸会自行压并发，本探针不代改"})

    critical = [g for g in gaps if g["severity"] == "critical"]
    verdict = "critical" if critical else ("warn" if warnings else "ok")
    policy_max = _int((policy or {}).get("max_parallel"))
    return {
        "schema": SCHEMA,
        "generated_at": _iso(now),
        "verdict": verdict,
        "summary": {
            "channels_total": len(rows),
            "enabled_total": sum(1 for r in rows if r["enabled"] is True),
            "healthy": healthy_ids,
            "healthy_count": len(healthy_ids),
            "shell_capable_healthy": shell_ids,
            "shell_capable_healthy_count": len(shell_ids),
            "pytest_capable_healthy": pytest_ids,
            "pytest_capable_healthy_count": len(pytest_ids),
            "unique_healthy": healthy_ids[0] if len(healthy_ids) == 1 else "",
            "unique_shell_healthy": shell_ids[0] if len(shell_ids) == 1 else "",
            "unique_pytest_healthy": pytest_ids[0] if len(pytest_ids) == 1 else "",
            "shell_capable_audit": sorted(shell_audit_ids) if audit_ok else [],
            "top_cap_share": round(top_share, 3),
            "config_incomplete": config_incomplete,
            "critical_gaps": [g["code"] for g in critical],
            "warnings": [w["code"] for w in warnings],
        },
        "gaps": gaps,
        "warnings": warnings,
        "channels": rows,
        "global_rate_context": global_ctx,
        "concurrency_snapshot": {
            "slot_policy_max_parallel": policy_max,
            "dispatcher_max_parallel": global_ctx["dispatcher_max_parallel"],
            "probe_modified_config": False,
            "probe_modified_concurrency": False,
            "note": "本探针只读；未改 platforms.json / slot_policy.json / dispatcher 状态",
        },
        "sources": sources or {},
        "audit_verdict": str((audit or {}).get("verdict") or "") if isinstance(audit, dict) else "",
    }


def _run_swarm_audit(root: Path = ROOT) -> tuple[dict[str, Any] | None, str]:
    script = root / "ops" / "swarm.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "audit", "--json"],
            cwd=str(root), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    # audit 在 critical 时故意返回 2；那是有效输出，不是执行失败。
    if proc.returncode not in (0, 2):
        return None, f"rc={proc.returncode}: {(proc.stderr or '')[:200]}"
    try:
        data = json.loads(proc.stdout)
    except ValueError as exc:
        return None, f"audit JSON 解析失败：{exc}"
    if not isinstance(data, dict):
        return None, "audit 输出不是对象"
    return data, ""


def collect(root: Path = ROOT) -> dict[str, Any]:
    """读四份只读快照（audit 用子进程跑），返回报告 payload。"""
    cfg = _load_json(root / "ops" / "platforms.json")
    state = _load_json(root / "ops" / ".platform_state.json")
    dispatcher = _load_json(root / "ops" / ".dispatcher_state.json")
    policy = _load_json(root / "ops" / "slot_policy.json")
    audit, audit_why = _run_swarm_audit(root)
    sources = {
        "platforms": {"path": "ops/platforms.json",
                      "sha256": _sha256(root / "ops" / "platforms.json")},
        "platform_state": {"path": "ops/.platform_state.json",
                           "sha256": _sha256(root / "ops" / ".platform_state.json")},
        "audit": {"path": "ops/swarm.py audit --json",
                  "verdict": str((audit or {}).get("verdict") or ""),
                  "error": audit_why},
        "dispatcher_state": {"path": "ops/.dispatcher_state.json",
                             "sha256": _sha256(root / "ops" / ".dispatcher_state.json")},
        "slot_policy": {"path": "ops/slot_policy.json",
                        "sha256": _sha256(root / "ops" / "slot_policy.json")},
    }
    payload = build_report(cfg, state, audit, dispatcher, policy, sources=sources)
    if audit_why:
        payload["audit_error"] = audit_why
    return payload


def _render_text(payload: dict[str, Any]) -> str:
    s = payload.get("summary") or {}
    lines = [
        f"通道盘点 {payload.get('verdict')}｜通道 {s.get('channels_total')}"
        f"｜健康 {s.get('healthy_count')}｜shell {s.get('shell_capable_healthy_count')}"
        f"｜pytest {s.get('pytest_capable_healthy_count')}",
        f"唯一健康={s.get('unique_healthy') or '-'}"
        f"｜唯一 shell={s.get('unique_shell_healthy') or '-'}"
        f"｜唯一 pytest={s.get('unique_pytest_healthy') or '-'}",
        "-" * 118,
        f"{'通道':<18}{'状态':<16}{'shell':>7}{'pytest':>7}{'健康':>6}"
        f"{'429风险':>9}{'今日':>11}{'限流':>5}",
        "-" * 118,
    ]
    for r in payload.get("channels") or []:
        healthy = {True: "yes", False: "no", None: "?"}[r.get("healthy")]
        used = f"{r.get('used_today')}/{r.get('daily_cap') or '?'}"
        lines.append(
            f"{str(r.get('id'))[:17]:<18}{str(r.get('status'))[:15]:<16}"
            f"{r.get('shell'):>7}{r.get('pytest'):>7}{healthy:>6}"
            f"{r.get('rate_limit_risk'):>9}{used:>11}"
            f"{(r.get('limited') if r.get('limited') is not None else '?'):>5}")
    for g in payload.get("gaps") or []:
        lines.append(f"- [{g['severity']}] {g['code']}：{g['detail']}")
    for w in payload.get("warnings") or []:
        lines.append(f"- [warn] {w['code']}：{w['detail']}")
    g = payload.get("global_rate_context") or {}
    if g.get("quota_probe_verdict") or g.get("dispatcher_max_parallel") is not None:
        lines.append(f"全局：dispatcher_max={g.get('dispatcher_max_parallel')}"
                     f"｜探针={g.get('quota_probe_verdict') or '-'}"
                     f"（2h 内={g.get('quota_probe_recent_2h')}）"
                     f"｜限流闸会压到 {g.get('rate_guard_would_cap')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="swarm 通道 shell/pytest 能力与 429 风险只读盘点")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--out", default="", help="把 JSON 写到指定路径（唯一的写盘行为）")
    ap.add_argument("--audit-json", default="", help="复用已落盘的 audit JSON，避免再跑子进程")
    ap.add_argument("--root", default=str(ROOT), help="项目根（测试/演练用）")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    if args.audit_json:
        audit = _load_json(Path(args.audit_json))
        if not isinstance(audit, dict):
            print(f"读不到 audit JSON：{args.audit_json}", file=sys.stderr)
            return 1
        cfg = _load_json(root / "ops" / "platforms.json")
        state = _load_json(root / "ops" / ".platform_state.json")
        dispatcher = _load_json(root / "ops" / ".dispatcher_state.json")
        policy = _load_json(root / "ops" / "slot_policy.json")
        payload = build_report(cfg, state, audit, dispatcher, policy, sources={
            "platforms": {"path": "ops/platforms.json",
                          "sha256": _sha256(root / "ops" / "platforms.json")},
            "audit": {"path": str(Path(args.audit_json)), "verdict": str(audit.get("verdict") or ""),
                      "error": ""},
        })
    else:
        payload = collect(root)

    text = json.dumps(payload, ensure_ascii=False, indent=2) if args.json else _render_text(payload)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out)
        print(f"已写 {out}", file=sys.stderr)
    return 2 if payload.get("verdict") == "critical" else 0


if __name__ == "__main__":
    raise SystemExit(main())
