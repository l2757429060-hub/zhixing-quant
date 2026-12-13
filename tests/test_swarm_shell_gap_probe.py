"""swarm 通道 shell/pytest 能力与 429 风险只读探针的单测。

三档覆盖验收口径：
1. 缺字段：配置缺 caps/enabled/daily_cap/id 时不崩，标 unknown + config_incomplete；
2. 全健康：多条健康且 shell/pytest 充足时不报单点；
3. 单健康：只剩一条健康通道时点名唯一者，并同时报 channel_single_point / shell_capability_gap。
另覆盖 429 风险分级、裸 429 不误伤、以及 CLI 只读不改配置。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import swarm_shell_gap_probe as P  # noqa: E402

NOW = datetime(2026, 12, 8, 10, 0, 0)


def _ch(cid: str, *, caps=("write", "shell", "long"), enabled=True, cap=300,
        note: str = "", **kw) -> dict:
    row = {"id": cid, "platform": cid.split(":")[0], "account": "main",
           "caps": list(caps), "cost": 1.0, "daily_cap": cap,
           "enabled": enabled, "priority": 20, "note": note}
    row.update(kw)
    return row


def _audit(healthy, blocked=(), shell=None) -> dict:
    shell = list(shell if shell is not None else healthy)
    return {
        "verdict": "critical" if len(healthy) <= 1 else "ok",
        "channels": {
            "ok": True,
            "healthy": [{"id": x, "cap": 300, "used": 0} for x in healthy],
            "blocked": [{"id": k, "why": v} for k, v in blocked],
            "healthy_count": len(healthy),
            "shell_capable": shell,
            "shell_capable_count": len(shell),
            "daily_cap_sum": 300 * len(healthy),
            "top_cap_share": 1.0 if len(healthy) == 1 else 1 / max(1, len(healthy)),
        },
    }


def _runtime(*, ok=0, fail=0, limited=0, used=0, cooldown="", reason="") -> dict:
    return {"ok": ok, "fail": fail, "limited": limited, "timeout": 0, "auth_bad": 0,
            "last_reason": reason, "cooldown_until": cooldown,
            "used": {"2026-12-08": used}}


def _by_id(payload: dict, cid: str) -> dict:
    return next(r for r in payload["channels"] if r["id"] == cid)


def test_缺字段不崩且标unknown():
    cfg = {"channels": [
        {"id": "a:main", "enabled": True},                 # 缺 caps/platform/daily_cap
        {"caps": ["shell"], "enabled": True},              # 缺 id
    ]}
    out = P.build_report(cfg, {"channels": {}}, _audit(["a:main"]), now=NOW)

    assert out["summary"]["config_incomplete"] is True
    assert "config_incomplete" in out["summary"]["warnings"]
    a = _by_id(out, "a:main")
    assert a["caps"] is None and a["caps_known"] is False
    assert a["shell"] == "unknown" and a["pytest"] == "unknown"
    assert a["daily_cap"] is None and a["used_ratio"] is None
    assert {"platform", "caps", "daily_cap"} <= set(a["missing_fields"])
    missing = next(r for r in out["channels"] if r["id"] == "<missing:id>")
    assert "id" in missing["missing_fields"]
    assert missing["rate_limit_risk"] == "unknown"


def test_全健康三通道不报单点():
    cfg = {"channels": [_ch("a:main"), _ch("b:main"), _ch("c:main")]}
    state = {"channels": {
        "a:main": _runtime(ok=5, used=10),
        "b:main": _runtime(ok=5, used=10),
        "c:main": _runtime(ok=5, used=10),
    }}
    out = P.build_report(cfg, state, _audit(["a:main", "b:main", "c:main"]),
                         {"max_parallel": 8}, {"max_parallel": 8}, now=NOW)

    s = out["summary"]
    assert out["verdict"] == "ok"
    assert s["healthy_count"] == 3 and s["shell_capable_healthy_count"] == 3
    assert s["pytest_capable_healthy_count"] == 3
    assert s["unique_healthy"] == "" and s["unique_shell_healthy"] == ""
    assert out["gaps"] == []
    assert all(r["rate_limit_risk"] == "low" for r in out["channels"])
    assert out["concurrency_snapshot"]["slot_policy_max_parallel"] == 8
    assert out["concurrency_snapshot"]["probe_modified_concurrency"] is False


def test_单健康点名唯一通道并报两项critical():
    cfg = {"channels": [_ch("a:main"), _ch("b:main"), _ch("c:main")]}
    state = {"channels": {x: _runtime(ok=1, used=1) for x in ("a:main", "b:main", "c:main")}}
    audit = _audit(["b:main"], blocked=[("a:main", "冷却 600s"), ("c:main", "未安装")],
                   shell=["b:main"])
    out = P.build_report(cfg, state, audit, now=NOW)

    s = out["summary"]
    assert out["verdict"] == "critical"
    assert s["unique_healthy"] == "b:main"
    assert s["unique_shell_healthy"] == "b:main"
    assert s["unique_pytest_healthy"] == "b:main"
    codes = [g["code"] for g in out["gaps"]]
    assert "channel_single_point" in codes
    assert "shell_capability_gap" in codes
    assert _by_id(out, "a:main")["status"] == "冷却 600s"
    assert _by_id(out, "a:main")["healthy"] is False


def test_429风险分级且裸429不误伤():
    cfg = {"channels": [
        _ch("doubao:main"),
        _ch("dsh:main"),
        _ch("qwen:main", caps=("write",)),
        _ch("noh:main", note="q-429 任务 1429 行，不是限流"),
    ]}
    state = {"channels": {
        "doubao:main": _runtime(ok=6, fail=19, limited=22, used=8,
                                cooldown="2026-12-08T11:00:00",
                                reason="Error: Too many requests. (error code 710022004)"),
        "dsh:main": _runtime(ok=3, fail=2, limited=4, used=10),
        "qwen:main": _runtime(fail=42, used=8),
    }}
    out = P.build_report(cfg, state, _audit(["dsh:main"]), now=NOW)

    doubao = _by_id(out, "doubao:main")
    assert doubao["rate_limit_risk"] == "high"
    assert any("冷却中" in r for r in doubao["rate_limit_reasons"])
    assert any("429" in r for r in doubao["rate_limit_reasons"])
    dsh = _by_id(out, "dsh:main")
    assert dsh["rate_limit_risk"] == "medium"
    assert any("历史限流 4 次" in r for r in dsh["rate_limit_reasons"])
    qwen = _by_id(out, "qwen:main")
    assert qwen["shell"] == "no" and qwen["pytest"] == "no"
    noh = _by_id(out, "noh:main")
    assert noh["rate_limit_risk"] == "unknown"   # 裸 "q-429"/"1429" 不能触发 429 风险
    assert noh["rate_limit_reasons"] == ["无运行时记录，无法判断 429 史"]


def test_audit缺失时健康为unknown而不是false():
    cfg = {"channels": [_ch("a:main")]}
    out = P.build_report(cfg, {"channels": {}}, None, now=NOW)
    row = _by_id(out, "a:main")
    assert row["healthy"] is None and row["health_source"] == "unknown"
    assert "audit_unavailable" in out["summary"]["warnings"]
    assert row["shell"] == "yes"   # 能力来自配置，不因 audit 缺失而抹掉


def test_cli只读不改配置且能落机器可读产物(tmp_path):
    ops = tmp_path / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    cfg = {"version": 1, "channels": [_ch("a:main"), _ch("b:main")]}
    state = {"channels": {"a:main": _runtime(ok=1, used=1), "b:main": _runtime(ok=1, used=1)}}
    disp = {"max_parallel": 8, "quota_probe": {"at": "2026-12-08T09:30:00",
                                               "verdict": "rate_limited"}}
    policy = {"max_parallel": 8}
    files = {
        ops / "platforms.json": cfg,
        ops / ".platform_state.json": state,
        ops / ".dispatcher_state.json": disp,
        ops / "slot_policy.json": policy,
    }
    for path, data in files.items():
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(_audit(["a:main"], shell=["a:main"]),
                                     ensure_ascii=False), encoding="utf-8")
    before = {p: p.read_bytes() for p in files}
    out_path = tmp_path / "report.json"

    rc = P.main(["--root", str(tmp_path), "--audit-json", str(audit_path),
                 "--json", "--out", str(out_path)])

    assert rc == 2   # 单健康 → critical
    after = {p: p.read_bytes() for p in files}
    assert before == after, "探针不得改写配置/状态/策略"
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema"] == P.SCHEMA
    assert payload["summary"]["unique_healthy"] == "a:main"
    assert payload["channels"][0]["pytest"] == "yes"
