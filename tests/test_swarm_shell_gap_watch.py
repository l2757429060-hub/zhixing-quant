"""swarm 第二通道恢复验收器（q-886）的单测。

验收口径三档：
1. ``1 -> 2``：基线 1 条健康 shell，当前 2 条 → rc=0 并打印新增 ``b:main``；
2. 全健康：当前 3 条全 shell → rc=0；
3. audit 缺失：健康 unknown → 不冒充恢复，按 shell=0 判 rc=2 并写明 audit 缺失。

另覆盖：仍为 1 条时逐条列缺 shell 原因、基线不可用 rc=1、summary/channels
自相矛盾 rc=1、CLI 只读且只写显式 ``--out``、真基线文件可读。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import swarm_shell_gap_probe as P  # noqa: E402
from scripts import swarm_shell_gap_watch as W  # noqa: E402

NOW = datetime(2026, 12, 8, 10, 0, 0)

SHELL = ("write", "shell", "long")


def _ch(cid: str, *, caps=SHELL, enabled=True, cap=300, note: str = "", **kw) -> dict:
    row = {"id": cid, "platform": cid.split(":")[0], "account": "main",
           "caps": list(caps), "cost": 1.0, "daily_cap": cap,
           "enabled": enabled, "priority": 20, "note": note}
    row.update(kw)
    return row


def _audit(healthy, blocked=(), shell=None) -> dict:
    shell = list(shell if shell is not None else healthy)
    return {
        "verdict": "ok" if len(healthy) >= 2 else "critical",
        "channels": {
            "ok": True,
            "healthy": [{"id": x, "cap": 300, "used": 0} for x in healthy],
            "blocked": [{"id": k, "why": v} for k, v in blocked],
            "healthy_count": len(healthy),
            "shell_capable": shell,
            "shell_capable_count": len(shell),
        },
    }


def _payload(*channels, audit=None) -> dict:
    cfg = {"channels": list(channels)}
    return P.build_report(cfg, {"channels": {}}, audit, now=NOW)


def test_1到2_rc0并打印新增通道():
    baseline = _payload(_ch("a:main"), audit=_audit(["a:main"]))
    current = _payload(_ch("a:main"), _ch("b:main"), audit=_audit(["a:main", "b:main"]))

    out = W.evaluate(baseline, current, baseline_path="baseline.json")

    assert baseline["summary"]["shell_capable_healthy_count"] == 1
    assert out["rc"] == 0 and out["verdict"] == "pass"
    assert out["current"]["shell_capable_healthy_count"] == 2
    assert out["newly_added_shell"] == ["b:main"]
    assert out["missing_shell"] == []
    text = W._render_text(out)
    assert "新增 shell 通道" in text and "b:main" in text


def test_全健康三通道_rc0():
    baseline = _payload(_ch("a:main"), audit=_audit(["a:main"]))
    current = _payload(_ch("a:main"), _ch("b:main"), _ch("c:main"),
                       audit=_audit(["a:main", "b:main", "c:main"]))

    out = W.evaluate(baseline, current)

    assert out["rc"] == 0
    assert out["current"]["shell_capable_healthy_count"] == 3
    assert out["newly_added_shell"] == ["b:main", "c:main"]
    assert out["pytest"]["current_count"] == 3
    assert out["notes"] == []


def test_audit缺失_rc2且不冒充已恢复():
    baseline = _payload(_ch("a:main"), audit=_audit(["a:main"]))
    # audit=None → probe 把 enabled 通道的健康标成 unknown，shell 计数为 0。
    current = _payload(_ch("a:main"), _ch("b:main"), audit=None)

    out = W.evaluate(baseline, current)

    assert out["rc"] == 2 and out["verdict"] == "gap"
    assert out["current"]["shell_capable_healthy_count"] == 0
    reasons = {m["id"]: m["reason"] for m in out["missing_shell"]}
    assert set(reasons) == {"a:main", "b:main"}
    assert all("健康未知" in r and "audit" in r for r in reasons.values())
    assert any("audit" in n for n in out["notes"])
    assert "缺 shell 的通道" in W._render_text(out)


def test_仍为1条_rc2并逐条列出缺shell原因():
    cfg = [
        _ch("doubao:main", enabled=False),
        _ch("doubao:backup", enabled=False),
        _ch("dsh:main"),
        _ch("qwen:main", caps=("write",), enabled=True),
        _ch("codebuddy:main", enabled=False),
    ]
    payload = _payload(*cfg, audit=_audit(["dsh:main"]))

    out = W.evaluate(payload, payload)

    assert out["rc"] == 2
    assert out["newly_added_shell"] == []
    reasons = {m["id"]: m["reason"] for m in out["missing_shell"]}
    assert reasons["doubao:main"] == "未启用（enabled=false）"
    assert reasons["qwen:main"].startswith("缺 shell 能力")
    assert "write" in reasons["qwen:main"]
    assert "dsh:main" not in reasons
    assert len(reasons) == 4


def test_基线不可用_rc1():
    current = _payload(_ch("a:main"), audit=_audit(["a:main"]))

    out = W.evaluate({}, current)

    assert out["rc"] == 1 and out["verdict"] == "unknown"
    assert "基线不可用" in out["error"]
    assert "无法验收" in " ".join(out["notes"])


def test_payload自相矛盾_rc1():
    current = _payload(_ch("a:main"), audit=_audit(["a:main"]))
    # 手动把 summary 改成 2 条，但 channels 里只有 1 条健康 shell。
    current["summary"]["shell_capable_healthy"] = ["a:main", "b:main"]
    current["summary"]["shell_capable_healthy_count"] = 2

    out = W.evaluate(current, current)

    assert out["rc"] == 1
    assert "自相矛盾" in out["error"]


def test_cli只读且只写显式out(tmp_path):
    ops = tmp_path / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    cfg_path = ops / "platforms.json"
    policy_path = ops / "slot_policy.json"
    cfg_path.write_text('{"version": 1, "channels": []}', encoding="utf-8")
    policy_path.write_text('{"max_parallel": 8}', encoding="utf-8")

    baseline = _payload(_ch("a:main"), audit=_audit(["a:main"]))
    current = _payload(_ch("a:main"), _ch("b:main"), audit=_audit(["a:main", "b:main"]))
    baseline_path = tmp_path / "baseline.json"
    probe_path = tmp_path / "probe.json"
    baseline_path.write_text(json.dumps(baseline, ensure_ascii=False), encoding="utf-8")
    probe_path.write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")
    out_path = tmp_path / "watch.json"
    before = {p: p.read_bytes() for p in (cfg_path, policy_path)}

    rc = W.main(["--root", str(tmp_path), "--baseline", str(baseline_path),
                 "--probe-json", str(probe_path), "--json", "--out", str(out_path)])

    assert rc == 0
    after = {p: p.read_bytes() for p in (cfg_path, policy_path)}
    assert before == after, "验收器不得改配置/并发策略"
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema"] == W.SCHEMA
    assert payload["newly_added_shell"] == ["b:main"]


def test_真基线可读且是q877_schema():
    payload = json.loads(W.DEFAULT_BASELINE.read_text(encoding="utf-8"))
    assert payload["schema"] == "swarm_shell_gap/v1"
    assert isinstance(payload["summary"]["shell_capable_healthy_count"], int)
    assert isinstance(payload["channels"], list) and payload["channels"]
