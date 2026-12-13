"""跨平台多智能体调度（swarm）单测：安全并发、车道配额、单点审计与接手清单。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops import swarm as S  # noqa: E402


def _mkroot(tmp_path: Path) -> Path:
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "rounds").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "logs").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _healthy(n: int, share: float = 1.0) -> dict:
    return {
        "ok": True,
        "healthy": [{"id": f"c{i}:main", "cap": 300, "used": 0} for i in range(n)],
        "blocked": [],
        "healthy_count": n,
        "daily_cap_sum": 300 * n if n else 0,
        "top_cap_share": share,
    }


def _item(i: str, status: str = "pending", files=None, priority: int = 2,
          lane: str | None = None, accept: str = "") -> dict:
    out = {"id": i, "status": status, "title": f"title-{i}", "priority": priority,
           "files": files or [], "created_at": "2026-12-07T00:00:00"}
    if lane:
        out["lane"] = lane
    if accept:
        out["accept"] = [accept]
    return out


def test_独立候选避开文件冲突与无声明上限():
    running = [_item("q-run", "in_progress", ["a.py"])]
    pending = [
        _item("q-a", files=["a.py"]),          # 与在跑冲突
        _item("q-b", files=["b.py"]),
        _item("q-c", files=[]),                # 无声明 1
        _item("q-d", files=[]),                # 无声明 2
    ]
    out = S.independent_set(pending, running, 4, undeclared_max=1)
    assert [i["id"] for i in out["selected"]] == ["q-b", "q-c"]
    assert any(h["id"] == "q-a" for h in out["holds"])


def test_车道配额含弹性且不把未分配当固定车道():
    policy = {"max_parallel": 8,
              "lanes": {"orchestrate": 1, "research": 2, "ops": 1},
              "elastic": 1, "elastic_priority": ["research", "ops"]}
    running = [_item("q-r", "in_progress", lane="research"),
               _item("q-x", "in_progress")]
    out = S.lane_capacity(policy, running)
    assert out["free"]["research"] == 2   # 1 空 + 弹性 1
    assert out["free"]["ops"] == 1
    assert out["unassigned_running"] == 1
    assert out["elastic_to"] == "research"


def test_限流探针会压安全并发并说明原因(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    _write(root / "ops" / "slot_policy.json", {
        "version": 2, "max_parallel": 8,
        "lanes": {"orchestrate": 1, "research": 3, "ops": 2},
        "elastic": 1, "elastic_priority": ["research"],
    })
    _write(root / "ops" / "queue.json", {"items": [
        _item("q-r1", "in_progress", files=["r1.py"]),
        _item("q-r2", "in_progress", files=["r2.py"]),
        _item("q-1", files=["a.py"]),
        _item("q-2", files=["b.py"]),
        _item("q-3", files=["c.py"]),
    ]})
    _write(root / "ops" / ".dispatcher_state.json", {
        "max_parallel": 2,
        "quota_probe": {"at": S._iso(), "verdict": "rate_limited"},
        "rate_backoff": {"until": ""},
    })
    monkeypatch.setattr(S, "_channel_health", lambda: _healthy(1))
    out = S.capacity(root, max_parallel=8)
    assert out["safe_width"] == 2
    assert any("rate_limited" in r or "配额探针" in r for r in out["reasons"])
    assert out["lanes"]["running"]["unassigned"] == 2


def test_限流探针带时区也不崩(tmp_path):
    """state 可能写 +08:00；naive now 相减会 TypeError，把整条 capacity 打崩。"""
    root = _mkroot(tmp_path)
    _write(root / "ops" / ".dispatcher_state.json", {
        "max_parallel": 2,
        "quota_probe": {"at": "2026-12-07T21:17:51+08:00", "verdict": "rate_limited"},
        "rate_backoff": {"until": "2026-12-07T23:17:51+08:00"},
    })
    from datetime import datetime
    out = S._rate_guard(root, now=datetime(2026, 12, 7, 22, 0, 0))
    assert out["cap"] == 2
    assert out["probe_at"].startswith("2026-12-07T21:17:51")


def test_单点审计同时抓通道与接手缺口(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    _write(root / "ops" / "slot_policy.json", {"max_parallel": 8,
          "lanes": {"orchestrate": 1, "research": 3, "ops": 2}, "elastic": 1})
    _write(root / "ops" / "queue.json", {"items": [
        _item("q-run", "in_progress", files=["a.py"]),
        _item("q-p", files=["b.py"]),
    ]})
    monkeypatch.setattr(S, "_channel_health", lambda: {
        "ok": True, "healthy": [{"id": "doubao:main"}], "blocked": [],
        "healthy_count": 1, "daily_cap_sum": 500, "top_cap_share": 1.0})
    monkeypatch.setattr(S, "_worklog_gaps", lambda root=root: [
        {"task": "q-run", "missing": ["next_actions"]}])
    out = S.audit(root)
    kinds = {r["kind"] for r in out["risks"]}
    assert out["verdict"] == "critical"
    assert "channel_single_point" in kinds
    assert "resume_gap" in kinds


def test_独立候选遵守车道空位():
    pending = [
        _item("q-o1", lane="ops", priority=1),
        _item("q-o2", lane="ops", priority=2),
        _item("q-r1", lane="research", priority=3),
    ]
    out = S.independent_set(pending, [], 3, lane_free={"ops": 1, "research": 1})
    assert [i["id"] for i in out["selected"]] == ["q-o1", "q-r1"]
    assert any(h["id"] == "q-o2" and "车道 ops 已满" in h["reason"] for h in out["holds"])


def test_接手清单每路都带胶囊命令(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    _write(root / "ops" / "slot_policy.json", {"max_parallel": 2,
          "lanes": {"orchestrate": 1, "research": 1, "ops": 1}, "elastic": 0})
    _write(root / "ops" / "queue.json", {"items": [
        _item("q-1", files=["a.py"], accept="产出文件存在"),
        _item("q-2", files=["b.py"]),
    ]})
    monkeypatch.setattr(S, "_channel_health", lambda: _healthy(1))
    monkeypatch.setattr(S, "_worklog_gaps", lambda root=root: [])
    out = S.manifest(root, max_parallel=2)
    assert out["max_agents"] == 2
    assert out["workers"][0]["capsule_cmd"] == "python ops/worklog.py capsule q-1"
    assert "--next" in out["workers"][0]["checkpoint_cmd"]


def test_交接配额覆盖策略默认(tmp_path):
    root = _mkroot(tmp_path)
    _write(root / "ops" / "slot_policy.json", {"max_parallel": 8,
          "lanes": {"orchestrate": 1, "research": 3, "ops": 2}, "elastic": 0})
    _write(root / "data" / "rounds" / "latest_handoff.json",
           {"supply_plan": [{"lane": "research", "count": 1},
                            {"lane": "ops", "count": 3}]})
    assert S.supply_plan(root) == {"research": 1, "ops": 3}


# ---- 预交接：单点审计既不误报「没有交接」，也不把快照当定稿 ----------------------

def _audit_root(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    _write(root / "ops" / "queue.json", {"items": [_item("q-p", files=["b.py"])]})
    monkeypatch.setattr(S, "_channel_health", lambda: _healthy(2))
    monkeypatch.setattr(S, "_worklog_gaps", lambda root=root: [])
    return root


def test_单点审计_有轮次无交接报handoff_single_point(tmp_path, monkeypatch):
    root = _audit_root(tmp_path, monkeypatch)
    (root / "data" / "rounds" / "round-001").mkdir(parents=True, exist_ok=True)
    kinds = {r["kind"] for r in S.audit(root)["risks"]}
    assert "handoff_single_point" in kinds
    assert "handoff_partial" not in kinds


def test_单点审计_预交接不算定稿(tmp_path, monkeypatch):
    root = _audit_root(tmp_path, monkeypatch)
    (root / "data" / "rounds" / "round-004").mkdir(parents=True, exist_ok=True)
    _write(root / "data" / "rounds" / "latest_handoff.json",
           {"round": 4, "partial": True, "partial_at": "2026-12-08T01:20:00",
            "supply_plan": [{"lane": "research", "count": 5},
                            {"lane": "ops", "count": 2}]})
    risks = S.audit(root)["risks"]
    kinds = {r["kind"] for r in risks}
    assert "handoff_partial" in kinds      # 快照要标「未定稿」
    assert "handoff_single_point" not in kinds  # 但承接单点已消除
    detail = next(r["detail"] for r in risks if r["kind"] == "handoff_partial")
    assert "未定稿" in detail and "round-4" in detail
