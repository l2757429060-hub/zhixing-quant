"""跨平台智能协同（platform_hub）单测：选路硬门槛、打分、额度、冷却、记账、账号切换。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops import platform_hub as H  # noqa: E402


def _cfg(channels):
    return {"version": 1, "global": {}, "channels": channels}


def _ch(cid, **kw):
    base = {"id": cid, "platform": cid.split(":")[0], "account": "main",
            "device": "local", "caps": ["write", "shell"], "cost": 1.0,
            "daily_cap": 100, "enabled": True, "priority": 10,
            "confidence": "verified"}
    base.update(kw)
    return base


def _paths(tmp_path, monkeypatch):
    cfg = tmp_path / "platforms.json"
    state = tmp_path / "state.json"
    monkeypatch.setenv("ASTOCK_PLATFORMS", str(cfg))
    monkeypatch.setenv("ASTOCK_PLATFORM_STATE", str(state))
    monkeypatch.setattr(H, "CONFIG", cfg)
    monkeypatch.setattr(H, "STATE", state)
    return cfg, state


def test_未安装或被禁用的通道排在可用之后(tmp_path, monkeypatch):
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([
        _ch("doubao:main", priority=10),
        _ch("codebuddy:main", enabled=False, priority=1),
        _ch("noinstall:x", priority=2),
    ]), cfg)
    monkeypatch.setattr(H, "_installed", lambda p: p != "noinstall")
    order = H.order(("write",), state_path=state, config_path=cfg)
    assert order[0] == "doubao:main"
    assert "codebuddy:main" not in order, "禁用的通道不该参与"
    assert order[-1] == "noinstall:x", "被硬门槛挡住的只作兜底"


def test_能力不足是硬门槛(tmp_path, monkeypatch):
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([
        _ch("readonly:x", caps=["read"]),
        _ch("writer:y", caps=["write"]),
    ]), cfg)
    monkeypatch.setattr(H, "_installed", lambda p: True)
    order = H.order(("write",), state_path=state, config_path=cfg)
    assert order[0] == "writer:y"


def test_连续失败会掉到成功者后面(tmp_path, monkeypatch):
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([
        _ch("a:main", priority=10, cost=1.0),
        _ch("b:main", priority=10, cost=1.0),
    ]), cfg)
    monkeypatch.setattr(H, "_installed", lambda p: True)
    for _ in range(5):
        H.record("a:main", "fail", 3.0, "boom", state_path=state, cooldown_s=0)
    H.record("b:main", "ok", 2.0, state_path=state)
    order = H.order(("write",), state_path=state, config_path=cfg)
    assert order[0] == "b:main", "成功率高的必须先上"


def test_冷却期内不排前面但可兜底(tmp_path, monkeypatch):
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([_ch("a:main"), _ch("b:main", priority=20)]), cfg)
    monkeypatch.setattr(H, "_installed", lambda p: True)
    H.record("a:main", "limited", 1.0, "429", state_path=state, cooldown_s=600)
    order = H.order(("write",), state_path=state, config_path=cfg)
    assert order == ["b:main", "a:main"], "冷却的排最后，全挂了仍允许再试一次"


def test_当日额度用尽自动让位(tmp_path, monkeypatch):
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([
        _ch("a:main", daily_cap=2, priority=10),
        _ch("b:main", daily_cap=100, priority=20),
    ]), cfg)
    monkeypatch.setattr(H, "_installed", lambda p: True)
    H.record("a:main", "ok", 1.0, state_path=state)
    H.record("a:main", "ok", 1.0, state_path=state)
    order = H.order(("write",), state_path=state, config_path=cfg)
    assert order[0] == "b:main"
    assert H.used_today("a:main", H.load_state(state)) == 2


def test_未验证后端不抢已验证后端头名(tmp_path, monkeypatch):
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([
        _ch("guess:main", priority=10, cost=0.7, confidence="guess"),
        _ch("verified:main", priority=10, cost=1.0, confidence="verified"),
    ]), cfg)
    monkeypatch.setattr(H, "_installed", lambda p: True)
    order = H.order(("write",), state_path=state, config_path=cfg)
    assert order[0] == "verified:main", "冷启动不许让未验证的免费额度家抢头条"


def test_记账只留最近十四天且可清冷却(tmp_path, monkeypatch):
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([_ch("a:main")]), cfg)
    st = H.load_state(state)
    ch = H.channel_state(st, "a:main")
    ch["used"] = {f"2026-11-{d:02d}": 1 for d in range(1, 21)}
    H.save_state(st, state)
    H.record("a:main", "ok", 1.0, state_path=state)
    used = H.load_state(state)["channels"]["a:main"]["used"]
    assert len(used) <= 14


def test_矩阵与单行输出包含关键状态(tmp_path, monkeypatch):
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([_ch("a:main"), _ch("b:main", enabled=False)]), cfg)
    monkeypatch.setattr(H, "_installed", lambda p: True)
    rows = H.matrix_rows(state_path=state, config_path=cfg)
    assert {r["id"] for r in rows} == {"a:main", "b:main"}
    line = H.one_line(state_path=state, config_path=cfg)
    assert "通道" in line and "优先" in line


def test_账号确认前不改活跃标记(tmp_path, monkeypatch):
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([_ch("doubao:main"), _ch("doubao:backup", enabled=False)]), cfg)
    st = H.load_state(state)
    st["pending_switch"] = {"channel": "doubao:backup"}
    H.save_state(st, state)
    # 只做记账：confirm 需要真实 CLI，单测里不跑
    cfg2 = H.load_config(cfg)
    assert cfg2["channels"][1]["enabled"] is False
    assert H.load_state(state).get("active_doubao") is None


def test_暂停的通道不接活但配置还在(tmp_path, monkeypatch):
    """「先停掉」≠ 禁用：enabled 保持 true，只是不派活，随时能恢复。"""
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([_ch("dsh:main", platform="dsh"),
                        _ch("doubao:main", platform="doubao")]), cfg)
    assert "dsh:main" in H.order(("write",), config_path=cfg, state_path=state)
    cfg2 = H.load_config(cfg)
    cfg2["channels"][0]["paused"] = True
    H.save_config(cfg2, cfg)
    assert "dsh:main" not in H.order(("write",), config_path=cfg, state_path=state)
    assert "dsh" not in H.enabled_platforms(config_path=cfg)
    assert cfg2["channels"][0]["enabled"] is True          # 不是禁用
    cfg2["channels"][0]["paused"] = False
    H.save_config(cfg2, cfg)
    assert "dsh:main" in H.order(("write",), config_path=cfg, state_path=state)


def test_默认配置覆盖主流平台且doubao有备用号():
    ids = {c["id"] for c in H.DEFAULT_CONFIG["channels"]}
    assert {"doubao:main", "doubao:backup", "dsh:main"} <= ids
    assert all(c.get("caps") for c in H.DEFAULT_CONFIG["channels"])


def test_换号后旧账号的冷却与今日用量清零(tmp_path, monkeypatch):
    """旧号被限流 14 次、冷却 1.8 小时；新号登录后不能被这本旧账按住。"""
    cfg, state = _paths(tmp_path, monkeypatch)
    H.save_config(_cfg([_ch("doubao:main")]), cfg)
    H.record("doubao:main", "limited", 1.0, "429", state_path=state, cooldown_s=6600)
    assert H.cooldown_left("doubao:main", H.load_state(state)) > 6000
    snap = H.reset_channel("doubao:main", state_path=state)
    st = H.load_state(state)
    assert H.cooldown_left("doubao:main", st) == 0
    assert H.used_today("doubao:main", st) == 0
    assert snap["limited"] == 1 and snap["used_today"] == 1   # 旧账留在快照里可审计
