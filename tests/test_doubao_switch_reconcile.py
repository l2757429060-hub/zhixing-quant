"""doubao 换号账实核对（只读）的单测。

覆盖验收口径：
1. 一致样本：active_doubao、最近 switch、enabled 三者对齐 → 无差异；
2. 坏样本「有 switch 记录但 config 未启用」→ switch_but_disabled + active_disabled +
   no_enabled_doubao 三条 critical；
3. 其它断点：active 指向配置外通道、switches 指向未知通道、多通道同时启用、
   启用通道与 active 不一致；
4. 历史旧号被停用不误报；非 doubao 通道不参与核对；
5. CLI 只读：跑完两份事实源字节不变；拒绝 --out 覆盖事实源；输入缺失返回 1。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import doubao_switch_reconcile as R  # noqa: E402

NOW = datetime(2026, 12, 8, 8, 0, 0)


def _ch(cid: str, *, enabled: bool = False, account: str = "", note: str = "") -> dict:
    return {
        "id": cid,
        "platform": cid.split(":")[0],
        "account": account or cid.split(":")[1],
        "caps": ["write"],
        "cost": 1.0,
        "daily_cap": 500,
        "enabled": enabled,
        "priority": 10,
        "note": note,
    }


def _cfg(*channels: dict) -> dict:
    return {"version": 1, "channels": list(channels)}


def _sw(cid: str, at: str = "2026-12-08T07:42:24") -> dict:
    return {"channel": cid, "at": at, "account": cid.split(":")[1], "before": {}}


def _state(active: str = "", switches: list[dict] | None = None) -> dict:
    return {"active_doubao": active, "switches": switches or [], "channels": {}}


def _codes(payload: dict) -> set[str]:
    return {d["code"] for d in payload["differences"]}


def _diff(payload: dict, code: str) -> dict:
    return next(d for d in payload["differences"] if d["code"] == code)


def test_一致样本无差异():
    cfg = _cfg(_ch("doubao:main"), _ch("doubao:backup", enabled=True))
    state = _state("doubao:backup", [_sw("doubao:backup")])

    out = R.build_report(cfg, state, now=NOW)

    assert out["schema"] == "doubao_switch_reconcile/v1"
    assert out["verdict"] == "ok"
    assert out["differences"] == []
    assert out["summary"]["consistent"] is True
    assert out["summary"]["enabled"] == ["doubao:backup"]
    assert out["summary"]["active_doubao"] == "doubao:backup"
    assert out["summary"]["last_switch"]["channel"] == "doubao:backup"


def test_有switch记录但config未启用是坏样本():
    # 真机形态：state 已换到 backup 且写了 switch，但两个 doubao 都是 enabled=false
    cfg = _cfg(_ch("doubao:main"), _ch("doubao:backup"))
    state = _state("doubao:backup", [_sw("doubao:backup")])

    out = R.build_report(cfg, state, now=NOW)

    assert out["verdict"] == "critical"
    assert {"switch_but_disabled", "active_disabled", "no_enabled_doubao"} <= _codes(out)
    d = _diff(out, "switch_but_disabled")
    assert d["severity"] == "critical"
    assert d["channel"] == "doubao:backup"
    assert "未启用" in d["detail"]
    assert out["summary"]["critical_count"] == len(
        [x for x in out["differences"] if x["severity"] == "critical"])
    assert out["summary"]["consistent"] is False


def test_active指向配置外通道():
    cfg = _cfg(_ch("doubao:main", enabled=True))
    state = _state("doubao:ghost", [_sw("doubao:main")])

    out = R.build_report(cfg, state, now=NOW)

    assert out["verdict"] == "critical"
    assert {"active_missing", "enabled_not_active"} <= _codes(out)
    assert _diff(out, "active_missing")["channel"] == "doubao:ghost"


def test_最近switch指向未知通道():
    cfg = _cfg(_ch("doubao:main", enabled=True))
    state = _state("doubao:main", [_sw("doubao:ghost")])

    out = R.build_report(cfg, state, now=NOW)

    assert out["verdict"] == "critical"
    assert {"switch_unknown_channel", "stale_active"} <= _codes(out)
    assert _diff(out, "switch_unknown_channel")["channel"] == "doubao:ghost"


def test_多条doubao同时启用():
    cfg = _cfg(_ch("doubao:main", enabled=True), _ch("doubao:backup", enabled=True))
    state = _state("doubao:backup", [_sw("doubao:backup")])

    out = R.build_report(cfg, state, now=NOW)

    assert out["verdict"] == "critical"
    assert "multi_enabled" in _codes(out)
    assert _diff(out, "multi_enabled")["channels"] == ["doubao:main", "doubao:backup"]


def test_启用通道与active不一致():
    cfg = _cfg(_ch("doubao:main", enabled=True), _ch("doubao:backup"))
    state = _state("", [])

    out = R.build_report(cfg, state, now=NOW)

    assert out["verdict"] == "critical"
    assert "enabled_not_active" in _codes(out)
    assert _diff(out, "enabled_not_active")["channels"] == ["doubao:main"]


def test_历史switch旧号已停用不误报():
    # 先换到 backup，再换回 main：backup 的 switch 是历史，停用属正常收尾
    cfg = _cfg(_ch("doubao:main", enabled=True), _ch("doubao:backup"))
    state = _state("doubao:main", [
        _sw("doubao:backup", "2026-12-08T07:42:24"),
        _sw("doubao:main", "2026-12-08T08:30:00"),
    ])

    out = R.build_report(cfg, state, now=NOW)

    assert out["verdict"] == "ok"
    assert out["differences"] == []
    assert out["summary"]["switch_count"] == 2


def test_非doubao通道不参与核对():
    cfg = _cfg(_ch("dsh:main", enabled=True), _ch("qwen:main", enabled=True))
    state = _state("", [])

    out = R.build_report(cfg, state, now=NOW)

    assert out["summary"]["doubao_channels"] == 0
    assert out["summary"]["enabled"] == []
    assert out["verdict"] == "warn"
    assert _codes(out) == {"no_doubao_channel"}


def test_cli只读不改事实源(tmp_path):
    (tmp_path / "ops").mkdir()
    cfg = _cfg(_ch("doubao:main"), _ch("doubao:backup", enabled=True))
    state = _state("doubao:backup", [_sw("doubao:backup")])
    config_path = tmp_path / "ops" / "platforms.json"
    state_path = tmp_path / "ops" / ".platform_state.json"
    config_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    before = (config_path.read_bytes(), state_path.read_bytes())

    out_path = tmp_path / "diff.json"
    rc = R.main(["--root", str(tmp_path), "--out", str(out_path)])

    assert rc == 0
    assert (config_path.read_bytes(), state_path.read_bytes()) == before
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["verdict"] == "ok"
    assert written["sources"]["platforms"]["sha256"]


def test_拒绝out覆盖事实源(tmp_path):
    (tmp_path / "ops").mkdir()
    config_path = tmp_path / "ops" / "platforms.json"
    state_path = tmp_path / "ops" / ".platform_state.json"
    config_path.write_text("{}", encoding="utf-8")
    state_path.write_text("{}", encoding="utf-8")

    rc = R.main(["--root", str(tmp_path), "--out", str(config_path)])

    assert rc == 1
    assert config_path.read_text(encoding="utf-8") == "{}"


def test_输入缺失返回1并输出error_json(tmp_path, capsys):
    rc = R.main(["--root", str(tmp_path)])

    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "error"
