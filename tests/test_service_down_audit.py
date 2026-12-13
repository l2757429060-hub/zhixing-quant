"""tests/test_service_down_audit.py — 服务掉线只读归因的判定口径（q-524）

覆盖验收要求的三态（端口在听 / 进程在但端口闭 / 均无），外加：
    - 端口被外部进程占用（port_conflict_foreign）
    - 8081 按设计停机（idle_by_design，不能被当成故障）
    - system_health 旧判定与实测不一致（stale 标记）
    - 只读红线：脚本里没有 Popen/taskkill 这类“顺手拉起服务”的路径
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import service_down_audit as S  # noqa: E402

GATEWAY = next(s for s in S.SPECS if s.key == "legacy_8090")
TEACHER = next(s for s in S.SPECS if s.key == "teacher_8081")
DASH = next(s for s in S.SPECS if s.key == "dashboard_8091")

NOW_LOGS = S.LogEvidence(path="x.log", last_line="[12-07 00:09:09] 网关启动 http://127.0.0.1:8090",
                         mtime="2026-12-07T00:09:09", scanned=10)


def _classify(spec, *, listening, owner_pid=None, procs=(), logs=None, health=None, manifest=None):
    return S.classify(
        spec, listening=listening, owner_pid=owner_pid, procs=list(procs),
        logs=logs or S.LogEvidence(), health_says=health, manifest=manifest or {},
    )


def test_port_listening_is_up():
    procs = [S.Proc(4242, r'"pythonw.exe" "webui\gateway.py" --port 8090')]
    r = _classify(GATEWAY, listening=True, owner_pid=4242, procs=procs, health=True)
    assert r.verdict == "up"
    assert r.ok
    assert r.mismatch is False
    assert r.recovery == ""


def test_process_alive_but_port_closed():
    procs = [S.Proc(4242, r'"pythonw.exe" "webui\gateway.py" --port 8090')]
    r = _classify(GATEWAY, listening=False, procs=procs)
    assert r.verdict == "process_alive_port_closed"
    assert not r.ok
    assert r.expected_pids == [4242]
    assert r.recovery  # 给人工恢复命令，但不执行


def test_neither_process_nor_port():
    r = _classify(GATEWAY, listening=False, procs=[])
    assert r.verdict == "down_unsupervised"
    assert not r.ok
    assert "没有守护" in r.attribution

    r2 = _classify(DASH, listening=False, procs=[])
    assert r2.verdict == "process_missing"
    assert not r2.ok


def test_foreign_listener_is_port_conflict():
    procs = [S.Proc(999, r'"D:\Tools\other\server.exe" --port 8090')]
    r = _classify(GATEWAY, listening=True, owner_pid=999, procs=procs)
    assert r.verdict == "port_conflict_foreign"
    assert not r.ok
    assert "pid=999" in r.attribution


def test_teacher_idle_by_design_is_not_failure():
    manifest = {"completed": True, "done": 2000, "target": 2000,
                "finished_at": "2026-12-07T12:22:48+08:00"}
    logs = S.LogEvidence(path="distill_window.log", last_line="[12-07 12:22:49] 老师已停止", idle_hit=True)
    r = _classify(TEACHER, listening=False, procs=[], logs=logs, manifest=manifest)
    assert r.verdict == "idle_by_design"
    assert r.ok, "设计停机不能被算成掉线，否则每天误报十几次"
    assert "2000/2000" in r.attribution


def test_teacher_without_manifest_evidence_stays_down():
    r = _classify(TEACHER, listening=False, procs=[], logs=S.LogEvidence())
    assert r.verdict == "process_missing"
    assert not r.ok


def test_health_snapshot_mismatch_is_flagged():
    procs = [S.Proc(4242, r'python.exe "webui\gateway.py"')]
    r = _classify(GATEWAY, listening=True, owner_pid=4242, procs=procs, health=False)
    assert r.verdict == "up"
    assert r.mismatch is True


def test_log_evidence_picks_newest_and_counts_fingerprints(tmp_path):
    old = tmp_path / "svc_20261206.err"
    new = tmp_path / "svc_20261207.err"
    old.write_text("old\n", encoding="utf-8")
    new.write_text("start\nPermissionError: [WinError 32] 占用\nTraceback (most recent call last):\n",
                   encoding="utf-8")
    import os, time
    os.utime(old, (time.time() - 86400, time.time() - 86400))
    ev = S.read_log_evidence(("svc_*.err",), tmp_path, tail=10)
    assert Path(ev.path).name == new.name
    assert "PermissionError" in ev.error_hits
    assert ev.fatal_hits == []          # 日志轮转失败不是致命，不能据此判崩
    assert ev.last_line.startswith("Traceback")


def test_json_output_and_exit_code(monkeypatch, capsys, tmp_path):
    procs = [S.Proc(4242, r'python.exe -m qwen_tuning.web_dashboard --port 8091')]
    fake = [
        _classify(DASH, listening=True, owner_pid=4242, procs=procs),
        _classify(GATEWAY, listening=False, procs=[]),
    ]
    monkeypatch.setattr(S, "audit", lambda **kw: fake)
    health = tmp_path / "health.json"
    health.write_text(json.dumps({"ts": "2026-12-07T13:44:04", "ports": {}}), encoding="utf-8")
    rc = S.main(["--json", "--health", str(health), "--manifest", str(tmp_path / "none.json")])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 2, "有无法解释的掉线要给出非零退出码"
    assert payload["unexplained"] == ["legacy_8090"]
    assert payload["services"][0]["ok"] is True


def test_render_keeps_recovery_but_marks_not_executed():
    procs = [S.Proc(4242, r'python.exe -m qwen_tuning.web_dashboard --port 8091')]
    rs = [_classify(GATEWAY, listening=False, procs=[]), _classify(DASH, listening=True, owner_pid=4242, procs=procs)]
    text = S.render(rs, "2026-12-07T13:44:04")
    assert "恢复命令（未执行）" in text
    assert "结论: 1/2 可解释" in text


def test_script_never_starts_services():
    src = (ROOT / "scripts" / "service_down_audit.py").read_text(encoding="utf-8")
    for forbidden in ("Popen", "taskkill", "Start-Process", "restart_dashboard("):
        assert forbidden not in src, f"只读脚本里不该出现 {forbidden}"
