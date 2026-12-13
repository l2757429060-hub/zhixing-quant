"""tests/test_watchdog_gateway_restart.py — q-535：8090 控制面网关的掉线自愈。

前提（q-524 只读取证）：8090 掉线 ≥13h42m，watchdog 每 5 分钟把 ``legacy_8090`` 记成
false 却没有任何重启分支，于是「掉线」被当成常态报了一整天。本文件守三条边界：

1. **幂等**：端口一直在听 → 完全不拉进程（``not-needed``，主循环 action 为空）；
2. **闭则起一次**：端口闭 → 起一次 ``webui/gateway.py --port 8090``，起完回探为 true；
3. **失败不重试风暴**：起进程抛错 / 回探超时 / 缺脚本缺解释器 → 只报原因，本 tick 内
   只尝试一次（下一次巡检再看），绝不连拉多个进程。

全部打桩：假 ``port_open`` + 假 ``Popen``，不起真网关、不读真 data/logs。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_watchdog_gateway_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()


class _Port:
    """假端口探针：按序列返回，末尾值保持（记录调用次数）。"""

    def __init__(self, seq):
        self.seq = list(seq)
        self.calls: list[int] = []

    def __call__(self, port, timeout=1.0):
        self.calls.append(port)
        idx = min(len(self.calls) - 1, len(self.seq) - 1)
        return self.seq[idx]


def _noop_sleep(_seconds):
    return None


def _prepare(monkeypatch, tmp_path, seq):
    """把真要落盘的路径与进程启动全换成桩，返回 (假端口, 拉起记录)。"""
    monkeypatch.setattr(wd, "LOGS", tmp_path)
    monkeypatch.setattr(wd, "GATEWAY_SCRIPT", tmp_path / "webui" / "gateway.py")
    monkeypatch.setattr(wd, "PY", tmp_path / "python.exe")
    monkeypatch.setattr(wd, "time", type("T", (), {"time": staticmethod(lambda: 0.0),
                                                    "sleep": staticmethod(_noop_sleep)}))
    probe = _Port(seq)
    spawned: list[list[str]] = []

    def _popen(cmd, **kwargs):
        spawned.append(list(cmd))
        return object()

    monkeypatch.setattr(wd.subprocess, "Popen", _popen)
    return probe, spawned


def _make_paths(tmp_path):
    (tmp_path / "webui").mkdir(parents=True, exist_ok=True)
    (tmp_path / "webui" / "gateway.py").write_text("# stub\n", encoding="utf-8")
    (tmp_path / "python.exe").write_text("", encoding="utf-8")


# ── 1. 端口一直听：不拉起 ───────────────────────────────────────────────────────


def test_port_open_never_spawns(monkeypatch, tmp_path):
    probe, spawned = _prepare(monkeypatch, tmp_path, [True])
    _make_paths(tmp_path)
    monkeypatch.setattr(wd, "port_open", probe)

    up, action = wd.gateway_up_or_restart()
    assert (up, action) == (True, "")
    assert spawned == []
    # 只探一次，不停留
    assert probe.calls == [wd.LEGACY_PORT]


def test_restart_gateway_is_idempotent_when_listening(monkeypatch, tmp_path):
    probe, spawned = _prepare(monkeypatch, tmp_path, [True])
    _make_paths(tmp_path)
    monkeypatch.setattr(wd, "port_open", probe)

    ok, why = wd.restart_gateway(timeout_s=0)
    assert (ok, why) == (True, "not-needed")
    assert spawned == []


# ── 2. 端口闭：起一次并回探成功 ─────────────────────────────────────────────────


def test_closed_port_spawns_once_and_reprobe_succeeds(monkeypatch, tmp_path):
    # 主循环探一次(False) → restart 内幂等检查(False) → 回探(True)
    probe, spawned = _prepare(monkeypatch, tmp_path, [False, False, True])
    _make_paths(tmp_path)
    monkeypatch.setattr(wd, "port_open", probe)

    up, action = wd.gateway_up_or_restart()

    assert (up, action) == (True, "gateway:restarted")
    assert len(spawned) == 1
    cmd = spawned[0]
    assert cmd[0] == str(tmp_path / "python.exe")
    assert cmd[1] == str(tmp_path / "webui" / "gateway.py")
    assert cmd[2:] == ["--port", str(wd.LEGACY_PORT)]
    # 四次探测：主循环(闭) → restart 幂等检查(闭) → 回探(开) → 主循环收尾(开)
    assert probe.calls.count(wd.LEGACY_PORT) == 4


# ── 3. 失败只报一次，不重试风暴 ─────────────────────────────────────────────────


def test_spawn_error_reports_once_without_retry(monkeypatch, tmp_path):
    probe, spawned = _prepare(monkeypatch, tmp_path, [False])
    _make_paths(tmp_path)
    monkeypatch.setattr(wd, "port_open", probe)

    attempts: list[list[str]] = []

    def _boom(cmd, **kwargs):
        attempts.append(list(cmd))
        raise OSError("winerror 5")

    monkeypatch.setattr(wd.subprocess, "Popen", _boom)

    up, action = wd.gateway_up_or_restart()

    assert up is False
    assert action.startswith("gateway:spawn-failed:")
    # 一次失败只对应一次拉起尝试；本 tick 内不循环重试
    assert len(attempts) == 1
    assert spawned == []


def test_probe_timeout_gives_up_after_single_spawn(monkeypatch, tmp_path):
    probe, spawned = _prepare(monkeypatch, tmp_path, [False, False, False])
    _make_paths(tmp_path)
    monkeypatch.setattr(wd, "port_open", probe)

    monkeypatch.setattr(wd.subprocess, "Popen", lambda cmd, **k: spawned.append(list(cmd)))

    # timeout_s=0 → 回探循环一次都不进，直接判超时（不打真 sleep）
    ok, why = wd.restart_gateway(timeout_s=0)

    assert (ok, why) == (False, "restart-timeout")
    assert len(spawned) == 1


def test_missing_script_or_interpreter_does_not_spawn(monkeypatch, tmp_path):
    probe, spawned = _prepare(monkeypatch, tmp_path, [False])
    monkeypatch.setattr(wd, "port_open", probe)
    # 不建任何文件 → 解释器与脚本都不在
    ok, why = wd.restart_gateway(timeout_s=0)

    assert (ok, why) == (False, "gateway-missing")
    assert spawned == []
