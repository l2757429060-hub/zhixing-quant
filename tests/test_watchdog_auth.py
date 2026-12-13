"""tests/test_watchdog_auth.py — q-107：watchdog 探控制面鉴权（无头 401 / 带头 200）。

只打本地桩（127.0.0.1 随机端口），不碰真实 8090 网关、不读真实 token；
测试里的 token 全部显式传入，不依赖这台机器上的环境变量/注册表。
"""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ops_watchdog_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()

TOKEN = "s3cr3t-under-test"


def _make_gateway(*, no_header_code: int = 401, with_header_code: int = 200,
                  expect_token: str = TOKEN):
    """起一个只有 /internal/health 的桩网关：带对 token 又按配置的码回，不带/带错一律 401。"""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.split("?")[0] != "/internal/health":
                self.send_response(404)
                self.end_headers()
                return
            got = (self.headers.get("X-Gateway-Token") or "").strip()
            if got == expect_token:
                code = with_header_code
            elif not got:
                code = no_header_code
            else:
                code = 401
            body = b'{"ok": true}'
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # noqa: A003
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_skipped_when_token_missing():
    """token 没配 = 判不了，记 skipped 而不是 fail（不能把「没配置」当成「鉴权坏了」）。"""
    state = wd.gateway_auth_state(base_url="http://127.0.0.1:1", token="")
    assert state["status"] == "skipped"
    assert state["no_header"] is None and state["with_header"] is None
    assert wd.TOKEN_ENV in state["why"]


def test_ok_when_gate_holds():
    """四道闸正常：无头 401、带头 200 → ok，差距为 0。"""
    srv, base = _make_gateway()
    try:
        state = wd.gateway_auth_state(base_url=base, token=TOKEN)
    finally:
        srv.shutdown()
        srv.server_close()
    assert state["status"] == "ok"
    assert state["no_header"] == 401 and state["with_header"] == 200
    assert state["url"] == base + "/internal/health"
    assert state["why"] == ""


def test_warn_when_no_header_lets_through():
    """无头也 200 = 控制面裸奔，必须 warn 并写清哪一半不符。"""
    srv, base = _make_gateway(no_header_code=200)
    try:
        state = wd.gateway_auth_state(base_url=base, token=TOKEN)
    finally:
        srv.shutdown()
        srv.server_close()
    assert state["status"] == "warn"
    assert "无头" in state["why"]
    assert state["no_header"] == 200
    assert state["with_header"] == 200


def test_warn_when_header_rejected():
    """带对头仍被 401 = 网关 token 与巡检用的不是同一个（配错/没重启），warn。"""
    srv, base = _make_gateway(expect_token="another-token")
    try:
        state = wd.gateway_auth_state(base_url=base, token=TOKEN)
    finally:
        srv.shutdown()
        srv.server_close()
    assert state["status"] == "warn"
    assert "带头" in state["why"]
    assert state["with_header"] == 401


def test_unreachable_when_port_closed():
    """端口没人听 = 无法判定，单独一档，不混进 ok/warn（免得把网关没起算成鉴权坏了）。"""
    probe = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = probe.server_address[1]
    probe.server_close()
    state = wd.gateway_auth_state(base_url=f"http://127.0.0.1:{port}", token=TOKEN, timeout=0.5)
    assert state["status"] == "unreachable"
    assert state["no_header"] is None and state["with_header"] is None


def test_token_prefers_process_env(monkeypatch):
    monkeypatch.setenv(wd.TOKEN_ENV, "  from-env  ")
    assert wd.gateway_token() == "from-env"


def test_gateway_base_honours_override_and_webui_port(monkeypatch):
    monkeypatch.setenv(wd.GATEWAY_URL_ENV, "http://127.0.0.1:9999/")
    assert wd.gateway_base() == "http://127.0.0.1:9999"
    monkeypatch.delenv(wd.GATEWAY_URL_ENV, raising=False)
    monkeypatch.setenv("WEBUI_PORT", "8123")
    assert wd.gateway_base() == "http://127.0.0.1:8123"
    monkeypatch.delenv("WEBUI_PORT", raising=False)
    assert wd.gateway_base() == f"http://127.0.0.1:{wd.LEGACY_PORT}"


def test_main_writes_gateway_auth_and_warning(tmp_path, monkeypatch):
    """快照必须带 gateway_auth；warn 时 watchdog.log 里要有一条 WARNING，而不是只藏在 JSON。"""
    monkeypatch.setattr(wd, "LOGS", tmp_path)
    monkeypatch.setattr(wd, "HEALTH", tmp_path / "system_health.json")
    monkeypatch.setattr(wd, "LINE_LOG", tmp_path / "watchdog.log")
    monkeypatch.setattr(wd, "LOCK", tmp_path / ".watchdog.lock")
    monkeypatch.setattr(wd, "port_open", lambda *a, **k: True)
    monkeypatch.setattr(wd, "restart_dashboard", lambda: (True, "noop"))
    monkeypatch.setattr(wd, "run_refill", lambda: "REFILL +0")
    monkeypatch.setattr(wd, "queue_state", lambda: {
        "done": 0, "pending": 3, "failed": 0, "running": None, "running_since": None})
    monkeypatch.setattr(wd, "distill_state", lambda: {
        "done": 0, "target": 100, "stale_h": 1.0, "last_ts": None, "teacher": True})
    monkeypatch.setattr(wd, "ledger_state_safe", lambda: {
        "status": "ok", "red": False, "latest_trade_date": "2026-12-04", "days_since": 0,
        "backfill": 0, "valid_candidates": 0, "picks": 0})
    monkeypatch.setattr(wd, "dispatcher_state_safe", lambda: {"status": "alive", "age_s": 5, "pid": 1})
    monkeypatch.setattr(wd, "gateway_auth_state", lambda: {
        "status": "warn", "why": "无头实得 200 ≠ 401",
        "url": "http://127.0.0.1:8090/internal/health",
        "no_header": 200, "with_header": 200, "expect": dict(wd.GATEWAY_EXPECT)})

    assert wd.main() == 0

    payload = json.loads((tmp_path / "system_health.json").read_text(encoding="utf-8"))
    assert payload["gateway_auth"]["status"] == "warn"
    log = (tmp_path / "watchdog.log").read_text(encoding="utf-8")
    assert "WARNING gateway_auth warn" in log
    assert "gw=warn" in log
