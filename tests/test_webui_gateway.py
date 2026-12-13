"""webui/gateway.py 控制面（/internal/*、/api/*）认证与来源校验回归测试（q-080，q-089 改默认强制）。

钉住五件事：
  1. /internal/* 默认强制 token：未配置 WEBUI_GATEWAY_TOKEN 时 503（fail-closed），
     配置后缺 token 一律 401；只有显式 WEBUI_ALLOW_UNAUTHENTICATED=1 才退回旧行为；
  2. token 支持 X-Gateway-Token 与 Authorization: Bearer 两种写法，错了就拒绝；
  3. Host 不是本机（DNS rebinding）或 Sec-Fetch-Site: cross-site 的请求 403，哪怕 token 正确；
  4. 只读的 /api/history 和浏览器代理路径不受 token 影响——不给前端加锁；
  5. 503 与 401 要能分开：前者是网关没配 token（配置问题），后者是调用方没带/带错（客户端问题）。
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

WEBUI = Path(__file__).resolve().parents[1] / "webui"
sys.path.insert(0, str(WEBUI))

import gateway  # noqa: E402

TOKEN = "q080-test-token"


def test_host_allowed_matrix():
    assert gateway.host_allowed("127.0.0.1:8090")
    assert gateway.host_allowed("localhost:8090")
    assert gateway.host_allowed("[::1]:8090")
    assert gateway.host_allowed(None)  # 非浏览器客户端不带 Host，沿用旧行为
    assert not gateway.host_allowed("evil.example:8090")
    assert not gateway.host_allowed("127.0.0.1.evil.example")


def test_cross_site_request_only_blocks_browser_marker():
    assert gateway.cross_site_request("cross-site")
    assert gateway.cross_site_request("CROSS-SITE")
    assert not gateway.cross_site_request("same-origin")
    assert not gateway.cross_site_request("none")
    assert not gateway.cross_site_request(None)


def test_token_allowed_matrix(monkeypatch):
    monkeypatch.delenv(gateway.TOKEN_ENV, raising=False)
    monkeypatch.delenv(gateway.OPTOUT_ENV, raising=False)
    assert not gateway.token_allowed({})  # 未配置且未 opt-out：默认拒绝（fail-closed）
    monkeypatch.setenv(gateway.OPTOUT_ENV, "1")
    assert gateway.token_allowed({})  # 显式 opt-out 才退回旧行为
    monkeypatch.delenv(gateway.OPTOUT_ENV, raising=False)
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    assert not gateway.token_allowed({})
    assert not gateway.token_allowed({"X-Gateway-Token": "wrong"})
    assert gateway.token_allowed({"X-Gateway-Token": TOKEN})
    assert gateway.token_allowed({"Authorization": f"Bearer {TOKEN}"})
    assert gateway.token_allowed({"Authorization": f"bearer {TOKEN}"})
    assert not gateway.token_allowed({"Authorization": "Basic abc"})


class _Server:
    def __init__(self):
        from http.server import ThreadingHTTPServer
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), gateway.Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, method: str, path: str, *, body: bytes | None = None,
                headers: dict | None = None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=body, method=method)
        for key, value in (headers or {}).items():
            req.add_header(key, value)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:  # 4xx/5xx 走异常
            return exc.code, exc.read()


def test_internal_get_requires_token_once_configured(monkeypatch):
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    with _Server() as srv:
        code, _ = srv.request("GET", "/internal/health")
        assert code == 401
        code, body = srv.request("GET", "/internal/health",
                                 headers={"X-Gateway-Token": TOKEN})
        assert code == 200
        assert json.loads(body.decode())["ok"] is True


def test_internal_get_fails_closed_when_token_unconfigured(monkeypatch):
    monkeypatch.delenv(gateway.TOKEN_ENV, raising=False)
    monkeypatch.delenv(gateway.OPTOUT_ENV, raising=False)
    with _Server() as srv:
        code, body = srv.request("GET", "/internal/health")
        assert code == 503
        assert "not configured" in json.loads(body.decode())["error"]
        code, _ = srv.request("GET", "/internal/result")
        assert code == 503  # 只读控制面同样拒绝：漏配 token 不等于开放


def test_internal_get_passes_without_token_when_explicitly_opted_out(monkeypatch):
    monkeypatch.delenv(gateway.TOKEN_ENV, raising=False)
    monkeypatch.setenv(gateway.OPTOUT_ENV, "1")
    with _Server() as srv:
        code, body = srv.request("GET", "/internal/health")
        assert code == 200
        assert json.loads(body.decode())["ok"] is True


def test_internal_write_rejects_bad_token_without_side_effect(monkeypatch, tmp_path):
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    pending = tmp_path / "pending.txt"
    pending.write_text("待补发", "utf-8")
    monkeypatch.setattr(gateway, "PENDING_FILE", pending)
    with _Server() as srv:
        code, _ = srv.request("POST", "/internal/pending/clear", body=b"{}",
                              headers={"X-Gateway-Token": "wrong"})
        assert code == 401
        assert pending.exists()  # 被拒时不能产生副作用

        code, body = srv.request("POST", "/internal/pending/clear", body=b"{}",
                                 headers={"Authorization": f"Bearer {TOKEN}"})
        assert code == 200
        assert json.loads(body.decode())["ok"] is True
        assert not pending.exists()


def test_internal_command_without_token_never_reaches_command(monkeypatch):
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    seen: list[str] = []
    monkeypatch.setattr(gateway, "command",
                        lambda text, source, user=None: seen.append(text) or {"reply": "ok"})
    with _Server() as srv:
        code, _ = srv.request("POST", "/internal/command",
                              body=json.dumps({"text": "帮我选股"}).encode(),
                              headers={"Content-Type": "application/json"})
        assert code == 401
        assert seen == []


def test_internal_command_with_token_reaches_command(monkeypatch):
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    seen: list[str] = []
    monkeypatch.setattr(gateway, "command",
                        lambda text, source, user=None: seen.append(text) or {"reply": "ok"})
    with _Server() as srv:
        code, body = srv.request("POST", "/internal/command",
                                 body=json.dumps({"text": "帮我选股"}).encode(),
                                 headers={"Content-Type": "application/json",
                                          "X-Gateway-Token": TOKEN})
        assert code == 200
        assert seen == ["帮我选股"]
        assert json.loads(body.decode())["reply"] == "ok"


def test_host_spoof_is_403_even_with_valid_token(monkeypatch):
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    with _Server() as srv:
        code, body = srv.request("GET", "/internal/health",
                                 headers={"Host": "evil.example",
                                          "X-Gateway-Token": TOKEN})
        assert code == 403
        assert "host" in json.loads(body.decode())["error"]


def test_sec_fetch_site_cross_site_is_403(monkeypatch):
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    with _Server() as srv:
        code, body = srv.request("GET", "/internal/health",
                                 headers={"Sec-Fetch-Site": "cross-site"})
        assert code == 403
        assert "cross-site" in json.loads(body.decode())["error"]


def test_foreign_origin_still_403_with_valid_token(monkeypatch):
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    with _Server() as srv:
        code, _ = srv.request("GET", "/internal/health",
                              headers={"Origin": "https://evil.example",
                                       "X-Gateway-Token": TOKEN})
        assert code == 403


def test_api_history_stays_readable_with_token_configured(monkeypatch):
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    with _Server() as srv:
        code, body = srv.request("GET", "/api/history")
        assert code == 200
        assert "items" in json.loads(body.decode())


def test_non_control_post_keeps_token_out_of_the_way(monkeypatch):
    monkeypatch.setenv(gateway.TOKEN_ENV, TOKEN)
    with _Server() as srv:
        code, _ = srv.request("POST", "/no-such-route", body=b"{}")
        assert code == 404  # 过了闸，落到路由层 404——浏览器代理路径不受 token 影响
