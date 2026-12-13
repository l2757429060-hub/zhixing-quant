"""webui/gateway.py 的来源校验（CSRF / DNS rebinding）测试。

背景：网关只监听 127.0.0.1，但浏览器里任何页面都能对本机发「简单请求」（POST + text/plain 不触发预检），
而 /internal/command 会真的起回测；DNS rebinding 还能让攻击者域名解析到 127.0.0.1 后读到响应。
所以写接口按 Origin/Referer 只放行本机来源，非浏览器客户端（不带 Origin）照旧放行。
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


def test_origin_allowed_matrix():
    assert gateway.origin_allowed(None)                      # curl / cmd_bot
    assert gateway.origin_allowed("http://127.0.0.1:8090")
    assert gateway.origin_allowed("http://localhost:8090")
    assert gateway.origin_allowed("https://LOCALHOST")
    assert not gateway.origin_allowed("null")                # file:// / sandboxed iframe
    assert not gateway.origin_allowed("https://evil.example")
    assert not gateway.origin_allowed("http://127.0.0.1.evil.example")
    assert not gateway.origin_allowed("http://192.168.1.9:8090")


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

    def post(self, path: str, origin: str | None, body: bytes = b"{}"):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=body, method="POST")
        req.add_header("Content-Type", "text/plain")  # 故意用「简单请求」的写法
        if origin:
            req.add_header("Origin", origin)
        return self._open(req)

    def get(self, path: str, origin: str | None = None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}")
        if origin:
            req.add_header("Origin", origin)
        return self._open(req)

    @staticmethod
    def _open(req):
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:  # 4xx/5xx 走异常
            return exc.code, exc.read()


def test_post_from_foreign_origin_is_403():
    with _Server() as srv:
        code, body = srv.post("/internal/command", "https://evil.example",
                              json.dumps({"text": "帮我选股"}).encode())
        assert code == 403
        assert "origin" in body.decode()


def test_post_without_origin_still_works():
    with _Server() as srv:
        # 不存在的路径：证明请求穿过了来源校验、落到路由层才 404
        code, _ = srv.post("/no-such-route", None)
        assert code == 404


def test_internal_get_from_foreign_origin_is_403():
    with _Server() as srv:
        code, _ = srv.get("/internal/health", "https://evil.example")
        assert code == 403


def test_local_origin_and_plain_get_pass():
    with _Server() as srv:
        code, body = srv.get("/healthz", "http://127.0.0.1:8090")
        assert code == 200
        assert json.loads(body.decode())["ok"] is True


def test_request_works_when_stderr_is_none(monkeypatch):
    """pythonw 下 sys.stderr 为 None：父类 log_message 写 stderr 会抛 AttributeError，请求被直接断开。

    实测 8090 网关由 start_gateway.vbs（pythonw）拉起后，GET /healthz、/history 全部 RemoteDisconnected。
    """
    monkeypatch.setattr(sys, "stderr", None)
    with _Server() as srv:
        code, body = srv.get("/healthz")
        assert code == 200
        assert json.loads(body.decode())["ok"] is True
