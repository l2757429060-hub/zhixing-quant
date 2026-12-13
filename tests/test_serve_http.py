"""qwen_tuning/serve.py 单测（下）：HTTP Handler 的应答契约与 main 的启动装配。

用假 self 直接调用 Handler 的未绑定方法，不 bind 端口、不起线程、不加载模型；
main 里的 load / ThreadingHTTPServer 全部假掉。
"""
from __future__ import annotations

import json
import sys
import types

import pytest

from qwen_tuning import serve


# ---------------------------------------------------------------- fakes
class _WFile:
    def __init__(self):
        self.data = b""

    def write(self, chunk):
        self.data += chunk


class _RFile:
    def __init__(self, body=b""):
        self.body = body
        self.read_calls = []

    def read(self, n=-1):
        self.read_calls.append(n)
        return self.body[:n] if n >= 0 else self.body


class _Handler:
    """Handler 方法只用到这些属性；_json 以绑定方法挂上。"""

    def __init__(self, path="/", headers=None, body=b""):
        self.path = path
        self.headers = headers or {}
        self.rfile = _RFile(body)
        self.wfile = _WFile()
        self.status = None
        self.sent = []
        self._json = types.MethodType(serve.Handler._json, self)

    def send_response(self, status):
        self.status = status

    def send_header(self, key, value):
        self.sent.append((key, value))

    def end_headers(self):
        pass

    def payload(self):
        return json.loads(self.wfile.data.decode("utf-8"))


def _post(path, payload, monkeypatch, *, raw=None, generate=None):
    body = raw if raw is not None else json.dumps(payload).encode("utf-8")
    fake = _Handler(path=path, headers={"Content-Length": str(len(body))}, body=body)
    monkeypatch.setattr(serve, "generate", generate or (lambda messages, max_tokens, temperature: "答案"))
    serve.Handler.do_POST(fake)
    return fake


# ---------------------------------------------------------------- _json
def test_json_headers_and_utf8_body(monkeypatch):
    fake = _Handler()
    serve.Handler._json(fake, 200, {"msg": "中文"})
    body = fake.wfile.data
    assert fake.status == 200
    assert ("Content-Type", "application/json; charset=utf-8") in fake.sent
    assert ("Content-Length", str(len(body))) in fake.sent
    assert body == '{"msg": "中文"}'.encode("utf-8")


# ---------------------------------------------------------------- do_GET
@pytest.mark.parametrize("path", ["/health", "/v1/health"])
def test_get_health(path):
    fake = _Handler(path=path)
    serve.Handler.do_GET(fake)
    assert fake.status == 200
    assert fake.payload() == {"status": "ok", "model": "qwen35-4b-lora"}


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_get_models(path):
    fake = _Handler(path=path)
    serve.Handler.do_GET(fake)
    assert fake.status == 200
    assert fake.payload() == {
        "object": "list",
        "data": [{"id": "qwen35-4b-lora", "object": "model"}],
    }


@pytest.mark.parametrize("path", ["/", "/v1/unknown", "/chat/completions"])
def test_get_unknown_404(path):
    fake = _Handler(path=path)
    serve.Handler.do_GET(fake)
    assert fake.status == 404
    assert fake.payload() == {"error": "not found"}


# ---------------------------------------------------------------- do_POST
@pytest.mark.parametrize("path", ["/", "/v1/completions"])
def test_post_wrong_path_404_without_reading_body(path, monkeypatch):
    fake = _post(path, {"messages": [{"role": "user", "content": "hi"}]}, monkeypatch)
    assert fake.status == 404
    assert fake.payload() == {"error": "not found"}
    assert fake.rfile.read_calls == []


@pytest.mark.parametrize("payload", [{}, {"messages": []}, {"messages": None}])
def test_post_empty_messages_500(payload, monkeypatch):
    fake = _post("/v1/chat/completions", payload, monkeypatch)
    assert fake.status == 500
    assert fake.payload()["error"] == {"message": "messages 不能为空", "type": "server_error"}


def test_post_invalid_json_500(monkeypatch):
    fake = _post("/v1/chat/completions", None, monkeypatch, raw=b"{oops")
    assert fake.status == 500
    assert fake.payload()["error"]["type"] == "server_error"


def test_post_bad_max_tokens_500(monkeypatch):
    fake = _post("/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                       "max_tokens": "abc"}, monkeypatch)
    assert fake.status == 500


def test_post_defaults(monkeypatch):
    seen = {}

    def fake_generate(messages, max_tokens, temperature):
        seen.update(messages=messages, max_tokens=max_tokens, temperature=temperature)
        return "ok"

    _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]},
          monkeypatch, generate=fake_generate)
    assert seen == {"messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 512, "temperature": 0.0}


def test_post_explicit_params(monkeypatch):
    seen = {}

    def fake_generate(messages, max_tokens, temperature):
        seen.update(max_tokens=max_tokens, temperature=temperature)
        return "ok"

    _post("/v1/chat/completions",
          {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "temperature": 0.3},
          monkeypatch, generate=fake_generate)
    assert seen == {"max_tokens": 64, "temperature": 0.3}


def test_post_zero_max_tokens_falls_back(monkeypatch):
    seen = {}

    def fake_generate(messages, max_tokens, temperature):
        seen["max_tokens"] = max_tokens
        return "ok"

    _post("/v1/chat/completions",
          {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
          monkeypatch, generate=fake_generate)
    assert seen["max_tokens"] == 512


def test_post_success_schema(monkeypatch):
    fake = _post("/v1/chat/completions",
                 {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.1},
                 monkeypatch, generate=lambda *a: "答案")
    body = fake.payload()
    assert fake.status == 200
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    assert isinstance(body["created"], int)
    assert body["model"] == "qwen35-4b-lora"
    assert body["choices"] == [{
        "index": 0,
        "message": {"role": "assistant", "content": "答案"},
        "finish_reason": "stop",
    }]
    assert body["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert isinstance(body["elapsed_s"], float)
    assert body["elapsed_s"] >= 0


def test_post_generate_exception_500(monkeypatch):
    def boom(*a):
        raise RuntimeError("显存不足")

    fake = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]},
                 monkeypatch, generate=boom)
    assert fake.status == 500
    assert fake.payload()["error"]["message"] == "显存不足"


# ---------------------------------------------------------------- log_message
def test_log_message_format(capsys):
    serve.Handler.log_message(None, "POST %s", "/v1/chat/completions")
    line = capsys.readouterr().out.strip()
    assert line.startswith("[") and line.endswith("] POST /v1/chat/completions")
    assert len(line.split("]")[0]) == 9  # "[HH:MM:SS"


# ---------------------------------------------------------------- main
class _Server:
    def __init__(self, addr, handler):
        _Server.addr = addr
        _Server.handler = handler
        _Server.served = False

    def serve_forever(self):
        _Server.served = True


def _run_main(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(serve, "load", lambda model, adapter: seen.update(model=model, adapter=adapter))
    monkeypatch.setattr(serve, "ThreadingHTTPServer", _Server)
    serve.main()
    return seen


def test_main_defaults(monkeypatch, capsys):
    seen = _run_main(monkeypatch, ["serve.py"])
    assert seen == {"model": serve.DEFAULT_MODEL, "adapter": str(serve.DEFAULT_ADAPTER)}
    assert _Server.addr == ("127.0.0.1", 8082)
    assert _Server.handler is serve.Handler
    assert _Server.served is True
    out = capsys.readouterr().out
    assert "loading" in out and "ready http://127.0.0.1:8082/v1" in out


def test_main_no_adapter(monkeypatch):
    seen = _run_main(monkeypatch, ["serve.py", "--no-adapter"])
    assert seen["adapter"] is None


def test_main_custom_args(monkeypatch):
    seen = _run_main(monkeypatch, [
        "serve.py", "--model", "M2", "--adapter", "A2", "--host", "0.0.0.0", "--port", "9000",
    ])
    assert seen == {"model": "M2", "adapter": "A2"}
    assert _Server.addr == ("0.0.0.0", 9000)

