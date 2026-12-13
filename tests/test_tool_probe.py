"""qwen_tuning/tool_probe.py 单测：健康探测、老师探测、research 取证、MCP 探测与报告落盘。

全部外部依赖假掉（requests / LLMClient / ToolBox / MCPClient / probe / research），
不启 8081、不起 MCP 子进程、不写真报告目录。
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from qwen_tuning import tool_probe as tp


class _Resp:
    def __init__(self, status):
        self.status_code = status


# ---------------------------------------------------------------- _health
def test_health_strips_v1_and_sets_timeout(monkeypatch):
    seen = {}

    def fake_get(url, timeout=None):
        seen["url"] = url
        seen["timeout"] = timeout
        return _Resp(200)

    monkeypatch.setattr("requests.get", fake_get)
    assert tp._health("http://127.0.0.1:8081/v1") is True
    assert seen == {"url": "http://127.0.0.1:8081/health", "timeout": 3}


def test_health_without_v1_suffix(monkeypatch):
    seen = {}

    def fake_get(url, timeout=None):
        seen["url"] = url
        return _Resp(200)

    monkeypatch.setattr("requests.get", fake_get)
    assert tp._health("http://127.0.0.1:8081") is True
    assert seen["url"] == "http://127.0.0.1:8081/health"


@pytest.mark.parametrize("status, expected", [(200, True), (404, False), (500, False)])
def test_health_status_mapping(monkeypatch, status, expected):
    monkeypatch.setattr("requests.get", lambda url, timeout=None: _Resp(status))
    assert tp._health("http://x/v1") is expected


def test_health_request_exception_false(monkeypatch):
    import requests

    def raiser(url, timeout=None):
        raise requests.RequestException("down")

    monkeypatch.setattr("requests.get", raiser)
    assert tp._health("http://x/v1") is False


# ---------------------------------------------------------------- _probe_teacher
class _FakeLLMClient:
    calls: list[dict] = []

    def __init__(self, **kw):
        _FakeLLMClient.calls.append(kw)


@pytest.fixture()
def fake_llm(monkeypatch):
    mod = types.ModuleType("utils.llm_client")
    mod.LLMClient = _FakeLLMClient
    monkeypatch.setitem(sys.modules, "utils.llm_client", mod)
    _FakeLLMClient.calls = []
    return _FakeLLMClient


def test_probe_teacher_builds_client_and_merges(monkeypatch, fake_llm):
    monkeypatch.setattr(tp, "probe", lambda client: {"mode": "native", "native_tools": True})
    out = tp._probe_teacher("http://t/v1", "qwen4")
    assert out == {"reachable": True, "mode": "native", "native_tools": True}
    assert fake_llm.calls == [
        {"provider": "local", "base_url": "http://t/v1", "model": "qwen4", "timeout": 60}
    ]


# ---------------------------------------------------------------- _run_research
class _FakeBox:
    instances: list["_FakeBox"] = []
    result: dict = {"ok": True}
    raise_in_execute = False

    def __init__(self, mcp_client=None):
        self.mcp_client = mcp_client
        self.closed = False
        self.executed: list[tuple] = []
        _FakeBox.instances.append(self)

    def execute(self, name, args=None):
        self.executed.append((name, args))
        if _FakeBox.raise_in_execute:
            raise RuntimeError("tool boom")
        return _FakeBox.result

    def close(self):
        self.closed = True


def _research_result(**kw):
    base = {
        "observations": [{"tool": "kb_search", "args": {"q": "x"}, "ok": True}],
        "steps": 2, "mode": "xml", "degraded": False, "error": "",
        "final_content": "F" * 400,
    }
    base.update(kw)
    return base


def test_run_research_maps_fields_and_closes(monkeypatch, fake_llm):
    _FakeBox.instances = []
    seen = {}

    def fake_research(client, system_prompt, idea, box, **kw):
        seen.update({"client": client, "system_prompt": system_prompt, "idea": idea, "box": box, **kw})
        return _research_result(finish_reason="stop")

    monkeypatch.setattr(tp, "ToolBox", _FakeBox)
    monkeypatch.setattr(tp, "research", fake_research)
    out = tp._run_research("http://t/v1", "qwen4", "换个思路")
    assert out["steps"] == 2 and out["mode"] == "xml"
    assert out["finish_reason"] == "stop"
    assert out["final_content_head"] == "F" * 300
    assert seen["idea"] == "换个思路"
    assert seen["max_steps"] == 3 and seen["max_tokens"] == 500
    assert "[TASK:factor_expr]" in seen["system_prompt"]
    assert _FakeBox.instances[0].closed is True


def test_run_research_none_final_content(monkeypatch, fake_llm):
    _FakeBox.instances = []
    monkeypatch.setattr(tp, "ToolBox", _FakeBox)
    monkeypatch.setattr(tp, "research", lambda *a, **k: _research_result(final_content=None))
    out = tp._run_research("http://t/v1", "qwen4", "i")
    assert out["final_content_head"] == ""
    assert out["finish_reason"] is None


def test_run_research_closes_box_on_error(monkeypatch, fake_llm):
    _FakeBox.instances = []

    def boom(*a, **k):
        raise RuntimeError("research 炸了")

    monkeypatch.setattr(tp, "ToolBox", _FakeBox)
    monkeypatch.setattr(tp, "research", boom)
    with pytest.raises(RuntimeError):
        tp._run_research("http://t/v1", "qwen4", "i")
    assert _FakeBox.instances[0].closed is True


# ---------------------------------------------------------------- _probe_mcp
class _FakeMCP:
    instances: list["_FakeMCP"] = []
    tools = [{"name": "tdx_quote"}, {"name": ""}, {}]
    connect_error: Exception | None = None
    init_error: Exception | None = None

    def __init__(self, command, timeout=30):
        if _FakeMCP.init_error:
            raise _FakeMCP.init_error
        self.command = command
        self.timeout = timeout
        self.closed = False
        _FakeMCP.instances.append(self)

    def connect(self):
        if _FakeMCP.connect_error:
            raise _FakeMCP.connect_error

    def tools_list(self):
        return _FakeMCP.tools

    def close(self):
        self.closed = True


def _mcp_env(monkeypatch):
    _FakeMCP.instances = []
    _FakeMCP.connect_error = None
    _FakeMCP.init_error = None
    _FakeBox.instances = []
    _FakeBox.result = {"code": "sh600519", "close": 1690.0}
    monkeypatch.setattr(tp, "MCPClient", _FakeMCP)
    monkeypatch.setattr(tp, "ToolBox", _FakeBox)
    monkeypatch.setattr(tp, "_tdx_installed", lambda: True)


def test_probe_mcp_happy(monkeypatch):
    _mcp_env(monkeypatch)
    out = tp._probe_mcp()
    assert out["installed"] is True and out["connected"] is True
    assert out["tool_count"] == 3
    assert out["tools"] == ["tdx_quote", "", ""]
    assert out["quote"] == {"code": "sh600519", "close": 1690.0}
    assert out["error"] is None
    client = _FakeMCP.instances[0]
    assert client.command[1:] == ["-m", "mcpServer"] and client.timeout == 30
    assert client.closed is True
    assert _FakeBox.instances[0].executed == [("tdx_quote", {"code": "sh600519"})]


def test_probe_mcp_connect_error(monkeypatch):
    from qwen_tuning.mcp_client import MCPError

    _mcp_env(monkeypatch)
    _FakeMCP.connect_error = MCPError("spawn failed")
    out = tp._probe_mcp()
    assert out["connected"] is False and out["tool_count"] == 0
    assert out["error"] == "MCPError: spawn failed"
    assert _FakeMCP.instances[0].closed is True


def test_probe_mcp_init_error_no_close(monkeypatch):
    from qwen_tuning.mcp_client import MCPError

    _mcp_env(monkeypatch)
    _FakeMCP.init_error = MCPError("bad command")
    out = tp._probe_mcp()
    assert out["error"] == "MCPError: bad command"
    assert _FakeMCP.instances == []


def test_probe_mcp_generic_error_truncated(monkeypatch):
    _mcp_env(monkeypatch)
    _FakeMCP.connect_error = RuntimeError("x" * 500)
    out = tp._probe_mcp()
    assert out["error"].startswith("RuntimeError: ")
    assert len(out["error"]) == 300


