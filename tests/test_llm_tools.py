"""utils.llm_client 工具调用支持的离线回归测试（不发真实网络请求）。"""
import json

import pytest

from utils.llm_client import (
    LLMClient,
    LLMError,
    LLMResponse,
    parse_tool_arguments,
    run_tool_loop,
)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text or json.dumps(self._payload, ensure_ascii=False)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, post_responses=None):
        self.post_responses = list(post_responses or [])
        self.calls = []
        self.trust_env = True

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json})
        if not self.post_responses:
            raise AssertionError("没有预置响应")
        item = self.post_responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def get(self, url, timeout=None):
        return FakeResponse(200, {"status": "ok"})


def _ok_payload(content="你好", tool_calls=None):
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message, "finish_reason": "stop"}], "usage": {}}


def _make_client(session):
    return LLMClient(
        provider="local", base_url="http://127.0.0.1:9/v1", model="m", session=session
    )


# ---------- 请求体兼容 ----------

def test_chat_without_tools_payload_has_no_tool_fields():
    session = FakeSession([FakeResponse(200, _ok_payload())])
    client = _make_client(session)
    client.chat("hi")
    payload = session.calls[0]["json"]
    assert "tools" not in payload
    assert "tool_choice" not in payload
    assert "parallel_tool_calls" not in payload


def test_chat_with_tools_injects_fields_verbatim():
    session = FakeSession([FakeResponse(200, _ok_payload())])
    client = _make_client(session)
    tools = [{"type": "function", "function": {"name": "ping", "parameters": {}}}]
    client.chat(
        "hi", tools=tools, tool_choice="auto", parallel_tool_calls=False,
    )
    payload = session.calls[0]["json"]
    assert payload["tools"] == tools
    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is False


def test_tool_choice_nested_function_passthrough():
    session = FakeSession([FakeResponse(200, _ok_payload())])
    client = _make_client(session)
    choice = {"type": "function", "function": {"name": "ping"}}
    client.chat("hi", tools=[], tool_choice=choice)
    assert session.calls[0]["json"]["tool_choice"] == choice


# ---------- 响应解析 ----------

def test_response_parses_tool_calls_and_keeps_raw_arguments():
    raw_calls = [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "ping", "arguments": '{"code": "sh600519"}'},
    }]
    session = FakeSession([FakeResponse(200, _ok_payload("", tool_calls=raw_calls))])
    resp = _make_client(session).chat("hi")
    assert resp.tool_calls == [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "ping", "arguments": '{"code": "sh600519"}'},
    }]
    assert resp.tool_args() == {"code": "sh600519"}


def test_parse_tool_arguments_failure_does_not_raise():
    assert parse_tool_arguments({"function": {"arguments": "not-json"}}) == {}
    assert parse_tool_arguments({"function": {"arguments": None}}) == {}
    # 服务端直接回对象也能兜底
    assert parse_tool_arguments({"function": {"arguments": {"a": 1}}}) == {"a": 1}


def test_empty_content_with_tool_calls_is_allowed():
    raw_calls = [{
        "id": "c2", "type": "function",
        "function": {"name": "f", "arguments": "{}"},
    }]
    session = FakeSession([FakeResponse(200, _ok_payload("", tool_calls=raw_calls))])
    resp = _make_client(session).chat("hi")
    assert resp.tool_calls and resp.content == ""


# ---------- run_tool_loop ----------

class StubClient:
    """按脚本依次返回响应的假 LLM 客户端。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def chat(self, messages, tools=None, **kwargs):
        self.requests.append({"messages": messages, "tools": tools, "kwargs": kwargs})
        return self.responses.pop(0)


def _resp(content="最终答案", tool_calls=None):
    return LLMResponse(
        content=content, provider="local", model="m", elapsed_s=0.1,
        tool_calls=tool_calls or [], finish_reason="stop",
    )


def test_run_tool_loop_executes_calls_and_appends_tool_messages():
    call = {
        "id": "call_9", "type": "function",
        "function": {"name": "ping", "arguments": '{"code": "sh600519"}'},
    }
    stub = StubClient([_resp("", [call]), _resp("最终答案")])
    seen = []

    def executor(name, args):
        seen.append((name, args))
        return {"ok": True, "price": 1513.0}

    out = run_tool_loop(stub, [{"role": "user", "content": "行情"}], [{"spec": 1}], executor)
    assert seen == [("ping", {"code": "sh600519"})]
    assert out["steps"] == 1
    roles = [m["role"] for m in out["messages"]]
    assert "assistant" in roles and "tool" in roles
    tool_msg = next(m for m in out["messages"] if m["role"] == "tool")
    assert tool_msg["tool_call_id"] == "call_9"
    assert json.loads(tool_msg["content"])["price"] == 1513.0
    assert out["observations"][0]["ok"] is True
    assert out["finish_reason"] == "stop"


def test_run_tool_loop_survives_executor_exception():
    call = {
        "id": "call_x", "type": "function",
        "function": {"name": "boom", "arguments": "{}"},
    }
    stub = StubClient([_resp("", [call]), _resp("最终答案")])

    def executor(name, args):
        raise RuntimeError("工具炸了")

    out = run_tool_loop(stub, [{"role": "user", "content": "x"}], [], executor)
    assert out["observations"][0]["ok"] is False
    assert "error" in out["observations"][0]["result"]
    # 异常后仍能拿到第二轮正常回复，循环没中断
    assert out["messages"][-1]["content"] == "最终答案"


def test_run_tool_loop_stops_without_tool_calls():
    stub = StubClient([_resp("一次性回答")])
    out = run_tool_loop(stub, [{"role": "user", "content": "x"}], [], lambda n, a: {})
    assert out["steps"] == 0
    assert out["observations"] == []
