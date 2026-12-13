"""qwen_tuning/tool_loop.py 的离线单测：假 client + 假 toolbox，不联网、不加载模型。"""
from __future__ import annotations

import pytest

from qwen_tuning import tool_loop as tl


class FakeResponse:
    def __init__(self, content="", tool_calls=None, finish_reason="stop"):
        self.content = content
        self.tool_calls = tool_calls or []
        self.finish_reason = finish_reason


class FakeClient:
    """按顺序吐预设响应；记录每次 chat 的 messages 与 kwargs。"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeToolbox:
    def __init__(self, result=None, raises=None):
        self.calls = []
        self.result = result if result is not None else {"ok": True, "data": {"v": 1}}
        self.raises = raises

    def execute(self, name, args):
        self.calls.append((name, args))
        if self.raises is not None:
            raise self.raises
        return self.result


# ── probe ─────────────────────────────────────────────────────────────────

def test_probe_uses_cache():
    client = FakeClient([])  # 一旦发起请求就会 IndexError
    cache = {"mode": "xml", "native_tools": False, "error": None}
    assert tl.probe(client, cache) is cache
    assert client.calls == []


def test_probe_native_when_tools_accepted():
    client = FakeClient([FakeResponse(content="收到", tool_calls=[{"id": "c1"}], finish_reason="tool_calls")])
    got = tl.probe(client)
    assert got["mode"] == "native" and got["native_tools"] is True and got["error"] is None
    assert got["probe_emitted_call"] is True and got["probe_finish_reason"] == "tool_calls"
    assert client.calls[0]["kwargs"]["tools"] and client.calls[0]["kwargs"]["tool_choice"] == "auto"


@pytest.mark.parametrize("code,mode", [("400", "xml"), ("422", "xml"), ("连接失败", "json")])
def test_probe_error_codes_pick_mode(code, mode):
    client = FakeClient([tl.LLMError(f"HTTP {code}: 参数错误")])
    got = tl.probe(client)
    assert got["mode"] == mode and got["native_tools"] is False
    assert got["error"].startswith("HTTP")


def test_probe_generic_exception_is_json_and_truncates():
    client = FakeClient([RuntimeError("x" * 500)])
    got = tl.probe(client)
    assert got["mode"] == "json"
    assert got["error"].startswith("RuntimeError: ") and len(got["error"]) == 300


def test_probe_writes_cache():
    cache = {}
    client = FakeClient([FakeResponse(content="收到")])
    got = tl.probe(client, cache)
    assert cache["mode"] == "native" and cache == got


# ── research：json 单次生成 ────────────────────────────────────────────────

def test_research_json_simple_path():
    client = FakeClient([FakeResponse(content='{"expression": "a"}')])
    out = tl.research(client, "SYS", "IDEA", FakeToolbox(), probe_cache={"mode": "json"})
    assert out["mode"] == "json" and out["degraded"] is True and out["error"] is None
    assert out["final_content"] == '{"expression": "a"}' and out["steps"] == 0
    assert [m["role"] for m in out["messages"]] == ["system", "user", "assistant"]


def test_research_json_upgrades_when_endpoint_still_calls_tools(monkeypatch):
    monkeypatch.setattr(
        tl, "run_tool_loop",
        lambda *a, **k: {"messages": [{"role": "assistant", "content": "最终JSON"}],
                         "observations": [{"tool": "t", "args": {}, "ok": True, "result": {"a": 1}, "ms": 3}],
                         "steps": 1, "finish_reason": "stop"},
    )
    client = FakeClient([FakeResponse(tool_calls=[{"id": "c", "function": {"name": "t"}}])])
    out = tl.research(client, "SYS", "IDEA", FakeToolbox(), probe_cache={"mode": "json"})
    assert out["mode"] == "native" and out["degraded"] is False
    assert out["final_content"] == "最终JSON" and out["observations"][0]["summary"] == '{"a": 1}'


# ── research：native ─────────────────────────────────────────────────────

def test_research_native_maps_loop_output(monkeypatch):
    seen = {}

    def fake_loop(client, messages, tools, executor, max_steps=3, **kw):
        seen["max_steps"] = max_steps
        return {"messages": messages + [{"role": "assistant", "content": "因子JSON"}],
                "observations": [{"tool": "tdx_quote", "args": {"code": "000001"},
                                  "ok": True, "result": {"close": 10}, "ms": 2}],
                "steps": 1, "finish_reason": "stop"}

    monkeypatch.setattr(tl, "run_tool_loop", fake_loop)
    out = tl.research(FakeClient([]), "SYS", "IDEA", FakeToolbox(), max_steps=2, probe_cache={"mode": "native"})
    assert seen["max_steps"] == 2
    assert out["mode"] == "native" and out["degraded"] is False
    assert out["final_content"] == "因子JSON" and out["steps"] == 1
    assert out["observations"][0]["tool"] == "tdx_quote" and out["observations"][0]["summary"] == '{"close": 10}'


def test_research_native_finalize_when_no_assistant_text(monkeypatch):
    monkeypatch.setattr(
        tl, "run_tool_loop",
        lambda *a, **k: {"messages": [{"role": "user", "content": "IDEA"}],
                         "observations": [], "steps": 2, "finish_reason": "length"},
    )
    client = FakeClient([FakeResponse(content='{"expression": "b"}')])
    out = tl.research(client, "SYS", "IDEA", FakeToolbox(), probe_cache={"mode": "native"})
    assert out["final_content"] == '{"expression": "b"}'
    assert client.calls[0]["kwargs"]["tool_choice"] == "none"
    assert out["messages"][-1] == {"role": "assistant", "content": '{"expression": "b"}'}


def test_research_native_finalize_failure_is_recorded(monkeypatch):
    monkeypatch.setattr(
        tl, "run_tool_loop",
        lambda *a, **k: {"messages": [], "observations": [], "steps": 0, "finish_reason": "length"},
    )
    out = tl.research(FakeClient([tl.LLMError("收尾失败")]), "SYS", "IDEA", FakeToolbox(),
                      probe_cache={"mode": "native"})
    assert out["final_content"] == ""
    assert out["error"].startswith("finalize: LLMError") and len(out["error"]) <= 300


def test_research_native_loop_exception_is_swallowed(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("loop 炸了")

    monkeypatch.setattr(tl, "run_tool_loop", boom)
    out = tl.research(FakeClient([]), "SYS", "IDEA", FakeToolbox(), probe_cache={"mode": "native"})
    assert out["error"] == "RuntimeError: loop 炸了"
    assert out["final_content"] == ""


# ── research：xml 文本协议 ────────────────────────────────────────────────

def test_research_xml_executes_then_finalizes():
    call = '<tool_call>{"name": "tdx_quote", "arguments": {"code": "000001"}}</tool_call>'
    client = FakeClient([FakeResponse(content=call), FakeResponse(content='{"expression": "c"}')])
    box = FakeToolbox(result={"ok": True, "data": {"close": 10.2}})
    out = tl.research(client, "SYS", "IDEA", box, max_steps=3, probe_cache={"mode": "xml"})
    assert box.calls == [("tdx_quote", {"code": "000001"})]
    assert out["steps"] == 1 and out["final_content"] == '{"expression": "c"}'
    assert out["observations"][0]["ok"] is True and out["observations"][0]["summary"] == '{"close": 10.2}'
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert out["messages"][-1]["content"].startswith("<tool_result>")
    assert "<tool_call>" in out["messages"][0]["content"] or "tool_call" in out["messages"][0]["content"]


def test_research_xml_no_calls_stops_immediately():
    client = FakeClient([FakeResponse(content="直接给结论")])
    out = tl.research(client, "SYS", "IDEA", FakeToolbox(), probe_cache={"mode": "xml"})
    assert out["steps"] == 0 and out["final_content"] == "直接给结论"
    assert len(client.calls) == 1


def test_research_xml_exhausts_steps_then_extra_final():
    call = '<tool_call>{"name": "t", "arguments": {}}</tool_call>'
    client = FakeClient([FakeResponse(content=call), FakeResponse(content=call), FakeResponse(content="收尾JSON")])
    out = tl.research(client, "SYS", "IDEA", FakeToolbox(), max_steps=2, probe_cache={"mode": "xml"})
    assert out["steps"] == 2 and out["final_content"] == "收尾JSON"
    assert len(client.calls) == 3


def test_research_xml_ignores_bad_calls_and_records_tool_error():
    bad = '<tool_call>{不是一个 JSON}</tool_call>'
    good = '<tool_call>{"name": "t", "arguments": "不是字典"}</tool_call>'
    client = FakeClient([FakeResponse(content=bad + good), FakeResponse(content="OK")])
    box = FakeToolbox(result={"ok": False, "error": "接口超时"})
    out = tl.research(client, "SYS", "IDEA", box, max_steps=2, probe_cache={"mode": "xml"})
    assert box.calls == [("t", {})]
    assert out["observations"][0]["ok"] is False and out["observations"][0]["summary"] == "接口超时"


def test_research_xml_toolbox_raises_outer_guard():
    call = '<tool_call>{"name": "t", "arguments": {}}</tool_call>'
    client = FakeClient([FakeResponse(content=call)])
    out = tl.research(client, "SYS", "IDEA", FakeToolbox(raises=ValueError("tool 崩")),
                      probe_cache={"mode": "xml"})
    assert out["error"] == "ValueError: tool 崩"


# ── 纯函数 ────────────────────────────────────────────────────────────────

def test_parse_xml_calls_variants():
    text = ('<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>'
            '<tool_call>{"name": "b"}</tool_call>'
            '<tool_call>{bad json}</tool_call>'
            '<tool_call>{"arguments": {}}</tool_call>'
            '<tool_call>["not", "dict"]</tool_call>')
    got = tl._parse_xml_calls(text)
    assert [c["name"] for c in got] == ["a", "b"]
    assert tl._parse_xml_calls(None) == [] and tl._parse_xml_calls("") == []


def test_summarize_none_str_dict_and_truncation():
    assert tl._summarize(None) == ""
    assert tl._summarize("plain") == "plain"
    assert tl._summarize({"a": 1}) == '{"a": 1}'
    long_text = "x" * 300
    assert len(tl._summarize(long_text)) == 200
    circular = {}
    circular["self"] = circular
    assert tl._summarize(circular).startswith("{")


def test_last_assistant_variants():
    msgs = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a1"},
            {"role": "assistant", "content": "a2"}]
    assert tl._last_assistant(msgs) == "a2"
    assert tl._last_assistant([{"role": "user"}]) == ""
    assert tl._last_assistant([]) == ""
    assert tl._last_assistant([{"role": "assistant", "content": None}]) == ""


def test_observe_maps_fields():
    got = tl._observe({"tool": "t", "args": {"k": 1}, "ok": 1, "result": {"r": 1}, "ms": 5})
    assert got == {"tool": "t", "args": {"k": 1}, "ok": True, "summary": '{"r": 1}', "ms": 5}
    assert tl._observe({})["ok"] is False and tl._observe({})["ms"] == 0


def test_now_ms_monotonic():
    assert tl._now_ms() > 0
