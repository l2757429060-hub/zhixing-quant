"""老师模型调工具的三级降级回路。

能力分级：
- ``native``：端点原生支持 OpenAI 兼容 tools（``tools/tool_choice`` 进请求体，
  回包带 ``tool_calls``），走 :func:`utils.llm_client.run_tool_loop`；
- ``xml``：端点不认 tools 参数，改用 prompt 约定 ``<tool_call>`` 文本协议，
  解析后执行工具、把结果以 ``<tool_result>`` 回灌，最后再要一次正常 JSON；
- ``json``：纯单次生成，不调工具，observations 为空。

硬性约束：
- 任何一级失败都只在返回值的 ``error`` 字段里记录，**不抛异常**，训练循环不能
  因为工具回路中断；
- 每条观测摘要压到 200 字以内，避免污染后续 prompt；
- 最终 ``final_content`` 必须仍是可被因子任务解析器消费的正文。
"""
from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from utils.llm_client import LLMClient, LLMError, run_tool_loop
from qwen_tuning.agent_tools import TOOL_SPECS

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_SUMMARY_LIMIT = 200

_XML_PROTOCOL_HINT = """
你可以在需要查证时调用本地工具。工具调用必须严格写成：
<tool_call>{"name": "工具名", "arguments": {参数键: 参数值}}</tool_call>
- 每次只输出一个 tool_call；收到 <tool_result> 后再决定下一步。
- 可用工具名见系统给定的工具清单；参数名以工具定义为准。
- 查证完成后，不要再输出 tool_call，直接按任务要求输出最终 JSON 对象。
""".strip()


def probe(client: LLMClient, probe_cache: dict[str, Any] | None = None) -> dict[str, Any]:
    """探测端点是否原生支持 tools。

    返回 ``{"native_tools": bool, "mode": "native"|"xml"|"json", "error": str|None}``。
    400/422 通常表示参数被拒绝 → 降到 xml；其余连接类错误 → 降到 json。
    """
    if probe_cache is not None and probe_cache.get("mode"):
        return probe_cache

    result: dict[str, Any] = {"native_tools": False, "mode": "json", "error": None}
    minimal = [TOOL_SPECS[0]]
    try:
        resp = client.chat(
            [{"role": "user", "content": "确认你已收到工具定义，回复“收到”即可。"}],
            tools=minimal,
            tool_choice="auto",
            max_tokens=64,
        )
        result["native_tools"] = True
        result["mode"] = "native"
        result["probe_finish_reason"] = getattr(resp, "finish_reason", None)
        result["probe_emitted_call"] = bool(getattr(resp, "tool_calls", None))
    except LLMError as exc:
        msg = str(exc)
        result["error"] = msg[:300]
        if "400" in msg or "422" in msg:
            result["mode"] = "xml"
        else:
            result["mode"] = "json"
    except Exception as exc:  # noqa: BLE001 - 探测本身绝不能炸
        result["error"] = f"{type(exc).__name__}: {exc}"[:300]
        result["mode"] = "json"

    if probe_cache is not None:
        probe_cache.update(result)
    return result


def research(
    client: LLMClient,
    system_prompt: str,
    idea: str,
    toolbox: Any,
    max_steps: int = 3,
    probe_cache: dict[str, Any] | None = None,
    **chat_kwargs: Any,
) -> dict[str, Any]:
    """带工具的一轮研究。返回结构见模块 docstring。

    ``toolbox`` 只需实现 ``execute(name, args) -> {"ok", "data"|"error", ...}``。
    """
    out: dict[str, Any] = {
        "observations": [],
        "steps": 0,
        "mode": "json",
        "degraded": False,
        "error": None,
        "messages": [],
        "final_content": "",
    }

    probe_info = probe(client, probe_cache)
    mode = str(probe_info.get("mode") or "json")
    out["mode"] = mode
    out["degraded"] = mode != "native"

    try:
        if mode == "native":
            return _research_native(client, system_prompt, idea, toolbox, max_steps, out, **chat_kwargs)
        if mode == "xml":
            return _research_xml(client, system_prompt, idea, toolbox, max_steps, out, **chat_kwargs)
        return _research_json(client, system_prompt, idea, toolbox, out, **chat_kwargs)
    except Exception as exc:  # noqa: BLE001 - 三层全部失败也只记 error
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
        return out


# ---------- native ----------

def _research_native(
    client: LLMClient,
    system_prompt: str,
    idea: str,
    toolbox: Any,
    max_steps: int,
    out: dict[str, Any],
    **chat_kwargs: Any,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"{idea}\n\n"
                "注意：在给结论之前，你必须至少真实调用一次工具查证"
                "（例如 tdx_quote 查个股行情、factor_history 查已产出因子），"
                "拿到工具返回的数据后再输出最终 JSON。不要凭记忆编造数字。"
            ),
        },
    ]
    loop = run_tool_loop(
        client, messages, TOOL_SPECS, toolbox.execute,
        max_steps=max_steps, **chat_kwargs,
    )
    out["messages"] = loop["messages"]
    out["observations"] = [_observe(o) for o in loop["observations"]]
    out["steps"] = loop.get("steps", 0)
    out["finish_reason"] = loop.get("finish_reason")
    out["final_content"] = _last_assistant(loop["messages"])
    if not (out["final_content"] or "").strip():
        # 步数用尽 / 最后一轮仍在调工具：老师手里没有正文，训练侧会白跑一轮。
        # 这里强制一次“禁止再调工具”的收尾生成，把因子 JSON 要出来。
        try:
            tail = list(loop["messages"]) + [{
                "role": "user",
                "content": "工具调用到此为止，不要再调用任何工具，直接按任务要求输出最终 JSON 对象。",
            }]
            resp = client.chat(tail, tool_choice="none", **chat_kwargs)
            out["final_content"] = resp.content or ""
            out["messages"] = tail + [{"role": "assistant", "content": out["final_content"]}]
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"finalize: {type(exc).__name__}: {exc}"[:300]
    return out


# ---------- xml 文本协议 ----------

def _research_xml(
    client: LLMClient,
    system_prompt: str,
    idea: str,
    toolbox: Any,
    max_steps: int,
    out: dict[str, Any],
    **chat_kwargs: Any,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"{system_prompt}\n\n{_XML_PROTOCOL_HINT}"},
        {"role": "user", "content": idea},
    ]
    steps = 0
    for _ in range(max(1, max_steps)):
        resp = client.chat(messages, **chat_kwargs)
        calls = _parse_xml_calls(resp.content)
        if not calls:
            out["final_content"] = resp.content
            break
        steps += 1
        messages.append({"role": "assistant", "content": resp.content})
        for call in calls:
            name = str(call.get("name") or "")
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            started = _now_ms()
            result = toolbox.execute(name, args)
            out["observations"].append({
                "tool": name,
                "args": args,
                "ok": bool(result.get("ok")),
                "summary": _summarize(result.get("data") if result.get("ok") else result.get("error")),
                "ms": round(_now_ms() - started, 1),
            })
            messages.append({
                "role": "user",
                "content": f"<tool_result>{json.dumps(result, ensure_ascii=False, default=str)[:_SUMMARY_LIMIT]}</tool_result>",
            })
    else:
        # 步数用尽后再要一次最终 JSON。
        resp = client.chat(messages, **chat_kwargs)
        out["final_content"] = resp.content

    out["messages"] = messages
    out["steps"] = steps
    return out


def _parse_xml_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text or ""):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("name"):
            calls.append(obj)
    return calls


# ---------- json 单次生成 ----------

def _research_json(
    client: LLMClient,
    system_prompt: str,
    idea: str,
    toolbox: Any,
    out: dict[str, Any],
    **chat_kwargs: Any,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": idea},
    ]
    resp = client.chat(messages, **chat_kwargs)
    if getattr(resp, "tool_calls", None):
        # 探测判成 json，但端点在真实请求里仍发起了工具调用：就地补跑工具回路，
        # 不能把调用丢掉——否则老师等于拿着“查一下”的意图空手编因子。
        out["mode"] = "native"
        out["degraded"] = False
        loop = run_tool_loop(
            client, messages, TOOL_SPECS, toolbox.execute, max_steps=1, **chat_kwargs,
        )
        out["messages"] = loop["messages"]
        out["observations"] = [_observe(o) for o in loop["observations"]]
        out["steps"] = loop.get("steps", 0)
        out["finish_reason"] = loop.get("finish_reason")
        out["final_content"] = _last_assistant(loop["messages"])
        return out
    out["messages"] = messages + [{"role": "assistant", "content": resp.content}]
    out["final_content"] = resp.content
    return out


# ---------- 工具函数 ----------

def _observe(o: dict[str, Any]) -> dict[str, Any]:
    return {
        "tool": o.get("tool"),
        "args": o.get("args"),
        "ok": bool(o.get("ok")),
        "summary": _summarize(o.get("result")),
        "ms": o.get("ms", 0),
    }


def _summarize(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        text = result
    else:
        try:
            text = json.dumps(result, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(result)
    return text[:_SUMMARY_LIMIT]


def _last_assistant(messages: Sequence[Mapping[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            return str(msg.get("content") or "")
    return ""


def _now_ms() -> float:
    import time
    return time.monotonic() * 1000


__all__ = ["probe", "research"]
