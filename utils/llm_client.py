"""统一 LLM 接入层：本地 llama.cpp / DeepSeek / 任意 OpenAI 兼容端点。

设计边界：
- 只做“请求 + 重试 + 解析”，不绑定选股、审核或因子业务；
- 本地与云端共用同一接口，业务层只切 provider；
- 失败抛 ``LLMError``，由调用方决定降级，不再返回 ``"[ERROR]"`` 字符串；
- 显式 ``trust_env=False``：本机存在 DOUBAO 转发代理变量，继承后会把
  本地 127.0.0.1 请求也转发出去。

用法::

    from utils.llm_client import LLMClient

    client = LLMClient()                       # provider 读 config/env，默认 local
    resp = client.chat([{"role": "user", "content": "用一句话解释缩量回踩"}])
    print(resp.content)

    client = LLMClient(provider="deepseek")    # 同一接口切云端
    data = client.chat_json([{"role": "user", "content": "..."}])

命令行自检::

    python utils/llm_client.py --ping
    python utils/llm_client.py --prompt "你好" --json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import requests

from utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config_loader import load_yaml_config  # noqa: E402

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
DEEPSEEK_KEY_FILE = PROJECT_ROOT / "ai_selector" / "api_key.txt"

PROVIDER_DEFAULTS = {
    "local": {
        "base_url": "http://127.0.0.1:8081/v1",
        "model": "qwen4",
        "timeout": 300,
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
        "timeout": 120,
    },
    "openai": {
        "base_url": "",
        "model": "",
        "timeout": 120,
    },
}

DEFAULT_MAX_TOKENS = 4000
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_RETRIES = 3

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


class LLMError(RuntimeError):
    """LLM 调用失败（网络、鉴权、协议或返回格式）。"""


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    base_url: str
    model: str
    api_key: str = ""
    timeout: int = 120
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    max_retries: int = DEFAULT_MAX_RETRIES
    task: str = ""


@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    elapsed_s: float
    usage: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    reasoning_content: str | None = None
    # 原生工具调用：[{"id", "type": "function", "function": {"name", "arguments"}}]
    # arguments 保留为原始字符串；需要 dict 时用 parse_tool_arguments()。
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def json(self) -> Any:
        """把 content 解析为 JSON；兼容 ```json 围栏与前后说明文字。"""
        return parse_json_object(self.content)

    def tool_args(self, index: int = 0) -> dict[str, Any]:
        """便捷方法：取第 index 条工具调用的 arguments 字典；解析失败返回 {}。"""
        if index < 0 or index >= len(self.tool_calls):
            return {}
        return parse_tool_arguments(self.tool_calls[index])


def parse_tool_arguments(tool_call: Mapping[str, Any]) -> dict[str, Any]:
    """把单条 tool_call 的 arguments 解析成 dict；解析失败不抛异常，返回 {}。

    arguments 可能是原始 JSON 字符串，也可能服务端直接回了对象；统一兜底成 dict。
    """
    function = tool_call.get("function") or {}
    raw = function.get("arguments")
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    if not isinstance(raw, str):
        raw = json.dumps(raw, ensure_ascii=False)
    raw = raw.strip()
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return {}
    if isinstance(obj, dict):
        return obj
    return {"value": obj}


def _dump_raw_toolcall(message: Any, data: Any) -> None:
    """finish_reason=tool_calls 却解析不出调用时，落盘原始 message 供结构核对。"""
    try:
        log_dir = Path(__file__).resolve().parents[1] / "data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        choice0 = data.get("choices", [None])[0] if isinstance(data, dict) else None
        record = {"message": message, "choice": choice0}
        with (log_dir / "llm_toolcall_raw.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:  # noqa: BLE001 - 诊断落盘绝不能影响主流程
        pass


def _parse_tool_calls(raw: Any) -> list[dict[str, Any]]:
    """从 message.tool_calls 原样整理成标准结构；arguments 保留原始字符串。

    兼容 OpenAI ``tool_calls`` 列表、单条 dict，以及遗留 ``function_call`` 结构。
    """
    calls: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return calls
    for tc in raw:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else None
        if fn is None:
            # 遗留/别名结构：调用信息直接挂在顶层。
            if tc.get("name") is not None or tc.get("arguments") is not None:
                fn = {"name": tc.get("name"), "arguments": tc.get("arguments")}
            else:
                continue
        arguments = fn.get("arguments")
        if not isinstance(arguments, str):
            arguments = (
                json.dumps(arguments, ensure_ascii=False) if arguments is not None else ""
            )
        calls.append({
            "id": tc.get("id"),
            "type": "function",
            "function": {
                "name": fn.get("name"),
                "arguments": arguments,
            },
        })
    return calls


def _read_key_file(path: Path) -> str:
    """读取 key 文件，跳过空行与注释行。"""
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return ""


def _provider_section(config: Mapping[str, Any], provider: str) -> Mapping[str, Any]:
    llm = config.get("llm") if isinstance(config, Mapping) else None
    if not isinstance(llm, Mapping):
        return {}
    section = llm.get(provider)
    return section if isinstance(section, Mapping) else {}


def resolve_settings(
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout: int | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    max_retries: int | None = None,
    config_path: str | Path | None = None,
    task: str | None = None,
) -> LLMSettings:
    """按“显式参数 > 环境变量 > 任务配置 > provider 配置 > 默认值”解析配置。

    环境变量：LLM_PROVIDER / LLM_BASE_URL / LLM_MODEL / LLM_API_KEY / LLM_TIMEOUT
    task 对应 config.yaml 的 ``llm.tasks.<task>``，用于把特调小模型按任务路由。
    """
    config = load_yaml_config(config_path or DEFAULT_CONFIG_PATH)
    cfg_llm = config.get("llm") if isinstance(config, Mapping) else {}
    cfg_llm = cfg_llm if isinstance(cfg_llm, Mapping) else {}
    tasks_cfg = cfg_llm.get("tasks") if isinstance(cfg_llm.get("tasks"), Mapping) else {}
    task_cfg = tasks_cfg.get(task) if task and isinstance(tasks_cfg.get(task), Mapping) else {}

    resolved_provider = (
        provider
        or os.environ.get("LLM_PROVIDER")
        or task_cfg.get("provider")
        or cfg_llm.get("provider")
        or "local"
    ).strip().lower()
    if resolved_provider not in PROVIDER_DEFAULTS:
        raise LLMError(
            f"未知 provider: {resolved_provider}，可选 local / deepseek / openai"
        )

    section = _provider_section(config, resolved_provider)
    defaults = PROVIDER_DEFAULTS[resolved_provider]

    resolved_base = (
        base_url
        or os.environ.get("LLM_BASE_URL")
        or task_cfg.get("base_url")
        or section.get("base_url")
        or defaults["base_url"]
    )
    resolved_model = (
        model
        or os.environ.get("LLM_MODEL")
        or task_cfg.get("model")
        or section.get("model")
        or defaults["model"]
    )
    if not resolved_base:
        raise LLMError(f"provider={resolved_provider} 缺少 base_url，请设置 LLM_BASE_URL")
    if not resolved_model and resolved_provider in ("local", "deepseek"):
        raise LLMError(f"provider={resolved_provider} 缺少 model")

    if api_key is not None:
        resolved_key = api_key
    elif resolved_provider == "local":
        resolved_key = os.environ.get("LLM_API_KEY", "") or task_cfg.get("api_key", "")
    else:
        resolved_key = (
            os.environ.get("LLM_API_KEY")
            or task_cfg.get("api_key")
            or section.get("api_key")
            or os.environ.get("DEEPSEEK_API_KEY")
            or (_read_key_file(DEEPSEEK_KEY_FILE) if resolved_provider == "deepseek" else "")
        )

    resolved_timeout = int(
        timeout
        or os.environ.get("LLM_TIMEOUT")
        or task_cfg.get("timeout")
        or section.get("timeout")
        or defaults["timeout"]
    )

    def _pick(key: str, default: Any) -> Any:
        if task_cfg.get(key) is not None:
            return task_cfg[key]
        if section.get(key) is not None:
            return section[key]
        return default

    return LLMSettings(
        provider=resolved_provider,
        base_url=str(resolved_base).rstrip("/"),
        model=str(resolved_model),
        api_key=resolved_key or "",
        timeout=resolved_timeout,
        max_tokens=int(max_tokens or _pick("max_tokens", DEFAULT_MAX_TOKENS)),
        temperature=float(
            temperature if temperature is not None else _pick("temperature", DEFAULT_TEMPERATURE)
        ),
        max_retries=int(max_retries or _pick("max_retries", DEFAULT_MAX_RETRIES)),
        task=task or "",
    )


def parse_json_object(text: str) -> Any:
    """从模型输出中提取 JSON。

    依次尝试：```json 围栏内容 → 原文 → 第一个 { 到最后一个 } 的片段。
    仍失败则抛 LLMError，并附上前 200 字符便于定位。
    """
    if not text or not text.strip():
        raise LLMError("模型返回为空，无法解析 JSON")

    candidates = [text.strip()]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        start, end = candidate.find("{"), candidate.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(candidate[start:end + 1])
            except json.JSONDecodeError:
                pass

    raise LLMError(f"返回不是合法 JSON：{text.strip()[:200]}")


class LLMClient:
    """OpenAI Chat Completions 协议的轻量封装。"""

    def __init__(
        self,
        provider: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        max_retries: int | None = None,
        session: requests.Session | None = None,
        config_path: str | Path | None = None,
        task: str | None = None,
    ):
        self.settings = resolve_settings(
            provider=provider,
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
            config_path=config_path,
            task=task,
        )
        self._session = session or requests.Session()
        # 本机的 DOUBAO 转发代理变量会劫持 127.0.0.1 请求，显式忽略环境代理。
        self._session.trust_env = False

    @property
    def provider(self) -> str:
        return self.settings.provider

    @property
    def model(self) -> str:
        return self.settings.model

    @property
    def task(self) -> str:
        return self.settings.task

    @property
    def available(self) -> bool:
        """本地端点无需 key；云端只看是否配置了 key。"""
        if self.settings.provider == "local":
            return True
        return bool(self.settings.api_key)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def _endpoint(self, suffix: str) -> str:
        return f"{self.settings.base_url}{suffix}"

    def ping(self, timeout: int = 10) -> bool:
        """健康检查：本地请求 /health；云端检查 key 是否存在。"""
        if self.settings.provider != "local":
            return self.available
        root = self.settings.base_url
        if root.endswith("/v1"):
            root = root[:-3]
        try:
            resp = self._session.get(f"{root}/health", timeout=timeout)
            ok = resp.status_code == 200
        except requests.RequestException:
            ok = False
        logger.event("llm.ping", level=logging.INFO if ok else logging.WARNING,
                     provider=self.settings.provider, ok=ok, base_url=root)
        return ok

    def chat(
        self,
        messages: Sequence[Mapping[str, str]] | str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
        json_object: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        parallel_tool_calls: bool | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """发送一轮对话，返回带耗时/用量元信息的 ``LLMResponse``。

        messages 可传 [{"role": "user", "content": "..."}]，也可直接传用户文本。
        json_object=True 时向端点声明 response_format=json_object。

        tools/tool_choice/parallel_tool_calls 仅在显式传入时才进入请求体；
        不传时请求体与旧版逐字节一致，不会多塞 null 字段。
        tool_choice 支持 "auto" / "none" /
        ``{"type": "function", "function": {"name": ...}}``。
        """
        payload_messages = self._normalize_messages(messages, system)
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": payload_messages,
            "temperature": (
                self.settings.temperature if temperature is None else temperature
            ),
            "max_tokens": max_tokens or self.settings.max_tokens,
        }
        if json_object:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = parallel_tool_calls
        if extra:
            payload.update(extra)

        started = time.monotonic()
        logger.event("llm.request", level=logging.DEBUG, provider=self.settings.provider,
                     model=self.settings.model, messages=len(payload_messages),
                     json_object=bool(json_object))
        try:
            data = self._post(payload, timeout or self.settings.timeout)
        except Exception as exc:
            logger.event("llm.error", level=logging.WARNING, provider=self.settings.provider,
                         model=self.settings.model,
                         duration_ms=round((time.monotonic() - started) * 1000, 1),
                         error=f"{type(exc).__name__}: {exc}")
            raise
        elapsed = time.monotonic() - started

        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"响应结构异常：{str(data)[:200]}") from exc

        content = (message.get("content") or "").strip()
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        if not tool_calls:
            tool_calls = _parse_tool_calls(message.get("function_call"))
        if choice.get("finish_reason") == "tool_calls" and not tool_calls:
            _dump_raw_toolcall(message, data)
        if not content and not tool_calls:
            if reasoning:
                raise LLMError(
                    "模型只返回了 reasoning_content，正文为空；"
                    "请关闭思考模式（llama-server 加 --reasoning-budget 0）"
                )
            raise LLMError("模型返回正文为空")

        usage = data.get("usage") or {}
        logger.event("llm.response", provider=self.settings.provider,
                     model=self.settings.model,
                     duration_ms=round(elapsed * 1000, 1),
                     prompt_tokens=usage.get("prompt_tokens"),
                     completion_tokens=usage.get("completion_tokens"),
                     content_chars=len(content),
                     finish_reason=choice.get("finish_reason"))

        return LLMResponse(
            content=content,
            provider=self.settings.provider,
            model=self.settings.model,
            elapsed_s=elapsed,
            usage=data.get("usage") or {},
            timings=data.get("timings") or {},
            finish_reason=choice.get("finish_reason"),
            reasoning_content=reasoning,
            tool_calls=tool_calls,
        )
    def complete(self, system: str, user: str, **kwargs) -> str:
        """便捷方法：system + user，直接返回正文。"""
        return self.chat(user, system=system, **kwargs).content

    def chat_json(self, messages: Sequence[Mapping[str, str]] | str, **kwargs) -> Any:
        """要求模型输出 JSON 并解析为 Python 对象。"""
        kwargs.setdefault("json_object", True)
        return self.chat(messages, **kwargs).json()

    def _post(self, payload: Mapping[str, Any], timeout: int) -> dict[str, Any]:
        url = self._endpoint("/chat/completions")
        last_error = ""
        for attempt in range(self.settings.max_retries):
            try:
                resp = self._session.post(
                    url, headers=self._headers(), json=payload, timeout=timeout
                )
            except requests.RequestException as exc:
                last_error = f"连接失败: {exc}"
                logger.event("llm.retry", level=logging.DEBUG, reason="connection",
                             attempt=attempt + 1, error=str(exc)[:200])
            else:
                if resp.status_code == 200:
                    try:
                        return resp.json()
                    except ValueError as exc:
                        raise LLMError(f"响应不是 JSON：{resp.text[:200]}") from exc
                if resp.status_code == 429:
                    last_error = f"限流 429: {resp.text[:150]}"
                    logger.event("llm.retry", level=logging.WARNING, reason="rate_limit",
                                 attempt=attempt + 1, status=429)
                elif resp.status_code >= 500:
                    last_error = f"服务端错误 {resp.status_code}: {resp.text[:150]}"
                    logger.event("llm.retry", level=logging.WARNING, reason="server_error",
                                 attempt=attempt + 1, status=resp.status_code)
                else:
                    # 400/401/404 重试无意义，直接暴露
                    logger.event("llm.retry", level=logging.ERROR, reason="client_error",
                                 attempt=attempt + 1, status=resp.status_code)
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")

            if attempt < self.settings.max_retries - 1:
                time.sleep(min(2 ** attempt, 8))

        raise LLMError(f"调用失败（{self.settings.max_retries} 次）：{last_error}")

    @staticmethod
    def _normalize_messages(
        messages: Sequence[Mapping[str, str]] | str,
        system: str | None,
    ) -> list[dict[str, str]]:
        if isinstance(messages, str):
            items: list[Mapping[str, str]] = [{"role": "user", "content": messages}]
        elif isinstance(messages, Mapping):
            items = [messages]
        else:
            items = list(messages)

        normalized: list[dict[str, str]] = []
        if system:
            normalized.append({"role": "system", "content": system})
        for item in items:
            role = str(item.get("role", "user"))
            content = item.get("content", "")
            if role not in ("system", "user", "assistant", "tool"):
                raise LLMError(f"非法消息角色: {role}")
            message: dict[str, Any] = {"role": role, "content": str(content)}
            # 工具循环需要把 assistant 的 tool_calls、tool 消息的 tool_call_id
            # 原样带回下一轮；普通调用方不会带这些键，行为保持不变。
            if item.get("tool_calls"):
                message["tool_calls"] = item["tool_calls"]
            if item.get("tool_call_id") is not None:
                message["tool_call_id"] = item["tool_call_id"]
            if item.get("name") is not None:
                message["name"] = item["name"]
            normalized.append(message)
        if not normalized:
            raise LLMError("messages 为空")
        return normalized


def get_client(**kwargs) -> LLMClient:
    """按当前配置创建客户端；每次新建，避免跨 provider 复用连接。"""
    return LLMClient(**kwargs)


def run_tool_loop(
    client: LLMClient,
    messages: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]],
    executor: Callable[[str, dict[str, Any]], Any],
    max_steps: int = 3,
    **chat_kwargs: Any,
) -> dict[str, Any]:
    """多轮原生工具循环：请求 → 执行 tool_calls → 回填 tool 消息 → 再请求。

    - 没有 tool_calls 或步数用尽即停；
    - ``executor(name, args)`` 抛异常时回填 ``{"error": "..."}`` 并继续，不中断；
    - 返回 ``{"messages", "observations", "finish_reason"}``，observations 逐条记录
      工具名、参数、是否成功、结果与耗时（毫秒）。
    """
    convo: list[dict[str, Any]] = [dict(m) for m in messages]
    observations: list[dict[str, Any]] = []
    finish_reason: str | None = None
    steps = 0
    for _ in range(max(1, max_steps)):
        resp = client.chat(convo, tools=tools, **chat_kwargs)
        finish_reason = resp.finish_reason
        if not resp.tool_calls:
            convo.append({"role": "assistant", "content": resp.content})
            break
        steps += 1
        convo.append({
            "role": "assistant",
            "content": resp.content,
            "tool_calls": resp.tool_calls,
        })
        for call in resp.tool_calls:
            fn = call.get("function") or {}
            name = fn.get("name") or ""
            args = parse_tool_arguments(call)
            started = time.monotonic()
            ok = True
            try:
                result = executor(name, args)
            except Exception as exc:  # noqa: BLE001 - 工具失败不能炸掉训练循环
                ok = False
                result = {"error": f"{type(exc).__name__}: {exc}"}
            observations.append({
                "tool": name,
                "args": args,
                "ok": ok,
                "result": result,
                "ms": round((time.monotonic() - started) * 1000, 1),
            })
            convo.append({
                "role": "tool",
                "tool_call_id": call.get("id"),
                "name": name,
                "content": json.dumps(result, ensure_ascii=False, default=str),
            })
    return {
        "messages": convo,
        "observations": observations,
        "finish_reason": finish_reason,
        "steps": steps,
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM 接入层自检")
    parser.add_argument("--provider", default=None, help="local / deepseek / openai")
    parser.add_argument("--task", default=None, help="任务路由，如 kb_qa / ai_review")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--prompt", default=None, help="发送一条用户消息")
    parser.add_argument("--system", default=None)
    parser.add_argument("--json", action="store_true", dest="as_json", help="要求并解析 JSON")
    parser.add_argument("--ping", action="store_true", help="只做健康检查")
    parser.add_argument("--max-tokens", type=int, default=200)
    args = parser.parse_args(argv)

    try:
        client = LLMClient(
            provider=args.provider,
            base_url=args.base_url,
            model=args.model,
            task=args.task,
        )
    except LLMError as exc:
        print(f"[配置错误] {exc}")
        return 2

    if args.ping:
        ok = client.ping()
        print(json.dumps(
            {"provider": client.provider, "model": client.model, "ok": ok},
            ensure_ascii=False,
        ))
        return 0 if ok else 1

    if not args.prompt:
        parser.error("需要 --prompt 或 --ping")

    try:
        if args.as_json:
            result = client.chat_json(
                args.prompt, system=args.system, max_tokens=args.max_tokens
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            resp = client.chat(
                args.prompt, system=args.system, max_tokens=args.max_tokens
            )
            print(resp.content)
            print(
                f"\n[{resp.provider}/{resp.model} {resp.elapsed_s:.1f}s "
                f"in={resp.usage.get('prompt_tokens', '-')} "
                f"out={resp.usage.get('completion_tokens', '-')}]",
                file=sys.stderr,
            )
    except LLMError as exc:
        print(f"[调用失败] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
