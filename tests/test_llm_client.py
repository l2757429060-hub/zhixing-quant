"""utils.llm_client 的离线回归测试（不发真实网络请求）。"""
import json

import pytest

from utils.llm_client import (
    LLMClient,
    LLMError,
    parse_json_object,
    resolve_settings,
)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text or json.dumps(self._payload, ensure_ascii=False)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, post_responses=None, get_response=None):
        self.post_responses = list(post_responses or [])
        self.get_response = get_response or FakeResponse(200, {"status": "ok"})
        self.calls = []
        self.get_calls = []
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
        self.get_calls.append(url)
        return self.get_response


def _ok_payload(content="你好", usage=None):
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5},
    }


def test_parse_json_object_plain_and_fenced():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('说明\n```json\n{"a": 2}\n```\n结束') == {"a": 2}
    assert parse_json_object('前缀 {"a": 3} 后缀') == {"a": 3}


def test_parse_json_object_rejects_garbage():
    with pytest.raises(LLMError):
        parse_json_object("这不是 json")


def test_resolve_settings_provider_defaults(tmp_path, monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    settings = resolve_settings(provider="local", config_path=tmp_path / "none.yaml")
    assert settings.provider == "local"
    assert settings.base_url == "http://127.0.0.1:8081/v1"
    assert settings.model == "qwen4"


def test_resolve_settings_env_overrides_config(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "llm:\n  provider: local\n  local:\n    base_url: http://from-config/v1\n"
        "    model: cfg-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_BASE_URL", "http://from-env/v1")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    settings = resolve_settings(config_path=cfg)
    assert settings.provider == "local"
    assert settings.base_url == "http://from-env/v1"
    assert settings.model == "env-model"


def test_unknown_provider_rejected():
    with pytest.raises(LLMError):
        resolve_settings(provider="not-a-provider")


def test_chat_returns_content_and_usage():
    session = FakeSession([FakeResponse(200, _ok_payload("一句话答案"))])
    client = LLMClient(
        provider="local", base_url="http://127.0.0.1:9/v1", model="m", session=session
    )
    resp = client.chat("测试问题", system="你是助手")
    assert resp.content == "一句话答案"
    assert resp.usage["completion_tokens"] == 5
    assert session.calls[0]["url"].endswith("/chat/completions")
    assert session.calls[0]["json"]["messages"][0] == {"role": "system", "content": "你是助手"}
    assert session.trust_env is False


def test_single_message_mapping_accepted():
    session = FakeSession([FakeResponse(200, _ok_payload())])
    client = LLMClient(
        provider="local", base_url="http://127.0.0.1:9/v1", model="m", session=session
    )
    resp = client.chat({"role": "user", "content": "hi"})
    assert resp.content == "你好"
    assert session.calls[0]["json"]["messages"] == [{"role": "user", "content": "hi"}]


def test_json_object_sets_response_format():
    session = FakeSession([FakeResponse(200, _ok_payload('{"x": 1}'))])
    client = LLMClient(
        provider="local", base_url="http://127.0.0.1:9/v1", model="m", session=session
    )
    assert client.chat_json("给我 JSON") == {"x": 1}
    assert session.calls[0]["json"]["response_format"] == {"type": "json_object"}


def test_retry_then_success(monkeypatch):
    monkeypatch.setattr("utils.llm_client.time.sleep", lambda _s: None)
    session = FakeSession(
        [FakeResponse(500, text="boom"), FakeResponse(429, text="slow"), FakeResponse(200, _ok_payload())]
    )
    client = LLMClient(
        provider="local",
        base_url="http://127.0.0.1:9/v1",
        model="m",
        max_retries=3,
        session=session,
    )
    resp = client.chat("hi")
    assert resp.content == "你好"
    assert len(session.calls) == 3


def test_client_error_not_retried(monkeypatch):
    monkeypatch.setattr("utils.llm_client.time.sleep", lambda _s: None)
    session = FakeSession([FakeResponse(401, text="no key")])
    client = LLMClient(
        provider="local",
        base_url="http://127.0.0.1:9/v1",
        model="m",
        max_retries=3,
        session=session,
    )
    with pytest.raises(LLMError):
        client.chat("hi")
    assert len(session.calls) == 1


def test_empty_content_reports_thinking_mode():
    payload = {
        "choices": [
            {
                "message": {"content": "", "reasoning_content": "只剩思考"},
                "finish_reason": "length",
            }
        ]
    }
    client = LLMClient(
        provider="local",
        base_url="http://127.0.0.1:9/v1",
        model="m",
        session=FakeSession([FakeResponse(200, payload)]),
    )
    with pytest.raises(LLMError, match="reasoning_content"):
        client.chat("hi")


def test_ping_local_uses_health():
    session = FakeSession(get_response=FakeResponse(200, {"status": "ok"}))
    client = LLMClient(
        provider="local", base_url="http://127.0.0.1:8081/v1", model="m", session=session
    )
    assert client.ping() is True
    assert session.get_calls == ["http://127.0.0.1:8081/health"]


def test_task_section_overrides_provider_defaults(tmp_path, monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "llm:\n  provider: local\n"
        "  local:\n    base_url: http://base/v1\n    model: qwen4\n"
        "  tasks:\n    ai_review:\n      base_url: http://tuned/v1\n"
        "      model: qwen35-4b-lora\n      max_tokens: 256\n",
        encoding="utf-8",
    )
    settings = resolve_settings(task="ai_review", config_path=cfg)
    assert settings.provider == "local"
    assert settings.base_url == "http://tuned/v1"
    assert settings.model == "qwen35-4b-lora"
    assert settings.max_tokens == 256
    assert settings.task == "ai_review"
