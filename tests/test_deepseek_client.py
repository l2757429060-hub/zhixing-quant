"""DeepSeekClient 单元测试 — API 调用、重试、限流、错误处理"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import MagicMock, patch, ANY

from ai_selector.deepseek_client import (
    DeepSeekClient, get_client, DEEPSEEK_DIRECT, OPENROUTER_URL,
    DEFAULT_MODEL, DEFAULT_TIMEOUT, DEFAULT_MAX_RETRIES,
)


# ── helpers ────────────────────────────────────────────

def _mock_response(status_code=200, content="AI analysis result"):
    """构造 mock requests.Response"""
    resp = MagicMock()
    resp.status_code = status_code
    if status_code == 200:
        resp.json.return_value = {
            "choices": [{"message": {"content": content}}]
        }
    else:
        resp.text = "Error body"
        resp.json.return_value = {}
    return resp


# ── API Key ───────────────────────────────────────────

class TestAPIKey:

    def test_explicit_key(self):
        client = DeepSeekClient(api_key="sk-test123")
        assert client.api_key == "sk-test123"
        assert client.is_available is True

    def test_no_key(self):
        with patch('ai_selector.deepseek_client.Path.exists', return_value=False):
            client = DeepSeekClient(api_key="")
            assert client.api_key == ""
            assert client.is_available is False

    def test_env_var_key(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env-test")
        with patch('ai_selector.deepseek_client.Path.exists', return_value=False):
            client = DeepSeekClient()
            assert client.api_key == "sk-env-test"

    def test_key_from_file(self, tmp_path):
        key_file = tmp_path / "api_key.txt"
        key_file.write_text("sk-file-test\n", encoding="utf-8")
        with patch('ai_selector.deepseek_client.Path.exists', return_value=True), \
             patch('ai_selector.deepseek_client.Path.read_text', return_value="sk-file-test\n"):
            client = DeepSeekClient(api_key="")
            assert client.api_key == "sk-file-test"


# ── Chat ──────────────────────────────────────────────

class TestChat:

    def test_no_api_key_returns_error(self):
        with patch.object(DeepSeekClient, '_load_api_key', return_value=''):
            client = DeepSeekClient(api_key="")
            result = client.chat("system", "user")
            assert result.startswith("[ERROR]")

    def test_successful_direct_call(self):
        client = DeepSeekClient(api_key="sk-test", model="deepseek-chat")
        with patch('requests.post') as mock_post:
            mock_post.return_value = _mock_response(200, "Great stock!")
            result = client.chat("You are an analyst", "Analyze 000001")
            assert result == "Great stock!"
            # 验证请求参数
            mock_post.assert_called_once()
            call_args = mock_post.call_args
            assert call_args[0][0] == DEEPSEEK_DIRECT
            body = call_args[1]['json']
            assert body['model'] == 'deepseek-chat'
            assert len(body['messages']) == 2

    def test_fallback_to_openrouter(self):
        """Direct call fails → falls back to OpenRouter"""
        client = DeepSeekClient(api_key="sk-test", timeout=5)
        with patch('requests.post') as mock_post:
            mock_post.side_effect = [
                # First call (direct) — connection error
                Exception("Connection refused"),
                # Second call (OpenRouter) — success
                _mock_response(200, "Fallback result"),
            ]
            result = client.chat("system", "user")
            assert result == "Fallback result"
            assert mock_post.call_count == 2
            # Second call should be to OpenRouter
            assert mock_post.call_args_list[1][0][0] == OPENROUTER_URL

    def test_max_retries_exhausted(self):
        client = DeepSeekClient(api_key="sk-test", max_retries=2)
        with patch('requests.post') as mock_post:
            mock_post.side_effect = Exception("Always fails")
            result = client.chat("system", "user")
            assert result.startswith("[ERROR]")
            assert "API call failed after 2 retries" in result

    def test_http_error_response(self):
        client = DeepSeekClient(api_key="sk-test", max_retries=1)
        with patch('requests.post') as mock_post:
            mock_post.return_value = _mock_response(500, "Internal error")
            result = client.chat("system", "user")
            assert result.startswith("[ERROR]")

    def test_rate_limit_response(self):
        """429 限流应视为失败（不再静默当成功返回），最终返回 [ERROR] 且含限流信息。"""
        client = DeepSeekClient(api_key="sk-test", max_retries=1)
        with patch('requests.post') as mock_post:
            mock_post.return_value = _mock_response(429, "Too many requests")
            result = client.chat("system", "user")
            assert result.startswith("[ERROR]")
            assert "[RATE_LIMITED]" in result

    def test_empty_choices_response(self):
        """空 choices 在重试耗尽后返回通用错误"""
        client = DeepSeekClient(api_key="sk-test", max_retries=1)
        with patch('requests.post') as mock_post:
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"choices": []}
            mock_post.return_value = resp
            result = client.chat("system", "user")
            assert result.startswith("[ERROR]")
            assert "API call failed" in result

    def test_retry_with_backoff(self):
        """前 2 个 attempt 失败（每次尝试2个URL共4次异常），第3个 attempt 命中"""
        client = DeepSeekClient(api_key="sk-test", max_retries=3, timeout=5)
        with patch('requests.post') as mock_post, \
             patch('time.sleep') as mock_sleep:
            # 每次 attempt 遍历 2 个 URL (direct + openrouter)
            mock_post.side_effect = [
                Exception("Fail 1a"),   # attempt 0, URL 0
                Exception("Fail 1b"),   # attempt 0, URL 1 → sleep(1)
                Exception("Fail 2a"),   # attempt 1, URL 0
                Exception("Fail 2b"),   # attempt 1, URL 1 → sleep(2)
                _mock_response(200, "Success on retry"),  # attempt 2, URL 0
            ]
            result = client.chat("system", "user")
            assert result == "Success on retry"
            assert mock_sleep.call_count == 2

    def test_openrouter_mode(self):
        """use_openrouter=True → only OpenRouter URL"""
        client = DeepSeekClient(api_key="sk-test")
        with patch('requests.post') as mock_post:
            mock_post.return_value = _mock_response(200, "OR result")
            client.chat("system", "user", use_openrouter=True)
            assert mock_post.call_args[0][0] == OPENROUTER_URL

    def test_openrouter_headers(self):
        """OpenRouter requests include referer and title headers"""
        client = DeepSeekClient(api_key="sk-test")
        with patch('requests.post') as mock_post:
            mock_post.return_value = _mock_response(200, "OK")
            client.chat("system", "user", use_openrouter=True)
            headers = mock_post.call_args[1]['headers']
            assert 'HTTP-Referer' in headers
            assert 'X-Title' in headers


# ── Default parameters ───────────────────────────────

class TestDefaults:

    def test_default_model(self):
        client = DeepSeekClient(api_key="sk-test")
        assert client.model == DEFAULT_MODEL

    def test_default_max_retries(self):
        client = DeepSeekClient(api_key="sk-test")
        assert client.max_retries == DEFAULT_MAX_RETRIES

    def test_override_params(self):
        client = DeepSeekClient(
            api_key="sk-test", model="custom-model",
            timeout=60, max_retries=5, temperature=0.7, max_tokens=2000,
        )
        assert client.model == "custom-model"
        assert client.timeout == 60
        assert client.max_retries == 5
        assert client.temperature == 0.7
        assert client.max_tokens == 2000


# ── Singleton ─────────────────────────────────────────

class TestGetClient:

    def test_singleton_behavior(self):
        # Reset singleton
        import ai_selector.deepseek_client as dc
        dc._default_client = None

        with patch('ai_selector.deepseek_client.Path.exists', return_value=False):
            c1 = get_client(api_key="sk-test1")
            c2 = get_client()
            assert c1 is c2  # Same instance

    def test_new_key_replaces_singleton(self):
        import ai_selector.deepseek_client as dc
        dc._default_client = None

        with patch('ai_selector.deepseek_client.Path.exists', return_value=False):
            c1 = get_client(api_key="sk-old")
            c2 = get_client(api_key="sk-new")
            assert c1 is not c2  # New key → new instance


# ── API response parsing ──────────────────────────────

class TestPostResponse:

    def test_missing_choices_key(self):
        client = DeepSeekClient(api_key="sk-test")
        with patch('requests.post') as mock_post:
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"data": "no choices"}
            mock_post.return_value = resp
            result = client._post(
                DEEPSEEK_DIRECT, "sys", "usr",
                "model", 100, 0.3, 30,
            )
            assert result.startswith("[ERROR]")

    def test_malformed_json_response(self):
        client = DeepSeekClient(api_key="sk-test")
        with patch('requests.post') as mock_post:
            resp = MagicMock()
            resp.status_code = 200
            resp.json.side_effect = ValueError("Bad JSON")
            mock_post.return_value = resp
            with pytest.raises(ValueError):
                client._post(DEEPSEEK_DIRECT, "sys", "usr", "model", 100, 0.3, 30)
