"""本地复核适配器测试：不启动模型，用假客户端验证串行/紧凑提示词约定。"""
from types import SimpleNamespace

from ai_selector.local_review_client import LOCAL_REVIEW_SYSTEM_PROMPT, LocalReviewClient
from utils.llm_client import LLMResponse


class FakeClient:
    model = "qwen4"
    settings = SimpleNamespace(base_url="http://127.0.0.1:8081/v1")

    def __init__(self):
        self.calls = 0
        self.last_system = ""

    def ping(self):
        return True

    def chat(self, messages, **kwargs):
        self.calls += 1
        self.last_system = kwargs.get("system", "")
        return LLMResponse(
            content='{"confidence": 72, "veto": false, "boost": true, "reason": "结构完整"}',
            provider="local",
            model=self.model,
            elapsed_s=1.0,
        )


def test_local_review_ignores_huge_system_prompt():
    fake = FakeClient()
    adapter = LocalReviewClient(client=fake)
    assert adapter.is_available is True
    result = adapter.chat("X" * 5000, "候选数据", temperature=0.3, max_tokens=500)
    assert "confidence" in result
    assert fake.calls == 1
    assert fake.last_system == LOCAL_REVIEW_SYSTEM_PROMPT


def test_local_review_model_name():
    adapter = LocalReviewClient(client=FakeClient())
    assert adapter.model == "qwen4"


def test_ai_review_backend_local_selection(monkeypatch):
    monkeypatch.setenv("AI_REVIEW_PROVIDER", "local")
    from pipeline.stages import AIReviewStage

    client, limit, workers, is_local = AIReviewStage._resolve_review_backend()
    assert is_local is True
    assert workers == 1
    assert 1 <= limit <= 10
    assert client is not None
