"""本地大模型复核适配器。

AIReviewStage 原本按 DeepSeek 的“多票并发”设计，本地 35B Q3 单实例无法
承受 5 路并发（会互相拖慢甚至超时）。这里做三件事：

1. 只接受 3–5 只 Top 候选，串行调用；
2. 不注入 3 万字级别的参考文献 system prompt，改用紧凑复核提示词，
   避免 8K 上下文被挤爆；
3. 保留与 DeepSeek 客户端相同的 ``chat`` 返回字符串接口。
"""
from __future__ import annotations

import logging
import time
from typing import Any

from utils.llm_client import LLMClient, LLMError

logger = logging.getLogger(__name__)

LOCAL_REVIEW_SYSTEM_PROMPT = """你是 A 股量化信号复核员。只根据候选数据评估信号质量，不预测涨跌，不编造消息。
只输出一个 JSON 对象，不要解释，不要 Markdown：
{"confidence": 0-100 的整数, "veto": true 或 false, "boost": true 或 false, "reason": "30 字以内中文"}
规则：明显追高、无量、逻辑不成立、风险收益差 → veto=true；结构清晰、有承接、信号共振 → boost=true。
拿不准时 confidence 给 50，veto/boost 都给 false。"""


class LocalReviewClient:
    """把 LLMClient 包装成 AIReviewStage 期望的 ``chat(system, user, ...)`` 形态。"""

    def __init__(self, client: LLMClient | None = None, health_ttl: int = 30):
        if client is None:
            from qwen_tuning.integration import enabled
            client = LLMClient(task="ai_review") if enabled("ai_review") else LLMClient(provider="local")
        self.client = client
        self._available: bool | None = None
        self._checked_at = 0.0
        self._health_ttl = health_ttl

    @property
    def model(self) -> str:
        return self.client.model

    @property
    def is_available(self) -> bool:
        # 复核一轮只查一次健康状态；失败后 30 秒内不重复打 /health
        now = time.monotonic()
        if self._available is None or now - self._checked_at > self._health_ttl:
            self._available = self.client.ping()
            self._checked_at = now
            if not self._available:
                logger.warning("本地模型端点不可用: %s", self.client.settings.base_url)
        return self._available

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 500,
        reasoning_effort: str | None = None,
        **_: Any,
    ) -> str:
        """忽略调用方传入的长 system prompt，使用紧凑复核提示词。"""
        try:
            response = self.client.chat(
                user_prompt,
                system=LOCAL_REVIEW_SYSTEM_PROMPT,
                temperature=temperature,
                max_tokens=max_tokens,
                json_object=True,
            )
        except LLMError:
            raise
        return response.content


__all__ = ["LOCAL_REVIEW_SYSTEM_PROMPT", "LocalReviewClient"]
