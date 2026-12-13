"""
Unified DeepSeek API client — single entry point for all AI analysis modules.

Supports two endpoints with automatic fallback:
  1. DeepSeek Direct (api.deepseek.com) — primary, lower latency
  2. OpenRouter (openrouter.ai) — fallback, higher availability

Previously ai_analyzer.py used OpenRouter while ai_backtest.py used direct
DeepSeek. This module unifies both paths.
"""
import time
import os
import json
import logging
from pathlib import Path
from typing import Optional

import requests

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Config ──────────────────────────────────────────
DEEPSEEK_DIRECT = "https://api.deepseek.com/v1/chat/completions"
OPENROUTER_URL  = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_REASONING_EFFORT = "max"  # DeepSeek V4 思考强度：max 档唯一真 max（medium/xhigh 均映射 high）
DEFAULT_TIMEOUT = 120
DEFAULT_MAX_RETRIES = 3
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 4000


class DeepSeekClient:
    """Unified DeepSeek API client."""

    def __init__(
        self,
        api_key: str = "",
        model: str = DEFAULT_MODEL,
        base_url: str = DEEPSEEK_DIRECT,
        timeout: int = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        self.api_key = api_key or self._load_api_key()
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens

    # ── API key ───────────────────────────────────
    @staticmethod
    def _load_api_key() -> str:
        """Load key from api_key.txt (跳过注释行) 或 DEEPSEEK_API_KEY 环境变量。"""
        key_path = Path(__file__).parent / "api_key.txt"
        if key_path.exists():
            for line in key_path.read_text(encoding="utf-8").strip().split("\n"):
                line = line.strip()
                if line and not line.startswith("#"):
                    return line
        return os.environ.get("DEEPSEEK_API_KEY", "")

    @property
    def is_available(self) -> bool:
        return bool(self.api_key)

    # ── Chat ──────────────────────────────────────
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str = None,
        max_tokens: int = None,
        temperature: float = None,
        timeout: int = None,
        use_openrouter: bool = False,
        reasoning_effort: str = None,
    ) -> str:
        """
        Send a chat completion request. Returns content string or error message.
        Tries DeepSeek direct first, falls back to OpenRouter on failure.
        reasoning_effort: None 用默认（max）；轻量分类/审核任务传 "low"/"medium" 降耗时。
        """
        if not self.api_key:
            logger.event("deepseek.skip", level=logging.WARNING, reason="no_api_key")
            return "[ERROR] No API key configured"

        urls = []
        if use_openrouter:
            urls = [OPENROUTER_URL]
        else:
            urls = [self.base_url, OPENROUTER_URL]

        last_error = ""
        started = time.monotonic()
        logger.event("deepseek.request", model=model or self.model,
                     reasoning_effort=reasoning_effort or DEFAULT_REASONING_EFFORT,
                     endpoints=len(urls), max_retries=self.max_retries,
                     prompt_chars=len(user_prompt or ""))
        for attempt in range(self.max_retries):
            for url in urls:
                try:
                    result = self._post(
                        url,
                        system_prompt,
                        user_prompt,
                        model=model or self.model,
                        max_tokens=max_tokens or self.max_tokens,
                        temperature=temperature if temperature is not None else self.temperature,
                        timeout=timeout or self.timeout,
                        reasoning_effort=reasoning_effort or DEFAULT_REASONING_EFFORT,
                    )
                    if result and not result.startswith(("[ERROR", "[RATE_LIMITED")):
                        logger.event("deepseek.response", status="ok",
                                     endpoint="openrouter" if "openrouter" in url else "direct",
                                     attempt=attempt + 1,
                                     duration_ms=round((time.monotonic() - started) * 1000, 1),
                                     chars=len(result))
                        return result
                    last_error = result
                    logger.event("deepseek.retry", level=logging.WARNING,
                                 endpoint="openrouter" if "openrouter" in url else "direct",
                                 attempt=attempt + 1, error=str(result)[:200])
                except Exception as e:
                    last_error = str(e)[:200]
                    logger.event("deepseek.retry", level=logging.WARNING,
                                 endpoint="openrouter" if "openrouter" in url else "direct",
                                 attempt=attempt + 1, error=last_error)
                    continue

            if attempt < self.max_retries - 1:
                wait = 2 ** attempt
                time.sleep(wait)

        logger.event("deepseek.response", level=logging.ERROR, status="failed",
                     duration_ms=round((time.monotonic() - started) * 1000, 1),
                     retries=self.max_retries, error=last_error[:300])
        return f"[ERROR] API call failed after {self.max_retries} retries: {last_error}"

    def _post(
        self, url: str, system: str, user: str,
        model: str, max_tokens: int, temperature: float, timeout: int,
        reasoning_effort: str = None,
    ) -> str:
        """Single POST with headers appropriate to the endpoint."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter" in url:
            headers["HTTP-Referer"] = "https://github.com/a-share-quant-selector"
            headers["X-Title"] = "A-Share Quant Selector"

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            # DeepSeek V4 思考强度（max 档唯一真 max，medium/xhigh 均映射 high）
            "reasoning_effort": reasoning_effort or DEFAULT_REASONING_EFFORT,
        }
        # 官方端点显式开启思考模式以锁定 max 档；OpenRouter 不识别该字段，跳过
        if "openrouter" not in url:
            payload["thinking"] = {"type": "enabled"}

        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            if "choices" in data and len(data["choices"]) > 0:
                return data["choices"][0]["message"]["content"]
            return f"[ERROR] Empty response: {json.dumps(data)[:200]}"
        elif resp.status_code == 429:
            return f"[RATE_LIMITED] {resp.text[:100]}"
        else:
            return f"[ERROR] HTTP {resp.status_code}: {resp.text[:200]}"


# ── Module-level convenience ────────────────────────
_default_client: Optional[DeepSeekClient] = None


def get_client(
    api_key: str = "",
    model: str = DEFAULT_MODEL,
    base_url: str = DEEPSEEK_DIRECT,
    **kwargs,
) -> DeepSeekClient:
    """Get or create a DeepSeekClient singleton."""
    global _default_client
    if _default_client is None or api_key:
        _default_client = DeepSeekClient(
            api_key=api_key, model=model, base_url=base_url, **kwargs
        )
    return _default_client
