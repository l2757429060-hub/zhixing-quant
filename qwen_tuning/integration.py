"""把特调 Qwen 接到现有业务调用方的开关层。

默认关闭：`qwen_tuning.enabled=false` 时所有工厂都返回原来的 LLMClient，
不改变既有行为；只有配置打开且 8082 服务就绪后才走任务路由。
"""
from __future__ import annotations

from pathlib import Path

from utils.config_loader import load_yaml_config
from utils.llm_client import LLMClient

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def _section() -> dict[str, Any]:
    config = load_yaml_config(DEFAULT_CONFIG_PATH)
    section = config.get("qwen_tuning") if isinstance(config, dict) else None
    return section if isinstance(section, dict) else {}


def enabled(task: str | None = None) -> bool:
    section = _section()
    if not bool(section.get("enabled")):
        return False
    allowed = section.get("tasks")
    if task and isinstance(allowed, list) and allowed:
        return task in allowed
    return True


def client_for(task: str, fallback: LLMClient | None = None) -> LLMClient:
    """返回任务路由客户端；开关关闭时返回 fallback 或默认客户端。"""
    if enabled(task):
        return LLMClient(task=task)
    return fallback or LLMClient()


def task_or_none(task: str) -> LLMClient | None:
    return LLMClient(task=task) if enabled(task) else None


__all__ = ["enabled", "client_for", "task_or_none"]
