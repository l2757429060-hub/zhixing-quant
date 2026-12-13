"""按任务调用特调 Qwen 的轻量封装。

用 ``LLMClient(task=...)`` 读取 config.yaml 的 ``llm.tasks.<task>`` 路由，
并注入对应 system prompt；不改变现有业务调用方的默认行为。
"""
from __future__ import annotations

import json
from typing import Any

from qwen_tuning.tasks import TASKS, parse_json_object, validate_output
from utils.llm_client import LLMClient, LLMError


class TaskQwen:
    def __init__(self, task: str, client: LLMClient | None = None):
        if task not in TASKS:
            raise KeyError(f"未知任务: {task}")
        self.task = task
        self.spec = TASKS[task]
        self.client = client or LLMClient(task=task)

    @property
    def model(self) -> str:
        return self.client.model

    def ask(self, user: str, *, validate: bool = True, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("json_object", True)
        kwargs.setdefault("temperature", 0.2)
        response = self.client.chat(user, system=self.spec.system_prompt, **kwargs)
        obj = parse_json_object(response.content)
        if validate:
            errors = validate_output(self.task, obj)
            if errors:
                retry = (
                    f"{user}\n\n上一次输出未通过 schema 校验："
                    f"{'; '.join(errors)}。请只输出修正后的完整 JSON，不要解释。"
                )
                response = self.client.chat(retry, system=self.spec.system_prompt, **kwargs)
                obj = parse_json_object(response.content)
                errors = validate_output(self.task, obj)
                if errors:
                    raise LLMError("输出未通过 schema 校验: " + "; ".join(errors))
        return obj

    def ask_json(self, user: str, **kwargs: Any) -> str:
        return json.dumps(self.ask(user, **kwargs), ensure_ascii=False)


__all__ = ["TaskQwen"]
