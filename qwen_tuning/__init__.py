"""Qwen 小模型领域特调模块。

独立于选股主流程：只负责数据构造、LoRA 训练、评测与任务路由，
不修改核心策略，也不直接产生交易指令。
"""
from qwen_tuning.tasks import TASK_IDS, TASKS, TaskSpec, validate_output

__all__ = ["TASK_IDS", "TASKS", "TaskSpec", "validate_output"]
