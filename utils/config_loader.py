"""配置加载公共工具 — 统一解析 YAML 配置中的 ${VAR} 环境变量占位符。

背景：config.yaml 中形如 `${DINGTALK_WEBHOOK_URL}` 的占位符过去会原样
透传到下游（钉钉推送静默失败、web token 变成字面量字符串）。
所有加载 config.yaml 的入口都应使用本模块，而不是直接 yaml.safe_load。
"""
import os
import re
from pathlib import Path

import yaml

_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def resolve_env_placeholders(value):
    """递归解析配置中的 ${VAR} 占位符。

    - VAR 已在环境变量中定义 → 替换为环境变量值
    - VAR 未定义 → 保留 `${VAR}` 原样（下游已有守卫可识别）
    支持 str / dict / list 嵌套结构，其余类型原样返回。
    """
    if isinstance(value, str):
        return _PLACEHOLDER.sub(
            lambda m: os.environ.get(m.group(1), m.group(0)), value
        )
    if isinstance(value, dict):
        return {k: resolve_env_placeholders(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_env_placeholders(v) for v in value]
    return value


def load_yaml_config(path):
    """加载 YAML 配置并解析 ${VAR} 占位符；文件不存在返回 {}。"""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return resolve_env_placeholders(yaml.safe_load(f) or {})
