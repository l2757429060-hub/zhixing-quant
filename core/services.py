"""按 config/config.yaml 组装各接缝的默认实现。

设计取向：
- 惰性：只有真正访问某个属性时才 import 对应模块、才实例化；
- 零新配置：沿用既有键（data_dir / data_source / data_sources / llm / notify），
  不引入第二套开关，避免与 config.yaml 漂移；
- 可替换：每个属性都走 core.registry，换成别的实现只改配置值。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping

from core.registry import registry

DEFAULT_CONFIG_PATH = "config/config.yaml"


@dataclass
class Services:
    """一次运行所需的全部接缝实现。"""

    config: Mapping[str, Any] = field(default_factory=dict)
    data_dir: Path | str | None = None
    config_path: str | None = None

    def __post_init__(self) -> None:
        if self.data_dir is None:
            self.data_dir = self.config.get("data_dir", "data")
        self.data_dir = Path(self.data_dir)

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        path: str = DEFAULT_CONFIG_PATH,
        *,
        data_dir: str | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "Services":
        """从 YAML 读取配置；overrides 用于测试或临时覆盖顶层键。"""
        from utils.config_loader import load_yaml_config

        config = load_yaml_config(path) or {}
        if overrides:
            config = {**config, **dict(overrides)}
        return cls(config=config, data_dir=data_dir, config_path=str(path))

    # ------------------------------------------------------------------
    # 选择结果（不实例化，供日志与 CLI 使用）
    # ------------------------------------------------------------------
    @property
    def store_name(self) -> str:
        return str(self.config.get("store") or "csv").strip().lower()

    @property
    def bars_name(self) -> str:
        value = self.config.get("data_source") or "tdx"
        return str(value).strip().lower()

    @property
    def data_sources_enabled(self) -> bool:
        section = self.config.get("data_sources") or {}
        return bool(section.get("enabled", False))

    @property
    def cache_dir(self) -> str:
        section = self.config.get("data_sources") or {}
        return str(section.get("cache_dir", "data/signal_cache"))

    @property
    def llm_name(self) -> str:
        # 环境变量优先，与 utils.llm_client.resolve_settings 的优先级保持一致
        env = os.getenv("LLM_PROVIDER")
        section = self.config.get("llm") or {}
        return str(env or section.get("provider") or "local").strip().lower()

    @property
    def notifier_name(self) -> str:
        # 环境变量优先，与 utils.wechat_notifier.build_notifier 保持一致
        section = self.config.get("notify") or {}
        return str(os.getenv("NOTIFY_CHANNEL") or section.get("channel") or "wechat").strip().lower()

    def plan(self) -> dict:
        """当前配置会解析到哪些实现。"""
        return {
            "data_dir": str(self.data_dir),
            "store": self.store_name,
            "bars": self.bars_name,
            "quotes": "mootdx" if self.data_sources_enabled else None,
            "signals": "default" if self.data_sources_enabled else None,
            "llm": self.llm_name,
            "notifier": self.notifier_name,
            "execution": "cn_a_share",
            "archive": "files",
        }

    # ------------------------------------------------------------------
    # 接缝实现（首次访问时构建）
    # ------------------------------------------------------------------
    @cached_property
    def store(self):
        """日线仓库，默认本地 CSV。"""
        return registry("store").create(self.store_name, data_dir=str(self.data_dir))

    @cached_property
    def bars(self):
        """日线取数器，默认通达信。"""
        return registry("bars").create(self.bars_name, data_dir=str(self.data_dir))

    @cached_property
    def quotes(self):
        """指数 / 实时报价；多源信号层关闭时为 None。"""
        if not self.data_sources_enabled:
            return None
        return registry("quotes").create("mootdx", cache_dir=self.cache_dir)

    @cached_property
    def signals(self):
        """情绪 / 资金信号；多源信号层关闭时为 None。"""
        if not self.data_sources_enabled:
            return None
        return registry("signals").create("default", cache_dir=self.cache_dir)

    @cached_property
    def llm(self):
        """大模型客户端，provider 取自 llm.provider。"""
        kwargs: dict[str, Any] = {"provider": self.llm_name}
        if self.config_path:
            kwargs["config_path"] = self.config_path
        return registry("llm").create("default", **kwargs)

    @cached_property
    def notifier(self):
        """通知通道；未知通道回落到微信并告警，保持原 build_notifier 行为。"""
        name = self.notifier_name
        reg = registry("notifier")
        if name not in reg:
            name = "wechat"
        return reg.create(reg.resolve_name(name), config=self.config, channel=name)

    @cached_property
    def execution(self):
        """成交与费用口径，默认 A 股规则。"""
        return registry("execution").create("cn_a_share")

    @cached_property
    def archive(self):
        """归档落盘，根目录 data/reports。"""
        return registry("archive").create("files", root=self.data_dir / "reports")


__all__ = ["Services", "DEFAULT_CONFIG_PATH"]
