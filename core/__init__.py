"""系统契约层。

对外只暴露三样东西：

- 契约：`core.contracts` 里的 Protocol
  （store / bars / quotes / signals / llm / notifier / execution / archive）
- 注册表：`core.registry`（名字 → 工厂，延迟导入）
- 组装：`core.services.Services`（按 config.yaml 解析出实现）

另有两个辅助入口：`core.engines.create_engine`（按名取回测引擎）、
`core.params`（引擎默认值与策略 YAML 的只读对照）。

    from core import Services
    svc = Services.from_config("config/config.yaml")
    svc.store.read_stock("600519")

命令行自检::

    python -m core list
    python -m core plan
"""
from core import providers  # noqa: F401  导入即完成内置实现登记
from core.contracts import (
    BarProvider,
    BarStore,
    CONTRACTS,
    LLMProvider,
    Notifier,
    QuoteProvider,
    SignalProvider,
)
from core.archive import FileArchive, atomic_write_text
from core.engines import create_engine
from core.registry import (
    Provider,
    Registry,
    UnknownProvider,
    build,
    groups,
    register,
    registry,
)
from core.services import Services

__all__ = [
    "BarStore", "BarProvider", "QuoteProvider", "SignalProvider",
    "LLMProvider", "Notifier", "ExecutionModel", "ArchiveSink", "CONTRACTS",
    "Registry", "Provider", "UnknownProvider",
    "registry", "groups", "register", "build",
    "Services", "FileArchive", "atomic_write_text", "create_engine",
]
