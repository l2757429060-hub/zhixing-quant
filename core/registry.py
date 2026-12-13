"""名字 → 实现的注册表。

所有接缝共用一套机制：启动时登记"组名 + 名字 + 工厂"，用到时按名字解析。
工厂可以写成 `"模块路径:类名"` 字符串，首次使用时才 import，
因此 `import core` 不会拉起 mootdx / akshare 这类重依赖，也不会联网。

用法::

    from core import registry, register

    @register("bars", "tushare", description="Tushare Pro 日线")
    class TushareFetcher:
        ...

    fetcher = registry("bars").create("tushare", data_dir="data")
"""
from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable


def normalize(name: str) -> str:
    """名字归一：去空格、转小写。"""
    return str(name).strip().lower()


class UnknownProvider(KeyError):
    """请求了未注册的实现。"""

    def __init__(self, group: str, name: str, known: Iterable[str]):
        self.group = group
        self.name = name
        self.known = sorted(known)
        hint = ", ".join(self.known) if self.known else "（该组为空）"
        super().__init__(f"未注册的 {group} 实现: {name!r}；可选: {hint}")


@dataclass(frozen=True)
class Provider:
    """一条登记记录。target 为可调用对象或 "module:attr" 字符串。"""

    group: str
    name: str
    target: str | Callable[..., Any]
    description: str = ""

    @property
    def is_lazy(self) -> bool:
        return isinstance(self.target, str)

    def factory(self) -> Callable[..., Any]:
        """解析出可调用对象；字符串按 "module:attr" 延迟导入。"""
        if callable(self.target):
            return self.target
        spec = str(self.target)
        module_name, sep, attr_path = spec.partition(":")
        if not sep or not module_name or not attr_path:
            raise ValueError(
                f"注册项 {self.group}.{self.name} 的 target 必须是可调用对象"
                f"或 'module:attr' 形式，收到: {spec!r}"
            )
        obj: Any = importlib.import_module(module_name)
        for part in attr_path.split("."):
            obj = getattr(obj, part)
        if not callable(obj):
            raise TypeError(f"{spec!r} 解析结果不可调用: {type(obj).__name__}")
        return obj

    def create(self, *args, **kwargs) -> Any:
        """实例化。位置参数原样透传给工厂。"""
        return self.factory()(*args, **kwargs)


class Registry:
    """单个组内的注册表。进程内共享，写操作加锁，读操作无锁。"""

    def __init__(self, group: str, description: str = ""):
        self.group = group
        self.description = description
        self._items: dict[str, Provider] = {}
        self._factories: dict[str, Callable[..., Any]] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    def register(
        self,
        name: str,
        target: str | Callable[..., Any],
        *,
        aliases: Iterable[str] = (),
        description: str = "",
        replace: bool = False,
    ) -> Provider:
        key = normalize(name)
        if not key:
            raise ValueError("实现名不能为空")
        with self._lock:
            if key in self._items and not replace:
                raise ValueError(
                    f"{self.group}.{key} 已注册；确需覆盖请传 replace=True"
                )
            provider = Provider(self.group, key, target, description)
            self._items[key] = provider
            self._factories.pop(key, None)
            for alias in aliases:
                alias_key = normalize(alias)
                if not alias_key:
                    continue
                if alias_key in self._items and not replace:
                    raise ValueError(
                        f"{self.group}.{alias_key} 已存在，无法作为别名注册"
                    )
                self._items[alias_key] = provider
            return provider

    def get(self, name: str) -> Provider:
        key = normalize(name)
        provider = self._items.get(key)
        if provider is None:
            raise UnknownProvider(self.group, name, self.names())
        return provider

    def create(self, name: str, /, *args, **kwargs) -> Any:
        """按名字实例化。"""
        return self.factory(name)(*args, **kwargs)

    def factory(self, name: str) -> Callable[..., Any]:
        provider = self.get(name)
        cached = self._factories.get(provider.name)
        if cached is None:
            cached = provider.factory()
            self._factories[provider.name] = cached
        return cached

    def names(self) -> list[str]:
        """规范名（不含别名），排序。"""
        return sorted({p.name for p in self._items.values()})

    def resolve_name(self, name: str) -> str:
        """别名 → 规范名。"""
        return self.get(name).name

    def describe(self) -> list[dict]:
        out = []
        seen: set[str] = set()
        for key in sorted(self._items):
            provider = self._items[key]
            if provider.name in seen:
                continue
            seen.add(provider.name)
            aliases = sorted(
                k for k, p in self._items.items()
                if p is provider and k != provider.name
            )
            target = provider.target
            out.append({
                "name": provider.name,
                "aliases": aliases,
                "target": target if isinstance(target, str)
                else getattr(target, "__qualname__", repr(target)),
                "description": provider.description,
            })
        return out

    def __contains__(self, name: object) -> bool:
        return normalize(str(name)) in self._items

    def __len__(self) -> int:
        return len(self.names())


_REGISTRIES: dict[str, Registry] = {}
_REGISTRY_LOCK = threading.RLock()


def registry(group: str, description: str = "") -> Registry:
    """取（或创建）一个组的注册表。"""
    key = normalize(group)
    with _REGISTRY_LOCK:
        reg = _REGISTRIES.get(key)
        if reg is None:
            reg = Registry(key, description)
            _REGISTRIES[key] = reg
        elif description and not reg.description:
            reg.description = description
        return reg


def groups() -> dict[str, Registry]:
    """全部组，按名字排序。"""
    return {key: _REGISTRIES[key] for key in sorted(_REGISTRIES)}


def register(
    group: str,
    name: str | None = None,
    target: str | Callable[..., Any] | None = None,
    *,
    aliases: Iterable[str] = (),
    description: str = "",
    replace: bool = False,
):
    """登记实现；可当装饰器用。

    @register("bars", "tushare", description="...")
    class TushareFetcher: ...
    """
    if name is None:
        raise TypeError("register() 缺少 name")

    def decorator(obj):
        registry(group).register(
            name, obj, aliases=aliases, description=description, replace=replace,
        )
        return obj

    if target is None:
        return decorator
    return decorator(target)


def build(group: str, name: str, /, *args, **kwargs) -> Any:
    """按组名 + 实现名直接实例化。"""
    return registry(group).create(name, *args, **kwargs)


__all__ = [
    "Provider", "Registry", "UnknownProvider",
    "registry", "groups", "register", "build", "normalize",
]
