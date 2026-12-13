"""core 契约层：注册表、结构契约、配置组装。"""
from __future__ import annotations

import pytest

from core.contracts import BarStore, LLMProvider
from core.registry import Registry, UnknownProvider, groups, registry
from core.services import Services


# ----------------------------------------------------------------------
# 注册表
# ----------------------------------------------------------------------
def test_registry_create_and_alias():
    reg = Registry("demo")
    reg.register("alpha", lambda x=1: {"x": x}, aliases=("A",))
    assert reg.create("alpha", x=2) == {"x": 2}
    assert reg.create(" a ", x=3) == {"x": 3}
    assert reg.resolve_name("A") == "alpha"
    assert reg.names() == ["alpha"]


def test_registry_unknown_lists_candidates():
    reg = Registry("demo")
    reg.register("alpha", lambda: None)
    with pytest.raises(UnknownProvider) as excinfo:
        reg.create("beta")
    assert "alpha" in str(excinfo.value)


def test_registry_rejects_duplicate_unless_replace():
    reg = Registry("demo")
    reg.register("alpha", lambda: 1)
    with pytest.raises(ValueError):
        reg.register("alpha", lambda: 2)
    reg.register("alpha", lambda: 3, replace=True)
    assert reg.create("alpha") == 3


def test_registry_lazy_spec_only_imports_on_use():
    reg = Registry("demo")
    reg.register("path", "pathlib:Path")
    provider = reg.get("path")
    assert provider.is_lazy is True
    assert str(reg.create("path", "x")) == "x"


def test_registry_bad_spec_raises():
    reg = Registry("demo")
    reg.register("bad", "not-a-spec")
    with pytest.raises(ValueError):
        reg.create("bad")


# ----------------------------------------------------------------------
# 结构契约
# ----------------------------------------------------------------------
def test_csv_manager_satisfies_bar_store(tmp_path):
    from utils.csv_manager import CSVManager

    assert isinstance(CSVManager(tmp_path), BarStore)


def test_llm_client_satisfies_llm_provider():
    from utils.llm_client import LLMClient

    assert isinstance(LLMClient(provider="local"), LLMProvider)


# ----------------------------------------------------------------------
# 内置登记
# ----------------------------------------------------------------------
def test_builtin_groups_registered():
    all_groups = groups()
    for name in ("store", "bars", "quotes", "signals", "llm", "notifier"):
        assert name in all_groups, f"缺少组 {name}"
    assert "tdx" in all_groups["bars"]
    assert "akshare" in all_groups["bars"]
    assert "local" in all_groups["llm"]
    assert "wechat" in all_groups["notifier"]


# ----------------------------------------------------------------------
# 配置组装
# ----------------------------------------------------------------------
def _config(tmp_path, **overrides):
    base = {
        "data_dir": str(tmp_path),
        "data_source": "tdx",
        "data_sources": {"enabled": False},
        "llm": {"provider": "local"},
        "notify": {"channel": "wechat"},
    }
    base.update(overrides)
    return base


def test_services_plan_from_disabled_signals(tmp_path):
    svc = Services(config=_config(tmp_path))
    plan = svc.plan()
    assert plan["store"] == "csv"
    assert plan["bars"] == "tdx"
    assert plan["quotes"] is None
    assert plan["signals"] is None
    assert plan["llm"] == "local"


def test_services_uses_configured_provider(tmp_path):
    registry("bars").register(
        "__fake__",
        lambda data_dir=None, **_: {"data_dir": data_dir},
        replace=True,
        description="测试替身",
    )
    svc = Services(config=_config(tmp_path, data_source="__fake__"))
    assert svc.bars == {"data_dir": str(tmp_path)}


def test_services_store_is_csv_manager(tmp_path):
    svc = Services(config=_config(tmp_path))
    assert type(svc.store).__name__ == "CSVManager"
    assert str(svc.store.data_dir) == str(tmp_path)


def test_services_unknown_source_fails_loudly(tmp_path):
    svc = Services(config=_config(tmp_path, data_source="no-such-source"))
    with pytest.raises(UnknownProvider):
        _ = svc.bars
