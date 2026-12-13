"""回测引擎入口。

默认引擎工厂仍由 backtest/engine_factory.py 实现（参数单一真相源）；
这里只负责"按名字取引擎"：event（默认事件引擎）、amv（0AMV 择时叠加）。
新引擎（向量化、ML）实现同一套构造签名后登记到 core/providers.py 即可。

    from core.engines import create_engine
    engine = create_engine("event", overrides={"hold_days": 10})
"""
from __future__ import annotations

from typing import Any

from core.registry import registry


def create_engine(kind: str = "default", *, strategies: list | None = None,
                  overrides: dict | None = None, strategy_tilt: dict | None = None,
                  **extra) -> Any:
    kwargs: dict[str, Any] = {
        "strategies": strategies,
        "overrides": overrides,
        "strategy_tilt": strategy_tilt,
    }
    kwargs.update(extra)
    return registry("engine").create(kind, **kwargs)


def defaults() -> dict:
    """引擎默认参数（委托 engine_factory，保持单一真相源）。"""
    from backtest.engine_factory import get_engine_defaults

    return get_engine_defaults()


def create_strategy(name: str, extra_params: dict | None = None):
    """按名字创建带 YAML 参数的策略实例。"""
    from backtest.engine_factory import create_strategy as _create

    return _create(name, extra_params)


def _create_amv(strategies: list | None = None, overrides: dict | None = None,
                strategy_tilt: dict | None = None, amv_timing=None):
    from backtest.amv_engine import OriginalAmvEngine
    from backtest.engine_factory import create_engine as _factory

    return _factory(
        strategies=strategies,
        overrides=overrides,
        strategy_tilt=strategy_tilt,
        engine_cls=OriginalAmvEngine,
        amv_timing=amv_timing,
    )


__all__ = ["create_engine", "defaults", "create_strategy"]
