"""参数视图：引擎默认值 + 各策略 YAML 覆盖。

背景：`backtest/engine_factory.DEFAULTS` 与 `config/strategy_params.yaml`
是两份文件、两类参数（引擎级 vs 策略级），但键名有重叠（hold_days、
stop_loss、take_profit 等）。本模块只做**只读合并与差异检查**，
不改任何一方的取值——策略侧文件在 strategy/ 下，按约定不动。

    python -m core params --diff
"""
from __future__ import annotations

from typing import Any


def engine_defaults() -> dict:
    from backtest.engine_factory import get_engine_defaults

    return get_engine_defaults()


def strategy_names() -> list[str]:
    from backtest.engine_factory import all_strategy_params

    return sorted(all_strategy_params())


def strategy_params(name: str) -> dict:
    from backtest.engine_factory import get_strategy_params

    return get_strategy_params(name)


def resolved(name: str) -> dict:
    """引擎默认值打底、策略 YAML 覆盖。仅用于查看，不参与运行期装配。"""
    merged = engine_defaults()
    merged.update(strategy_params(name))
    return merged


def divergences(names: list[str] | None = None) -> list[dict]:
    """列出同名键在 DEFAULTS 与策略 YAML 中取值不同的项。"""
    base = engine_defaults()
    rows: list[dict] = []
    for name in (names or strategy_names()):
        for key, value in strategy_params(name).items():
            if key in base and base[key] != value:
                rows.append({
                    "strategy": name,
                    "key": key,
                    "default": base[key],
                    "strategy_value": value,
                })
    return rows


__all__ = [
    "engine_defaults", "strategy_names", "strategy_params",
    "resolved", "divergences",
]
