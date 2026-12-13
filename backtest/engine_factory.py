"""
统一引擎工厂 — 所有模块的唯一回测引擎入口。

消除多套参数加载路径，确保 swarm/ combo/ pipeline/ diagnostics 跑的是同一套参数。

用法:
    from backtest.engine_factory import create_engine, load_defaults
    engine = create_engine(strategies=[BowlReboundStrategy()])
"""
import sys
from pathlib import Path
from typing import Optional

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from backtest.engine import BacktestEngine

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PARAMS_PATH = _PROJECT_ROOT / "config" / "strategy_params.yaml"
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"

# 全局默认值 — 单一真相源
DEFAULTS = {
    "initial_cash": 1_000_000,
    # 离场参数 2026-09-05 三窗口 walk-forward 重调优（reports/b1_tune2_20260905.json）：
    #   hold_days 20→10、stop_loss -0.05→-0.04、dynamic_exit 停用——
    #   dynamic_line_break 与碗内入场几何矛盾（中位持仓1天、156/169笔亏损），
    #   任何碗线快速离场均无效（reports/b1_exit_variant_20260905.json），唯一有效是固定离场。
    #   三窗口对比基线：W1 -2.49→+0.77 / W2 -0.79→-0.21 / W3 -1.02→-0.05。
    "hold_days": 10,
    "take_profit": 0.15,
    "stop_loss": -0.04,
    "max_positions": 10,
    "position_size": 0.10,
    "commission": 0.0003,
    "stamp_tax": None,  # 按成交日期切换；显式覆盖仅用于实验
    "slippage": 0.002,
    "max_industry_pct": 0.30,
    "dynamic_exit_enabled": False,  # B1 动态离场已停用（见上方 2026-09-05 调优注释）
    "b1_resonance_enabled": True,  # B1+砖型图共振
    # 风控参数
    "max_drawdown_limit": 0.15,    # 总回撤15%熔断
    "daily_loss_limit": 0.03,      # 单日亏3%强平
    "volatility_position_cap": 0.03,  # ATR>3%仓位减半
}


def _load_yaml_overrides() -> dict:
    """从 strategy_params.yaml 加载已验证的策略参数。"""
    overrides = {}
    if _PARAMS_PATH.exists():
        with open(_PARAMS_PATH, "r", encoding="utf-8") as f:
            all_params = yaml.safe_load(f)
        for strategy_name, params in all_params.items():
            if isinstance(params, dict):
                flat = {}
                for k, v in params.items():
                    if k == "macd" and isinstance(v, dict):
                        for mk, mv in v.items():
                            flat[f"macd_{mk}"] = mv
                    elif not isinstance(v, dict) and not isinstance(v, list):
                        flat[k] = v
                overrides[strategy_name] = flat
    return overrides


# 启动时缓存
_YAML_OVERRIDES = _load_yaml_overrides()


def get_strategy_params(strategy_name: str) -> dict:
    """获取某个策略的已验证参数（从YAML）。"""
    return _YAML_OVERRIDES.get(strategy_name, {}).copy()


def all_strategy_params() -> dict:
    """全部策略的 YAML 参数快照（只读副本）。"""
    return {name: params.copy() for name, params in _YAML_OVERRIDES.items()}


def get_engine_defaults() -> dict:
    """返回引擎默认参数。"""
    return DEFAULTS.copy()


def create_engine(
    strategies: list = None,
    overrides: dict = None,
    strategy_tilt: dict = None,
    engine_cls=None,
    **engine_kwargs,
) -> BacktestEngine:
    """
    创建统一配置的回测引擎。

    Args:
        strategies: 策略实例列表（可选，用于后续 load_data）
        overrides: 引擎参数覆盖（如 hold_days, stop_loss 等）
        strategy_tilt: 策略仓位倾斜 {strategy_name: multiplier}
        engine_cls: 引擎类，默认 BacktestEngine；0AMV 传 OriginalAmvEngine
        engine_kwargs: 透传给引擎构造函数（如 amv_timing）
    """
    params = DEFAULTS.copy()
    if overrides:
        params.update({k: v for k, v in overrides.items() if k in DEFAULTS})

    engine = (engine_cls or BacktestEngine)(
        initial_cash=params["initial_cash"],
        hold_days=params["hold_days"],
        take_profit=params["take_profit"],
        stop_loss=params["stop_loss"],
        max_positions=params["max_positions"],
        position_size=params["position_size"],
        commission=params["commission"],
        stamp_tax=params["stamp_tax"],
        slippage=params["slippage"],
        max_industry_pct=params["max_industry_pct"],
        dynamic_exit_enabled=params["dynamic_exit_enabled"],
        **engine_kwargs,
    )

    engine.b1_resonance_enabled = params.get("b1_resonance_enabled", True)
    if strategy_tilt:
        engine.strategy_tilt = strategy_tilt
    return engine


def create_strategy(strategy_name: str, extra_params: dict = None):
    """
    创建带YAML最优参数的策略实例。

    Args:
        strategy_name: "BowlReboundStrategy" 等
        extra_params: 额外参数覆盖
    """
    from strategy.dual_ma import DualMAStrategy
    from strategy.bowl_rebound import BowlReboundStrategy
    from strategy.brick_chart import BrickChartStrategy
    from strategy.single_needle import SingleNeedleStrategy
    from strategy.lowvol_dividend import LowVolDividendStrategy

    REGISTRY = {
        "DualMAStrategy": DualMAStrategy,
        "BowlReboundStrategy": BowlReboundStrategy,
        "BrickChartStrategy": BrickChartStrategy,
        "SingleNeedleStrategy": SingleNeedleStrategy,
        "LowVolDividendStrategy": LowVolDividendStrategy,
    }

    cls = REGISTRY.get(strategy_name)
    if not cls:
        return None

    baseline = get_strategy_params(strategy_name)
    baseline.pop("features", None)
    if extra_params:
        baseline.update(extra_params)

    return cls(params=baseline) if baseline else cls()
