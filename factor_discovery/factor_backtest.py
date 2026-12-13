"""合格因子 → 横截面目标组合 → BacktestEngine 回测。

流程：
1. 用因子表达式在历史行情上算出逐股因子值；
2. 每个再平衡日横截面排序，取 top N 作为目标组合；
3. `FactorRotationStrategy` 把目标组合交给现有 `BacktestEngine`：
   收盘产单、次日开盘成交，非目标持仓由引擎的 factor_rebalance 钩子卖出。

因子值方向已在评估阶段确定（`evaluation.direction`），这里统一转成
“分数越高越该持有”，再做 top N。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from backtest.engine_factory import create_engine
from factor_discovery.expression import FactorExpression
from factor_discovery.evaluator import load_universe
from factor_discovery.rotation import FactorRotationStrategy
from utils.csv_manager import CSVManager

DEFAULT_START = "2024-01-01"
DEFAULT_END = "2025-12-31"
DEFAULT_TOP_N = 20


@dataclass
class RotationPlan:
    signals: dict[str, dict[str, dict[str, Any]]]
    targets: dict[str, set[str]]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "signals": {
                day: {code: dict(sig) for code, sig in by_code.items()}
                for day, by_code in self.signals.items()
            },
            "targets": {day: sorted(codes) for day, codes in self.targets.items()},
            "stats": self.stats,
        }


def load_factor_panel(
    expression: str | FactorExpression,
    codes: Iterable[str],
    start: str,
    end: str,
    *,
    data_dir: str = "data",
) -> pd.DataFrame:
    """读取行情并计算逐股因子值，返回 long 面板 date/code/close/volume/factor/name。"""
    expr = expression if isinstance(expression, FactorExpression) else FactorExpression(expression)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if start_ts > end_ts:
        raise ValueError("start 晚于 end")

    names_path = Path(data_dir) / "stock_names.json"
    names: dict[str, str] = {}
    if names_path.exists():
        names = json.loads(names_path.read_text(encoding="utf-8"))

    manager = CSVManager(data_dir)
    frames: list[pd.DataFrame] = []
    for code in sorted(set(codes)):
        df = manager.read_stock(code)
        if df is None or df.empty or len(df) < 60:
            continue
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.sort_values("date").reset_index(drop=True)
        # 先在完整历史上算因子（允许 start 前预热），再裁到回测区间
        df["factor"] = expr.eval(df)
        df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
        if df.empty:
            continue
        df["code"] = code
        df["name"] = names.get(code, "")
        frames.append(df[["date", "code", "name", "close", "volume", "factor"]])

    if not frames:
        raise ValueError("没有可用行情，无法构建因子面板")
    return pd.concat(frames, ignore_index=True)


def build_rotation_plan(
    panel: pd.DataFrame,
    *,
    top_n: int = DEFAULT_TOP_N,
    direction: int = 1,
    rebalance: str = "monthly",
    min_cross_section: int = 20,
    start: str | None = None,
    end: str | None = None,
) -> RotationPlan:
    """每个再平衡日选因子分数最高的 top_n，生成引擎可查表的信号。"""
    if top_n < 1:
        raise ValueError("top_n 必须 >= 1")
    if direction not in (1, -1):
        raise ValueError("direction 只能是 1 或 -1")
    if rebalance not in ("monthly", "weekly"):
        raise ValueError("rebalance 只支持 monthly/weekly")

    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["factor"] = pd.to_numeric(frame["factor"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    frame["name"] = frame["name"].fillna("").astype(str)

    frame = frame[
        np.isfinite(frame["factor"])
        & (frame["close"] > 0)
        & (frame["volume"] > 0)
        & ~frame["name"].str.startswith(("ST", "*ST"))
        & ~frame["name"].str.contains("退", na=False)
    ]
    if start:
        frame = frame[frame["date"] >= pd.Timestamp(start)]
    if end:
        frame = frame[frame["date"] <= pd.Timestamp(end)]
    if frame.empty:
        raise ValueError("过滤后没有有效因子值")

    period = frame["date"].dt.to_period("M" if rebalance == "monthly" else "W")
    rebalance_dates = sorted(frame.groupby(period)["date"].min().tolist())

    signals: dict[str, dict[str, dict[str, Any]]] = {}
    targets: dict[str, set[str]] = {}
    candidate_counts: list[int] = []

    for day in rebalance_dates:
        rows = frame[frame["date"] == day].copy()
        if len(rows) < min_cross_section:
            continue
        rows["score"] = direction * rows["factor"]
        rows = rows.sort_values(["score", "code"], ascending=[False, True])
        top = rows.head(top_n)
        key = pd.Timestamp(day).strftime("%Y-%m-%d")
        targets[key] = set(top["code"])
        signals[key] = {
            row["code"]: {
                "date": key,
                "close": float(row["close"]),
                "factor_value": round(float(row["factor"]), 6),
                "score": round(float(row["score"]), 6),
                "reasons": ["factor_top", f"score={float(row['score']):.4f}"],
                "category": "factor_rotation",
            }
            for _, row in top.iterrows()
        }
        candidate_counts.append(len(rows))

    if not targets:
        raise ValueError("没有满足最小截面数量的再平衡日")

    turnover: list[float] = []
    previous: set[str] = set()
    for key in sorted(targets):
        current = targets[key]
        if previous:
            turnover.append(len(previous.symmetric_difference(current)) / max(len(previous | current), 1))
        previous = current

    stats = {
        "rebalances": len(targets),
        "top_n": top_n,
        "direction": direction,
        "rebalance": rebalance,
        "min_cross_section": min_cross_section,
        "avg_candidates": round(float(np.mean(candidate_counts)), 1),
        "avg_turnover": round(float(np.mean(turnover)), 4) if turnover else 0.0,
        "first_rebalance": min(targets),
        "last_rebalance": max(targets),
    }
    return RotationPlan(signals=signals, targets=targets, stats=stats)


def _plain(value: Any) -> Any:
    """numpy 标量转 Python 原生类型，保证 json 可序列化。"""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _date_str(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001
        return str(value)


def _trade_dict(pos: Any) -> dict[str, Any]:
    """单笔成交的完整快照，回测 JSON / CSV 都用这一份字段。"""
    holding_days = None
    if pos.entry_date is not None and pos.exit_date is not None:
        try:
            holding_days = int((pd.Timestamp(pos.exit_date) - pd.Timestamp(pos.entry_date)).days)
        except Exception:  # noqa: BLE001
            holding_days = None
    partial = []
    for item in getattr(pos, "partial_exits", []) or []:
        partial.append({
            "date": _date_str(item.get("date")),
            "price": _plain(item.get("price")),
            "shares": _plain(item.get("shares")),
            "net_proceeds": _plain(item.get("net_proceeds")),
            "pnl_pct": _plain(item.get("pnl_pct")),
        })
    return {
        "code": getattr(pos, "code", ""),
        "name": getattr(pos, "name", ""),
        "entry_date": _date_str(getattr(pos, "entry_date", None)),
        "entry_price": _plain(getattr(pos, "entry_price", None)),
        "shares": _plain(getattr(pos, "shares", None)),
        "exit_date": _date_str(getattr(pos, "exit_date", None)),
        "exit_price": _plain(getattr(pos, "exit_price", None)),
        "exit_reason": getattr(pos, "exit_reason", None),
        "holding_days": holding_days,
        "pnl_pct": round(float(getattr(pos, "pnl_pct", 0.0) or 0.0), 6),
        "pnl_amount": round(float(getattr(pos, "pnl_amount", 0.0) or 0.0), 2),
        "entry_cost": round(float(getattr(pos, "entry_cost", 0.0) or 0.0), 2),
        "strategy": getattr(pos, "strategy", None),
        "signal_reasons": str(getattr(pos, "signal_reasons", ""))[:300],
        "partial_exits": partial,
    }


def run_factor_backtest(
    *,
    name: str,
    expression: str | None = None,
    panel: pd.DataFrame | None = None,
    direction: int,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    top_n: int = DEFAULT_TOP_N,
    stocks: int = 120,
    rebalance: str = "monthly",
    data_dir: str = "data",
    codes: Sequence[str] | None = None,
    initial_cash: float = 1_000_000,
    min_cross_section: int = 20,
    with_trades: bool = False,
) -> dict[str, Any]:
    """构建因子组合并跑现有回测引擎，返回 summary + 组合构建统计。

    ``panel`` 用于已经算好因子值的场景（如文本事件因子）；不传则按
    ``expression`` 从行情现算。
    """
    universe = list(codes) if codes else load_universe(stocks, data_dir)
    if not universe:
        raise ValueError("股票池为空")
    top_n = min(top_n, len(universe))

    if panel is None:
        if not expression:
            raise ValueError("panel 与 expression 至少传一个")
        panel = load_factor_panel(expression, universe, start, end, data_dir=data_dir)
    else:
        required = {"date", "code", "name", "close", "volume", "factor"}
        missing = required - set(panel.columns)
        if missing:
            raise ValueError(f"panel 缺少列: {sorted(missing)}")
        panel = panel.copy()

    plan = build_rotation_plan(
        panel,
        top_n=top_n,
        direction=direction,
        rebalance=rebalance,
        min_cross_section=min_cross_section,
        start=start,
        end=end,
    )
    strategy = FactorRotationStrategy(plan.signals, plan.targets, name, top_n)

    engine = create_engine(
        strategies=[strategy],
        overrides={
            "initial_cash": initial_cash,
            "max_positions": top_n,
            "position_size": 0.95 / top_n,
            "hold_days": 100_000,
            "take_profit": 9.9,
            "stop_loss": -0.99,
            "max_industry_pct": 1.0,
            "dynamic_exit_enabled": False,
        },
    )
    engine.data_dir = data_dir
    engine.b1_resonance_enabled = False
    # 因子研究要看到完整组合表现，不能被选股策略的账户级熔断提前截断；
    # 回撤/单日亏损仍记录在 summary 里，但不冻结交易。
    engine.max_drawdown_limit = 1.0
    engine.daily_loss_limit = 1.0

    load_start = (pd.Timestamp(start) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    manager = CSVManager(data_dir)
    engine.load_data(manager, universe, load_start, end, [strategy], evaluation_start=start)
    engine.precompute_indicators([strategy])
    engine.run([strategy])

    out = {
        "factor": {"name": name, "expression": expression or "panel", "direction": direction},
        "period": {"start": start, "end": end},
        "params": {
            "top_n": top_n,
            "stocks": len(universe),
            "rebalance": rebalance,
            "position_size": 0.95 / top_n,
            "hold_days": 100_000,
            "take_profit": 9.9,
            "stop_loss": -0.99,
        },
        "plan": plan.stats,
        "summary": engine.summary(),
    }
    if with_trades:
        out["trades"] = [_trade_dict(t) for t in engine.closed_trades]
    return out


__all__ = [
    "DEFAULT_END",
    "DEFAULT_START",
    "DEFAULT_TOP_N",
    "RotationPlan",
    "build_rotation_plan",
    "load_factor_panel",
    "run_factor_backtest",
]
