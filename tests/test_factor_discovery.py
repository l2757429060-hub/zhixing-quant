"""因子发现模块的离线测试：解析安全、LLM输出过滤、门禁与落库。"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_discovery.evaluator import evaluate_proposals
from factor_discovery.expression import ExpressionError, FactorExpression
from factor_discovery.factor_backtest import build_rotation_plan
from factor_discovery.generator import FactorGenerator
from factor_discovery.rotation import FactorRotationStrategy
from factor_discovery.schema import FactorProposal, GenerationResult
from factor_discovery.store import FactorRegistry
from utils.llm_client import LLMResponse


def _make_df(n=120):
    rng = np.random.default_rng(7)
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, n),
            "amount": close * rng.integers(1_000_000, 5_000_000, n),
            "turnover": rng.uniform(0.5, 5, n),
            "market_cap": rng.uniform(1e9, 1e10, n),
        }
    )


def test_expression_parses_and_evaluates():
    expr = FactorExpression("close / ts_mean(close, 20) - 1")
    values = expr.eval(_make_df())
    assert len(values) == 120
    assert np.isfinite(values[30:]).all()
    assert expr.formula == "close / ts_mean(close, 20) - 1"


def test_expression_rejects_unsafe_syntax():
    for text in (
        "close.shift(-1)",
        "__import__('os').system('dir')",
        "close[0]",
        "delay(close, -1)",
        "ts_mean(close, 0)",
        "unknown_field + 1",
        "lambda x: x",
    ):
        with pytest.raises(ExpressionError):
            FactorExpression(text)


def test_rank_and_window_defaults():
    values = FactorExpression("rank(close)").eval(_make_df())
    assert np.isfinite(values[-1])


def test_comparison_and_where():
    expr = FactorExpression("where(close > delay(ts_max(close, 20), 1), 1, -1)")
    values = expr.eval(_make_df())
    assert set(np.unique(values)).issubset({-1.0, 1.0})
    assert (values == 1).any()


class FakeClient:
    provider = "local"
    model = "fake-qwen"

    def __init__(self, payload):
        self.payload = payload

    def chat(self, *args, **kwargs):
        return LLMResponse(
            content=json.dumps(self.payload, ensure_ascii=False),
            provider=self.provider,
            model=self.model,
            elapsed_s=0.1,
        )


def test_generator_filters_invalid_and_duplicate():
    payload = {
        "proposals": [
            {
                "name": "reversion",
                "hypothesis": "短期偏离均值",
                "expression": "close / ts_mean(close,20) - 1",
                "direction": 1,
            },
            {
                "name": "bad",
                "hypothesis": "未来函数",
                "expression": "close.shift(-1)",
                "direction": 1,
            },
            {
                "name": "dup",
                "hypothesis": "重复",
                "expression": "close/ts_mean(close,20)-1",
                "direction": 1,
            },
            {
                "name": "future",
                "hypothesis": "负窗口",
                "expression": "delay(close, -1)",
                "direction": 1,
            },
            {
                "name": "量价背离",
                "hypothesis": "量价相关性下降",
                "expression": "ts_corr(close, volume, 10)",
                "direction": "short",
            },
        ]
    }
    gen = FactorGenerator(FakeClient(payload), max_tokens=512)
    result = gen.propose("量价关系", n=3)
    assert len(result.proposals) == 2
    assert result.proposals[0].name == "reversion"
    assert result.proposals[1].direction == -1
    assert len(result.rejected) == 3
    assert result.provider == "local"


def test_generation_result_roundtrip():
    proposal = FactorProposal.from_dict(
        {"name": "x", "hypothesis": "h", "expression": "close / delay(close,5)", "direction": 1}
    )
    result = GenerationResult("idea", [proposal], [], "local", "m", 1.2)
    data = result.to_dict()
    restored = FactorProposal.from_dict(data["proposals"][0])
    assert restored.formula == proposal.formula


def test_registry_dedupes(tmp_path):
    registry = FactorRegistry(tmp_path / "registry.jsonl")
    proposal = FactorProposal.from_dict(
        {"name": "x", "hypothesis": "h", "expression": "close / ts_mean(close,10)", "direction": 1}
    )
    generation = GenerationResult("idea", [proposal], [], "local", "m", 0.5)
    first = registry.save_batch(generation)
    second = registry.save_batch(generation)
    assert first == {"added": 1, "updated": 0, "total": 1}
    assert second["added"] == 0
    assert len(registry.load()) == 1
    assert registry.expressions() == {"close / ts_mean(close, 10)"}


def _fake_ic(mean_ic, n=60, ir=0.6):
    return {
        "mean_ic": mean_ic,
        "std_ic": 0.1,
        "ir": ir,
        "pos_pct": 0.6,
        "n": n,
        "observations": n * 8,
        "status": "ok",
    }


def test_gate_passes_on_train_direction_and_val_confirmation(monkeypatch):
    values = {"2021-01-01": 0.06, "2024-01-01": 0.04, "2025-01-01": 0.05}

    def fake_eval(alpha, codes, start, end, **kwargs):
        return _fake_ic(values[start])

    monkeypatch.setattr("factor_discovery.evaluator.evaluate_ic", fake_eval)
    proposal = FactorProposal.from_dict(
        {"name": "p", "hypothesis": "h", "expression": "close / ts_mean(close,20)", "direction": 1}
    )
    report = evaluate_proposals([proposal], codes=[f"00000{i}" for i in range(6)])
    assert report["results"][0]["eligible"] is True
    assert report["results"][0]["test"]["ic_adj"] == pytest.approx(0.05)


def test_gate_rejects_when_validation_sign_flips(monkeypatch):
    values = {"2021-01-01": 0.06, "2024-01-01": -0.04, "2025-01-01": 0.05}

    def fake_eval(alpha, codes, start, end, **kwargs):
        return _fake_ic(values[start])

    monkeypatch.setattr("factor_discovery.evaluator.evaluate_ic", fake_eval)
    proposal = FactorProposal.from_dict(
        {"name": "p", "hypothesis": "h", "expression": "close / ts_mean(close,20)", "direction": 1}
    )
    report = evaluate_proposals([proposal], codes=[f"00000{i}" for i in range(6)])
    assert report["results"][0]["eligible"] is False
    assert "验证段" in report["results"][0]["reason"]


def test_real_evaluate_ic_on_synthetic_panel(tmp_path):
    source = Path("data/00/000001.csv")
    if not source.exists():
        pytest.skip("缺少真实行情样例，跳过集成测试")
    dates = (
        pd.read_csv(source, parse_dates=["date"])["date"]
        .sort_values()
        .tail(180)
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(3)
    codes = []
    for i in range(8):
        code = f"00000{i}"
        codes.append(code)
        close = 10 * np.exp(np.cumsum(rng.normal(0.001, 0.02, len(dates))))
        frame = pd.DataFrame(
            {
                "date": dates.dt.strftime("%Y-%m-%d"),
                "open": close * 0.99,
                "high": close * 1.02,
                "low": close * 0.98,
                "close": close,
                "volume": rng.integers(100_000, 1_000_000, len(dates)),
                "amount": close * rng.integers(100_000, 1_000_000, len(dates)),
            }
        )
        path = tmp_path / "data" / code[:2] / f"{code}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

    from strategy.alpha_search import evaluate_ic

    result = evaluate_ic(
        FactorExpression("close / ts_mean(close, 5) - 1"),
        codes,
        dates.iloc[20].strftime("%Y-%m-%d"),
        dates.iloc[-1].strftime("%Y-%m-%d"),
        forward_days=10,
        n_stocks=8,
        data_dir=str(tmp_path / "data"),
    )
    assert result["status"] == "ok"
    assert result["n"] >= 10
    assert math.isfinite(result["mean_ic"])


def _plan_panel():
    dates = [pd.Timestamp("2024-01-02")] * 6 + [pd.Timestamp("2024-02-01")] * 6
    frame = pd.DataFrame(
        {
            "date": dates,
            "code": [f"00000{i}" for i in range(6)] * 2,
            "name": [""] * 12,
            "close": [10.0] * 12,
            "volume": [1_000_000] * 12,
            "factor": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] * 2,
        }
    )
    return frame


def test_build_rotation_plan_picks_top_scores():
    plan = build_rotation_plan(
        _plan_panel(), top_n=2, direction=1, rebalance="monthly", min_cross_section=5
    )
    assert plan.stats["rebalances"] == 2
    assert plan.targets["2024-01-02"] == {"000004", "000005"}
    assert plan.targets["2024-02-01"] == {"000004", "000005"}
    assert plan.stats["avg_turnover"] == 0.0
    assert len(plan.signals["2024-01-02"]) == 2


def test_build_rotation_plan_respects_direction():
    plan = build_rotation_plan(
        _plan_panel(), top_n=2, direction=-1, rebalance="monthly", min_cross_section=5
    )
    assert plan.targets["2024-01-02"] == {"000000", "000001"}


def test_rotation_strategy_lookup():
    plan = build_rotation_plan(
        _plan_panel(), top_n=2, direction=1, rebalance="monthly", min_cross_section=5
    )
    strategy = FactorRotationStrategy(plan.signals, plan.targets, "test_factor", 2)
    day = pd.Timestamp("2024-01-02")
    df = pd.DataFrame([{"date": day, "close": 10.0}])
    assert len(strategy.select_stocks(df, "000005")) == 1
    assert strategy.select_stocks(df, "000000") == []
    assert strategy.target_codes(day) == {"000004", "000005"}
    assert strategy.target_codes(pd.Timestamp("2024-01-03")) is None


def test_engine_rebalance_hook_closes_non_target():
    from backtest.engine import BacktestEngine, Position

    today = pd.Timestamp("2024-01-03")
    previous = pd.Timestamp("2024-01-02")
    engine = BacktestEngine(
        initial_cash=100_000, hold_days=100_000, take_profit=9.9, stop_loss=-0.99
    )
    engine.daily_idx = {
        previous: {"000001": {"date": previous, "open": 10.0, "close": 10.0}},
        today: {"000001": {"date": today, "open": 10.0, "close": 10.0}},
    }
    engine.trading_days = [previous, today]
    engine.positions = [
        Position(
            code="000001", name="测试", entry_date=previous, entry_price=10.0,
            shares=100, strategy_name="FactorRotationStrategy", signal_reasons=[],
        )
    ]
    closed = []
    engine._close_position = lambda pos, date, price, reason: closed.append(reason) or True

    strategy = FactorRotationStrategy(
        {}, {"2024-01-03": {"000002"}}, "test_factor", 1
    )
    engine._before_trading(today, [strategy])
    assert closed == ["factor_rebalance"]

