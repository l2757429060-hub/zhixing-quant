"""横截面指标测试。"""
import numpy as np
import pandas as pd

from ml_factor.metrics import quantile_returns, rank_ic


def _frame(days: int = 20, stocks: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for day in pd.date_range("2024-01-01", periods=days, freq="B"):
        scores = rng.normal(size=stocks)
        rows.extend({"date": day, "code": f"{i:06d}", "score": s,
                     "label": s, "forward_ret": s * 0.02}
                    for i, s in enumerate(scores))
    return pd.DataFrame(rows)


def test_rank_ic_perfect_relation():
    metrics = rank_ic(_frame())
    assert metrics["mean_ic"] > 0.99
    assert metrics["n"] == 20
    assert metrics["pos_pct"] == 1.0


def test_quantile_returns_monotonic():
    result = quantile_returns(_frame())
    assert result["q5"] > result["q1"]
    assert result["top_minus_bottom"] > 0


def test_rank_ic_empty():
    assert rank_ic(pd.DataFrame({"date": [], "score": [], "label": []}))["n"] == 0
