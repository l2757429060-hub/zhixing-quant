"""Regression coverage for pattern-stage data contracts."""
from types import SimpleNamespace

import pandas as pd

from pipeline.context import PipelineContext
from pipeline.stages import AIReviewStage, PatternStage
from strategy.consensus import ConsensusScorer
from strategy.pattern_feature_extractor import PatternFeatureExtractor
from utils.technical import calculate_zhixing_trend


def _ascending_prices_as_descending_bars(days=150):
    """Return the project-standard, newest-first bars for a steady uptrend."""
    dates = pd.date_range("2026-01-01", periods=days, freq="B")
    closes = pd.Series(range(10, 10 + days), dtype=float)
    return pd.DataFrame({
        "date": dates[::-1],
        "open": closes.iloc[::-1].values,
        "high": (closes + 1).iloc[::-1].values,
        "low": (closes - 1).iloc[::-1].values,
        "close": closes.iloc[::-1].values,
        "volume": 1_000_000,
    })


def test_pattern_trend_uses_descending_indicator_contract_before_feature_ordering():
    bars = _ascending_prices_as_descending_bars()
    expected = calculate_zhixing_trend(bars)
    latest = bars.iloc[0]
    expected_short = expected.iloc[0]["short_term_trend"]
    expected_bull = expected.iloc[0]["bull_bear_line"]

    features = PatternFeatureExtractor(lookback_days=len(bars)).extract(bars)
    trend = features["trend_structure"]

    # Both lines are rolling historical values, not a relabelled last close.
    assert expected_short != latest["close"]
    assert expected_bull != latest["close"]
    assert trend["price_vs_short_pct"] == round(
        (latest["close"] - expected_short) / expected_short * 100, 4
    )
    assert trend["price_vs_bullbear_pct"] == round(
        (latest["close"] - expected_bull) / expected_bull * 100, 4
    )


def test_pattern_score_is_written_to_b1_raw_signal_before_consensus(monkeypatch):
    class FakeLibrary:
        def __init__(self, _csv):
            self.cases = {"case": object()}

        def find_best_match(self, _code, _df, lookback_days):
            assert lookback_days > 0
            return {"best_match": {
                "similarity_score": 88,
                "case_name": "回归案例",
                "case_date": "2020-01-01",
            }}

    import strategy.pattern_library as pattern_library
    import pipeline.stages as stages

    monkeypatch.setattr(pattern_library, "B1PatternLibrary", FakeLibrary)
    monkeypatch.setattr(stages.Selector, "validate_bowl_structure", lambda _df: True)

    signal = {"category": "bowl_center", "close": 10.0}
    ctx = PipelineContext(
        data=SimpleNamespace(csv=object()),
        results={"BowlReboundStrategy": [{
            "code": "000001", "name": "测试", "signals": [signal],
        }]},
        indicators={"000001": _ascending_prices_as_descending_bars(60)},
    )

    PatternStage().run(ctx)

    assert signal["similarity_score"] == 88
    assert ctx.matched[0]["similarity_score"] == 88
    scored = ConsensusScorer().score(ctx.results, {})
    assert scored[0]["ranking_features"]["similarity"] == 88


def test_ai_review_market_cap_presentation_converts_yuan_to_yi():
    ctx = PipelineContext(realtime_caps={"000001": 5_000_000_000})
    prompt = AIReviewStage._build_review_prompt(
        {"code": "000001", "name": "测试", "strategy": "B1", "category": "any", "close": 10},
        ctx,
    )
    assert "总市值: 50亿" in prompt
