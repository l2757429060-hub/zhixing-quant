"""策略协同评分测试"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from strategy.consensus import ConsensusScorer, DEFAULT_WEIGHTS


def _make_results(codes_signals):
    """
    codes_signals: [
        ("000001", "股1", "BowlReboundStrategy", "bowl_center", 75),
        ...
    ]
    """
    results = {}
    for code, name, strategy, cat, sim in codes_signals:
        if strategy not in results:
            results[strategy] = []
        results[strategy].append({
            "code": code, "name": name,
            "signals": [{"category": cat, "similarity_score": sim}],
        })
    return results


def _make_df(dif=2.0):
    """构造带 MACD_DIF 的 DataFrame"""
    dates = pd.date_range(end=pd.Timestamp.now(), periods=100, freq='B')[::-1]
    return pd.DataFrame({
        'date': dates,
        'close': np.linspace(10, 15, 100),
        'MACD_DIF': [dif] * 100,
        'MA5': np.linspace(10, 15, 100),
    })


class TestConsensusScorer:

    def test_empty_results(self):
        scorer = ConsensusScorer()
        scored = scorer.score({}, {})
        assert scored == []

    def test_single_strategy_single_stock(self):
        results = _make_results([
            ("000001", "股1", "BowlReboundStrategy", "bowl_center", 75),
        ])
        df = _make_df(dif=2.0)
        stock_data = {"000001": df}

        scorer = ConsensusScorer()
        scored = scorer.score(results, stock_data)

        assert len(scored) == 1
        assert scored[0]["code"] == "000001"
        assert scored[0]["strategy_count"] == 1
        assert scored[0]["macd_status"] == "dif_positive"
        assert 0 < scored[0]["composite_score"] <= 100

    def test_multi_strategy_resonance_bonus(self):
        """两个策略同时信号 → 共振加成"""
        results = _make_results([
            ("000001", "股1", "BowlReboundStrategy", "bowl_center", 75),
            ("000001", "股1", "BrickChartStrategy", "near_duokong", 65),
        ])
        df = _make_df(dif=2.0)
        stock_data = {"000001": df}

        scorer = ConsensusScorer()
        scored = scorer.score(results, stock_data)

        assert len(scored) == 1
        assert scored[0]["resonance"] == "multi"
        assert scored[0]["strategy_count"] == 2

    def test_macd_veto_penalty(self):
        """DIF<0 总分打折"""
        results = _make_results([
            ("000001", "股1", "BowlReboundStrategy", "bowl_center", 75),
        ])
        df_pos = _make_df(dif=2.0)
        df_neg = _make_df(dif=-2.0)

        scorer = ConsensusScorer()
        score_pos = scorer.score(results, {"000001": df_pos})[0]["composite_score"]
        score_neg = scorer.score(results, {"000001": df_neg})[0]["composite_score"]

        assert score_neg < score_pos  # DIF<0 应更低

    def test_scored_sorted_desc(self):
        results = _make_results([
            ("000001", "股1", "BowlReboundStrategy", "bowl_center", 85),
            ("000002", "股2", "BowlReboundStrategy", "bowl_center", 60),
        ])
        stock_data = {c: _make_df(dif=2.0) for c in ["000001", "000002"]}

        scorer = ConsensusScorer()
        scored = scorer.score(results, stock_data)

        assert len(scored) == 2
        # 两只有相同策略但相似度不同 → signal_strength 同，分数应接近
        # 排序应保证降序
        for i in range(len(scored) - 1):
            assert scored[i]["composite_score"] >= scored[i + 1]["composite_score"]

    def test_custom_weights(self):
        results = _make_results([
            ("000001", "股1", "BowlReboundStrategy", "bowl_center", 75),
        ])
        df = _make_df(dif=2.0)

        scorer_default = ConsensusScorer()
        scorer_custom = ConsensusScorer(weights={"BowlReboundStrategy": 5.0})

        score_default = scorer_default.score(results, {"000001": df})[0]["composite_score"]
        score_custom = scorer_custom.score(results, {"000001": df})[0]["composite_score"]

        assert score_custom > score_default  # 高权重 → 高得分

    def test_format_report(self):
        results = _make_results([
            ("000001", "股1", "BowlReboundStrategy", "bowl_center", 75),
            ("000001", "股1", "BrickChartStrategy", "near_duokong", 65),
            ("000002", "股2", "BowlReboundStrategy", "bowl_center", 60),
        ])
        stock_data = {c: _make_df(dif=2.0) for c in ["000001", "000002"]}

        scorer = ConsensusScorer()
        scored = scorer.score(results, stock_data)
        report = scorer.format_report(scored, top_n=5)

        assert "协同评分" in report
        assert "000001" in report
        assert "多策略共振" in report

    def test_unknown_macd(self):
        results = _make_results([
            ("000001", "股1", "BowlReboundStrategy", "bowl_center", 75),
        ])
        scorer = ConsensusScorer()
        scored = scorer.score(results, {})  # 无 stock_data
        assert scored[0]["macd_status"] == "unknown"

    def test_category_strength_matters(self):
        """bowl_center (1.0) > near_short_trend (0.5)"""
        results_bowl = _make_results([
            ("000001", "股1", "BowlReboundStrategy", "bowl_center", 75),
        ])
        results_weak = _make_results([
            ("000001", "股1", "BowlReboundStrategy", "near_short_trend", 75),
        ])
        df = _make_df(dif=2.0)

        scorer = ConsensusScorer()
        score_bowl = scorer.score(results_bowl, {"000001": df})[0]["composite_score"]
        score_weak = scorer.score(results_weak, {"000001": df})[0]["composite_score"]

        assert score_bowl > score_weak


def test_category_without_similarity_is_not_lost():
    results = {'BowlReboundStrategy': [
        {'code': '000001', 'name': '测试', 'signals': [{'category': 'bowl_center'}]},
        {'code': '000002', 'name': '测试2', 'signals': [{'category': 'near_short_trend'}]},
    ]}
    scored = ConsensusScorer().score(results, {})
    assert scored[0]['strongest_signal'] == 'bowl_center'
    assert scored[0]['composite_score'] > scored[1]['composite_score']


def test_continuous_tiebreak_changes_order_without_changing_entry_score():
    results = _make_results([
        ('000001', '较弱匹配', 'BowlReboundStrategy', 'bowl_center', 60),
        ('000002', '较强匹配', 'BowlReboundStrategy', 'bowl_center', 90),
    ])
    scorer = ConsensusScorer()
    scored = scorer.score(results, {})
    assert [s['code'] for s in scored] == ['000002', '000001']
    assert scored[0]['composite_score'] == scored[1]['composite_score']
    assert scored[0]['ranking_score'] > scored[1]['ranking_score']
    assert scored[0]['ranking_components']['similarity'] == 1
    assert scored[1]['ranking_components']['similarity'] == 0


def test_tiebreak_is_deterministic_for_reordered_input():
    results = _make_results([
        ('000002', 'B', 'BowlReboundStrategy', 'bowl_center', 75),
        ('000001', 'A', 'BowlReboundStrategy', 'bowl_center', 75),
    ])
    scorer = ConsensusScorer()
    forward = scorer.score(results, {})
    results['BowlReboundStrategy'].reverse()
    backward = scorer.score(results, {})
    assert forward == backward
    assert [s['code'] for s in forward] == ['000001', '000002']


def test_dif_is_price_normalized_and_data_order_independent():
    results = _make_results([
        ('000001', 'A', 'BowlReboundStrategy', 'bowl_center', 75),
        ('000002', 'B', 'BowlReboundStrategy', 'bowl_center', 75),
    ])
    a = _make_df(dif=2)
    b = a.copy()
    b['close'] *= 10
    b['MACD_DIF'] *= 10
    scorer = ConsensusScorer()
    scored = scorer.score(results, {'000001': a, '000002': b.iloc[::-1]})
    assert scored[0]['ranking_features']['dif_pct'] == pytest.approx(scored[1]['ranking_features']['dif_pct'])
    assert scored == scorer.score(results, {'000001': a.iloc[::-1], '000002': b})


def test_as_of_excludes_future_bars_and_missing_data_has_no_bonus():
    results = _make_results([('000001', 'A', 'BowlReboundStrategy', 'bowl_center', 0)])
    df = pd.DataFrame({'date': ['2026-09-04', '2026-09-07'], 'close': [10, 20], 'dif': [-1, 5]})
    scored = ConsensusScorer().score(results, {'000001': df}, as_of='2026-09-04')
    assert scored[0]['macd_status'] == 'dif_negative'
    assert scored[0]['ranking_features']['dif_pct'] == -10
    assert scored[0]['ranking_components']['volatility'] == 0
    assert scored[0]['ranking_data_coverage'] == 0.25


def test_nonfinite_features_do_not_generate_nonfinite_scores():
    results = _make_results([('000001', 'A', 'BowlReboundStrategy', 'bowl_center', float('nan'))])
    scored = ConsensusScorer().score(results, {'000001': _make_df(dif=float('inf'))})
    assert scored[0]['macd_status'] == 'unknown'
    assert np.isfinite(scored[0]['ranking_score'])
