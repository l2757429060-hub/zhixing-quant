"""回归：策略时点与同源策略共振完整性。"""
import pandas as pd

from strategy.consensus import ConsensusScorer
from strategy.single_needle import SingleNeedleStrategy


def _historical_single_needle_frame():
    """固定历史截面，最新日期在前，满足 B2 主信号。"""
    dates = pd.bdate_range('2020-01-02', periods=60)[::-1]
    return pd.DataFrame({
        'date': dates,
        'close': 10.0,
        'short_term_trend': 11.0,
        'bull_bear_line': 9.0,
        'dif': 0.5,
        'dif_danger': False,
        'sn_short': 10.0,
        'sn_long': 90.0,
        'sn_mid': 50.0,
        'sn_mid_long': 50.0,
        'sn_signal_under30': False,
        'sn_signal_cross_long': False,
        'sn_signal_cross_mid': False,
        'sn_signal_zero': False,
    })


def _result(strategy_name, category='bowl_center'):
    return {
        strategy_name: [{
            'code': '000001',
            'name': '测试股',
            'signals': [{'category': category}],
        }]
    }


def _merge_results(*results):
    merged = {}
    for result in results:
        for strategy_name, signals in result.items():
            merged.setdefault(strategy_name, []).extend(signals)
    return merged


def test_single_needle_keeps_historical_signal_relative_to_data_as_of_date():
    """历史截面不能因为运行机器已到今天而被全部判为过期。"""
    df = _historical_single_needle_frame()

    signals = SingleNeedleStrategy().select_stocks(df, '测试股')

    assert len(signals) == 1
    assert signals[0]['category'] == 'b2_main'
    assert signals[0]['date'] == '2020-03-25'


def test_b1_family_has_one_vote_and_retains_source_audit_data():
    """B1 基线和优化版同中时，不能凭同源重复触发共振。"""
    results = _merge_results(
        _result('BowlReboundStrategy'),
        _result('B1OptimizedStrategy'),
    )

    scored = ConsensusScorer().score(results, {})

    assert len(scored) == 1
    item = scored[0]
    assert item['strategy_count'] == 1
    assert item['strategies'] == ['B1OptimizedStrategy']
    assert item['resonance'] == 'single'
    assert item['source_strategies'] == [
        'B1OptimizedStrategy', 'BowlReboundStrategy',
    ]
    assert item['strategy_families']['B1'] == item['source_strategies']
    assert item['family_representatives']['B1'] == 'B1OptimizedStrategy'


def test_bowl_and_brick_remain_independent_resonance():
    """不同策略族的 B1 与砖型图仍应获得正常共振。"""
    results = _merge_results(
        _result('BowlReboundStrategy'),
        _result('BrickChartStrategy', category='brick_xg'),
    )

    scored = ConsensusScorer().score(results, {})

    assert len(scored) == 1
    item = scored[0]
    assert item['strategy_count'] == 2
    assert item['strategies'] == ['BowlReboundStrategy', 'BrickChartStrategy']
    assert item['resonance'] == 'multi'
