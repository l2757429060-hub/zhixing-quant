from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from strategy.bowl_rebound import BowlReboundStrategy
from strategy.bowl_rebound_optimized import B1OptimizedStrategy
from strategy.b1_reference import reference_indicators, reference_exit


def raw_b1():
    # L(3)-H(7)-L(11)-H(15)，随后缩量回踩，第二低/高点都抬高。
    close = np.array([10, 9.8, 9.5, 9, 9.6, 10.2, 10.8, 11.5,
                      11, 10.6, 10.2, 10, 10.5, 11, 11.6, 12,
                      11.7, 11.4, 11.1, 10.9])
    n = len(close)
    volume = np.full(n, 1000.)
    volume[12] = 4000
    volume[-1] = 400
    return pd.DataFrame(dict(date=pd.date_range('2025-01-01', periods=n),
        open=close-.05, close=close, high=close+.1, low=close-.1, volume=volume,
        short_term_trend=np.full(n, 11.2), bull_bear_line=np.linspace(9.8,10.5,n),
        J=np.full(n, 10.), K=np.full(n, 15.), D=np.full(n, 20.),
        dif=np.full(n, .5), dea=np.full(n, .3), market_cap=np.full(n, 1e10)))


def test_actual_ohlcv_selects_and_optimized_cannot_bypass():
    for cls in (BowlReboundStrategy, B1OptimizedStrategy):
        s = cls({'features': {'category_filter': False}, 'M': 30})
        ind = s.calculate_indicators(raw_b1())
        signals = s.select_stocks(ind)
        assert len(signals) == 1
        assert signals[0]['b1_stop_price'] == pytest.approx(9.9)
        assert signals[0]['entry_floor'] == pytest.approx(10.8)
        ind.loc[ind.index[0], 'close'] = 9
        assert not s.select_stocks(ind)


@pytest.mark.parametrize('column,value', [('J', 13), ('dif', -.1), ('dea', .6),
    ('volume', 1500), ('b1_structure', False), ('support_rising', False),
    ('distribution', True), ('b1_stop_price', np.nan)])
def test_independent_hard_vetoes(column, value):
    s = BowlReboundStrategy()
    a = s.calculate_indicators(raw_b1())
    assert s.select_stocks(a)
    a.loc[a.index[0], column] = value
    if column == 'volume':
        a = s.calculate_indicators(a)
    assert not s.select_stocks(a)


def test_prefix_invariance_and_input_order():
    s = BowlReboundStrategy()
    raw = raw_b1()
    full = s.calculate_indicators(raw)
    pd.testing.assert_frame_equal(full, s.calculate_indicators(raw.iloc[::-1]))
    for size in range(6, len(raw)+1):
        prefix = s.calculate_indicators(raw.iloc[:size])
        pd.testing.assert_frame_equal(prefix, full[full.date <= raw.iloc[size-1].date])


def test_flat_or_lower_highs_are_not_n_structure():
    raw = raw_b1()
    raw.loc[13:17, ['high','low','close','open']] -= 1.5
    assert not reference_indicators(raw, {'M': 30}).iloc[0].b1_structure


def test_structural_exit_and_half_are_causal():
    h = raw_b1().tail(3).copy()
    h['short_term_trend'] = 10.7
    pos = SimpleNamespace(entry_date=h.iloc[0].date, entry_price=10.5, b1_stop_price=9.9)
    assert reference_exit(pos, h, 9.8) == ('b1_structure_stop', False)
    assert reference_exit(pos, h, 10.9) == (None, True)
    h.iloc[-1, h.columns.get_loc('close')] = 10.4
    assert reference_exit(pos, h, 10.4) == ('b1_yellow_break', False)


def test_inside_bowl_does_not_trigger_white_line_exit():
    h = raw_b1().tail(3).copy()
    h['short_term_trend'] = 12
    pos = SimpleNamespace(entry_date=h.iloc[0].date, entry_price=11.5, b1_stop_price=9.9)
    assert reference_exit(pos, h, 10.9) == (None, False)


@pytest.mark.parametrize('opening,filled', [(9.8, False), (10., True)])
def test_engine_cancels_broken_candidate_and_transfers_stop(opening, filled):
    from backtest.engine import BacktestEngine
    dates = pd.to_datetime(['2026-09-02', '2026-09-03'])
    bars = pd.DataFrame(dict(date=dates, open=[10., opening], close=[10., 10.],
                            high=[10.1, 10.1], low=[9.7, 9.7], volume=[1e6, 1e6]))
    e = BacktestEngine(slippage=0)
    e.data = {'000001': bars}
    e.pending_orders = [dict(code='000001', signal_date=dates[0],
        b1_rule_version='reference_v1', entry_floor=9.9, b1_stop_price=9.5)]
    e._execute_pending_orders(dates[1])
    assert bool(e.positions) == filled
    assert not e.pending_orders
    if filled:
        assert e.positions[0].b1_stop_price == 9.5
        assert e.positions[0].b1_rule_version == 'reference_v1'


def test_engine_reference_exit_uses_previous_indicators_only():
    from backtest.engine import BacktestEngine
    dates = pd.to_datetime(['2026-09-02', '2026-09-03', '2026-09-04'])
    bars = pd.DataFrame(dict(date=dates, open=10., close=10., high=10.1,
                            low=9.9, volume=1e6, short_term_trend=10.2, bull_bear_line=9.8))
    e = BacktestEngine(slippage=0)
    e.data = {'000001': bars}
    e.indicators = {'000001': bars.copy()}
    e._open_position('000001', 'test', dates[0], 10., 'BowlReboundStrategy', [])
    pos = e.positions[0]
    pos.b1_rule_version, pos.b1_stop_price = 'reference_v1', 9.5
    e.indicators['000001'].loc[2, 'bull_bear_line'] = 1000  # 当日尚未知
    e._before_trading(dates[2])
    assert e.positions
    e.indicators['000001'].loc[1, 'bull_bear_line'] = 10.1
    e._before_trading(dates[2])
    assert not e.positions
    assert e.closed_trades[0].exit_reason == 'b1_yellow_break'
