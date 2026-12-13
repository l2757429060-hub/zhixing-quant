"""成交时序、跨执行器一致性、风险冻结与不可成交路径。"""
from types import SimpleNamespace
import pandas as pd
import pytest
from backtest.engine import BacktestEngine, Position
from simulation import SimAccount, SimBroker
from utils.execution_policy import stamp_tax_rate, slippage_rate, exit_decision


def bars(dates=('2026-09-02', '2026-09-03', '2026-09-04')):
    return pd.DataFrame(dict(date=pd.to_datetime(dates), open=10., close=10.,
                             high=10.1, low=9.9, volume=1e6, turnover=2.))


class Context:
    def __init__(self, df):
        self.df = df
    def get_stock_data(self, code):
        return self.df.copy()


def engine_with_position(df, strategy='test', entry='2026-09-02'):
    engine = BacktestEngine(initial_cash=100000, slippage=0, dynamic_exit_enabled=True)
    engine.data = {'000001': df}
    engine._open_position('000001', 'test', pd.Timestamp(entry), 10., strategy, [])
    return engine


@pytest.mark.parametrize('strategy', ['test', 'SingleNeedleStrategy', 'LowVolDividendStrategy'])
@pytest.mark.parametrize('blocked', ['t0', 'limit_down', 'suspended'])
def test_all_sell_paths_obey_exchange_constraints(tmp_path, strategy, blocked):
    df = bars()
    df['w_j'] = 90.
    df['short_term_trend'] = 12.
    df['bull_bear_line'] = 11.
    if blocked == 'limit_down':
        df.loc[2, 'open'] = 9.
    if blocked == 'suspended':
        df.loc[2, 'volume'] = 0.
    entry = '2026-09-04' if blocked == 't0' else '2026-09-03'
    engine = engine_with_position(df, strategy, entry)
    pos = engine.positions[0]
    cash = engine.cash
    engine._before_trading(pd.Timestamp('2026-09-04'))
    engine._force_close_all(pd.Timestamp('2026-09-04'))
    assert not engine._partial_close(pos, pd.Timestamp('2026-09-04'), 9., 400, 'test')
    assert engine.positions == [pos] and not engine.closed_trades and engine.cash == cash
    account = SimAccount(str(tmp_path), 100000)
    account.open_position('000001', 'test', entry, 10., 1000, strategy)
    broker = SimBroker(account, slippage=0, strategies=[])
    assert broker.check_exits(Context(df), '2026-09-04') == 0
    assert account.positions and not account.closed_trades


def test_account_layer_rejects_t0_and_invalid_sale(tmp_path):
    account = SimAccount(str(tmp_path), 100000)
    account.open_position('000001', 'test', '2026-09-03', 10., 1000, 'test')
    cash = account.cash
    assert not account.close_position('000001', '2026-09-03', 11.)
    assert not account.reduce_position('000001', '2026-09-03', 11., 500)
    assert not account.close_position('000001', '2026-09-04', float('nan'))
    assert account.cash == cash and account.positions['000001']['shares'] == 1000


def test_b1_break_actually_closes_and_counts_fill(tmp_path):
    df = bars()
    df['short_term_trend'] = 10.2
    df['bull_bear_line'] = 10.
    df.loc[2, 'open'] = 9.8
    account = SimAccount(str(tmp_path), 100000)
    account.open_position('000001', 'test', '2026-09-03', 10., 1000, 'BowlReboundStrategy')
    assert SimBroker(account, slippage=0).check_exits(Context(df), '2026-09-04') == 1
    assert not account.positions
    assert account.closed_trades[-1]['exit_reason'] == 'dynamic_line_break'


def test_today_indicator_and_turnover_cannot_change_open_fill(tmp_path):
    df = bars()
    df['w_j'] = 50.
    outputs = []
    for j, turnover in [(90., .01), (-20., 100.)]:
        current = df.copy()
        current.loc[2, ['w_j', 'turnover']] = [j, turnover]
        engine = engine_with_position(current, 'LowVolDividendStrategy', '2026-09-03')
        engine._before_trading(pd.Timestamp('2026-09-04'))
        outputs.append((engine.cash, len(engine.positions), len(engine.closed_trades)))
    assert outputs[0] == outputs[1]
    assert slippage_rate({'turnover': 2.}) == .001
    assert slippage_rate({}) == .002


def test_full_run_never_owns_future_stock_and_prefix_is_stable():
    df = bars(pd.bdate_range('2026-06-01', periods=65))
    df.loc[61, ['open', 'close']] = [10.8, 10.8]
    def run(frame):
        engine = BacktestEngine(initial_cash=100000, max_positions=1, position_size=.9,
                                slippage=0, dynamic_exit_enabled=False)
        engine.data = {'000001': frame}
        engine.indicators = engine.data
        engine.trading_days = list(frame.date)
        engine._get_signals = lambda strategy, day: [
            {'code': '000001', 'strategy': 'test'}] if day == df.date.iloc[60] else []
        engine.run([SimpleNamespace(name='test')])
        return engine
    short = run(df.iloc[:62])
    full = run(df)
    assert full.daily_nav[1]['cash'] == 100000
    assert full.daily_nav[1]['nav'] == 100000
    assert full.daily_nav[:len(short.daily_nav)] == short.daily_nav
    assert len({r['date'] for r in full.daily_nav}) == len(full.daily_nav)
    assert all(t.exit_date > t.entry_date for t in full.closed_trades)
    assert short.positions[0].entry_date == df.date.iloc[61]
    assert short.summary()['open_positions'] == 1


def test_risk_exit_deferred_and_frozen_account_keeps_nav():
    df = bars(pd.bdate_range('2026-06-01', periods=65))
    df.loc[61, 'close'] = 9.
    df.loc[62, ['open', 'close']] = [8.1, 8.1]
    df.loc[63:, ['open', 'close']] = [8.2, 8.2]
    engine = BacktestEngine(initial_cash=100000, max_positions=1, position_size=.9,
                            slippage=0, dynamic_exit_enabled=False)
    engine.data = {'000001': df}
    engine.indicators = engine.data
    engine.trading_days = list(df.date)
    engine._get_signals = lambda s, d: [{'code':'000001', 'strategy':'test'}] if d == df.date.iloc[60] else []
    engine.run([SimpleNamespace(name='test')])
    assert engine.risk_frozen
    assert len(engine.daily_nav) == 6
    assert engine.closed_trades[0].exit_date == df.date.iloc[63]
    assert engine.closed_trades[0].exit_reason == 'risk_daily_loss'
    # 熔断必须留痕：哪天触发、之后又被冻了几天——否则报告里的"横线"没法解释
    assert engine.frozen_at is not None
    assert engine.frozen_days >= 1
    summary = engine.summary()
    assert summary['frozen_at'] == engine.frozen_at
    assert summary['frozen_days'] == engine.frozen_days


def test_broker_and_engine_same_cash_and_fees(tmp_path):
    df = bars()
    df.loc[2, 'open'] = 10.2
    engine = BacktestEngine(initial_cash=100000, slippage=.002)
    engine.data = {'000001': df}
    engine.pending_orders = [{'code':'000001', 'signal_date':pd.Timestamp('2026-09-02'),
                              'strategy':'SingleNeedleStrategy'}]
    account = SimAccount(str(tmp_path), 100000)
    broker = SimBroker(account, slippage=.002, strategies=[])
    account.pending_orders = [{'code':'000001', 'signal_date':'2026-09-02',
                               'strategy':'SingleNeedleStrategy'}]
    engine._execute_pending_orders(pd.Timestamp('2026-09-03'))
    broker.daily_settle(Context(df), '2026-09-03')
    assert account.cash == pytest.approx(engine.cash)
    engine._before_trading(pd.Timestamp('2026-09-04'))
    broker.daily_settle(Context(df), '2026-09-04')
    assert account.cash == pytest.approx(engine.cash)
    assert len(account.closed_trades) == len(engine.closed_trades) == 1
    before = account.cash
    broker.daily_settle(Context(df), '2026-09-04')
    assert account.cash == before and len(account.closed_trades) == 1


@pytest.mark.parametrize('date,rate', [('2023-08-25', .001), ('2023-08-28', .0005), ('2026-09-04', .0005)])
def test_date_based_stamp_tax(date, rate):
    assert stamp_tax_rate(date) == rate
    assert SimAccount._stamp_tax(10000, date) == pytest.approx(10000 * rate)
    assert stamp_tax_rate(date, .002) == .002


def test_buy_minimum_commission_and_cash_nonnegative():
    engine = BacktestEngine(initial_cash=1000, position_size=1., max_positions=1)
    engine._open_position('000001', 'test', pd.Timestamp('2026-09-04'), 1., 'test', [])
    assert engine.positions[0].shares == 900
    assert engine.cash == 95.


def test_weekly_indicators_and_precomputation_are_prefix_invariant():
    from strategy.lowvol_dividend import LowVolDividendStrategy
    df = bars(pd.bdate_range('2025-01-01', periods=330))
    df['close'] = 10 + pd.Series(range(len(df))) * .01
    strategy = LowVolDividendStrategy()
    cutoff = 327
    full = strategy.calculate_indicators(df.copy()).sort_values('date')
    short = strategy.calculate_indicators(df.iloc[:cutoff].copy()).sort_values('date')
    pd.testing.assert_series_equal(full.iloc[:cutoff]['w_dif'].reset_index(drop=True),
                                   short['w_dif'].reset_index(drop=True))
    engine = BacktestEngine()
    engine.data = {'000001': df}
    engine._from_archive = set()
    engine.precompute_indicators([strategy])
    assert list(engine.indicators['000001'].date) == list(df.date)
    assert list(engine.indicators['000001'].close) == list(df.close)


def test_sim_risk_freeze_persists_and_cannot_sell_bought_today(tmp_path):
    df = bars()
    df.loc[1, 'close'] = 9.
    df.loc[2, ['open', 'close']] = [9.2, 9.2]
    account = SimAccount(str(tmp_path), 100000)
    broker = SimBroker(account, position_size_pct=.9, slippage=0, strategies=[])
    account.pending_orders = [{'code':'000001', 'signal_date':'2026-09-02', 'strategy':'test'}]
    broker.daily_settle(Context(df), '2026-09-03')
    assert account.risk_frozen and not account.closed_trades
    assert account.positions['000001']['pending_exit'] == 'risk_daily_loss'
    restored = SimAccount.load_or_create(str(tmp_path))
    assert restored.risk_frozen
    broker = SimBroker(restored, position_size_pct=.9, slippage=0, strategies=[])
    broker.daily_settle(Context(df), '2026-09-04')
    assert not restored.positions and len(restored.closed_trades) == 1
    assert restored.closed_trades[0]['exit_reason'] == 'risk_daily_loss'
    assert len(restored.daily_nav) == 2


@pytest.mark.parametrize('strategy_name', ['BowlReboundStrategy', 'BrickChartStrategy', 'SingleNeedleStrategy'])
def test_strategy_precomputation_cannot_change_past_with_future_rows(strategy_name):
    import numpy as np
    from backtest.engine_factory import create_strategy
    df = bars(pd.bdate_range('2025-01-01', periods=190))
    df['close'] = 10 + np.sin(np.arange(len(df)) / 7)
    df['high'], df['low'] = df['close'] + .2, df['close'] - .2
    df['volume'] = 100000 + (np.arange(len(df)) % 17) * 10000
    df['market_cap'] = 5e10
    def compute(frame):
        engine = BacktestEngine()
        engine.data = {'000001': frame.copy()}
        engine._from_archive = set()
        engine.precompute_indicators([create_strategy(strategy_name)])
        return engine.indicators['000001'].reset_index(drop=True)
    full, prefix = compute(df), compute(df.iloc[:170])
    pd.testing.assert_frame_equal(full.iloc[:170].reset_index(drop=True), prefix)


def test_localized_strategy_name_does_not_bypass_exit_dispatch():
    from backtest.engine_factory import create_strategy
    from utils.execution_policy import strategy_key
    strategy = create_strategy('BowlReboundStrategy')
    assert strategy.name != 'BowlReboundStrategy'
    assert strategy_key(strategy) == 'BowlReboundStrategy'


@pytest.mark.parametrize('bad_kind', ['duplicate_daily_timestamp', 'nontrading'])
def test_load_data_rejects_invalid_sessions_without_mutating_source(tmp_path, monkeypatch, bad_kind):
    from utils.shared_indicators import SharedIndicators
    df = bars(pd.bdate_range('2026-01-01', periods=200))
    from utils.trading_calendar import is_trading_day
    df = df[df.date.map(is_trading_day)].reset_index(drop=True)
    if bad_kind == 'duplicate_daily_timestamp':
        duplicate = df.iloc[0:1].copy()
        duplicate['date'] += pd.Timedelta(hours=12)
        df = pd.concat([df, duplicate], ignore_index=True)
    else:
        df.loc[0, 'date'] = pd.Timestamp('2026-01-03')
    original = df.copy()
    monkeypatch.setattr(SharedIndicators, 'list_dates', lambda self: [])
    manager = SimpleNamespace(read_stock=lambda code: df)
    engine = BacktestEngine()
    engine.data_dir = str(tmp_path)
    engine.load_data(manager, ['000001'], '2026-01-01', '2026-10-31', [])
    assert not engine.data and not engine.trading_days
    assert '000001' in engine.summary()['data_rejections']
    pd.testing.assert_frame_equal(df, original)
