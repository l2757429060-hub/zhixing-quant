"""b-020 / b-021 拍板落地后的口径契约（2026-12-07）。

锁死三件事，防止默认值被无意改回去：
1. 仓位口径默认 nav，且定仓估值时点是开盘价（不是收盘价，避免未来函数）；
2. 研究侧两个熔断阈值统一 1.0，实盘侧仍 15%/3% + 永久冻结；
3. 冷却复位只是实验开关，默认关闭；summary 与 research_journal 都记录口径。
"""
import pytest

from backtest.engine import BacktestEngine
from simulation.account import SimAccount
from simulation.broker import SimBroker
from utils import research_journal as RJ


def test_default_sizing_is_nav_with_open_mark():
    e = BacktestEngine(initial_cash=1_000_000)
    assert e.sizing_base == 'nav'
    assert e.sizing_valuation_mark == 'open'


def test_cash_sizing_still_selectable():
    e = BacktestEngine(initial_cash=1_000_000, sizing_base='cash')
    assert e.sizing_base == 'cash'
    assert e.sizing_valuation_mark == 'cash'


def test_research_mode_thresholds_unified_to_1():
    e = BacktestEngine(initial_cash=1_000_000, fuse_mode='research')
    assert e.max_drawdown_limit == 1.0
    assert e.daily_loss_limit == 1.0


def test_live_side_keeps_permanent_freeze_thresholds():
    e = BacktestEngine(initial_cash=1_000_000)
    assert e.fuse_mode == 'permanent'
    assert e.fuse_cooldown_days == 0
    assert e.max_drawdown_limit == 0.15
    assert e.daily_loss_limit == 0.03


def test_cooldown_is_experimental_only_and_off_by_default():
    e = BacktestEngine(initial_cash=1_000_000, fuse_mode='cooldown')
    # 只给 mode 不给天数 → 不应真的冷却复位
    assert e.fuse_cooldown_days == 0
    assert e.cooldown_count == 0


def test_summary_records_sizing_and_valuation():
    e = BacktestEngine(initial_cash=1_000_000)
    e.daily_nav = [{'date': __import__('pandas').Timestamp('2024-01-02'), 'nav': 1_000_000, 'cash': 1_000_000}]
    s = e.summary()
    assert s['sizing_base'] == 'nav'
    assert s['sizing_valuation_mark'] == 'open'
    assert s['fuse_mode'] == 'permanent'
    assert 'cooldown_count' in s


def test_research_journal_settings_include_sizing(monkeypatch):
    e = BacktestEngine(initial_cash=1_000_000)
    e.trading_days = []
    snap = RJ.snapshot(e, [])
    for key in ('sizing_base', 'sizing_valuation_mark', 'fuse_mode', 'fuse_cooldown_days'):
        assert key in snap['settings'], key
    assert snap['settings']['sizing_base'] == 'nav'
    assert snap['settings']['sizing_valuation_mark'] == 'open'


def test_broker_default_sizing_matches_engine():
    acc = SimAccount(data_dir='/tmp/x_b020_probe', initial_cash=1_000_000)
    b = SimBroker(account=acc)
    assert b.sizing_base == 'nav'
    assert b.sizing_valuation_mark == 'open'


def test_broker_cash_still_selectable():
    acc = SimAccount(data_dir='/tmp/x_b020_probe2', initial_cash=1_000_000)
    b = SimBroker(account=acc, sizing_base='cash')
    assert b.sizing_base == 'cash'
    assert b.sizing_valuation_mark == 'cash'


def test_bad_sizing_base_rejected():
    with pytest.raises(ValueError):
        BacktestEngine(initial_cash=1_000_000, sizing_base='navv')
    acc = SimAccount(data_dir='/tmp/x_b020_probe3', initial_cash=1_000_000)
    with pytest.raises(ValueError):
        SimBroker(account=acc, sizing_base='navv')


# --- q-390 回归：定仓估值时点必须是「当日开盘价」，不能拿昨收市值当分母 ---
import pandas as pd  # noqa: E402


def _flat_bars(dates, price=10.):
    return pd.DataFrame(dict(date=pd.to_datetime(dates), open=price, close=price,
                             high=price * 1.01, low=price * 0.99,
                             volume=1e6, turnover=2.))


class _Ctx:
    def __init__(self, mapping):
        self.mapping = mapping

    def get_stock_data(self, code):
        return self.mapping[code].copy()


def test_broker_open_nav_marks_existing_positions_at_today_open(tmp_path):
    """持仓市值还是上次收盘结算值，nav 定仓必须改按当日开盘价重估。"""
    existing = pd.DataFrame(dict(
        date=pd.to_datetime(['2026-09-03', '2026-09-04']),
        open=[10., 20.], close=[10., 20.], high=[10.2, 20.2], low=[9.8, 19.8],
        volume=[1e6, 1e6], turnover=[2., 2.]))
    acc = SimAccount(data_dir=str(tmp_path), initial_cash=300_000)
    assert acc.open_position('000001', 'x', '2026-09-03', 10., 1000, 's')
    stale_mv = float(acc.positions['000001']['market_value'])  # 10000（昨收口径）
    broker = SimBroker(account=acc, slippage=0)
    nav = broker._open_nav(_Ctx({'000001': existing}), pd.Timestamp('2026-09-04'))
    assert nav == pytest.approx(acc.cash + 1000 * 20.)
    assert nav != pytest.approx(acc.cash + stale_mv)


def test_broker_nav_vs_cash_budget_diverges_on_same_batch(tmp_path):
    """同一批订单：nav 用开盘估值、cash 用剩余现金，买入股数应不同且 nav ≥ cash。"""
    existing = pd.DataFrame(dict(
        date=pd.to_datetime(['2026-09-03', '2026-09-04']),
        open=[10., 20.], close=[10., 20.], high=[10.2, 20.2], low=[9.8, 19.8],
        volume=[1e6, 1e6], turnover=[2., 2.]))
    fresh = pd.DataFrame(dict(
        date=pd.to_datetime(['2026-09-03', '2026-09-04']),
        open=[10., 10.5], close=[10., 10.5], high=[10.2, 10.7], low=[9.8, 10.3],
        volume=[1e6, 1e6], turnover=[2., 2.]))
    ctx = _Ctx({'000001': existing, '000002': fresh})
    got = {}
    for base in ('nav', 'cash'):
        acc = SimAccount(data_dir=str(tmp_path / base), initial_cash=300_000)
        assert acc.open_position('000001', 'x', '2026-09-03', 10., 1000, 's')
        acc.pending_orders = [{'code': '000002', 'name': 'y', 'signal_date': '2026-09-03',
                              'strategy': 's', 'category': '', 'reasons': []}]
        broker = SimBroker(account=acc, slippage=0, sizing_base=base)
        assert broker._execute_pending_orders(ctx, '2026-09-04') == 1
        got[base] = int(acc.positions['000002']['shares'])
    assert got['nav'] > got['cash'] > 0


def test_engine_total_nav_open_mark_uses_todays_open_not_close():
    e = BacktestEngine(initial_cash=1_000_000)
    df = pd.DataFrame(dict(date=pd.to_datetime(['2026-09-03', '2026-09-04']),
                           open=[10., 30.], close=[10., 12.],
                           high=[10.2, 30.2], low=[9.8, 11.8],
                           volume=[1e6, 1e6], turnover=[2., 2.]))
    e.data = {'000001': df}
    e._open_position('000001', 't', pd.Timestamp('2026-09-03'), 10., 's', [])
    shares = e.positions[0].remaining_shares
    assert e._total_nav(pd.Timestamp('2026-09-04'), mark='open') == pytest.approx(e.cash + shares * 30.)
    assert e._total_nav(pd.Timestamp('2026-09-04')) == pytest.approx(e.cash + shares * 12.)


def test_nav_sizing_reaches_design_exposure_cash_does_not():
    """10 槽位、单仓 10%、价格不变：nav 应接近满仓，cash 只能到 ~65%。"""
    dates = ['2026-09-03', '2026-09-04']
    for base, lo, hi in (('nav', 0.97, 1.0001), ('cash', 0.63, 0.67)):
        e = BacktestEngine(initial_cash=1_000_000, sizing_base=base)
        e.data = {f'0000{i:02d}': _flat_bars(dates) for i in range(10)}
        for i in range(10):
            e._open_position(f'0000{i:02d}', 't', pd.Timestamp('2026-09-04'), 10., 's', [])
        assert len(e.positions) == 10
        nav = e._total_nav(pd.Timestamp('2026-09-04'), mark='open')
        exposure = 1 - e.cash / nav
        assert lo <= exposure <= hi, (base, exposure)

