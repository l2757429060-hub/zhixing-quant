"""
回测引擎单元测试 — 覆盖前瞻偏差修复、涨跌停/停牌保护、行业集中度。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import pytest
from datetime import datetime

from backtest.engine import BacktestEngine, Position
from utils.technical import compute_limit_prices, is_at_limit_up, is_at_limit_down


# ── helpers ────────────────────────────────────────────
def _make_ohlcv(dates, closes, opens=None, highs=None, lows=None,
                volumes=None):
    """构建升序 OHLCV DataFrame。"""
    n = len(closes)
    if opens is None:
        opens = closes
    if highs is None:
        highs = [max(o, c) * 1.01 for o, c in zip(opens, closes)]
    if lows is None:
        lows = [min(o, c) * 0.99 for o, c in zip(opens, closes)]
    if volumes is None:
        volumes = [1_000_000] * n
    return pd.DataFrame({
        'date': pd.to_datetime(dates),
        'open': opens, 'high': highs, 'low': lows,
        'close': closes, 'volume': volumes,
    }).sort_values('date').reset_index(drop=True)


def _make_engine(**kwargs):
    defaults = dict(
        initial_cash=100_000, hold_days=10, take_profit=0.15,
        stop_loss=-0.05, max_positions=5, position_size=0.2,
        slippage=0.0, max_industry_pct=1.0,
    )
    defaults.update(kwargs)
    return BacktestEngine(**defaults)


# ═══════════════════════════════════════════════════
# 前瞻偏差修复
# ═══════════════════════════════════════════════════

def test_stop_loss_uses_prev_close_not_today():
    """止损用前日收盘判断，以当日开盘离场——不依赖当日收盘价。"""
    engine = _make_engine(stop_loss=-0.05)
    dates = pd.date_range('2025-01-02', periods=30, freq='B')

    # 前日收盘 9.4（跌穿止损 9.5），当日开盘 9.3
    closes = [10.0] * 25 + [9.4, 9.3, 9.2, 9.1, 9.0]
    opens = [10.0] * 25 + [9.5, 9.3, 9.2, 9.1, 9.0]
    df = _make_ohlcv(dates, closes=closes, opens=opens)
    engine.data = {'000001': df}

    pos = Position('000001', 'test', dates[20], 10.0, 1000, 'test', [])
    engine.positions.append(pos)
    engine.cash = 90_000

    # 前日(25) close=9.4 < 9.5 止损线 → 今日(26) 开盘 9.3 离场
    engine._before_trading(dates[26])
    assert len(engine.positions) == 0
    assert engine.closed_trades[-1].exit_reason == 'stop_loss'
    assert engine.closed_trades[-1].exit_price == 9.3  # 开盘离场，不是收盘


def test_take_profit_uses_prev_close():
    """止盈用前日收盘判断，以当日开盘离场。"""
    engine = _make_engine(take_profit=0.15)
    dates = pd.date_range('2025-01-02', periods=30, freq='B')

    closes = [10.0] * 25 + [11.6, 11.7, 11.8, 11.9, 12.0]
    opens = [10.0] * 25 + [11.5, 11.7, 11.8, 11.9, 12.0]
    df = _make_ohlcv(dates, closes=closes, opens=opens)
    engine.data = {'000001': df}

    pos = Position('000001', 'test', dates[20], 10.0, 1000, 'test', [])
    engine.positions.append(pos)
    engine.cash = 90_000

    # 前日 close=11.6 > 11.5 止盈线 → 今日开盘 11.7 离场
    engine._before_trading(dates[26])
    assert len(engine.positions) == 0
    assert engine.closed_trades[-1].exit_reason == 'take_profit'
    assert engine.closed_trades[-1].exit_price == 11.7


def test_hold_expire_uses_open():
    """已知到期时间统一在当日开盘离场。"""
    engine = _make_engine(hold_days=5)
    dates = pd.date_range('2025-01-02', periods=30, freq='B')

    closes = [10.0] * 30
    df = _make_ohlcv(dates, closes=closes)
    engine.data = {'000001': df}

    # 入场日期 dates[20]，5天后 dates[25]
    pos = Position('000001', 'test', dates[20], 10.0, 1000, 'test', [])
    engine.positions.append(pos)
    engine.cash = 90_000

    engine._before_trading(dates[25])
    assert len(engine.positions) == 0
    assert engine.closed_trades[-1].exit_reason == 'hold_expire'
    # 到期以开盘离场
    assert engine.closed_trades[-1].exit_price == 10.0


def test_b2_next_day_exit_settles_and_closes_position():
    """B2 次日离场必须结算现金并写入已平仓交易。"""
    engine = _make_engine()
    dates = pd.date_range('2025-01-02', periods=30, freq='B')
    df = _make_ohlcv(dates, closes=[10.0] * 30, opens=[10.0, 10.2] + [10.0] * 28)
    engine.data = {'000001': df}

    pos = Position('000001', 'test', dates[0], 10.0, 1000,
                   'SingleNeedleStrategy', [])
    engine.positions.append(pos)
    engine.cash = 90_000

    engine._before_trading(dates[1])

    assert engine.positions == []
    assert len(engine.closed_trades) == 1
    assert engine.closed_trades[0].exit_reason == 'b2_next_day'
    assert engine.cash > 90_000


def test_lowvol_exit_waits_for_next_open():
    """当日指标不能用于当日开盘，次日确认后真正平仓。"""
    engine = _make_engine()
    dates = pd.date_range('2025-01-02', periods=30, freq='B')
    df = _make_ohlcv(dates, closes=[10.0] * 30)
    df['w_j'] = [50.0] * 30
    df.loc[1, 'w_j'] = 85.0
    engine.data = {'000001': df}

    pos = Position('000001', 'test', dates[0], 10.0, 1000,
                   'LowVolDividendStrategy', [])
    engine.positions.append(pos)
    engine.cash = 90_000

    engine._before_trading(dates[1])
    assert engine.positions == [pos]
    engine._before_trading(dates[2])
    assert engine.positions == []
    assert engine.closed_trades[-1].exit_reason == 'lowvol_j_overbought'
    assert engine.closed_trades[-1].exit_date == dates[2]


def test_partial_close_only_values_and_sells_remaining_shares():
    """部分平仓后，净值与最终回款只能包含尚未卖出的股份。"""
    engine = _make_engine()
    dates = pd.date_range('2025-01-02', periods=2, freq='B')
    df = _make_ohlcv(dates, closes=[10.0, 11.0])
    engine.data = {'000001': df}
    pos = Position('000001', 'test', dates[0], 10.0, 1000,
                   'BowlReboundStrategy', [])
    engine.positions.append(pos)
    engine.cash = 90_000

    engine._partial_close(pos, dates[1], 11.0, 500, 'dynamic_half_fly')
    expected_nav = engine.cash + 500 * 11.0
    assert engine._total_nav(dates[1]) == pytest.approx(expected_nav)

    engine._close_position(pos, dates[1], 12.0, 'take_profit')
    expected_cash = (
        90_000
        + 500 * 11.0 - max(5, 500 * 11.0 * engine.commission) - 500 * 11.0 * 0.0005
        + 500 * 12.0 - max(5, 500 * 12.0 * engine.commission) - 500 * 12.0 * 0.0005
    )
    assert engine.cash == pytest.approx(expected_cash)
    assert engine.closed_trades[-1].remaining_shares == 0


def test_gap_down_through_stop_exits_at_open():
    """跳空跌穿止损 → 开盘即离场。"""
    engine = _make_engine(stop_loss=-0.05)
    dates = pd.date_range('2025-01-02', periods=30, freq='B')

    # 前日 close=10.0（未触发），今日 open=9.3（跳空跌穿 9.5 止损线）
    closes = [10.0] * 30
    opens = [10.0] * 25 + [9.3, 9.2, 9.1, 9.0, 9.0]
    df = _make_ohlcv(dates, closes=closes, opens=opens)
    engine.data = {'000001': df}

    pos = Position('000001', 'test', dates[20], 10.0, 1000, 'test', [])
    engine.positions.append(pos)
    engine.cash = 90_000

    engine._before_trading(dates[25])
    assert len(engine.positions) == 0
    assert engine.closed_trades[-1].exit_reason == 'stop_loss'
    assert engine.closed_trades[-1].exit_price == 9.3


# ═══════════════════════════════════════════════════
# 涨跌停保护
# ═══════════════════════════════════════════════════

def test_limit_up_prevents_buy():
    """涨停股不生成买入——is_at_limit_up 返回 True。"""
    # 主板 10%
    assert is_at_limit_up('600519', 10.0, 11.0)   # +10% = 涨停
    assert not is_at_limit_up('600519', 10.0, 10.9)  # +9% = 未涨停

    # 创业板 20%
    assert is_at_limit_up('300750', 100.0, 120.0)
    assert not is_at_limit_up('300750', 100.0, 119.0)

    # 科创板 20%
    assert is_at_limit_up('688981', 50.0, 60.0)


def test_limit_down_prevents_stop_loss_exit():
    """持仓跌停封板 → 止损无法执行。"""
    engine = _make_engine(stop_loss=-0.05)
    dates = pd.date_range('2025-01-02', periods=30, freq='B')

    # dates[24] 的前日收盘 9.0（< 止损线 9.5，触发止损条件）
    # dates[25] 开盘 8.1（= 9.0 的跌停价），跌停封板无法卖出
    closes = [10.0] * 24 + [9.0, 8.1, 8.1, 8.1, 8.1, 8.1]
    opens  = [10.0] * 24 + [9.0, 8.1, 8.1, 8.1, 8.1, 8.1]
    df = _make_ohlcv(dates, closes=closes, opens=opens)
    engine.data = {'000001': df}

    pos = Position('000001', 'test', dates[20], 10.0, 1000, 'test', [])
    engine.positions.append(pos)
    engine.cash = 90_000

    # prev_close=9.0 < 9.5 触发止损
    # today_open=8.1 <= limit_down(prev_close=9.0) * 1.005 = 8.14 → 跌停封板
    engine._before_trading(dates[25])
    assert len(engine.positions) == 1  # 仍然持仓


def test_limit_up_blocks_entry_day_buy():
    """买入日开盘即涨停 → 买不到。"""
    assert is_at_limit_up('600519', 10.0, 11.0)


# ═══════════════════════════════════════════════════
# 停牌保护
# ═══════════════════════════════════════════════════

def test_suspended_stock_no_entry():
    """停牌（entry_price=0）拒绝买入。"""
    engine = _make_engine()
    engine._open_position('000001', 'test', pd.Timestamp('2025-01-02'), 0.0, 'test', [])
    assert len(engine.positions) == 0

    engine._open_position('000001', 'test', pd.Timestamp('2025-01-02'), float('nan'), 'test', [])
    assert len(engine.positions) == 0

    # 正常价格允许
    engine._open_position('000001', 'test', pd.Timestamp('2025-01-02'), 10.0, 'test', [])
    assert len(engine.positions) == 1


# ═══════════════════════════════════════════════════
# 仓位管理
# ═══════════════════════════════════════════════════

def test_max_positions_not_exceeded():
    """最终开仓入口也限制持仓数量。"""
    engine = _make_engine(max_positions=3)
    dates = pd.date_range('2025-01-02', periods=30, freq='B')
    closes = [10.0] * 30
    df = _make_ohlcv(dates, closes=closes)
    engine.data = {}

    for i in range(5):
        engine.data[str(i).zfill(6)] = df
        engine._open_position(str(i).zfill(6), f'stock{i}', dates[i],
                             10.0, 'test', [])
    # 最终入口不能绕过持仓数量门禁
    assert len(engine.positions) == 3


def test_duplicate_stock_prevented():
    """同一只股票不能从底层入口重复买入。"""
    engine = _make_engine()
    dates = pd.date_range('2025-01-02', periods=30, freq='B')
    df = _make_ohlcv(dates, closes=[10.0]*30)
    engine.data = {'000001': df}

    engine._open_position('000001', 'test', dates[0], 10.0, 'test', [])
    # 直接调用底层入口也拒绝重复
    engine._open_position('000001', 'test2', dates[1], 11.0, 'test', [])
    # 最终入口去重
    assert len(engine.positions) == 1


def test_force_close_at_end():
    """回测结束时所有持仓强制平仓（需要 data 属性）。"""
    engine = _make_engine()
    dates = pd.date_range('2025-01-02', periods=30, freq='B')
    closes = [10.0] * 30
    df = _make_ohlcv(dates, closes=closes)
    engine.data = {}

    for i in range(3):
        code = str(i).zfill(6)
        engine.data[code] = df
        engine._open_position(code, f'stock{i}', dates[i], 10.0, 'test', [])

    assert len(engine.positions) == 3
    engine._force_close_all(dates[-1])
    assert len(engine.positions) == 0
    assert len(engine.closed_trades) == 3
    for t in engine.closed_trades:
        assert t.exit_reason == 'force_close'


# ═══════════════════════════════════════════════════
# 交易成本
# ═══════════════════════════════════════════════════

def test_commission_on_buy():
    """买入时扣除佣金。"""
    engine = _make_engine(initial_cash=100_000, position_size=0.5,
                          commission=0.0003)
    engine._open_position('000001', 'test', pd.Timestamp('2025-01-02'), 10.0, 'test', [])
    pos = engine.positions[0]
    cost = pos.shares * 10.0 * (1 + 0.0003)
    expected_cash = 100_000 - cost
    assert abs(engine.cash - expected_cash) < 0.01


def test_commission_and_stamp_on_sell():
    """卖出时扣除佣金+印花税。"""
    engine = _make_engine(initial_cash=100_000, commission=0.0003,
                          stamp_tax=0.001)
    engine._open_position('000001', 'test', pd.Timestamp('2025-01-02'), 10.0, 'test', [])
    pos = engine.positions[0]
    cash_before = engine.cash

    engine.data = {'000001': _make_ohlcv(
        ['2025-01-02', '2025-01-03'], [10., 12.])}
    engine._close_position(pos, pd.Timestamp('2025-01-03'), 12.0, 'take_profit')
    expected_proceeds = pos.shares * 12.0 * (1 - 0.0003 - 0.001)
    assert abs(engine.cash - cash_before - expected_proceeds) < 0.01


# ═══════════════════════════════════════════════════
# 行业集中度
# ═══════════════════════════════════════════════════

def test_industry_limit_allows_unknown():
    """未知行业不触发集中度限制。"""
    engine = _make_engine(max_industry_pct=0.30)
    # 无 industry_classifier → 直接放行
    assert engine._check_industry_limit('000001') is True


def test_atr_calculation():
    """ATR 计算正确性校验。"""
    from utils.technical import calculate_atr
    dates = pd.date_range('2025-01-02', periods=20, freq='B')
    highs = [10.5] * 20
    lows = [9.5] * 20
    closes = [10.0] * 20
    df = _make_ohlcv(dates, closes=closes, highs=highs, lows=lows)
    atr = calculate_atr(df, period=14)
    # ATR ≈ 1.0（high-low=1.0 每天），ewm 稳定后接近 1.0
    assert 0.9 < atr.iloc[-1] < 1.1


# ═══════════════════════════════════════════════════
# 参数校验
# ═══════════════════════════════════════════════════

def test_warns_on_high_total_exposure(caplog):
    """仓位*持仓数 > 100% 时发出警告。"""
    import logging
    caplog.set_level(logging.WARNING)
    _make_engine(max_positions=10, position_size=0.15)  # 150% > 100%
    assert 'total exposure' in caplog.text
