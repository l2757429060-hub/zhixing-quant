"""回测/模拟盘共用的日线成交规则。指标只取上一根已完成日线。

普通 A 股；开盘触及涨跌停一律保守地视为无法成交，不模拟排队。
成交量仅作为该日是否交易的事后可成交性检查，不用于开盘定价。
"""
import math
import pandas as pd

from utils.technical import is_at_limit_up, is_at_limit_down
from utils.trading_calendar import calendar_info, is_trading_day


def strategy_key(strategy):
    name = type(strategy).__name__
    return name if name.endswith('Strategy') else getattr(strategy, 'name', name)


def invalid_session_dates(dates):
    """周末恒无效；配置覆盖的年份再核对休市。未知年份不声称已核实假日。"""
    years = calendar_info()['covered_years']
    values = pd.to_datetime(dates, errors='coerce')
    return [str(day) for day in values if pd.isna(day) or day.weekday() >= 5
            or (day.year in years and not is_trading_day(day))]


def positive(value):
    try:
        return math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        return False


def sell_date_allowed(entry_date, exit_date):
    if entry_date is None or exit_date is None:
        return False
    return pd.Timestamp(exit_date).normalize() > pd.Timestamp(entry_date).normalize()


def commission(amount, rate=0.0003):
    return max(5.0, amount * rate)


def stamp_tax_rate(date, override=None):
    if override is not None:
        return float(override)
    if date is None or pd.isna(pd.Timestamp(date)):
        raise ValueError('自动印花税必须提供成交日期')
    return 0.0005 if pd.Timestamp(date) >= pd.Timestamp('2023-08-28') else 0.001


def market_rows(df, today):
    """不修改调用方数据；返回当日、上一实际交易日。"""
    if df is None or df.empty:
        return None, None
    frame = df.copy()
    frame['date'] = pd.to_datetime(frame['date']).dt.normalize()
    frame = frame.sort_values('date')
    current = frame[frame['date'] == pd.Timestamp(today)]
    previous = frame[frame['date'] < pd.Timestamp(today)]
    if len(current) > 1 or previous['date'].duplicated().any():
        return None, None  # 同日多份日线存在歧义，不猜哪份可成交
    return (current.iloc[-1].to_dict() if not current.empty else None,
            previous.iloc[-1].to_dict() if not previous.empty else None)


def can_fill(code, current, previous, side, entry_date=None, date=None):
    if not current or not previous:
        return False
    if not positive(current.get('open')) or not positive(current.get('volume')):
        return False
    if not positive(previous.get('close')):
        return False
    if side == 'sell':
        return (sell_date_allowed(entry_date, date)
                and not is_at_limit_down(code, previous['close'], current['open']))
    return not is_at_limit_up(code, previous['close'], current['open'])


def slippage_rate(previous, fallback=0.002):
    """仅上一日换手率；缺失时使用配置值，显式 0 用于无滑点实验。"""
    if fallback == 0:
        return 0.0
    turnover = previous.get('turnover') if previous else None
    if not positive(turnover):
        return fallback
    for threshold, rate in ((5, .0005), (2, .001), (1, .002), (.5, .0035)):
        if float(turnover) >= threshold:
            return rate
    return .005


def exit_decision(strategy, entry_price, previous, open_price, held_days,
                  hold_days=20, take_profit=.15, stop_loss=-.05,
                  dynamic=True, b1_confirmed=False):
    """返回全平原因、是否半仓。previous 必须是上一根完成的日线。"""
    if not previous or not positive(open_price):
        return None, False
    # 数据源可能显式给None；它不是零，也不能参加比较。
    previous = {key: (float('nan') if value is None else value) for key, value in previous.items()}
    if strategy == 'SingleNeedleStrategy' and held_days >= 1 and not b1_confirmed:
        return 'b2_next_day', False
    if strategy == 'LowVolDividendStrategy':
        if previous.get('w_j', float('nan')) > 80:
            return 'lowvol_j_overbought', False
        if previous.get('w_dif', float('nan')) < 0:
            return 'lowvol_dif_negative', False
        if previous.get('w_ma20', float('nan')) < previous.get('w_ma60', float('nan')):
            return 'lowvol_ma_breakdown', False
    half = False
    if dynamic and strategy in ('BowlReboundStrategy', 'B1OptimizedStrategy', 'test'):
        short, bull = previous.get('short_term_trend'), previous.get('bull_bear_line')
        if positive(short) and positive(bull):
            if open_price < bull or open_price < short * .98:
                return 'dynamic_line_break', False
            half = (open_price > entry_price and open_price > short
                    and previous.get('close', 0) > short)
    if previous['close'] >= entry_price * (1 + take_profit) or open_price >= entry_price * (1 + take_profit):
        return 'take_profit', False
    if previous['close'] <= entry_price * (1 + stop_loss) or open_price <= entry_price * (1 + stop_loss):
        return 'stop_loss', False
    if held_days >= hold_days:
        return 'hold_expire', False
    return None, half
