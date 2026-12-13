"""普通B1的因果结构门禁；工程假设见交易逻辑手册。"""
import numpy as np


def reference_exit(pos, history, open_price):
    """只用已完成K线作决定，当前仅允许读取开盘价；受限卖出由引擎递延。"""
    if open_price <= pos.b1_stop_price:
        return 'b1_structure_stop', False
    if history.empty:
        return None, False
    h = history.sort_values('date')
    x = h.iloc[-1]
    if x.close <= pos.b1_stop_price:
        return 'b1_structure_stop', False
    if x.close < x.get('bull_bear_line', np.nan) or open_price < x.get('bull_bear_line', np.nan):
        return 'b1_yellow_break', False
    held = h[h.date >= pos.entry_date]
    # 碗内本来就在白线下，只在持仓后曾收复白线时启用白线跌破规则。
    if len(held) >= 3 and (held.close > held.short_term_trend).any():
        if (held.tail(2).close < held.tail(2).short_term_trend).all():
            return 'b1_white_break_two_closes', False
    if len(h) >= 2:
        prev = h.iloc[-2]
        if x.close < x.open and x.volume >= prev.volume * .75 and x.close < prev.close:
            return 'b1_bearish_volume', False
    half = (len(held) >= 2 and (held.tail(2).close > held.tail(2).open).all()
            and x.close > pos.entry_price and open_price > pos.entry_price)
    return None, bool(half)


def reference_indicators(df, params):
    a = df.sort_values('date').copy()
    m = int(params['M'])
    r = 2  # 拐点经过两根已完成日线确认
    avg = a.volume.shift(1).rolling(5).mean()
    a['pullback_shrink'] = (a.volume < avg * 0.8)
    a['support_rising'] = a.bull_bear_line > a.bull_bear_line.shift(5)
    ph = a.high.shift(r).eq(a.high.rolling(5).max())
    pl = a.low.shift(r).eq(a.low.rolling(5).min())
    for offset in (0, 1, 3, 4):
        ph &= a.high.shift(r) > a.high.shift(offset)
        pl &= a.low.shift(r) < a.low.shift(offset)
    pivots, flags, stops = [], [], []
    for i in range(len(a)):
        for kind, mask, values in [('L', pl, a.low), ('H', ph, a.high)]:
            if mask.iloc[i]:
                p = (kind, i-r, float(values.iloc[i-r]))
                if pivots and pivots[-1][0] == kind:
                    if (kind == 'H' and p[2] > pivots[-1][2]) or (kind == 'L' and p[2] < pivots[-1][2]):
                        pivots[-1] = p
                else:
                    pivots.append(p)
        pivots = [p for p in pivots if p[1] >= i-m]
        p = pivots[-4:]
        valid = (len(p) == 4 and [v[0] for v in p] == ['L', 'H', 'L', 'H']
                 and p[2][2] > p[0][2] and p[3][2] > p[1][2]
                 and a.low.iloc[i] > p[2][2] and a.close.iloc[i] < p[3][2])
        flags.append(valid)
        stops.append(p[2][2] if valid else np.nan)
    a['b1_structure'] = flags
    a['b1_stop_price'] = stops
    a['distribution'] = (a.volume.where(a.close < a.open).rolling(m, min_periods=1).max()
                         >= a.volume.rolling(m, min_periods=1).max())
    return a.sort_values('date', ascending=False)


def reference_signal(df, params, stock_name):
    if df.empty or any(s in stock_name.upper() for s in ('ST', '退', '未知')):
        return []
    df = df.sort_values('date', ascending=False)
    x = df.iloc[0]
    required = ['close', 'low', 'volume', 'J', 'dif', 'dea', 'short_term_trend',
                'bull_bear_line', 'b1_stop_price']
    if any(not np.isfinite(x.get(k, np.nan)) for k in required) or x.volume <= 0:
        return []
    if any(x.get(k, False) != True for k in ('b1_structure', 'pullback_shrink', 'support_rising', 'trend_above')):
        return []
    if (x.J > params['J_VAL'] or x.dif <= 0 or x.dif <= x.dea
            or x.close < x.bull_bear_line or x.get('distribution', True)):
        return []
    category = next((name for name, col in [('bowl_center', 'fall_in_bowl'),
                     ('near_short_trend', 'near_short_trend'), ('near_duokong', 'near_duokong')]
                     if x.get(col, False)), None)
    if category is None:
        return []
    keys = df.iloc[1:params['M']+1]
    keys = keys[keys.key_candle.eq(True)]
    if keys.empty or x.volume >= keys.iloc[0].volume:
        return []
    return [dict(date=x.date, close=round(x.close, 2), J=round(x.J, 2),
                 volume_ratio=float(x.vol_ratio), category=category,
                 short_term_trend=float(x.short_term_trend), bull_bear_line=float(x.bull_bear_line),
                 market_cap=float(x.get('market_cap', 0))/1e8,
                 key_candle_date=keys.iloc[0].date,
                 b1_rule_version='reference_v1', signal_stage='pullback_candidate',
                 entry_floor=float(x.low), b1_stop_price=float(x.b1_stop_price),
                 reasons=['N型高低点抬高', '当前缩量回踩', '双线支撑向上', 'J低位',
                          'MACD零上红柱', '待次日开盘验证前低'])]
