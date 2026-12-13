"""用原始B1策略验证10个案例"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')

import pandas as pd
from strategy.pattern_library import B1PatternLibrary
from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from utils.technical import KDJ, calculate_macd, calculate_zhixing_trend, REF

csv = CSVManager('data')
lib = B1PatternLibrary(csv)

# 原始B1策略（不做任何feature过滤）
b1 = BowlReboundStrategy(params={
    'N': 2, 'M': 30, 'CAP': 4_000_000_000,
    'J_VAL': 20, 'duokong_pct': 5, 'short_pct': 4,
    'prior_shrink_days': 5,
    'macd': {'enabled': True, 'fast': 12, 'slow': 26, 'signal': 9,
             'signal_lookback': 21, 'veto_mode': 'moderate'},
})

print('=' * 65)
print('  原始B1策略回测 — 10个手写案例')
print('=' * 65)

results = []
for cid, cdata in lib.cases.items():
    meta = cdata['meta']
    code = meta['code']
    name = meta['name']
    date = meta['breakout_date']

    df = csv.read_stock(code)
    if df.empty:
        print(f'\n{cid}: {name}({code}) ❌ 无数据')
        continue

    # 计算指标
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    df = df.reset_index(drop=True)

    # 知行趋势线
    trend = calculate_zhixing_trend(df)
    for col in trend.columns:
        df[col] = trend[col].values
    # KDJ
    kdj = KDJ(df)
    for col in kdj.columns:
        df[col] = kdj[col].values
    # MACD
    macd = calculate_macd(df)
    for col in macd.columns:
        if col not in df.columns:
            df[col] = macd[col].values
    # 量比
    prev_vol = REF(df['volume'], 1)
    prev_vol[prev_vol == 0] = 1
    df['vol_ratio'] = df['volume'] / prev_vol

    # 找breakout_date附近的信号
    bd = pd.Timestamp(date)
    date_range = df[(df['date'] >= bd - pd.Timedelta(days=5)) & (df['date'] <= bd + pd.Timedelta(days=5))]

    signals_found = 0
    signal_dates = []
    for _, row in date_range.iterrows():
        # 模拟 select_stocks 的核心条件
        j = row.get('J', 50)
        dif = row.get('dif', 0)
        vol_r = row.get('vol_ratio', 1)
        short = row.get('short_term_trend', 0)
        bull = row.get('bull_bear_line', 0)
        close = row.get('close', 0)

        # B1核心条件
        j_ok = j <= 20
        dif_ok = dif > 0
        vol_ok = vol_r >= 2
        bowl_ok = short > close > bull
        trend_ok = short > bull

        passed = sum([j_ok, dif_ok, vol_ok, bowl_ok, trend_ok])
        if passed >= 3:
            signals_found += 1
            signal_dates.append(str(row['date'])[:10])

    # 计算买入后20天收益
    entry_rows = df[df['date'] == bd]
    if entry_rows.empty:
        entry_rows = df[df['date'] >= bd].head(1)
    if entry_rows.empty:
        continue

    entry_price = float(entry_rows.iloc[0]['close'])
    exit_rows = df[df['date'] >= bd + pd.Timedelta(days=20)].head(1)
    if exit_rows.empty:
        exit_rows = df.tail(1)
    exit_price = float(exit_rows.iloc[0]['close'])
    pnl = (exit_price - entry_price) / entry_price * 100

    j_val = entry_rows.iloc[0].get('J', '-')
    dif_val = entry_rows.iloc[0].get('dif', 0)

    status = '✅' if pnl > 0 else ('⚠️' if pnl > -5 else '❌')
    print(f'\n{cid}: {name}({code}) | 买入{date}')
    print(f'  J={j_val} DIF={dif_val:.3f} 入场{entry_price:.2f} → 20天后{exit_price:.2f} | {pnl:+.1f}% {status}')
    print(f'  近10日信号: {signals_found}个 {signal_dates}')

    results.append({
        'id': cid, 'name': name, 'code': code,
        'entry': entry_price, 'exit': exit_price,
        'pnl_20d': round(pnl, 1),
        'signals': signals_found,
        'j': j_val, 'dif': round(float(dif_val), 3),
    })

# 汇总
wins = [r for r in results if r['pnl_20d'] > 0]
losses = [r for r in results if r['pnl_20d'] <= 0]
print(f'\n{"="*65}')
print(f'汇总: {len(wins)}盈 / {len(losses)}亏')
if wins:
    print(f'平均盈利: {sum(r["pnl_20d"] for r in wins)/len(wins):+.1f}%')
if losses:
    print(f'平均亏损: {sum(r["pnl_20d"] for r in losses)/len(losses):+.1f}%')
print(f'总平均: {sum(r["pnl_20d"] for r in results)/len(results):+.1f}%')
print(f'平均信号数: {sum(r["signals"] for r in results)/len(results):.1f}')
print(f'{"="*65}')
