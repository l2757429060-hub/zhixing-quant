#!/usr/bin/env python
"""诊断 B1 哪步卡死"""
import sys, json, random
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

from utils.csv_manager import CSVManager
from utils.technical import KDJ, calculate_zhixing_trend, calculate_macd, REF
from strategy.bowl_rebound import BowlReboundStrategy

names = json.load(open('data/stock_names.json', 'r', encoding='utf-8'))
codes = sorted(names.keys())
rng = random.Random(42)
by_prefix = {}
for c in codes:
    p = c[:2]
    by_prefix.setdefault(p, []).append(c)
samples = []
for p in ['00', '30', '60', '68']:
    if p in by_prefix:
        samples.extend(rng.sample(by_prefix[p], min(25, len(by_prefix[p]))))

mgr = CSVManager('data')
strategy = BowlReboundStrategy()

stats = {'loaded': 0, 'trend_ok': 0, 'j_low': 0, 'j_turn': 0,
         'k_cross': 0, 'vol_surge': 0, 'bowl': 0, 'signal': 0}

for code in samples:
    df = mgr.read_stock(code)
    if df.empty or len(df) < 60:
        continue
    stats['loaded'] += 1

    df_ind = df.copy()
    for col in calculate_zhixing_trend(df).columns:
        df_ind[col] = calculate_zhixing_trend(df)[col].values
    for col in KDJ(df).columns:
        df_ind[col] = KDJ(df)[col].values
    for col in calculate_macd(df).columns:
        df_ind[col] = calculate_macd(df)[col].values
    pv = REF(df['volume'], 1)
    pv[pv == 0] = 1
    df_ind['vol_ratio'] = df['volume'] / pv

    df_ind = strategy.calculate_indicators(df_ind)
    latest = df_ind.iloc[0]

    if latest['trend_above']:
        stats['trend_ok'] += 1
    if latest['j_low']:
        stats['j_low'] += 1
    if latest.get('j_turning_up', False):
        stats['j_turn'] += 1
    if latest.get('k_golden_cross', False):
        stats['k_cross'] += 1
    lookback = df_ind.head(strategy.params['M'])
    if lookback['key_candle'].any():
        stats['vol_surge'] += 1
    if latest['fall_in_bowl'] or latest['near_duokong'] or latest['near_short_trend']:
        stats['bowl'] += 1

    sig = strategy.analyze_stock(code, 'test', df_ind)
    if sig:
        stats['signal'] += 1

print(f'总加载: {stats["loaded"]}')
print(f'  趋势在上: {stats["trend_ok"]}')
print(f'  J<20: {stats["j_low"]}')
print(f'  J拐头向上: {stats["j_turn"]}')
print(f'  K金叉: {stats["k_cross"]}')
print(f'  M天内倍量阳线: {stats["vol_surge"]}')
print(f'  碗口位置: {stats["bowl"]}')
print(f'  最终信号: {stats["signal"]}')
print()

# 看哪个组合最稀有
all_four = 0
for code in samples:
    df = mgr.read_stock(code)
    if df.empty or len(df) < 60:
        continue
    df_ind = df.copy()
    for col in calculate_zhixing_trend(df).columns:
        df_ind[col] = calculate_zhixing_trend(df)[col].values
    for col in KDJ(df).columns:
        df_ind[col] = KDJ(df)[col].values
    pv = REF(df['volume'], 1)
    pv[pv == 0] = 1
    df_ind['vol_ratio'] = df['volume'] / pv
    df_ind = strategy.calculate_indicators(df_ind)
    latest = df_ind.iloc[0]
    if latest['trend_above'] and latest['j_low'] and latest.get('j_turning_up', False) and latest.get('k_golden_cross', False):
        all_four += 1
        print(f'  趋势+J低+拐头+K金叉同时满足: {code} J={latest["J"]:.1f} K={latest["K"]:.1f} D={latest["D"]:.1f}')

print(f'四条件同时满足: {all_four} 只')
