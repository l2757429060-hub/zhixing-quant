"""诊断回测信号生成"""
import sys, json, random
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

from utils.csv_manager import CSVManager
from strategy.bowl_rebound import BowlReboundStrategy
from backtest.engine import BacktestEngine

names = json.load(open('data/stock_names.json', 'r', encoding='utf-8'))
codes = sorted(names.keys())
rng = random.Random(42)
by_prefix = {}
for c in codes:
    p = c[:2]; by_prefix.setdefault(p, []).append(c)
samples = []
for p in ['00', '30', '60', '68']:
    if p in by_prefix: samples.extend(rng.sample(by_prefix[p], min(25, len(by_prefix[p]))))

mgr = CSVManager('data')
strategy = BowlReboundStrategy()

engine = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
engine.load_data(mgr, samples, '2024-01-01', '2025-05-14', [strategy])
print(f"Loaded: {len(engine.data)} stocks, {len(engine.trading_days)} trading days")

engine.precompute_indicators([strategy])
print(f"Precomputed: {len(engine.indicators)} stocks")

# 选最新日检查信号（和 debug_b1.py 一样的方式）
from utils.technical import KDJ, calculate_macd, calculate_zhixing_trend, REF
latest_signals = 0
for code in list(engine.data.keys())[:20]:
    df = engine.data[code]
    df_ind = df.copy()
    for col in calculate_zhixing_trend(df).columns:
        df_ind[col] = calculate_zhixing_trend(df)[col].values
    for col in KDJ(df).columns:
        df_ind[col] = KDJ(df)[col].values
    for col in calculate_macd(df).columns:
        df_ind[col] = calculate_macd(df)[col].values
    pv = REF(df['volume'], 1); pv[pv==0]=1; df_ind['vol_ratio']=df['volume']/pv
    df_ind = strategy.calculate_indicators(df_ind)
    if strategy.select_stocks(df_ind, code):
        latest_signals += 1
        latest = df_ind.iloc[0]
        print(f"  SIGNAL: {code} bowl={latest['fall_in_bowl']} near_duokong={latest['near_duokong']} near_short={latest['near_short_trend']} key_candle={latest['key_candle'].any()} j_low={latest['j_low']}")

print(f"\nLatest day signals (first 20 stocks): {latest_signals}")

# 回测引擎方式检查
print("\n--- Backtest engine signals ---")
sample_days = sorted(engine.trading_days)[100:600]
total_signals = 0
for day in sample_days[::50]:  # 每50天取一次
    sigs = engine._get_signals(strategy, day)
    total_signals += len(sigs)
    if sigs:
        print(f"  {day.date()}: {len(sigs)} signals")
print(f"Check {len(sample_days[::50])} days: {total_signals} signals")
