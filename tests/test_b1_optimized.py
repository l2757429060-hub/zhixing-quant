"""验证 B1 动态调优版选股"""
import sys, json, random
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

from utils.csv_manager import CSVManager
from utils.technical import KDJ, calculate_macd, calculate_zhixing_trend, calculate_brick_chart, REF
from strategy.bowl_rebound_optimized import B1OptimizedStrategy
from strategy.bowl_rebound import BowlReboundStrategy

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
opt = B1OptimizedStrategy()
orig = BowlReboundStrategy()

print(f'B1优化版: {opt.name}')
print(f'因子: ON={[k for k,v in opt.params["features"].items() if v]}')
print(f'      OFF={[k for k,v in opt.params["features"].items() if not v]}')
print()

opt_signals = 0
orig_signals = 0
for code in samples[:30]:
    df = mgr.read_stock(code)
    if df.empty or len(df) < 60: continue
    df_ind = df.copy()
    for col in calculate_zhixing_trend(df).columns: df_ind[col] = calculate_zhixing_trend(df)[col].values
    for col in KDJ(df).columns: df_ind[col] = KDJ(df)[col].values
    for col in calculate_macd(df).columns: df_ind[col] = calculate_macd(df)[col].values
    for col in calculate_brick_chart(df).columns: df_ind[col] = calculate_brick_chart(df)[col].values
    pv = REF(df['volume'], 1); pv[pv == 0] = 1; df_ind['vol_ratio'] = df['volume'] / pv

    r1 = opt.analyze_stock(code, 'test', df_ind)
    r2 = orig.analyze_stock(code, 'test', df_ind)
    if r1: opt_signals += 1
    if r2: orig_signals += 1
    if r1 and not r2:
        print(f'  [仅优化版] {code} -> {r1["signals"][0]["category"]}')
    if r2 and not r1:
        print(f'  [仅原始版] {code} -> {r2["signals"][0]["category"]}')

print(f'\nB1优化版: {opt_signals} 只 | B1原始版: {orig_signals} 只')
