"""Debug #2: trade date distribution + signal availability in 2025."""
import sys, json
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')
from collections import Counter
import pandas as pd

from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine

names = json.load(open('data/stock_names.json', encoding='utf-8'))
import random
rng = random.Random(42)
by_prefix = {}
for c in sorted(names.keys()):
    by_prefix.setdefault(c[:2], []).append(c)
samples = []
for p in ('00', '30', '60', '68'):
    samples.extend(rng.sample(by_prefix[p], min(25, len(by_prefix[p]))))

mgr = CSVManager('data')
strategy = BowlReboundStrategy()
engine = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
engine.load_data(mgr, samples, '2019-01-02', '2026-09-04', [strategy], evaluation_start='2019-07-01')
engine.precompute_indicators([strategy])
engine.run([strategy])
print('trades:', len(engine.closed_trades))
years = Counter()
for t in engine.closed_trades:
    years[str(t.entry_date)[:4]] += 1
print('entries by year:', dict(sorted(years.items())))
print('max exit date:', max(t.exit_date for t in engine.closed_trades))

nav = engine.daily_nav
print('nav keys sample:', nav[0].keys())
import numpy as np
for y in ('2019', '2021', '2023', '2024', '2025', '2026'):
    vals = [r['nav'] for r in nav if str(r['date'])[:4] == y]
    if vals:
        print(f'  nav {y}: first {vals[0]:.4f} last {vals[-1]:.4f} n={len(vals)} max {max(vals):.4f}')

# signal probe on 2025 dates
for probe in ('2024-12-20', '2025-03-10', '2025-08-20'):
    sigs = engine._get_signals(strategy, pd.Timestamp(probe))
    print(f'signals on {probe}: {len(sigs)}')

# indicator tail sanity for one code
code = samples[0]
df = engine.indicators[code]
df['date'] = pd.to_datetime(df['date'])
tail = df[df['date'] >= '2025-01-01']
print(f'{code} indicator rows 2025+: {len(tail)}, cols: {list(df.columns)}')
print('tail 2025-01 sample:', df[df['date'].isin(pd.to_datetime(['2025-01-02', '2025-01-03']))].to_string()[:400])
print('last row date:', df['date'].max(), 'close:', df.iloc[-1].get('close'))
