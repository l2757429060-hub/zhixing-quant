"""Debug: why did the engine trade nothing after 2025-01-01?"""
import sys, json
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd

from utils.shared_indicators import SharedIndicators
from utils.csv_manager import CSVManager

si = SharedIndicators('data')
print('archive dates:', si.list_dates()[:3], '... total', len(si.list_dates()))
mgr = CSVManager('data')

names = json.load(open('data/stock_names.json', encoding='utf-8'))
import random
rng = random.Random(42)
by_prefix = {}
for c in sorted(names.keys()):
    by_prefix.setdefault(c[:2], []).append(c)
samples = []
for p in ('00', '30', '60', '68'):
    samples.extend(rng.sample(by_prefix[p], min(25, len(by_prefix[p]))))

for code in samples[:6]:
    df = mgr.read_stock(code)
    if df is None:
        print(code, 'csv missing'); continue
    df['date'] = pd.to_datetime(df['date'])
    ad = si.load_daily(code, csv_manager=mgr, date_str=si.list_dates()[0])
    if ad is not None:
        ad['date'] = pd.to_datetime(ad['date'])
        print(f'{code}: csv {df["date"].min().date()} -> {df["date"].max().date()} ({len(df)}) | '
              f'archive {ad["date"].min().date()} -> {ad["date"].max().date()} ({len(ad)})')
    else:
        print(f'{code}: csv {df["date"].min().date()} -> {df["date"].max().date()} | archive None')
