"""诊断市值数据"""
import sys, json
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
from pathlib import Path
from data_sources.context import DataContext

dc = DataContext('data')

# 1. 缓存
cache = Path('data/.mcap_cache.json')
if cache.exists():
    data = json.loads(cache.read_text(encoding='utf-8'))
    print(f'缓存日期: {data.get("date")}')
    caps = data.get('caps', {})
    print(f'缓存条目: {len(caps)}')
    for i, (k, v) in enumerate(caps.items()):
        if i < 5: print(f'  {k}: {v}')
else:
    print('缓存文件不存在')

# 2. 腾讯行情
print()
from data_sources.market import MarketDataSource
m = MarketDataSource()
codes = ['000001', '600519', '300750', '688981', '002594']
try:
    quotes = m.get_tencent_quotes(codes)
    print(f'腾讯行情返回: {len(quotes)} 只')
    for c, q in quotes.items():
        print(f'  {c} {q.get("name","?")}: 价格{q.get("price",0)} 市值{q.get("mcap_yi",0)}亿')
except Exception as e:
    print(f'腾讯行情失败: {e}')

# 3. DataContext.get_market_caps
print()
caps2 = dc.get_market_caps(codes)
print(f'DataContext市值: {len(caps2)} 只')
for c, v in caps2.items():
    print(f'  {c}: {v}')

# 4. CSV中的市值列
print()
from utils.csv_manager import CSVManager
csv = CSVManager('data')
for code in codes[:3]:
    df = csv.read_stock(code)
    if not df.empty:
        mcap_col = df.get('market_cap', None)
        if mcap_col is not None and not mcap_col.dropna().empty:
            print(f'  {code} CSV市值: {mcap_col.iloc[0]/1e8:.1f}亿 (日期{df.iloc[0].get("date","?")})')
        else:
            print(f'  {code} CSV无市值列')
