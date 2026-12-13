"""全数据源诊断 — 逐层检查"""
import sys, json, random, time
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
from pathlib import Path
from data_sources.context import DataContext

dc = DataContext('data')
codes = dc.list_stocks()
sample = random.sample(codes, min(20, len(codes)))
print(f'股票总数: {len(codes)} | 抽样: {len(sample)}')

# 1. 股票名称
print('\n=== 1. 名称映射 ===')
names = dc.get_stock_names()
missing_names = [c for c in sample if c not in names or names[c].startswith('股票')]
print(f'  名称总数: {len(names)} | 缺失/兜底: {len(missing_names)}')
if missing_names:
    print(f'  缺失: {missing_names[:5]}')

# 2. 市值
print('\n=== 2. 市值 ===')
caps = dc.get_market_caps(sample)
has_cap = sum(1 for v in caps.values() if v > 0)
print(f'  有市值: {has_cap}/{len(sample)}')
zeros = [c for c, v in caps.items() if v == 0]
if zeros:
    print(f'  无市值: {zeros[:5]}')

# 3. CSV数据新鲜度
print('\n=== 3. CSV数据 ===')
from datetime import datetime
csv_dates = {}
for c in sample:
    df = dc.csv.read_stock(c)
    if not df.empty and 'date' in df.columns:
        csv_dates[c] = str(df.iloc[0]['date'])[:10]
if csv_dates:
    date_counts = {}
    for d in csv_dates.values():
        date_counts[d] = date_counts.get(d, 0) + 1
    for d, n in sorted(date_counts.items(), reverse=True)[:5]:
        print(f'  {d}: {n}只')

# 4. 腾讯实时行情
print('\n=== 4. 腾讯行情 ===')
try:
    quotes = dc.market.get_tencent_quotes(sample[:10])
    print(f'  返回: {len(quotes)}只')
    for c, q in list(quotes.items())[:3]:
        print(f'  {c} {q.get("name","?")}: PE={q.get("pe_ttm",0)} PB={q.get("pb",0)}')
except Exception as e:
    print(f'  失败: {e}')

# 5. 同花顺强势股
print('\n=== 5. 同花顺强势股 ===')
try:
    hot = dc.get_hot_stocks()
    if not hot.empty:
        print(f'  返回: {len(hot)}只')
        cols = hot.columns.tolist()
        print(f'  列: {cols[:8]}')
except Exception as e:
    print(f'  失败: {e}')

# 6. 北向资金
print('\n=== 6. 北向资金 ===')
try:
    nb = dc.get_northbound_flow()
    print(f'  沪:{nb.get("sh_net",0)} 深:{nb.get("sz_net",0)} 合计:{nb.get("total_net",0)} → {nb.get("signal","?")}')
except Exception as e:
    print(f'  失败: {e}')

# 7. 龙虎榜
print('\n=== 7. 龙虎榜 ===')
try:
    dt = dc.get_daily_dragon_tiger()
    print(f'  返回: {dt.get("total_records",0)}条')
except Exception as e:
    print(f'  失败: {e}')

# 8. 共享指标归档
print('\n=== 8. 共享指标归档 ===')
from utils.shared_indicators import SharedIndicators
si = SharedIndicators('data')
dates = si.list_dates()
print(f'  归档日期: {dates[:5] if dates else "无"}')
print(f'  今日就绪: {si.today_ready()}')

# 9. 新闻
print('\n=== 9. 新闻 ===')
try:
    news = dc.get_financial_news('A股', 5)
    print(f'  返回: {len(news)}条')
except Exception as e:
    print(f'  失败: {e}')

# 交叉验证
print('\n=== 10. 多源交叉验证 ===')
cross = dc.cross_validate(sample_size=15)
print(f'  差异: {cross["total_discrepancies"]}处 (严重{cross["high_severity"]})')
if cross.get('list_discrepancy'):
    ld = cross['list_discrepancy']
    print(f'  列表差异: CSV独有{ld["in_csv_only"]} akshare独有{ld["in_akshare_only"]}')
for d in cross['discrepancies'][:5]:
    print(f'  {d["severity"]} {d["code"]} {d["metric"]}: {d["pct_diff"]}% {d["sources"]}')

print('\n=== 诊断完成 ===')
