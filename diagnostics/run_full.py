"""知行量化AI选股系统 — 生产流程"""
import sys, time
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')

t0 = time.time()
print('=' * 60)
print('  知行量化AI选股系统 — 生产流程')
print('=' * 60)

from data_sources.context import DataContext
dc = DataContext('data')

# 1. 新鲜度
print('\n[1/4] 数据新鲜度 (三源交叉)...')
fresh = dc.check_freshness(30)
print(f'  CSV: {fresh["csv_latest"]} (落后{fresh["csv_stale_days"]}天)')
print(f'  Tencent实时: {fresh["tencent_live"]}')
print(f'  akshare: {fresh["akshare_latest"]}')
print(f'  {fresh["advice"]}')

# 2. 归档
print('\n[2/4] 共享指标归档...')
if not dc.daily_ready():
    m = dc.archive_daily(force=True)
    print(f'  归档: {m["date"]} ok={m["ok"]} fail={m["fail"]}')
else:
    print('  今日已归档')

# 3. 选股
print('\n[3/4] 策略选股 (读归档 + AI审核)...')
from strategy.strategy_registry import get_registry
from pipeline.pipeline import Pipeline, PipelineContext
reg = get_registry()
reg.auto_register_from_directory('strategy')
ctx = PipelineContext(
    data=dc, max_stocks=0, enable_ai=True, enable_signals=True,
    parallel=True, strategies=reg.strategies,
)
result = Pipeline().run(ctx)
total = sum(len(v) for v in result.results.values())
print(f'  有效: {ctx.stats.get("valid",0)} | 信号: {total}')
print(f'  匹配: {len(result.matched)} | 评分: {len(result.consensus)}')
if result.errors:
    for e in result.errors:
        print(f'  ! {e}')

# 4. 结果
print('\n[4/4] Top 5:')
if result.consensus:
    for i, s in enumerate(result.consensus[:5], 1):
        tag = ''
        if s.get('ai_veto'): tag += ' [AI否决]'
        if s.get('ai_boost'): tag += ' [AI加分]'
        print(f'  {i}. {s["code"]} {s["name"]} {s["composite_score"]:.0f}分 [{s["macd_status"]}]{tag}')

if result.ai_review:
    v = sum(1 for r in result.ai_review.values() if r.get('veto'))
    b = sum(1 for r in result.ai_review.values() if r.get('boost'))
    print(f'  AI审核: {len(result.ai_review)}只 | 否决{v} | 加分{b}')
    if result.ai_suggestions.get('new_cases'):
        print(f'  候选入库: {len(result.ai_suggestions["new_cases"])}只')
else:
    print('  AI审核: 未配置key')

# 案例库
from strategy.pattern_library import B1PatternLibrary
lib = B1PatternLibrary(dc.csv)
print(f'  案例库: 活跃{len(lib.cases)} | 待确认{len(lib.list_pending_cases())} | 永久{len(lib.list_confirmed_cases())}')

print(f'\n总耗时: {time.time()-t0:.0f}s')
print('=' * 60)
