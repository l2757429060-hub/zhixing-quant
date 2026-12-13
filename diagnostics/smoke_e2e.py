"""端到端冒烟测试 — 验证 DataContext → Pipeline → AI 闭环全链路"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')

from data_sources.context import DataContext
from pipeline.pipeline import Pipeline, PipelineContext
from strategy.strategy_registry import get_registry

print("=" * 60)
print("全链路冒烟测试")
print("=" * 60)

# 1. DataContext
dc = DataContext('data')
stocks = dc.list_stocks()
print(f"\n[1] DataContext: {len(stocks)} 只股票")

# 2. 数据质量
quality = dc.validate()
print(f"[2] 数据质量: health={quality.get('health_score', '?')}")

# 3. 策略注册
reg = get_registry()
reg.auto_register_from_directory('strategy')
print(f"[3] 策略白名单: {reg.list_strategies()}")

# 4. AI 参数建议
reg.print_param_hints()

# 5. Pipeline（max_stocks=20, 不含AI审核）
print("\n[5] Pipeline 选股（前20只，无AI）...")
ctx = PipelineContext(
    data=dc, max_stocks=20, enable_ai=False, enable_signals=False,
    parallel=False, strategies=reg.strategies,
)
pipeline = Pipeline()
result = pipeline.run(ctx)
total = sum(len(v) for v in result.results.values())
print(f"  结果: {ctx.stats.get('valid', 0)} 有效, {total} 信号, {len(result.errors)} 错误")
print(f"  耗时: {ctx.stats.get('pipeline_timing', {})}")

# 6. 验证案例库
print("\n[6] 案例库状态...")
from strategy.pattern_library import B1PatternLibrary
lib = B1PatternLibrary(dc.csv)
print(f"  活跃案例: {len(lib.cases)}")
print(f"  待确认候选: {len(lib.list_pending_cases())}")
confirmed_list = lib.list_confirmed_cases()
print(f"  已确认永久案例: {len(confirmed_list)}")
for c in confirmed_list[:5]:
    print(f"    {c['id']}: {c['name']}({c['code']}) 收益{c['profit']:.1f}% 胜率{c['win_rate']:.0%}")

print("\n" + "=" * 60)
print("全链路验证完成")
print("=" * 60)
