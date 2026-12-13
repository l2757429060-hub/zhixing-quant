"""B1参数动态调优"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
from strategy.param_tuner import tune_b1_params

r = tune_b1_params(data_dir='data', max_stocks=200, min_combo_stocks=80)
print()
print('=' * 60)
print('  调优结果')
print('=' * 60)
print(f'最优参数: {r["best_params"]}')
print(f'最优Sharpe: {r["best_sharpe"]}')
print(f'已应用: {r["applied"]}')
print(f'耗时: {r["elapsed"]}s')
print()
print('Top 5:')
for i, x in enumerate(r['top5'], 1):
    print(f'  {i}. Sharpe={x["sharpe"]} 收益={x["return"]} 胜率={x["win_rate"]} 交易={x["trades"]} {x["params"]}')
