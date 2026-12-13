#!/usr/bin/env python
"""B1 63 组合全量搜索重跑 — 2026-09-04 正确性修复后数据快照复验。

基于 tests/run_composer.py（生成 docs/B1_交易逻辑手册.md 第五章表格的原始驱动），
口径完全一致：随机种子42、每前缀抽25只（00/30/60/68 共~100只）、
2024-01-01~2025-05-14、初始资金100万、最大10持仓、单笔10%仓位。
差异：①数据为腾讯 qfq 修复后快照；②代码含市值单位/信号健壮性修复；
     ③结果落盘 JSON，避免只打印。
"""
import sys, json, time, random, itertools
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

from strategy.walkforward import STRATEGY_FEATURES
from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine

OUT_JSON = 'reports/b1_composer_rerun_20260905.json'

# ── 数据 ──
names = json.load(open('data/stock_names.json', 'r', encoding='utf-8'))
codes = sorted(names.keys())
rng = random.Random(42)
by_prefix = {}
for c in codes:
    p = c[:2]; by_prefix.setdefault(p, []).append(c)
samples = []
for p in ['00','30','60','68']:
    if p in by_prefix: samples.extend(rng.sample(by_prefix[p],min(25,len(by_prefix[p]))))

# ── 创建引擎并加载（仅一次）──
mgr = CSVManager('data')
strategy = BowlReboundStrategy()
engine = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
engine.load_data(mgr, samples, '2024-01-01', '2025-05-14', [strategy])
engine.precompute_indicators([strategy])
print(f'引擎就绪: {len(engine.data)} 只股票, {len(engine.trading_days)} 交易日', flush=True)

# ── 63 个 mask ──
features = STRATEGY_FEATURES['BowlReboundStrategy']
fnames = list(features.keys())
all_masks = []
for n in range(1,len(fnames)+1):
    for combo in itertools.combinations(fnames, n):
        all_masks.append({f:(f in combo) for f in fnames})

# ── 保存基准指标副本（每个组合在此基础上重建）──
base_indicators = {code: df.copy() for code, df in engine.indicators.items()}

# ── 逐组合重跑 ──
results = []
t0 = time.time()
for idx, mask in enumerate(all_masks, 1):
    s = BowlReboundStrategy()
    s.params['features'] = mask
    if not mask.get('macd_filter',True):
        s.params.setdefault('macd',{})['enabled'] = False

    try:
        for code in list(engine.data.keys()):
            if code in base_indicators:
                engine.indicators[code] = s.calculate_indicators(base_indicators[code].copy())

        # 完整重置运行状态（含 risk_frozen——旧版脚本未重置导致 62/63 组合静默零交易）
        engine.reset_run_state()

        engine.run([s])
        sm = engine.summary()
        sharpe = sm.get('sharpe_ratio',0) or 0
        ret = float(str(sm.get('total_return','0%')).rstrip('%'))/100
        trades = sm.get('total_trades',0)
        maxdd = float(str(sm.get('max_drawdown','0%')).rstrip('%'))/100
    except Exception as e:
        sharpe = -999; ret = 0; trades = 0; maxdd = 0
        print(f"  ⚠ 组合[{idx}]异常: {e}", flush=True)

    active = [f for f,v in mask.items() if v]
    results.append({'rank':idx,'sharpe':sharpe,'return':ret,'trades':trades,
                    'max_drawdown':maxdd,'mask':mask,'active':active})
    elapsed = (time.time()-t0)/60
    eta = elapsed/(idx)*(len(all_masks)-idx) if idx else 0
    print(f"[{idx:02d}/{len(all_masks)}] 激活={len(active)} | SHARPE={sharpe:+.2f} | "
          f"收益={ret:+.1%} | 交易={trades} | 回撤={maxdd:.1%} | {elapsed:.0f}min ETA{eta:.0f}min", flush=True)

    # 增量落盘（中断不丢）
    if idx % 10 == 0 or idx == len(all_masks):
        with open(OUT_JSON,'w',encoding='utf-8') as f:
            json.dump({'meta':{'date':'2026-09-05','data':'tencent_qfq_repaired','period':'2024-01-01~2025-05-14',
                       'n_stocks':len(engine.data),'n_trading_days':len(engine.trading_days)},
                       'results':results}, f, ensure_ascii=False, indent=1)

# ── 排序 & 输出 ──
results.sort(key=lambda r: r['sharpe'], reverse=True)
elapsed = (time.time()-t0)/60
print()
print("="*70)
print(f"  Top 10 (总耗时 {elapsed:.0f} 分钟)")
print("="*70)
print(f"{'排名':<4} {'夏普':>7} {'收益':>8} {'交易':>5}  {'激活指标'}")
print("-"*70)
for i,r in enumerate(results[:10],1):
    print(f"{i:<4} {r['sharpe']:>+7.2f} {r['return']:>+7.1%} {r['trades']:>5}  {', '.join(r['active'])}")
print()
print("最优组合:")
best = results[0]
for k,v in features.items():
    print(f"  {k}: {'ON' if best['mask'][k] else 'OFF'} — {v}")
print(f"  Sharpe:{best['sharpe']:+.2f} 收益:{best['return']:+.1%} 交易:{best['trades']} 回撤:{best['max_drawdown']:.1%}")
with open(OUT_JSON,'w',encoding='utf-8') as f:
    json.dump({'meta':{'date':'2026-09-05','data':'tencent_qfq_repaired','period':'2024-01-01~2025-05-14',
               'n_stocks':len(engine.data),'n_trading_days':len(engine.trading_days)},
               'results':results}, f, ensure_ascii=False, indent=1)
print(f"\n结果已落盘: {OUT_JSON}")
