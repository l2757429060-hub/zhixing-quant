#!/usr/bin/env python
"""B1 63 组合全量搜索 — 引擎复用"""
import sys, json, time, random, itertools
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

from strategy.walkforward import STRATEGY_FEATURES
from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine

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
print(f'引擎就绪: {len(engine.data)} 只股票, {len(engine.trading_days)} 交易日')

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
        # 从基准副本重建策略指标
        for code in list(engine.data.keys()):
            if code in base_indicators:
                engine.indicators[code] = s.calculate_indicators(base_indicators[code].copy())

        # 重置引擎状态（须含 risk_frozen：2026-09-05 修复前未复位熔断，
        # 首个触发 3% 日亏的组合会把其后 62 个组合冻结为 0 交易）
        engine.reset_run_state()

        engine.run([s])
        sm = engine.summary()
        sharpe = sm.get('sharpe_ratio',0) or 0
        ret = float(str(sm.get('total_return','0%')).rstrip('%'))/100
        trades = sm.get('total_trades',0)
    except Exception as e:
        sharpe = -999
        ret = 0
        trades = 0
        print(f"  ⚠ 组合[{idx}]异常: {e}")

    active = [f for f,v in mask.items() if v]
    results.append({'sharpe':sharpe,'return':ret,'trades':trades,'mask':mask,'active':active})
    elapsed = (time.time()-t0)/60
    eta = elapsed/(idx)*(63-idx) if idx else 0
    print(f"[{idx:02d}/63] 激活={len(active)} | SHARPE={sharpe:+.2f} | "
          f"收益={ret:+.1%} | 交易={trades} | {elapsed:.0f}min ETA{eta:.0f}min", flush=True)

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
print(f"  Sharpe:{best['sharpe']:+.2f} 收益:{best['return']:+.1%} 交易:{best['trades']}")
