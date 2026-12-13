#!/usr/bin/env python
"""B1 调优第2轮 — 修复W3 + W1 加密网格找平台区 + 一次性双窗样本外验证。

与 b1_tune.py 差异：
  1) W3 引擎 end_date 用 2026-12-31（上轮 None 导致 0 交易日）；
  2) Stage A2 只在 W1 上加密 sl×hold×tp 网格（上轮最优 sl=-0.03/hold=10 是角点，
     需确认邻域是否成平台，防过拟合）；
  3) W2/W3 只在最终选定后各跑一次（不做网格选择，避免数据窥探）。
"""
import sys, json, time, random
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine

OUT_JSON = 'reports/b1_tune2_20260905.json'
WARMUP_START = '2023-06-01'
W1 = ('2024-01-01', '2024-10-31')
W2 = ('2024-11-01', '2025-05-14')
W3 = ('2025-05-15', '2026-12-31')  # 远期样本外（数据到 2026-09-04，到头即止）

names = json.load(open('data/stock_names.json', 'r', encoding='utf-8'))
codes = sorted(names.keys())
rng = random.Random(42)
by_prefix = {}
for c in codes:
    p = c[:2]; by_prefix.setdefault(p, []).append(c)
samples = []
for p in ['00','30','60','68']:
    if p in by_prefix: samples.extend(rng.sample(by_prefix[p], min(25, len(by_prefix[p]))))

def make_engine(eval_start, end_date):
    eng = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
    eng.load_data(CSVManager('data'), samples, WARMUP_START, end_date,
                  [BowlReboundStrategy()], evaluation_start=eval_start)
    eng.precompute_indicators([BowlReboundStrategy()])
    return eng

t0 = time.time()
E1 = make_engine(W1[0], W1[1])
E2 = make_engine(W2[0], W2[1])
E3 = make_engine(W3[0], W3[1])
base_strategy = BowlReboundStrategy()
print(f'引擎就绪 {time.time()-t0:.0f}s: W1={len(E1.trading_days)} W2={len(E2.trading_days)} W3={len(E3.trading_days)} 交易日', flush=True)

def run_config(eng, stop_loss=-0.05, take_profit=0.15, hold_days=20,
               dynamic=True, strat=None):
    eng.stop_loss = stop_loss; eng.take_profit = take_profit
    eng.hold_days = hold_days; eng.dynamic_exit_enabled = dynamic
    eng.reset_run_state()
    eng.run([strat or base_strategy])
    sm = eng.summary()
    tr = eng.closed_trades
    wins = [t for t in tr if t.pnl_pct > 0]
    return {'sharpe': round(sm.get('sharpe_ratio', 0) or 0, 3),
            'return': round(float(str(sm.get('total_return', '0%')).rstrip('%')) / 100, 4),
            'trades': sm.get('total_trades', 0),
            'maxdd': round(float(str(sm.get('max_drawdown', '0%')).rstrip('%')) / 100, 4),
            'win_rate': round(len(wins) / len(tr), 3) if tr else 0.0}

results = {'meta': {'date': '2026-09-05', 'warmup': WARMUP_START,
                    'windows': {'W1': W1, 'W2': W2, 'W3': W3}},
           'stage_a2': [], 'validate': {}}

def dump():
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

# ── Stage A2: W1 加密网格（sl × hold × tp，dynamic 全 OFF）──
print('\n===== Stage A2: W1 加密网格 =====', flush=True)
grid = [(sl, hd, tp) for sl in (-0.02, -0.03, -0.04)
                   for hd in (5, 7, 10, 14)
                   for tp in (0.12, 0.15, 0.30)]
best = None
for i, (sl, hd, tp) in enumerate(grid, 1):
    r = run_config(E1, stop_loss=sl, take_profit=tp, hold_days=hd, dynamic=False)
    r.update({'stop_loss': sl, 'take_profit': tp, 'hold_days': hd})
    results['stage_a2'].append(r)
    mark = ''
    if r['trades'] >= 15:
        if best is None or (r['sharpe'], -abs(r['sharpe'])) > (best['sharpe'], 0):
            best, mark = r, ' *'
    print(f"[A{i:02d}/{len(grid)}] sl={sl:+.3f} hold={hd:>2} tp={tp:.2f} → "
          f"Sharpe={r['sharpe']:+.2f} ret={r['return']:+.1%} trades={r['trades']:>3} "
          f"dd={r['maxdd']:.1%} win={r['win_rate']:.0%}{mark}", flush=True)
    if i % 6 == 0: dump()
dump()

print(f"\nW1 最优: sl={best['stop_loss']:+.3f} hold={best['hold_days']} "
      f"tp={best['take_profit']:.2f} Sharpe={best['sharpe']:+.2f} ({best['trades']}笔)", flush=True)

# 平台区检查：与最优同 sl 邻域(hold±2)的结果
neighbors = [r for r in results['stage_a2']
             if r['stop_loss'] == best['stop_loss'] and r != best]
plat = sum(1 for r in neighbors if r['sharpe'] > 0)
print(f"同止损邻域 Sharpe>0 的邻居: {plat}/{len(neighbors)}", flush=True)

# ── 一次性双窗样本外验证 ──
print('\n===== 样本外验证（一次性）=====', flush=True)
c2 = run_config(E2, stop_loss=best['stop_loss'], take_profit=best['take_profit'],
                hold_days=best['hold_days'], dynamic=False)
c3 = run_config(E3, stop_loss=best['stop_loss'], take_profit=best['take_profit'],
                hold_days=best['hold_days'], dynamic=False)
print(f"W2(近期OOS): Sharpe={c2['sharpe']:+.2f} ret={c2['return']:+.1%} "
      f"trades={c2['trades']} dd={c2['maxdd']:.1%} win={c2['win_rate']:.0%}", flush=True)
print(f"W3(远期OOS): Sharpe={c3['sharpe']:+.2f} ret={c3['return']:+.1%} "
      f"trades={c3['trades']} dd={c3['maxdd']:.1%} win={c3['win_rate']:.0%}", flush=True)
# 基线对照（现行默认）在 W2/W3
b2 = run_config(E2, dynamic=True)
b3 = run_config(E3, dynamic=True)
print(f"基线对照     W2: Sharpe={b2['sharpe']:+.2f} | W3: Sharpe={b3['sharpe']:+.2f}", flush=True)
results['validate'] = {'candidate_W1': best,
                       'candidate_W2': c2, 'candidate_W3': c3,
                       'baseline_W2': b2, 'baseline_W3': b3,
                       'plateau_neighbors_positive': plat,
                       'plateau_neighbors_total': len(neighbors)}
dump()
print('\n结果已落盘: ' + OUT_JSON, flush=True)
