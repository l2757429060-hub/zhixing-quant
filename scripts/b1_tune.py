#!/usr/bin/env python
"""B1 参数调优 — 三窗口 walk-forward（2026-09-05 第9轮）。

背景：b1_diagnose 证实现行代码基线为 Sharpe -2.99 / 胜率 23% / 中位持仓 1 天，
亏损集中于 dynamic_line_break（出场规则要求开盘>=碗口×0.98，而入场必然在碗内，
次日开盘几乎必触发 → 平均持仓1天被踢出）。本脚本：
  Stage A: dynamic_exit OFF × stop_loss × take_profit × hold_days 网格（W1 训练窗）
  Stage B: 最优出场下的入场参数（N/M）小网格
  Stage C: 入选配置在 W2（近期样本外）与 W3（远期样本外，调优全程未接触）验证
口径：seed42 / 92只 / qfq修复后数据；指标从 2023-06-01 预热（消除 MA114 NaN 死区）；
每轮回测前 engine.reset_run_state()；结果增量落盘 JSON。
"""
import sys, json, time, random, itertools, statistics
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine

OUT_JSON = 'reports/b1_tune_20260905.json'
WARMUP_START = '2023-06-01'
W1 = ('2024-01-01', '2024-10-31')   # 训练窗（eval 起，数据到 end）
W2 = ('2024-11-01', '2025-05-14')   # 近期样本外
W3 = ('2025-05-15', None)           # 远期样本外（end=数据末尾）

names = json.load(open('data/stock_names.json', 'r', encoding='utf-8'))
codes = sorted(names.keys())
rng = random.Random(42)
by_prefix = {}
for c in codes:
    p = c[:2]; by_prefix.setdefault(p, []).append(c)
samples = []
for p in ['00','30','60','68']:
    if p in by_prefix: samples.extend(rng.sample(by_prefix[p], min(25, len(by_prefix[p]))))

def make_engine(eval_start, end_date, strategy):
    eng = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
    eng.load_data(CSVManager('data'), samples, WARMUP_START, end_date, [strategy],
                  evaluation_start=eval_start)
    eng.precompute_indicators([strategy])
    return eng

t0 = time.time()
print('构建 W1/W2/W3 引擎（预热自 2023-06-01）...', flush=True)
base_strategy = BowlReboundStrategy()
E1 = make_engine(W1[0], W1[1], base_strategy)
E2 = make_engine(W2[0], W2[1], base_strategy)
E3 = make_engine(W3[0], None, base_strategy)
print(f'引擎就绪 {time.time()-t0:.0f}s: W1={len(E1.trading_days)}天 W2={len(E2.trading_days)}天 W3={len(E3.trading_days)}天', flush=True)

def run_config(eng, stop_loss=-0.05, take_profit=0.15, hold_days=20,
               dynamic=True, strat=None):
    """在指定引擎上按给定出场参数跑一轮；入场参数变更由调用方重建指标。"""
    eng.stop_loss = stop_loss
    eng.take_profit = take_profit
    eng.hold_days = hold_days
    eng.dynamic_exit_enabled = dynamic
    eng.reset_run_state()
    eng.run([strat or base_strategy])
    sm = eng.summary()
    tr = eng.closed_trades
    wins = [t for t in tr if t.pnl_pct > 0]
    return {
        'sharpe': round(sm.get('sharpe_ratio', 0) or 0, 3),
        'return': round(float(str(sm.get('total_return', '0%')).rstrip('%')) / 100, 4),
        'trades': sm.get('total_trades', 0),
        'maxdd': round(float(str(sm.get('max_drawdown', '0%')).rstrip('%')) / 100, 4),
        'win_rate': round(len(wins) / len(tr), 3) if tr else 0.0,
    }

results = {'meta': {'date': '2026-09-05', 'warmup': WARMUP_START,
                    'windows': {'W1': W1, 'W2': W2, 'W3': W3 + ('data_end',)},
                    'note': 'W3为远期样本外，调优过程不接触'},
           'stage_a': [], 'stage_b': [], 'stage_c': []}

def dump():
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

# ── Stage A: 出场参数网格（W1）──
print('\n===== Stage A: W1 出场参数网格 =====', flush=True)
grid = []
for dyn in (True, False):
    for sl in (-0.05, -0.03, -0.08):
        for tp in (0.15, 0.10, 0.25):
            for hd in (20, 10, 40):
                if dyn and not (sl == -0.05 and tp == 0.15 and hd == 20):
                    continue  # dynamic=True 只跑基线
                grid.append((dyn, sl, tp, hd))
for i, (dyn, sl, tp, hd) in enumerate(grid, 1):
    r = run_config(E1, stop_loss=sl, take_profit=tp, hold_days=hd, dynamic=dyn)
    tag = 'dynamic=ON(基线)' if dyn else 'dynamic=OFF'
    results['stage_a'].append({'dyn': dyn, 'stop_loss': sl, 'take_profit': tp,
                               'hold_days': hd, **r})
    print(f"[A{i:02d}/{len(grid)}] {tag} sl={sl:+.2f} tp={tp:.2f} hold={hd} "
          f"→ Sharpe={r['sharpe']:+.2f} ret={r['return']:+.1%} trades={r['trades']} "
          f"dd={r['maxdd']:.1%} win={r['win_rate']:.0%}", flush=True)
    dump()

stage_a_ok = [r for r in results['stage_a'] if not r['dyn'] and r['trades'] >= 15]
stage_a_ok.sort(key=lambda r: r['sharpe'], reverse=True)
if not stage_a_ok:
    print('Stage A 无交易数>=15 的配置，终止', flush=True); dump(); sys.exit(0)
best_a = stage_a_ok[0]
print(f"\nStage A 最优: dynamic=OFF sl={best_a['stop_loss']:+.2f} "
      f"tp={best_a['take_profit']:.2f} hold={best_a['hold_days']} "
      f"Sharpe={best_a['sharpe']:+.2f}", flush=True)

# ── Stage B: 入场参数小网格（W1，最优出场下）──
print('\n===== Stage B: W1 入场参数网格 =====', flush=True)
ba = {'stop_loss': best_a['stop_loss'], 'take_profit': best_a['take_profit'],
      'hold_days': best_a['hold_days']}
b_grid = []
for N in (2, 1.5, 3.0):
    for M in (30, 15):
        b_grid.append((N, M))
for i, (N, M) in enumerate(b_grid, 1):
    s = BowlReboundStrategy({'N': N, 'M': M})
    E1.precompute_indicators([s])
    r = run_config(E1, dynamic=False, strat=s, **ba)
    results['stage_b'].append({'N': N, 'M': M, **ba, **r})
    print(f"[B{i:02d}/{len(b_grid)}] N={N} M={M} → Sharpe={r['sharpe']:+.2f} "
          f"ret={r['return']:+.1%} trades={r['trades']} win={r['win_rate']:.0%}", flush=True)
    dump()

b_ok = [r for r in results['stage_b'] if r['trades'] >= 15]
b_ok.sort(key=lambda r: r['sharpe'], reverse=True)
# 恢复 W1 引擎默认指标（后续对比用默认入场参数）
E1.precompute_indicators([base_strategy])
cand_b = b_ok[0] if b_ok else None
if cand_b and cand_b['sharpe'] > best_a['sharpe'] + 0.05:
    print(f"Stage B 改进: N={cand_b['N']} M={cand_b['M']} Sharpe={cand_b['sharpe']:+.2f}", flush=True)
    entry_over = {'N': cand_b['N'], 'M': cand_b['M']}
else:
    entry_over = None
    print('Stage B 无实质改进，入场参数维持默认', flush=True)

# ── Stage C: 样本外验证（W2 近期 / W3 远期）──
print('\n===== Stage C: 样本外验证 =====', flush=True)
def oos(eng, label, entry_over):
    if entry_over:
        s = BowlReboundStrategy({'N': entry_over['N'], 'M': entry_over['M']})
        eng.precompute_indicators([s])
    else:
        s = base_strategy
    r = run_config(eng, dynamic=False, strat=s, **ba)
    print(f"  {label}: Sharpe={r['sharpe']:+.2f} ret={r['return']:+.1%} "
          f"trades={r['trades']} dd={r['maxdd']:.1%} win={r['win_rate']:.0%}", flush=True)
    return r

base_exits = {'stop_loss': -0.05, 'take_profit': 0.15, 'hold_days': 20}
# 基线（现行默认，dynamic=ON）在三个窗的表现
rb1 = run_config(E1, dynamic=True, **base_exits)
rb2 = run_config(E2, dynamic=True, **base_exits)
rb3 = run_config(E3, dynamic=True, **base_exits)
print(f"基线(dynamic=ON)  W1:{rb1['sharpe']:+.2f} W2:{rb2['sharpe']:+.2f} W3:{rb3['sharpe']:+.2f}", flush=True)
# 入选配置在三个窗
c1 = run_config(E1, dynamic=False, strat=(BowlReboundStrategy(entry_over) if entry_over else base_strategy), **ba)
c2 = oos(E2, 'W2(近期OOS)', entry_over)
c3 = oos(E3, 'W3(远期OOS)', entry_over)
results['stage_c'] = {
    'baseline_dyn_on': {'W1': rb1, 'W2': rb2, 'W3': rb3},
    'candidate': {'exits': ba, 'entry': entry_over, 'W1': c1, 'W2': c2, 'W3': c3},
}
dump()
print('\n结果已落盘: ' + OUT_JSON, flush=True)
