#!/usr/bin/env python
"""B1 出场规则修复变体验证 — rim-aware 动态离场 vs 纯关闭（W1 对比）。

缺陷回顾：现行 dynamic_line_break = 开盘<短期线×0.98 即全卖，但 B1 入场
必然在碗内（短期线之下）→ 次日开盘几乎必触发 → 中位持仓1天。
手册 TDX 原意：跌破短期线=减仓信号，跌破多空线（碗底）=卖出信号。

rim-aware 语义（对齐手册）：
  - 开盘 < 多空线（碗底破位）→ 全卖
  - 前收曾在短期线上方（已冲上碗口）且开盘回落短期线×0.98 下方 → 全卖（跟踪止盈）
  - 开盘 > 短期线 且 前收 > 短期线 → 半仓飞（原有逻辑保留）
本脚本读取 b1_tune2 的 W1 最优出场参数，在相同参数下对比三种出场：
  OFF / rim-aware / 现行ON（对照）。只跑 W1，不改生产代码。
"""
import sys, json, time, random
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import backtest.engine as be
from utils.execution_policy import exit_decision as _orig_exit

from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine

tune2 = json.load(open('reports/b1_tune2_20260905.json', encoding='utf-8'))
best = tune2['validate']['candidate_W1']
SL, TP, HD = best['stop_loss'], best['take_profit'], best['hold_days']
print(f"采用 tune2 W1 最优出场: sl={SL:+.3f} tp={TP:.2f} hold={HD}", flush=True)

def rim_aware_exit(strategy, entry_price, previous, open_price, held_days,
                   hold_days=20, take_profit=.15, stop_loss=-.05,
                   dynamic=True, b1_confirmed=False):
    if not previous or not positive(open_price):
        return None, False
    previous = {k: (float('nan') if v is None else v) for k, v in previous.items()}
    half = False
    if dynamic and strategy in ('BowlReboundStrategy', 'B1OptimizedStrategy', 'test'):
        short, bull = previous.get('short_term_trend'), previous.get('bull_bear_line')
        prev_close = previous.get('close', float('nan'))
        if pd.notna(short) and pd.notna(bull) and short > 0 and bull > 0:
            if open_price < bull:                       # 碗底破位 → 全卖
                return 'rim_floor_break', False
            if pd.notna(prev_close) and prev_close > short and open_price < short * .98:
                return 'rim_trail_break', False         # 冲上碗口后回落 → 全卖
            half = (open_price > entry_price and open_price > short and prev_close > short)
    if previous['close'] >= entry_price * (1 + take_profit) or open_price >= entry_price * (1 + take_profit):
        return 'take_profit', False
    if previous['close'] <= entry_price * (1 + stop_loss) or open_price <= entry_price * (1 + stop_loss):
        return 'stop_loss', False
    if held_days >= hold_days:
        return 'hold_expire', False
    return None, half

def positive(v):
    try:
        return float(v) > 0 and float(v) == float(v)
    except (TypeError, ValueError):
        return False

WARMUP_START = '2023-06-01'
W1 = ('2024-01-01', '2024-10-31')
names = json.load(open('data/stock_names.json', 'r', encoding='utf-8'))
codes = sorted(names.keys())
rng = random.Random(42)
by_prefix = {}
for c in codes:
    p = c[:2]; by_prefix.setdefault(p, []).append(c)
samples = []
for p in ['00','30','60','68']:
    if p in by_prefix: samples.extend(rng.sample(by_prefix[p], min(25, len(by_prefix[p]))))

eng = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
eng.load_data(CSVManager('data'), samples, WARMUP_START, W1[1],
              [BowlReboundStrategy()], evaluation_start=W1[0])
eng.precompute_indicators([BowlReboundStrategy()])
base_strategy = BowlReboundStrategy()
print(f"引擎就绪: {len(eng.trading_days)} 交易日", flush=True)

def run(mode):
    if mode == 'rim':
        be.exit_decision = rim_aware_exit
        eng.dynamic_exit_enabled = True
    else:
        be.exit_decision = _orig_exit
        eng.dynamic_exit_enabled = (mode == 'on')
    eng.stop_loss, eng.take_profit, eng.hold_days = SL, TP, HD
    eng.reset_run_state()
    eng.run([base_strategy])
    sm = eng.summary()
    tr = eng.closed_trades
    wins = [t for t in tr if t.pnl_pct > 0]
    hold = [(t.exit_date - t.entry_date).days for t in tr if t.exit_date]
    from collections import Counter
    reasons = Counter(t.exit_reason for t in tr).most_common(4)
    out = {'sharpe': round(sm.get('sharpe_ratio', 0) or 0, 3),
           'return': round(float(str(sm.get('total_return', '0%')).rstrip('%')) / 100, 4),
           'trades': sm.get('total_trades', 0),
           'maxdd': round(float(str(sm.get('max_drawdown', '0%')).rstrip('%')) / 100, 4),
           'win_rate': round(len(wins) / len(tr), 3) if tr else 0.0,
           'median_hold': int(statistics.median(hold)) if hold else 0,
           'reasons': {str(k): v for k, v in reasons}}
    print(f"{mode:>4}: Sharpe={out['sharpe']:+.2f} ret={out['return']:+.1%} "
          f"trades={out['trades']} dd={out['maxdd']:.1%} win={out['win_rate']:.0%} "
          f"持仓中位={out['median_hold']}天 {out['reasons']}", flush=True)
    return out

import statistics
print('\n── W1 三种出场对比（同一入场/出场参数）──', flush=True)
res = {'sl': SL, 'tp': TP, 'hold': HD,
       'off': run('off'), 'rim': run('rim'), 'on_baseline': run('on')}
with open('reports/b1_exit_variant_20260905.json', 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print('\n已落盘: reports/b1_exit_variant_20260905.json', flush=True)
