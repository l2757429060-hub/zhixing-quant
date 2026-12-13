#!/usr/bin/env python
"""B1 基线诊断 — 亏损结构分析（2026-09-05 第9轮调优前置）。

与 rerun_b1_composer.py 完全同口径（seed42 / 92只 / 2024-01-01~2025-05-14），
单跑一次默认配置，输出：胜率/盈亏比/出场原因分布/持仓天数分布，
用于决定参数网格的搜索方向。
"""
import sys, json, time, random
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine

names = json.load(open('data/stock_names.json', 'r', encoding='utf-8'))
codes = sorted(names.keys())
rng = random.Random(42)
by_prefix = {}
for c in codes:
    p = c[:2]; by_prefix.setdefault(p, []).append(c)
samples = []
for p in ['00','30','60','68']:
    if p in by_prefix: samples.extend(rng.sample(by_prefix[p], min(25, len(by_prefix[p]))))

mgr = CSVManager('data')
strategy = BowlReboundStrategy()
engine = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
engine.load_data(mgr, samples, '2024-01-01', '2025-05-14', [strategy])
engine.precompute_indicators([strategy])
print(f'引擎就绪: {len(engine.data)} 只, {len(engine.trading_days)} 交易日', flush=True)

t0 = time.time()
engine.run([strategy])
el = time.time() - t0
sm = engine.summary()
print(f"\n单跑耗时 {el:.1f}s")
print(f"Sharpe={sm.get('sharpe_ratio',0):+.2f} 收益={sm.get('total_return')} "
      f"交易={sm.get('total_trades')} 回撤={sm.get('max_drawdown')} "
      f"胜率={sm.get('win_rate','-')}")

trades = engine.closed_trades
if not trades:
    print('无成交'); sys.exit(0)

import statistics
wins = [t for t in trades if t.pnl_pct > 0]
losses = [t for t in trades if t.pnl_pct <= 0]
hold = [(t.exit_date - t.entry_date).days for t in trades if t.exit_date]

print(f"\n── 亏损结构 ──")
print(f"胜 {len(wins)} 笔 平均+{statistics.mean([t.pnl_pct for t in wins]):+.2%}" if wins else "胜 0 笔")
print(f"亏 {len(losses)} 笔 平均{statistics.mean([t.pnl_pct for t in losses]):+.2%}" if losses else "亏 0 笔")
if wins and losses:
    aw = statistics.mean([t.pnl_pct for t in wins]); al = abs(statistics.mean([t.pnl_pct for t in losses]))
    print(f"盈亏比 {aw/al:.2f}")
if hold:
    print(f"持仓天数: 中位{statistics.median(hold):.0f} 最大{max(hold)} 最小{min(hold)}")

from collections import Counter
print("\n── 出场原因分布 ──")
for reason, n in Counter(t.exit_reason for t in trades).most_common():
    sub = [t.pnl_pct for t in trades if t.exit_reason == reason]
    print(f"  {reason:<24} {n:>3}笔  均值{sum(sub)/len(sub):+.2%}  合计{sum(sub):+.1%}")

print("\n── 最差5笔 ──")
for t in sorted(trades, key=lambda x: x.pnl_pct)[:5]:
    print(f"  {t.code} {t.entry_date.date()}→{t.exit_date.date()} {t.pnl_pct:+.2%} [{t.exit_reason}] {t.signal_reasons}")
print("\n── 最好5笔 ──")
for t in sorted(trades, key=lambda x: x.pnl_pct, reverse=True)[:5]:
    print(f"  {t.code} {t.entry_date.date()}→{t.exit_date.date()} {t.pnl_pct:+.2%} [{t.exit_reason}] {t.signal_reasons}")
