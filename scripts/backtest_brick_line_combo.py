#!/usr/bin/env python
"""Research backtest for BrickChart near the Zhixing bull/bear line.

No AMV input is used. Compares BrickChart alone and combinations with B1/B2.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtest.engine import BacktestEngine
from strategy.brick_chart import BrickChartStrategy
from strategy.bowl_rebound import BowlReboundStrategy
from strategy.single_needle import SingleNeedleStrategy
from utils.csv_manager import CSVManager
from scripts.robust_amv_gate_bowl import perf_from_nav


def sample_codes(max_stocks):
    names = json.load(open('data/stock_names.json', encoding='utf-8'))
    rng = random.Random(42)
    groups = {}
    for code in sorted(names):
        groups.setdefault(code[:2], []).append(code)
    per = max(1, max_stocks // 4)
    codes = []
    for prefix in ('00', '30', '60', '68'):
        values = groups.get(prefix, [])
        codes.extend(rng.sample(values, min(per, len(values))))
    return codes[:max_stocks]


def variant(name, brick_pct):
    brick = BrickChartStrategy({'bullbear_entry_pct': brick_pct})
    if name == 'brick':
        return [brick]
    if name == 'brick_b1':
        return [brick, BowlReboundStrategy()]
    if name == 'brick_b2':
        return [brick, SingleNeedleStrategy()]
    return [brick, BowlReboundStrategy(), SingleNeedleStrategy()]


def run_one(data_engine, name, strategies, start):
    engine = BacktestEngine(
        initial_cash=1_000_000, max_positions=10, position_size=0.10,
        hold_days=3, take_profit=0.08, stop_loss=-0.03,
        commission=0.0003, slippage=0.002,
    )
    engine.data = data_engine.data
    engine.indicators = data_engine.indicators
    engine.daily_idx = data_engine.daily_idx
    engine.trading_days = list(data_engine.trading_days)
    engine.evaluation_start = pd.Timestamp(start)
    engine.run(strategies)
    dates = [pd.Timestamp(row['date']) for row in engine.daily_nav]
    navs = [row['nav'] for row in engine.daily_nav]
    perf = perf_from_nav(dates, navs, split_date='2025-01-02')
    reasons = {}
    by_strategy = {}
    for trade in engine.closed_trades:
        reason = getattr(trade, 'exit_reason', None) or 'other'
        reasons[reason] = reasons.get(reason, 0) + 1
        by_strategy[trade.strategy] = by_strategy.get(trade.strategy, 0) + 1
    return {'name': name, 'trades': len(engine.closed_trades),
            'trades_by_strategy': by_strategy, 'exit_reasons': reasons,
            'performance': perf}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-stocks', type=int, default=100)
    parser.add_argument('--start', default='2021-01-01')
    parser.add_argument('--end', default='2026-09-04')
    parser.add_argument('--line-pct', type=float, default=3.0)
    parser.add_argument('--output', default='reports/compass_amv_extracted_20260905/brick_line_combo_result.json')
    args = parser.parse_args()
    t0 = time.time()
    codes = sample_codes(args.max_stocks)
    all_strategies = variant('all', args.line_pct)
    data_engine = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
    data_engine.load_data(CSVManager('data'), codes, '2019-01-02', args.end,
                          all_strategies, evaluation_start=args.start)
    data_engine.precompute_indicators(all_strategies)
    results = {}
    for name in ('brick', 'brick_b1', 'brick_b2', 'brick_b1_b2'):
        strategies = variant(name, args.line_pct)
        results[name] = run_one(data_engine, name, strategies, args.start)
        p = results[name]['performance']
        print(f"{name}: trades={results[name]['trades']} CAGR={p['cagr_pct']}% "
              f"MDD={p['max_drawdown_pct']}% Sharpe={p['sharpe']}", flush=True)
    output = {
        'experiment': 'brick_chart_zhixing_bullbear_line_combinations',
        'universe': len(codes), 'seed': 42, 'window': [args.start, args.end],
        'line_entry_pct': args.line_pct,
        'execution': {'signal': 'completed close', 'fill': 'next executable open',
                      'hold_days': 3, 'take_profit': 0.08,
                      'stop_loss': -0.03, 'commission': 0.0003, 'slippage': 0.002},
        'uses_amv': False, 'results': results,
        'promotion_allowed': False, 'runtime_sec': round(time.time() - t0, 1),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'WROTE {args.output}', flush=True)


if __name__ == '__main__':
    main()
