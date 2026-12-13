#!/usr/bin/env python
"""Experiment: ultra-short BrickChart entries only during original-0AMV bear regimes.

This is research-only. It does not alter the live selector or production defaults.
Signals use yesterday's completed bar and execute at the next executable open.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest.engine import BacktestEngine, sell_date_allowed
from strategy.brick_chart import BrickChartStrategy
from utils.csv_manager import CSVManager
from robust_amv_gate_bowl import build_gate_state, load_amv_map, perf_from_nav


class BearBrickEngine(BacktestEngine):
    """Allow BrickChart entries only while the AMV gate is OFF (bear regime)."""

    def __init__(self, *args, gate_map=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate_map = gate_map or {}
        self.gate_dates = sorted(self.gate_map)

    def _gate_on(self, today):
        day = pd.Timestamp(today).date()
        known = [d for d in self.gate_dates if d < day]
        return self.gate_map[known[-1]] if known else 1

    def _on_bar(self, idx, today, strategies):
        # Bear-only experiment: no new orders in AMV multi-head regime.
        if self._gate_on(today):
            return
        super()._on_bar(idx, today, strategies)

    def _before_trading(self, today, strategies=None):
        super()._before_trading(today, strategies)
        # Close experimental bear positions when the market returns to bull.
        if self._gate_on(today):
            for pos in list(self.positions):
                if not sell_date_allowed(pos.entry_date, today):
                    continue
                row = self._get_row(pos.code, today)
                if row:
                    self._close_position(
                        pos, today, row.get('open', row.get('close', 0)),
                        'amv_bear_regime_end',
                    )


def sample_codes(max_stocks: int) -> list[str]:
    names = json.load(open('data/stock_names.json', encoding='utf-8'))
    rng = random.Random(42)
    by_prefix = {}
    for code in sorted(names):
        by_prefix.setdefault(code[:2], []).append(code)
    per_prefix = max(1, max_stocks // 4)
    selected = []
    for prefix in ('00', '30', '60', '68'):
        selected.extend(rng.sample(by_prefix.get(prefix, []),
                                   min(per_prefix, len(by_prefix.get(prefix, [])))))
    return selected[:max_stocks]


def run_variant(data_engine, strategy, gate, hold_days, start, end):
    engine = BearBrickEngine(
        gate_map=gate, initial_cash=1_000_000, max_positions=10,
        position_size=0.10, hold_days=hold_days, take_profit=0.08,
        stop_loss=-0.03, slippage=0.002, commission=0.0003,
    )
    engine.data = data_engine.data
    engine.indicators = data_engine.indicators
    engine.daily_idx = data_engine.daily_idx
    engine.trading_days = list(data_engine.trading_days)
    engine.evaluation_start = pd.Timestamp(start)
    engine.run([strategy])
    dates = [pd.Timestamp(row['date']) for row in engine.daily_nav]
    navs = [row['nav'] for row in engine.daily_nav]
    perf = perf_from_nav(dates, navs, split_date='2025-01-02')
    reasons = {}
    for trade in engine.closed_trades:
        reason = getattr(trade, 'exit_reason', None) or 'other'
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        'hold_days': hold_days,
        'trades': len(engine.closed_trades),
        'exit_reasons': reasons,
        'performance': perf,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-stocks', type=int, default=100)
    parser.add_argument('--start', default='2021-01-01')
    parser.add_argument('--end', default='2026-09-04')
    parser.add_argument('--output', default='reports/compass_amv_extracted_20260905/bear_brick_result.json')
    args = parser.parse_args()
    t0 = time.time()
    amv = load_amv_map()
    dates = sorted(amv)
    gate = build_gate_state(dates, [amv[d] for d in dates], 0.04, 0.023)
    codes = sample_codes(args.max_stocks)
    strategy = BrickChartStrategy()
    data_engine = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
    data_engine.load_data(CSVManager('data'), codes, '2019-01-02', args.end,
                          [strategy], evaluation_start=args.start)
    data_engine.precompute_indicators([strategy])
    results = {}
    for hold_days in (1, 3, 5):
        results[str(hold_days)] = run_variant(
            data_engine, strategy, gate, hold_days, args.start, args.end)
        print(f'hold={hold_days}: {results[str(hold_days)]}', flush=True)
    output = {
        'experiment': 'amv_bear_only_brick_chart_ultrashort',
        'universe': len(codes), 'seed': 42,
        'window': [args.start, args.end],
        'gate': {'entry_pct': 0.04, 'exit_pct': 0.023,
                 'entries_allowed_when': 'AMV gate OFF / bear regime'},
        'execution': {'signal': 'completed close', 'fill': 'next executable open',
                      'commission': 0.0003, 'slippage': 0.002,
                      'take_profit': 0.08, 'stop_loss': -0.03},
        'results': results, 'runtime_sec': round(time.time() - t0, 1),
        'promotion_allowed': False,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'WROTE {args.output}', flush=True)


if __name__ == '__main__':
    main()
