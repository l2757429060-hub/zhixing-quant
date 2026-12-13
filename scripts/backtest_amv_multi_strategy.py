#!/usr/bin/env python
"""Expanded original-0AMV timing comparison across the project's strategies."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backtest.amv_engine import OriginalAmvEngine
from strategy.bowl_rebound import BowlReboundStrategy
from strategy.brick_chart import BrickChartStrategy
from strategy.single_needle import SingleNeedleStrategy
from strategy.lowvol_dividend import LowVolDividendStrategy
from utils.amv_timing import OriginalAmvTiming, current_timing
from utils.csv_manager import CSVManager


def sample_codes(per_prefix: int, eligible_codes: set[str] | None = None):
    names = json.load(open(ROOT / 'data' / 'stock_names.json', encoding='utf-8'))
    groups = {}
    for code in sorted(names):
        if eligible_codes is not None and code not in eligible_codes:
            continue
        groups.setdefault(code[:2], []).append(code)
    rng = random.Random(42)
    out = []
    for prefix in ('00', '30', '60', '68'):
        values = groups.get(prefix, [])
        out.extend(rng.sample(values, min(per_prefix, len(values))))
    return out


def make_strategies():
    return {
        'B1': BowlReboundStrategy(),
        'BrickChart': BrickChartStrategy(),
        'B2': SingleNeedleStrategy(),
        'LowVolDividend': LowVolDividendStrategy(),
    }


def run_arm(data_engine, strategies, selected, timing, start):
    engine = OriginalAmvEngine(
        initial_cash=1_000_000, commission=0.0003, slippage=0.002,
        hold_days=10, take_profit=0.15, stop_loss=-0.04,
        max_positions=10, position_size=0.10, amv_timing=timing,
    )
    engine.data = data_engine.data
    engine.indicators = data_engine.indicators
    engine.daily_idx = data_engine.daily_idx
    engine.trading_days = list(data_engine.trading_days)
    engine.evaluation_start = pd.Timestamp(start)
    engine.run(selected)
    summary = engine.summary()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-prefix', type=int, default=125)
    parser.add_argument('--start', default='2021-01-01')
    parser.add_argument('--end', default='2026-09-04')
    parser.add_argument('--names', default='B1,BrickChart,B2,LowVolDividend')
    parser.add_argument('--combo-only', action='store_true')
    parser.add_argument('--audit-report', default=None,
                        help='optional read-only research-universe audit JSON; only eligible_codes are sampled')
    parser.add_argument('--output', default='reports/original_amv_multi_strategy_20260905.json')
    args = parser.parse_args()
    t0 = time.time()
    live = current_timing()
    if live.get('status') != 'validated':
        raise ValueError(live)
    timing = OriginalAmvTiming.from_export(live['export_directory'])
    eligible_codes = None
    if args.audit_report:
        audit = json.loads((ROOT / args.audit_report).read_text(encoding='utf-8'))
        eligible_codes = set(audit.get('eligible_codes', []))
        if not eligible_codes:
            raise ValueError('audit report has no eligible_codes')
    codes = sample_codes(args.per_prefix, eligible_codes)
    available = make_strategies()
    selected_names = [x.strip() for x in args.names.split(',') if x.strip()]
    unknown = [x for x in selected_names if x not in available]
    if unknown:
        raise ValueError(f'unknown strategies: {unknown}')
    strategies = {name: available[name] for name in selected_names}
    all_strategies = list(strategies.values())
    data_engine = OriginalAmvEngine()
    # Historical audit recomputes indicators from CSV; do not use current archives.
    with patch('utils.shared_indicators.SharedIndicators.list_dates', return_value=[]):
        data_engine.load_data(CSVManager(str(ROOT / 'data')), codes, '2019-01-02', args.end,
                              all_strategies, evaluation_start=args.start)
    data_engine.precompute_indicators(all_strategies)
    results = {}
    if not args.combo_only:
        for name, strategy in strategies.items():
            results[name] = {}
            for arm, overlay in (('baseline', None), ('original_amv', timing)):
                results[name][arm] = run_arm(data_engine, all_strategies, [strategy], overlay, args.start)
                s = results[name][arm]
                print(f'{name}/{arm}: return={s["total_return"]} mdd={s["max_drawdown"]} '
                      f'sharpe={s["sharpe_ratio"]} trades={s["total_trades"]}', flush=True)
    combo = all_strategies
    results['AllStrategies'] = {}
    for arm, overlay in (('baseline', None), ('original_amv', timing)):
        results['AllStrategies'][arm] = run_arm(data_engine, all_strategies, combo, overlay, args.start)
        s = results['AllStrategies'][arm]
        print(f'AllStrategies/{arm}: return={s["total_return"]} mdd={s["max_drawdown"]} '
              f'sharpe={s["sharpe_ratio"]} trades={s["total_trades"]}', flush=True)
    report = {
        'rule': 'original Compass 0AMV: daily close/previous close >=1.04 opens, <0.977 closes; next open execution',
        'window': [args.start, args.end], 'seed': 42,
        'requested_codes': len(codes), 'loaded_codes': len(data_engine.data),
        'source': live['export_directory'], 'audit_report': args.audit_report,
        'results': results,
        'risk_breakers': 'unchanged and enabled in both arms',
        'indicator_source': 'CSV recomputed; archive reuse disabled',
        'promotion_allowed': False,
        'limitations': ['Current-universe sample, not point-in-time universe.',
                        'Previously examined history, not untouched holdout.',
                        'No parameter optimization or production promotion performed.'],
        'runtime_sec': round(time.time() - t0, 1),
    }
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(f'REPORT {out}', flush=True)


if __name__ == '__main__':
    main()
