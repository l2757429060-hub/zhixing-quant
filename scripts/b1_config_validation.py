"""Reproducible B1 configured-baseline comparison; never changes live parameters.

Previously examined windows are diagnostic, not fresh out-of-sample evidence.
Run from the repository root with the project virtual environment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from backtest.engine import BacktestEngine
from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager


def sample_codes(codes, seed=42, per_board=25):
    rng = random.Random(seed)
    return [code for prefix in ('00', '30', '60', '68')
            for code in rng.sample(sorted(c for c in codes if c.startswith(prefix)),
                                   min(per_board, sum(c.startswith(prefix) for c in codes)))]


def frame_digest(frame):
    return hashlib.sha256(frame.to_csv(index=False, float_format='%.17g').encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--per-board', type=int, default=25)
    args = parser.parse_args()
    if args.per_board < 1:
        parser.error('--per-board must be positive')
    output = Path(args.output)
    if output.exists():
        parser.error('output already exists; choose a new filename')
    config_path = ROOT / 'config/strategy_params.yaml'
    config_bytes = config_path.read_bytes()
    params = yaml.safe_load(config_bytes)['BowlReboundStrategy']
    names = json.loads((ROOT / 'data/stock_names.json').read_text(encoding='utf-8'))
    samples = sample_codes(names, per_board=args.per_board)
    variants = {
        'configured_baseline': (True, -.05, .15, 20),
        'configured_exit_off': (False, -.05, .15, 20),
        'previous_exit_candidate': (False, -.04, .15, 10),
    }
    report = {
        'config_sha256': hashlib.sha256(config_bytes).hexdigest(),
        'effective_params': BowlReboundStrategy(params).params,
        'seed': 42, 'requested_codes': samples,
        'limitations': ['Previously examined dates: diagnostic comparison, not fresh OOS.',
                         'Current-name universe has survivorship bias; no historical cap filter guarantee.',
                         'Four-board sample excludes Beijing; results do not represent the entire market.'],
        'variants': variants, 'windows': {},
    }
    for label, start, end in [('W1', '2024-01-01', '2024-10-31'),
                              ('W2', '2024-11-01', '2025-05-14'),
                              ('W3', '2025-05-15', '2026-09-04')]:
        strategy = BowlReboundStrategy(params)
        engine = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=.1)
        engine.load_data(CSVManager(str(ROOT / 'data')), samples, '2022-01-01', end,
                         [strategy], evaluation_start=start)
        window = {'start': start, 'end': end,
                  'loaded_codes': sorted(engine.data),
                  'rejections': engine._data_rejections,
                  'data_hashes': {c: frame_digest(df) for c, df in engine.data.items()},
                  'results': {}}
        engine.precompute_indicators([strategy])
        for name, (dynamic, stop, profit, hold) in variants.items():
            engine.dynamic_exit_enabled = dynamic
            engine.stop_loss, engine.take_profit, engine.hold_days = stop, profit, hold
            engine.reset_run_state()
            engine.run([strategy])
            if not engine.nav_trade_dates:
                raise RuntimeError(f'{label}: no evaluation dates')
            summary = engine.summary()
            window['results'][name] = summary
            window['actual_start'] = str(engine.nav_trade_dates[0])
            window['actual_end'] = str(engine.nav_trade_dates[-1])
            print(label, name, json.dumps(summary, ensure_ascii=True, default=str), flush=True)
        report['windows'][label] = window
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
    print(f'Saved: {output}', flush=True)


if __name__ == '__main__':
    main()
