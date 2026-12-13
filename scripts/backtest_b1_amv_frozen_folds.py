#!/usr/bin/env python
"""Chronological robustness check for frozen B1 and original 0AMV rules.

This is a fixed-rule, chronological split, not a claim of untouched live OOS:
the current-universe data and the historical rule have already been examined.
It is deliberately research-only and never updates strategy parameters.
"""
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
from utils.amv_timing import OriginalAmvTiming, current_timing
from utils.csv_manager import CSVManager


DEFAULT_FOLDS = '2021-01-01:2022-12-30,2023-01-01:2024-12-31,2025-01-01:2026-09-04'


def parse_folds(value: str) -> list[tuple[str, str]]:
    folds = []
    for item in value.split(','):
        start, end = (part.strip() for part in item.split(':', 1))
        if pd.Timestamp(start) >= pd.Timestamp(end):
            raise ValueError(f'fold start must precede end: {item}')
        folds.append((start, end))
    if not folds:
        raise ValueError('at least one fold is required')
    return folds


def _latest_audit() -> str:
    folder = ROOT / 'reports' / 'data_quality'
    files = sorted(folder.glob('research_universe_audit*.json'))
    if not files:
        raise FileNotFoundError(f'找不到股票池审计文件：{folder}/research_universe_audit*.json')
    return str(files[-1].relative_to(ROOT))


def sample_by_prefix(codes: list[str], per_prefix: int, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    selected = []
    for prefix in ('00', '30', '60', '68'):
        pool = sorted(code for code in codes if code.startswith(prefix))
        selected.extend(rng.sample(pool, min(per_prefix, len(pool))))
    return selected


def run_arm(source: OriginalAmvEngine, strategy, timing, start: str, end: str,
            circuit_breaker: bool = True) -> dict:
    engine = OriginalAmvEngine(
        initial_cash=1_000_000, commission=0.0003, slippage=0.002,
        hold_days=10, take_profit=0.15, stop_loss=-0.04,
        max_positions=10, position_size=0.10, amv_timing=timing,
    )
    if not circuit_breaker:
        # 研究口径：熔断会在单次 run 内永久冻结开仓，净值后半段是横线。
        # 想量"信号本身有没有边际"就必须关掉它，否则比的是谁活得久。
        engine.max_drawdown_limit = 1.0
        engine.daily_loss_limit = 1.0
    engine.data = source.data
    engine.indicators = source.indicators
    engine.daily_idx = source.daily_idx
    engine.trading_days = [day for day in source.trading_days if day <= pd.Timestamp(end)]
    engine.evaluation_start = pd.Timestamp(start)
    engine.run([strategy])
    return engine.summary()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-report', default=None,
                        help='默认取 reports/data_quality/ 下最新的 research_universe_audit*.json')
    parser.add_argument('--per-prefix', type=int, default=125)
    parser.add_argument('--folds', default=DEFAULT_FOLDS)
    parser.add_argument('--output', default='reports/b1_original_amv_frozen_folds.json')
    parser.add_argument('--no-circuit-breaker', action='store_true',
                        help='研究口径：关掉 15%% 回撤/3%% 单日熔断，拿不被截断的净值')
    args = parser.parse_args()
    folds = parse_folds(args.folds)
    audit_path = args.audit_report or _latest_audit()
    audit = json.loads((ROOT / audit_path).read_text(encoding='utf-8'))
    if not audit.get('eligible_codes'):
        raise ValueError('audit report has no eligible codes')
    live = current_timing()
    if live.get('status') != 'validated':
        raise ValueError(f'original 0AMV unavailable: {live}')
    timing = OriginalAmvTiming.from_export(live['export_directory'])
    codes = sample_by_prefix(audit['eligible_codes'], args.per_prefix)
    source = OriginalAmvEngine()
    strategy = BowlReboundStrategy()
    max_end = max(end for _, end in folds)
    t0 = time.time()
    with patch('utils.shared_indicators.SharedIndicators.list_dates', return_value=[]):
        source.load_data(CSVManager(str(ROOT / 'data')), codes, '2019-01-02', max_end,
                         [strategy], evaluation_start=folds[0][0])
    source.precompute_indicators([strategy])
    results = []
    for start, end in folds:
        breaker = not args.no_circuit_breaker
        baseline = run_arm(source, strategy, None, start, end, circuit_breaker=breaker)
        amv = run_arm(source, strategy, timing, start, end, circuit_breaker=breaker)
        results.append({'window': [start, end], 'baseline': baseline, 'original_amv': amv})
        print(f'{start}..{end}: baseline={baseline["total_return"]} '
              f'amv={amv["total_return"]}', flush=True)
    report = {
        'experiment': 'B1 original 0AMV frozen-rule chronological robustness',
        'rule_frozen': True, 'promotion_allowed': False,
        'not_blind_oos': True,
        'circuit_breaker': 'off' if args.no_circuit_breaker else 'max_dd_15pct+daily_3pct',
        'limitations': [
            'Current-universe sample; no point-in-time universe.',
            'Historical rules and data were previously inspected.',
            'This report must not be used as a production-promotion certificate.',
        ],
        'sample': {'seed': 42, 'per_prefix': args.per_prefix, 'codes': codes,
                   'loaded_codes': len(source.data), 'audit_report': audit_path},
        'execution': {'signal': 'completed close', 'fill': 'next executable open',
                      'commission': 0.0003, 'slippage': 0.002},
        'folds': results, 'runtime_sec': round(time.time() - t0, 1),
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(f'REPORT {output}', flush=True)


if __name__ == '__main__':
    main()
