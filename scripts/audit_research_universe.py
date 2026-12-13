#!/usr/bin/env python
"""Create a read-only eligibility report for backtests and live research.

The script never rewrites market CSVs.  Files with an ambiguous daily-bar
history are listed as blocked so callers can exclude them explicitly instead
of silently cleaning or changing the source data.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

import sys
sys.path.insert(0, str(ROOT))

from utils.daily_bar_audit import audit_daily_bars


def list_codes(data_dir: Path) -> list[str]:
    return sorted(
        path.stem
        for prefix in data_dir.iterdir() if prefix.is_dir()
        for path in prefix.glob('*.csv')
        if path.stem.isdigit() and len(path.stem) == 6 and not path.stem.startswith('881')
    )


def audit_codes(data_dir: Path, codes: list[str]) -> dict:
    """Audit explicit codes and return a serializable eligibility manifest."""
    eligible: list[str] = []
    blocked: list[dict] = []
    totals = {
        'files': len(codes), 'read_failures': 0, 'invalid_date_count': 0,
        'duplicate_day_count': 0, 'conflicting_ohlc_day_count': 0,
        'invalid_price_row_count': 0, 'invalid_ohlc_range_count': 0,
        'nontrading_day_count': 0,
    }
    for code in sorted(set(codes)):
        path = data_dir / code[:2] / f'{code}.csv'
        try:
            result = audit_daily_bars(pd.read_csv(path))
        except Exception as exc:
            totals['read_failures'] += 1
            blocked.append({'code': code, 'errors': [f'read_failure: {exc}']})
            continue
        for key in totals:
            if key != 'files':
                totals[key] += int(result.get(key, 0))
        if result['errors']:
            blocked.append({
                'code': code, 'errors': result['errors'],
                'duplicate_examples': result['duplicate_examples'],
                'conflict_examples': result['conflict_examples'],
                'invalid_price_examples': result['invalid_price_examples'],
            })
        else:
            eligible.append(code)
    return {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'source_policy': 'read_only; source CSVs are never cleaned or rewritten',
        'requested_codes': len(codes), 'eligible_codes': eligible,
        'blocked_codes': blocked, 'totals': totals,
        'research_ready': not blocked,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output', default='reports/data_quality/research_universe_audit.json')
    args = parser.parse_args()
    data_dir = ROOT / args.data_dir
    report = audit_codes(data_dir, list_codes(data_dir))
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({
        'output': str(output), 'eligible': len(report['eligible_codes']),
        'blocked': len(report['blocked_codes']), 'totals': report['totals'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
