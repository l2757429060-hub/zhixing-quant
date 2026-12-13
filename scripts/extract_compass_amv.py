"""Extract observed Compass Z_SK vdat pages, without modifying the source.

This is an empirically verified cache reader, not a reconstruction of 0AMV.
Unknown file layouts fail closed. The 16-byte page trailers are not decoded.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import struct

KEY = b'Z_SK0AMV' + bytes(24)
RECORD = struct.Struct('<I6f')
PAGE_STRIDE = 7048
PAGE_ROWS = 250
# Values transcribed from actual Compass screenshots in this task.
ANCHORS = {
    20260630: (261055.6, 270005.6, 261055.6, 267415.5),
    20260708: (246761.6, 247103.3, 237412.8, 237470.2),
    20260731: (198441.5, 204850.2, 197105.4, 197225.3),
    20260904: (182063.3, 184859.9, 176961.9, 178158.1),
}


def read_page(blob, offset):
    if blob[offset:offset + 32] != KEY or offset + 7032 > len(blob):
        raise ValueError('Invalid page signature or truncated page')
    rows, padded = [], False
    for index in range(PAGE_ROWS):
        raw = RECORD.unpack_from(blob, offset + 32 + index * RECORD.size)
        if raw == (0,) * 7:
            padded = True
            continue
        if padded:
            raise ValueError('Nonzero record after page padding')
        date, op, high, low, close, volume, amount = raw
        datetime.strptime(str(date), '%Y%m%d')
        if not all(math.isfinite(v) for v in raw[1:]):
            raise ValueError('Nonfinite data')
        if not (0 < low <= min(op, close) <= max(op, close) <= high):
            raise ValueError('Invalid OHLC')
        if volume < 0 or amount < 0:
            raise ValueError('Negative volume/amount')
        if rows and date <= rows[-1][0]:
            raise ValueError('Duplicate or unordered date within page')
        rows.append(raw)
    if not rows:
        raise ValueError('Empty page')
    return rows


def extract(blob):
    candidates, rejected = {}, []
    offset = blob.find(KEY)
    while offset >= 0:
        try:
            candidates[offset] = read_page(blob, offset)
        except ValueError as exc:
            rejected.append({'offset': offset, 'reason': str(exc)})
        offset = blob.find(KEY, offset + 1)
    if not candidates:
        raise ValueError('No valid AMV pages')
    offsets = sorted(candidates)
    if any(b - a != PAGE_STRIDE for a, b in zip(offsets, offsets[1:])):
        raise ValueError('AMV page chain is not contiguous; layout requires review')
    rows = [r for offset in offsets for r in candidates[offset]]
    if any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError('Duplicate or unordered dates across pages')
    return rows, offsets, rejected


def verify_anchors(rows):
    by_date = {r[0]: r for r in rows}
    checks = []
    for date, expected in ANCHORS.items():
        actual = by_date.get(date)
        if actual is None or any(abs(a - e) > .051 for a, e in zip(actual[1:5], expected)):
            raise ValueError(f'UI anchor mismatch: {date}')
        checks.append({'date': date, 'expected_ohlc': expected, 'actual_ohlc': actual[1:5]})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    blob = args.source.read_bytes()
    rows, offsets, rejected = extract(blob)
    checks = verify_anchors(rows)
    # New directory only: never overwrite an earlier extraction.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / '0AMV_daily.csv'
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['date', 'open', 'high', 'low', 'close', 'volume_raw', 'amount_raw'])
        for date, *values in rows:
            writer.writerow([datetime.strptime(str(date), '%Y%m%d').date().isoformat(),
                             *[format(v, '.17g') for v in values]])
    weekends = [r[0] for r in rows if datetime.strptime(str(r[0]), '%Y%m%d').weekday() >= 5]
    report = {'source': str(args.source.resolve()), 'source_sha256': hashlib.sha256(blob).hexdigest(),
              'csv_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'rows': len(rows), 'start': rows[0][0], 'end': rows[-1][0],
              'page_offsets': offsets, 'rejected_marker_candidates': rejected,
              'ui_anchor_checks': checks, 'weekend_dates': weekends,
              'production_ready': False,
              'limitations': ['Empirical page format, not an official documented API.',
                              'Trailer checksums not decoded; structural and UI checks only.',
                              'Preserved raw float32 values; volume/amount units not independently verified.',
                              'Historical holiday coverage and missing-session audit still required.',
                              'No timing-system integration or live trading activation in this extraction.']}
    (args.output_dir / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('rows', 'start', 'end', 'weekend_dates', 'production_ready')}))


if __name__ == '__main__':
    main()
