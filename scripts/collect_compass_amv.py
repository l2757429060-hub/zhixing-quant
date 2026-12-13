"""Read original 0AMV from an updated, unlocked Compass cache; never synthesize it.

CLI exit 0 means a fresh validated export; exit 2 means unavailable/invalid.
This does not launch, update, close Compass, or activate trading.
"""
import argparse
import csv
from datetime import date, timedelta
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.extract_compass_amv import extract, verify_anchors, PAGE_STRIDE
from scripts.compass_vdat import parse_vdat, render_csv as render_stable_csv
from utils.trading_calendar import latest_completed_trading_day, is_trading_day, shanghai_now

DEFAULT_SOURCE = Path('D:/Compass/WavMain/ANALYSE/Data/ChinaStk/Z_SK/day.vdat')
STABLE_PARSER = 'compass_vdat_r2'   # sync_compass_0amv 的清单标记：vdat 直解，不走页链


def validate_page_chain(pages, rejected):
    # The observed index area also contains this key; retain unrelated markers
    # in the manifest, but reject damaged pages at either end of the data chain.
    if not pages or any(pages[0] - PAGE_STRIDE <= item['offset'] <= pages[-1] + PAGE_STRIDE for item in rejected):
        raise ValueError('rejected_amv_markers_require_review')


def render_csv(rows, dates):
    handle = io.StringIO(newline='')
    writer = csv.writer(handle)
    writer.writerow(['date', 'open', 'high', 'low', 'close', 'volume_raw', 'amount_raw'])
    for day, row in zip(dates, rows):
        writer.writerow([day.isoformat(), *[format(v, '.17g') for v in row[1:]]])
    return handle.getvalue().encode('utf-8')


def verify_export(directory, as_of=None):
    """Revalidate the snapshot AND CSV, not just the presence of a manifest.

    两种导出同一个清单契约，按 report['parser'] 分流：
      compass_vdat_r2（sync_compass_0amv 写 data/compass）→ vdat 直解，无页链；
      其它（collect 写 reports/compass_amv_auto）→ 页式解析，校验页链与 UI 锚点。
    """
    report = json.loads(stable_read(directory / 'complete.json'))
    if not isinstance(report, dict) or report.get('status') != 'fresh_original_cache' or report.get('trading_enabled') is not False:
        raise ValueError('invalid_manifest')
    blob = stable_read(directory / 'source.vdat')
    exported = stable_read(directory / '0AMV_daily.csv')
    for key, content in [('source_sha256', blob), ('csv_sha256', exported)]:
        if report.get(key) != hashlib.sha256(content).hexdigest():
            raise ValueError(f'hash_mismatch: {key}')
    stable = report.get('parser') == STABLE_PARSER
    if stable:
        rows = parse_vdat(blob)
    else:
        rows, pages, rejected = extract(blob)
        validate_page_chain(pages, rejected)
    verify_anchors(rows)
    dates = validate_dates(rows, latest_completed_trading_day(as_of))
    if report.get('last_date') != str(dates[-1]) or report.get('row_count') != len(rows):
        raise ValueError('manifest_data_mismatch')
    expected_csv = render_stable_csv(rows) if stable else render_csv(rows, dates)
    if exported != expected_csv:
        raise ValueError('csv_snapshot_mismatch')
    return report


def rows_from_export(directory, as_of=None):
    """校验通过后才返回行：列口径跟着清单走，不猜。"""
    report = verify_export(Path(directory), as_of)
    blob = stable_read(Path(directory) / 'source.vdat')
    if report.get('parser') == STABLE_PARSER:
        return parse_vdat(blob)
    return extract(blob)[0]


def stable_read(path):
    before = path.stat()
    blob = path.read_bytes()
    second = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or blob != second:
        raise ValueError('source_changed_during_read')
    return blob


def validate_dates(rows, expected, start=date(2024, 1, 1)):
    dates = [date.fromisoformat(f'{r[0]:08d}'[:4] + '-' + f'{r[0]:08d}'[4:6] + '-' + f'{r[0]:08d}'[6:]) for r in rows]
    if not dates or dates != sorted(set(dates)):
        raise ValueError('empty_or_unordered_dates')
    if dates[-1] != expected:
        raise ValueError(f'cache_not_current: last={dates[-1]}, required={expected}')
    if expected < start:
        raise ValueError('expected_date_before_validation_window')
    required = set()
    current = start
    while current <= expected:
        if is_trading_day(current):
            required.add(current)
        current += timedelta(days=1)
    actual = {d for d in dates if d >= start}
    if actual != required:
        raise ValueError(f'calendar_mismatch: missing={sorted(required-actual)}, extra={sorted(actual-required)}')
    return dates


def collect(source, output_root, as_of=None):
    expected = latest_completed_trading_day(as_of)
    blob = stable_read(source)
    rows, pages, rejected = extract(blob)
    validate_page_chain(pages, rejected)
    anchors = verify_anchors(rows)
    dates = validate_dates(rows, expected)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix=f'{expected}_', dir=output_root))
    # Completion manifest is written last. A partial directory is never a valid export.
    (destination / 'source.vdat').write_bytes(blob)
    csv_path = destination / '0AMV_daily.csv'
    csv_bytes = render_csv(rows, dates)
    with csv_path.open('xb') as handle:
        handle.write(csv_bytes)
    if stable_read(destination / 'source.vdat') != blob or stable_read(csv_path) != csv_bytes:
        raise ValueError('export_readback_mismatch')
    report = {
        'status': 'fresh_original_cache', 'source': str(source.resolve()),
        'parser': 'page_cache',
        'schema_version': 1, 'collected_at': shanghai_now().isoformat(),
        'source_sha256': hashlib.sha256(blob).hexdigest(),
        'csv_sha256': hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        'last_date': str(expected), 'row_count': len(rows),
        'validated_calendar_start': '2024-01-01',
        'ui_anchors': anchors, 'page_offsets': pages, 'rejected_markers': rejected,
        'trading_enabled': False,
        'limitations': ['Reads local cache; does not download from Compass servers.',
                        'Compass must update its data and release the cache file.',
                        'Empirical format; page trailers not verified.',
                        'Before 2024: original records retained, trading calendar not validated.',
                        'Volume and amount units remain unverified; use date and OHLC only.'],
    }
    pending = destination / 'complete.pending.json'
    pending.write_text(json.dumps(report, indent=2), encoding='utf-8')
    pending.replace(destination / 'complete.json')
    return destination, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output-root', type=Path, default=ROOT/'reports/compass_amv_auto')
    parser.add_argument('--verify-directory', type=Path, help='Read-only integrity and freshness verification of an existing export')
    args = parser.parse_args()
    try:
        if args.verify_directory:
            path = args.verify_directory
            report = verify_export(path)
        else:
            path, report = collect(args.source, args.output_root)
    except (OSError, ValueError) as exc:
        print(json.dumps({'status': 'blocked', 'reason': str(exc), 'trading_enabled': False}))
        return 2
    print(json.dumps({'status': report['status'], 'last_date': report['last_date'],
                      'rows': report['row_count'], 'directory': str(path)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
