from datetime import date
from types import SimpleNamespace
import pytest
from scripts.collect_compass_amv import stable_read, validate_dates


def test_stable_read(tmp_path):
    path = tmp_path/'cache'
    path.write_bytes(b'cache')
    assert stable_read(path) == b'cache'


def test_changed_content_same_size_is_rejected():
    reads = iter([b'abc', b'xyz'])
    path = SimpleNamespace(stat=lambda: SimpleNamespace(st_size=3, st_mtime_ns=1),
                           read_bytes=lambda: next(reads))
    with pytest.raises(ValueError, match='changed'):
        stable_read(path)


def test_locked_source_is_not_ignored():
    def locked():
        raise PermissionError('locked')
    path = SimpleNamespace(stat=locked)
    with pytest.raises(PermissionError):
        stable_read(path)


def test_current_dates():
    assert validate_dates([(20260903,), (20260904,)], date(2026,9,4), date(2026,9,3))[-1] == date(2026,9,4)


@pytest.mark.parametrize('rows', [[(20260903,)], [(20260907,)]])
def test_stale_and_future_rejected(rows):
    with pytest.raises(ValueError, match='not_current'):
        validate_dates(rows, date(2026,9,4), date(2026,9,3))


def test_gap_rejected():
    with pytest.raises(ValueError, match='calendar_mismatch'):
        validate_dates([(20260904,)], date(2026,9,4), date(2026,9,3))


def test_duplicates_rejected():
    with pytest.raises(ValueError, match='unordered'):
        validate_dates([(20260904,), (20260904,)], date(2026,9,4))


def test_page_chain_rejects_adjacent_damage_but_not_index():
    from scripts.collect_compass_amv import validate_page_chain, PAGE_STRIDE
    validate_page_chain([100000], [{'offset':100}])
    for offset in [100000-PAGE_STRIDE,100000+PAGE_STRIDE]:
        with pytest.raises(ValueError, match='markers'):
            validate_page_chain([100000], [{'offset':offset}])


def test_export_verification_and_tampering(tmp_path, monkeypatch):
    import hashlib
    import json
    from datetime import datetime
    import scripts.collect_compass_amv as module
    rows = [(20260903,1.,2.,1.,2.,0.,0.), (20260904,2.,3.,2.,3.,0.,0.)]
    monkeypatch.setattr(module, 'extract', lambda blob: (rows,[100000],[]))
    monkeypatch.setattr(module, 'verify_anchors', lambda rows: [])
    original_dates = module.validate_dates
    monkeypatch.setattr(module, 'validate_dates', lambda rows, expected: original_dates(rows,expected,date(2026,9,3)))
    source = tmp_path/'input'
    source.write_bytes(b'snapshot')
    now = datetime(2026,9,5,12)
    dest, _ = module.collect(source,tmp_path/'exports',now)
    assert module.verify_export(dest,now)['row_count'] == 2
    with pytest.raises(ValueError, match='not_current'):
        module.verify_export(dest,datetime(2026,9,7,17))
    target = dest/'0AMV_daily.csv'
    target.write_bytes(target.read_bytes().replace(b'2026-09-04',b'2026-09-05'))
    with pytest.raises(ValueError, match='hash_mismatch'):
        module.verify_export(dest,now)
    # Even rewriting the manifest hash must not hide CSV/source inconsistency.
    manifest = dest/'complete.json'
    report = json.loads(manifest.read_text())
    report['csv_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='csv_snapshot_mismatch'):
        module.verify_export(dest,now)


def test_incomplete_export_rejected(tmp_path):
    from scripts.collect_compass_amv import verify_export
    with pytest.raises(OSError):
        verify_export(tmp_path)


def _stable_export(tmp_path, rows, module, monkeypatch, now):
    """造一份 sync_compass_0amv 口径的导出（parser=compass_vdat_r2，带 source.vdat）。"""
    import hashlib
    import json
    from scripts.compass_vdat import render_csv as render_stable
    original_dates = module.validate_dates
    monkeypatch.setattr(module, 'parse_vdat', lambda blob: rows)
    monkeypatch.setattr(module, 'verify_anchors', lambda rows: [])
    monkeypatch.setattr(module, 'validate_dates',
                        lambda rows, expected: original_dates(rows, expected, date(2026, 9, 3)))
    blob = b'vdat-bytes'
    csv_bytes = render_stable(rows)
    (tmp_path / 'source.vdat').write_bytes(blob)
    (tmp_path / '0AMV_daily.csv').write_bytes(csv_bytes)
    manifest = {
        'status': 'fresh_original_cache', 'parser': 'compass_vdat_r2',
        'source_sha256': hashlib.sha256(blob).hexdigest(),
        'csv_sha256': hashlib.sha256(csv_bytes).hexdigest(),
        'last_date': '2026-09-04', 'row_count': len(rows), 'trading_enabled': False,
    }
    (tmp_path / 'complete.json').write_text(json.dumps(manifest), encoding='utf-8')
    return manifest


def test_vdat_style_export_verified_without_page_chain(tmp_path, monkeypatch):
    """data/compass 是 vdat 直解导出：没有页链，也不该按页式去校验。"""
    import json
    from datetime import datetime
    import scripts.collect_compass_amv as module
    rows = [(20260903, 1., 2., 1., 2., 0., 0.), (20260904, 2., 3., 2., 3., 0., 0.)]
    now = datetime(2026, 9, 5, 12)
    manifest = _stable_export(tmp_path, rows, module, monkeypatch, now)
    assert module.verify_export(tmp_path, now)['row_count'] == 2
    assert module.rows_from_export(tmp_path, now) == rows
    # 行数对不上必须在清单层拦下，而不是把截断的净值当结果。
    manifest['row_count'] = 1
    (tmp_path / 'complete.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='manifest_data_mismatch'):
        module.verify_export(tmp_path, now)
