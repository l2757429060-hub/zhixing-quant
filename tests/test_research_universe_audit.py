import pandas as pd

from scripts.audit_research_universe import audit_codes


def _bars(close=10.0):
    return pd.DataFrame({
        'date': ['2026-09-04', '2026-09-03'],
        'open': [close, close], 'high': [close + 1, close + 1],
        'low': [close - 1, close - 1], 'close': [close, close],
        'volume': [1, 1],
    })


def test_research_audit_keeps_source_and_lists_only_valid_codes(tmp_path):
    good = tmp_path / '00' / '000001.csv'
    bad = tmp_path / '00' / '000002.csv'
    good.parent.mkdir()
    _bars().to_csv(good, index=False)
    _bars(close=-1).to_csv(bad, index=False)
    before = bad.read_bytes()

    report = audit_codes(tmp_path, ['000001', '000002'])

    assert report['eligible_codes'] == ['000001']
    assert report['blocked_codes'][0]['code'] == '000002'
    assert report['research_ready'] is False
    assert bad.read_bytes() == before
