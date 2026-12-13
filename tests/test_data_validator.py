from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from data_sources.validator import DataValidator


def _report():
    return {'tests': {}, 'passed': 0, 'failed': 0, 'warnings': [], 'errors': []}


def test_missing_external_quotes_are_not_a_successful_cross_check():
    dc = SimpleNamespace(csv=SimpleNamespace(read_stock=lambda code: pd.DataFrame({'close': [10]})), market=MagicMock())
    dc.market.get_tencent_quotes.return_value = {}
    report = _report()
    DataValidator(dc)._test_price_cross(['000001'], report)
    assert report['tests']['price_cross']['passed'] is False
    assert report['tests']['price_cross']['checked'] == 0
    assert report['tests']['price_cross']['status'] == 'degraded'


def test_empty_market_caps_are_counted_as_missing():
    dc = SimpleNamespace(get_market_caps=lambda codes: {})
    report = _report()
    DataValidator(dc)._test_mcap_cross(['000001', '000002'], report)
    assert report['tests']['mcap_cross']['passed'] is False
    assert report['tests']['mcap_cross']['missing'] == 2


def test_freshness_failure_cannot_pass_as_one_warning():
    validator = DataValidator(None)
    validator._results = {'health': 'warn', 'failed': 1, 'tests': {'freshness': {'passed': False}}}
    assert validator.ok_to_archive()[0] is False
