import pytest

from scripts.backtest_b1_amv_frozen_folds import parse_folds, sample_by_prefix


def test_parse_folds_and_sample_each_market_prefix():
    assert parse_folds('2021-01-01:2021-12-31') == [('2021-01-01', '2021-12-31')]
    codes = ['000001', '000002', '300001', '300002', '600001', '600002', '680001', '680002']
    assert sample_by_prefix(codes, 1, seed=42) == ['000001', '300001', '600002', '680001']


def test_fold_start_must_precede_end():
    with pytest.raises(ValueError):
        parse_folds('2022-01-01:2022-01-01')
