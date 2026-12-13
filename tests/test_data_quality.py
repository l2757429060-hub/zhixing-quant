"""数据质量监控单元测试"""
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date

from utils.data_quality import (
    DataQualityChecker, _latest_trading_day,
    EXPECTED_STOCK_COUNT_MIN, EXPECTED_STOCK_COUNT_MAX,
    SAMPLE_SIZE, STALE_DAYS_ERROR,
)


@pytest.fixture(autouse=True)
def fixed_market_time(monkeypatch):
    monkeypatch.setattr('utils.data_quality.shanghai_now', lambda: datetime(2026, 9, 4, 16))


def _make_df(n_days=100, dates_offset=0, with_spikes=False, with_zeros=False):
    """构造降序 CSV DataFrame"""
    end = pd.Timestamp('2026-09-04') - timedelta(days=dates_offset)
    from utils.trading_calendar import is_trading_day
    candidates = pd.date_range(end=end, periods=n_days * 3, freq='D')[::-1]
    dates = [day for day in candidates if is_trading_day(day)][:n_days]
    close = np.linspace(9, 15, n_days) + np.random.normal(0, 0.1, n_days)

    if with_spikes and len(close) >= 3:
        close[0] = close[1] * 2  # +100% 尖刺

    vol = np.random.randint(5000000, 20000000, n_days)
    if with_zeros:
        vol[:12] = 0  # 连续 12 天零量

    return pd.DataFrame({
        'date': dates,
        'open': close - 0.1,
        'high': close + 0.2,
        'low': close - 0.2,
        'close': close,
        'volume': vol,
    })


def _setup_data_dir(tmp_path, codes, dates_offset=0, **kwargs):
    data_dir = tmp_path / 'data'
    for code in codes:
        prefix_dir = data_dir / code[:2]
        prefix_dir.mkdir(parents=True, exist_ok=True)
        df = _make_df(dates_offset=dates_offset, **kwargs)
        df.to_csv(prefix_dir / f'{code}.csv', index=False)
    return data_dir


class TestDataQualityChecker:

    def test_full_check_healthy(self, tmp_path):
        codes = [f'{i:06d}' for i in range(1, 51)]
        data_dir = _setup_data_dir(tmp_path, codes, dates_offset=0)

        checker = DataQualityChecker(str(data_dir))
        report = checker.run_full_check()

        # 50 只低于 EXPECTED_STOCK_COUNT_MIN 所以 coverage 不 ok，但 freshness 应 ok
        assert report["total_stocks"] == 50
        assert report["checks"]["freshness"]["ok"] is True
        assert report["healthy"] is True
        # 结构应完整
        for key in ["check_time", "total_stocks", "checks", "healthy"]:
            assert key in report

    def test_coverage_too_low(self, tmp_path):
        codes = ['000001', '000002']
        data_dir = _setup_data_dir(tmp_path, codes)

        checker = DataQualityChecker(str(data_dir))
        report = checker.run_full_check()

        assert report["checks"]["coverage"]["ok"] is False
        # 因为总数低于 EXPECTED_STOCK_COUNT_MIN，应该有 warning
        assert any("超出预期范围" in w for w in report["warnings"])

    def test_stale_data_detected(self, tmp_path):
        codes = [f'{i:06d}' for i in range(1, 51)]
        # 数据偏移 5 天 → 严重过期
        data_dir = _setup_data_dir(tmp_path, codes, dates_offset=STALE_DAYS_ERROR + 2)

        checker = DataQualityChecker(str(data_dir))
        report = checker.run_full_check()

        assert report["healthy"] is False
        assert any("数据过期" in e for e in report["errors"])

    def test_price_spike_detected(self, tmp_path):
        codes = ['000001', '000002']
        data_dir = _setup_data_dir(tmp_path, codes, with_spikes=True)

        checker = DataQualityChecker(str(data_dir))
        report = checker.run_full_check()

        anomalies = report["checks"]["anomalies"]
        assert anomalies["price_spike_count"] >= 1

    def test_zero_volume_detected(self, tmp_path):
        codes = ['000001', '000002']
        data_dir = _setup_data_dir(tmp_path, codes, with_zeros=True)

        checker = DataQualityChecker(str(data_dir))
        report = checker.run_full_check()

        anomalies = report["checks"]["anomalies"]
        assert anomalies["zero_vol_count"] >= 1

    def test_report_has_all_keys(self, tmp_path):
        codes = [f'{i:06d}' for i in range(1, 30)]
        data_dir = _setup_data_dir(tmp_path, codes)

        checker = DataQualityChecker(str(data_dir))
        report = checker.run_full_check()

        for key in ["check_time", "total_stocks", "checks", "warnings",
                     "errors", "healthy", "elapsed_sec"]:
            assert key in report, f"Missing: {key}"

        assert "coverage" in report["checks"]
        assert "freshness" in report["checks"]
        assert "anomalies" in report["checks"]

    def test_empty_data_dir(self, tmp_path):
        data_dir = tmp_path / 'empty_data'
        data_dir.mkdir(parents=True, exist_ok=True)

        checker = DataQualityChecker(str(data_dir))
        report = checker.run_full_check()

        assert report["total_stocks"] == 0
        assert report["checks"]["coverage"]["ok"] is False

    def test_excludes_881_codes(self, tmp_path):
        """881xxx 是板块指数，应被排除"""
        codes = ['000001', '881001']
        data_dir = _setup_data_dir(tmp_path, codes)

        checker = DataQualityChecker(str(data_dir))
        report = checker.run_full_check()

        assert report["total_stocks"] == 1  # 只有 000001


class TestLatestTradingDay:

    def test_weekday(self):
        from datetime import date
        # 周三 → 返回当日
        wed = date(2026, 5, 13)  # 2026-05-13 is a Wednesday
        result = _latest_trading_day(wed)
        assert result == wed

    def test_saturday(self):
        sat = date(2026, 5, 16)
        result = _latest_trading_day(sat)
        assert result.weekday() == 4  # 周五

    def test_sunday(self):
        sun = date(2026, 5, 17)
        result = _latest_trading_day(sun)
        assert result.weekday() == 4  # 周五


def test_holiday_gap_is_not_missing_trading_data(tmp_path):
    path = tmp_path / '00'
    path.mkdir()
    df = _make_df(n_days=5)
    df['date'] = ['2026-02-26', '2026-02-25', '2026-02-24', '2026-02-13', '2026-02-12']
    df.to_csv(path / '000001.csv', index=False)
    report = DataQualityChecker(str(tmp_path), as_of=datetime(2026, 2, 26, 16)).run_full_check()
    assert report['checks']['freshness']['ok'] is True
    assert report['checks']['anomalies']['date_gap_count'] == 0


def test_calendar_coverage_failure_blocks_trading(tmp_path):
    # 2028 完全没登记（2027 已有 provisional 表，不再算覆盖失败）→ 仍必须挡住
    data_dir = _setup_data_dir(tmp_path, ['000001'])
    report = DataQualityChecker(str(data_dir), as_of=datetime(2028, 1, 5, 16)).run_full_check()
    assert report['checks']['freshness']['status'] == 'unknown'
    assert report['trade_ready'] is False
