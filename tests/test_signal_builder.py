"""build_signal_matrix() 测试 — mock 网络调用"""
import pytest
import pandas as pd
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).parent.parent))

from unittest.mock import patch, MagicMock
from data_sources.signals import SignalDataSource


class TestBuildSignalMatrix:

    def _make_service(self):
        tmp = tempfile.mkdtemp()
        return SignalDataSource(cache_dir=tmp)

    def test_empty_candidates(self):
        svc = self._make_service()
        df = svc.build_signal_matrix([])
        assert df.empty or len(df) == 0

    def test_returns_expected_columns(self):
        svc = self._make_service()
        with patch.object(svc, 'get_hot_stocks', return_value=[]):
            with patch.object(svc, 'get_northbound_flow', return_value={'total_net': 0, 'signal': 'neutral'}):
                with patch.object(svc, 'get_daily_dragon_tiger', return_value={'stocks': []}):
                    with patch.object(svc, 'get_lockup_expiry', return_value={'upcoming': []}):
                        with patch.object(svc, 'get_fund_flow_history', return_value=pd.DataFrame()):
                            df = svc.build_signal_matrix(['000001', '000002'])
        expected_cols = [
            'code', 'hot_score', 'nb_score', 'flow_score',
            'dt_score', 'lockup_score', 'composite_score',
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_all_services_fail_gracefully(self):
        svc = self._make_service()
        # All methods raise — should return DataFrame with zeros, not crash
        with patch.object(svc, 'get_hot_stocks', side_effect=Exception('network error')):
            with patch.object(svc, 'get_northbound_flow', side_effect=Exception('timeout')):
                with patch.object(svc, 'get_daily_dragon_tiger', side_effect=Exception('error')):
                    with patch.object(svc, 'get_lockup_expiry', side_effect=Exception('error')):
                        with patch.object(svc, 'get_fund_flow_history', side_effect=Exception('error')):
                            df = svc.build_signal_matrix(['000001'])
        assert len(df) == 1
        assert df.iloc[0]['composite_score'] == 0

    def test_hot_stock_adds_score(self):
        svc = self._make_service()
        hot = pd.DataFrame([{'名称': '测试股', '代码': '000001', '涨幅%': '5.0'}])
        with patch.object(svc, 'get_hot_stocks', return_value=hot):
            with patch.object(svc, 'get_northbound_flow', return_value={'total_net': 0, 'signal': 'neutral'}):
                with patch.object(svc, 'get_daily_dragon_tiger', return_value={'stocks': []}):
                    with patch.object(svc, 'get_lockup_expiry', return_value={'upcoming': []}):
                        with patch.object(svc, 'get_fund_flow_history', return_value=pd.DataFrame()):
                            df = svc.build_signal_matrix(['000001'])
        assert df.iloc[0]['hot_score'] > 0
        assert df.iloc[0]['composite_score'] > 0

    def test_lockup_penalty_negative(self):
        svc = self._make_service()
        lockup = {'upcoming': [{'code': '000001', 'name': '测试', 'ratio': 10.0, 'days_until': 15}]}
        with patch.object(svc, 'get_hot_stocks', return_value=[]):
            with patch.object(svc, 'get_northbound_flow', return_value={'total_net': 0, 'signal': 'neutral'}):
                with patch.object(svc, 'get_daily_dragon_tiger', return_value={'stocks': []}):
                    with patch.object(svc, 'get_lockup_expiry', return_value=lockup):
                        with patch.object(svc, 'get_fund_flow_history', return_value=pd.DataFrame()):
                            df = svc.build_signal_matrix(['000001'])
        assert df.iloc[0]['lockup_score'] < 0

    def test_northbound_bullish_adds_score(self):
        svc = self._make_service()
        with patch.object(svc, 'get_hot_stocks', return_value=[]):
            with patch.object(svc, 'get_northbound_flow', return_value={'total_net': 50, 'signal': 'bullish'}):
                with patch.object(svc, 'get_daily_dragon_tiger', return_value={'stocks': []}):
                    with patch.object(svc, 'get_lockup_expiry', return_value={'upcoming': []}):
                        with patch.object(svc, 'get_fund_flow_history', return_value=pd.DataFrame()):
                            df = svc.build_signal_matrix(['000001'])
        assert df.iloc[0]['nb_score'] > 0

    def test_northbound_bearish_subtracts_score(self):
        svc = self._make_service()
        with patch.object(svc, 'get_hot_stocks', return_value=[]):
            with patch.object(svc, 'get_northbound_flow', return_value={'total_net': -30, 'signal': 'bearish'}):
                with patch.object(svc, 'get_daily_dragon_tiger', return_value={'stocks': []}):
                    with patch.object(svc, 'get_lockup_expiry', return_value={'upcoming': []}):
                        with patch.object(svc, 'get_fund_flow_history', return_value=pd.DataFrame()):
                            df = svc.build_signal_matrix(['000001'])
        assert df.iloc[0]['nb_score'] < 0
