"""配置校验测试"""
import pytest
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config_validator import (
    validate_main_config,
    validate_strategy_params,
    ConfigValidationError,
)


class TestMainConfigValidation:
    """config/config.yaml 校验"""

    def _valid_config(self):
        return {
            'data_dir': 'data',
            'data_source': 'tdx',
            'dingtalk': {
                'webhook_url': 'https://example.com/webhook',
                'secret': 'SEC123456',
            },
            'schedule': {'time': '17:00'},
            'update': {'lookback_days': 10, 'skip_failed': True},
            'data_sources': {
                'enabled': True,
                'signal_boost': {
                    'hot_stock_weight': 30,
                    'northbound_buy_weight': 25,
                    'northbound_sell_weight': -25,
                    'fund_inflow_weight': 10,
                    'dragon_tiger_weight': 20,
                    'lockup_penalty': -20,
                },
            },
        }

    def test_valid_config_passes(self):
        validate_main_config(self._valid_config())

    def test_missing_required_top_level(self):
        with pytest.raises(ConfigValidationError) as exc:
            validate_main_config({})
        assert 'data_dir' in str(exc.value)
        assert 'data_source' in str(exc.value)

    def test_missing_required_nested(self):
        cfg = self._valid_config()
        cfg['dingtalk'] = {}
        with pytest.raises(ConfigValidationError) as exc:
            validate_main_config(cfg)
        assert 'webhook_url' in str(exc.value)
        assert 'secret' in str(exc.value)

    def test_wrong_choice(self):
        cfg = self._valid_config()
        cfg['data_source'] = 'invalid'
        with pytest.raises(ConfigValidationError) as exc:
            validate_main_config(cfg)
        assert '非法值' in str(exc.value)
        assert 'tdx' in str(exc.value)

    def test_wrong_type(self):
        cfg = self._valid_config()
        cfg['data_sources']['enabled'] = 'yes'  # should be bool
        with pytest.raises(ConfigValidationError) as exc:
            validate_main_config(cfg)
        assert '类型错误' in str(exc.value)
        assert 'enabled' in str(exc.value)

    def test_multiple_errors_reported(self):
        cfg = {'dingtalk': {}}
        with pytest.raises(ConfigValidationError) as exc:
            validate_main_config(cfg)
        # Should report ALL missing keys, not just the first
        assert len(exc.value.errors) >= 4

    def test_real_config_passes(self):
        cfg_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
        if cfg_path.exists():
            with open(cfg_path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f) or {}
            validate_main_config(cfg)

    def test_optional_sections_tolerated(self):
        cfg = self._valid_config()
        # Add extra section that schema doesn't know about
        cfg['extra_feature'] = {'enabled': True}
        validate_main_config(cfg)  # should pass


class TestStrategyParamsValidation:
    """config/strategy_params.yaml 校验"""

    def _valid_params(self):
        return {
            'BowlReboundStrategy': {
                'CAP': 4000000000,
                'J_VAL': 20,
                'M': 30,
                'N': 2,
            },
            'BrickChartStrategy': {
                'min_red_days': 1,
            },
        }

    def test_valid_params_passes(self):
        validate_strategy_params(self._valid_params())

    def test_missing_bowl_params(self):
        params = {'BrickChartStrategy': {'min_red_days': 1}}
        with pytest.raises(ConfigValidationError) as exc:
            validate_strategy_params(params)
        assert 'BowlReboundStrategy' in str(exc.value)

    def test_missing_bowl_field(self):
        params = self._valid_params()
        del params['BowlReboundStrategy']['CAP']
        with pytest.raises(ConfigValidationError) as exc:
            validate_strategy_params(params)
        assert 'CAP' in str(exc.value)

    def test_wrong_type_int_for_float(self):
        params = self._valid_params()
        # CAP accepts int or float — should pass
        validate_strategy_params(params)

    def test_wrong_type_str_for_int(self):
        params = self._valid_params()
        params['BrickChartStrategy']['min_red_days'] = '1'  # should be int
        with pytest.raises(ConfigValidationError) as exc:
            validate_strategy_params(params)
        assert 'min_red_days' in str(exc.value)

    def test_empty_params(self):
        with pytest.raises(ConfigValidationError) as exc:
            validate_strategy_params({})
        assert len(exc.value.errors) >= 2

    def test_real_params_passes(self):
        cfg_path = Path(__file__).parent.parent / 'config' / 'strategy_params.yaml'
        if cfg_path.exists():
            with open(cfg_path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f) or {}
            validate_strategy_params(cfg)
