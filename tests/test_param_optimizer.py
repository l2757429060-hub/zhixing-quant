"""策略参数优化器测试"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import MagicMock, patch

from strategy.param_optimizer import (
    ParamOptimizer, LITERATURE_CONSTRAINTS,
    DEFLATED_SHARPE_FACTOR,
)


class TestParamOptimizer:

    def test_literature_constraints_defined(self):
        """所有文献约束已定义"""
        assert "MACD_DIF_MIN" in LITERATURE_CONSTRAINTS
        assert "TREND_ALIGNMENT" in LITERATURE_CONSTRAINTS
        assert "VOLUME_CONFIRMATION" in LITERATURE_CONSTRAINTS
        assert "STAGE2_ONLY" in LITERATURE_CONSTRAINTS

    def test_check_constraints_valid(self):
        opt = ParamOptimizer()
        checks = opt._check_literature_constraints("BowlReboundStrategy", {
            "macd_enabled": [True],
            "J_VAL": [15, 20],
            "N": [2.0, 2.5],
            "CAP": [4e9, 8e9],
        })
        for check, ok in checks.items():
            assert ok, f"Constraint {check} should pass"

    def test_check_constraints_violation(self):
        opt = ParamOptimizer()
        # J_VAL > 30 违反 SEPA 不追高原则
        checks = opt._check_literature_constraints("BowlReboundStrategy", {
            "J_VAL": [35, 40],
        })
        for check, ok in checks.items():
            if "SEPA" in check:
                assert not ok, f"Constraint {check} should fail"

    def test_macd_disabled_violates_zge(self):
        opt = ParamOptimizer()
        checks = opt._check_literature_constraints("BowlReboundStrategy", {
            "macd_enabled": [False],
        })
        for check, ok in checks.items():
            if "MACD" in check:
                assert not ok, f"Constraint {check} should fail (MACD cannot be disabled)"

    def test_grid_search_params_valid(self):
        """参数网格搜索 — 小网格（mock 回测）"""
        opt = ParamOptimizer()

        with patch.object(opt, '_evaluate_params') as mock_eval:
            mock_eval.return_value = {
                "params": {"J_VAL": 20},
                "total_return": 0.25,
                "sharpe_ratio": 1.2,
                "win_rate": 0.55,
                "max_drawdown": -0.15,
                "calmar_ratio": 1.67,
                "total_trades": 30,
            }

            results = opt._grid_search(
                "BowlReboundStrategy",
                {"J_VAL": [15, 20], "N": [2.0, 2.5]},
                "sharpe_ratio",
                "2024-01-01", "2024-06-30", None,
            )
            assert len(results) == 4  # 2x2 组合

    def test_evaluate_params_loads_data_and_uses_summary(self, tmp_path):
        """参数评估必须加载数据、预计算指标并读取引擎 summary。"""
        opt = ParamOptimizer(str(tmp_path))
        strategy = MagicMock()
        strategy.name = 'BowlReboundStrategy'
        engine = MagicMock()
        engine.data = {'000001': MagicMock()}
        engine.trading_days = [1]
        engine.summary.return_value = {
            'total_return': '12.50%', 'sharpe_ratio': 1.25,
            'win_rate': '55.0%', 'max_drawdown': '-8.00%',
            'total_trades': 12,
        }

        with patch.object(opt, '_build_strategy', return_value=strategy), \
             patch('utils.csv_manager.CSVManager') as csv_manager_cls, \
             patch('backtest.BacktestEngine', return_value=engine) as engine_cls:
            csv_manager_cls.return_value.list_all_stocks.return_value = ['000001']
            result = opt._evaluate_params(
                'BowlReboundStrategy', {'J_VAL': 10}, 'sharpe_ratio',
                '2024-01-01', '2024-12-31', 100,
            )

        assert result['total_return'] == 0.125
        assert result['win_rate'] == 0.55
        engine.load_data.assert_called_once()
        engine.precompute_indicators.assert_called_once_with([strategy])
        engine.run.assert_called_once_with([strategy])
        engine.summary.assert_called_once()
        assert engine_cls.return_value.data_dir == str(tmp_path)

    def test_walk_forward_reoptimizes_inside_each_training_window(self):
        """验证期只能使用对应训练窗寻得的参数。"""
        opt = ParamOptimizer()
        trained_params = {'J_VAL': 15}
        with patch.object(opt, '_grid_search', return_value=[{
            'params': trained_params, 'sharpe_ratio': 1.0,
        }]) as grid, patch.object(opt, '_evaluate_params', return_value={
            'sharpe_ratio': 0.5,
        }) as evaluate:
            score = opt._walk_forward_validate(
                'BowlReboundStrategy', {'J_VAL': [10, 15]}, 'sharpe_ratio',
                '2024-01-01', '2025-12-31', 100,
            )

        assert score == 0.5
        assert grid.called
        assert all(call.args[1] == trained_params for call in evaluate.call_args_list)

    def test_format_report(self):
        report = {
            "strategy": "BowlReboundStrategy",
            "method": "grid",
            "metric": "sharpe_ratio",
            "period": "2024-01-01 ~ 2025-01-01",
            "best_params": {"J_VAL": 20, "N": 2.0},
            "best_detail": {
                "total_return": 0.35, "sharpe_ratio": 1.5,
                "win_rate": 0.6, "max_drawdown": -0.12,
                "calmar_ratio": 2.9, "total_trades": 45,
            },
            "deflated_score": 1.35,
            "walk_forward_score": 1.28,
            "n_trials": 20,
            "literature_constraints": {"MACD一票否决权 [Z哥]": True},
            "elapsed_sec": 12.5,
        }
        opt = ParamOptimizer()
        text = opt.format_report(report)
        assert "BowlReboundStrategy" in text
        assert "J_VAL: 20" in text
        assert "[Bailey 2014]" in text

    def test_deflated_sharpe_factor(self):
        """验证 deflated sharpe 公式"""
        assert 0 < DEFLATED_SHARPE_FACTOR < 1

    def test_n_cap_constraint(self):
        """N < 1.5 违反威科夫量能确认"""
        opt = ParamOptimizer()
        checks = opt._check_literature_constraints("BowlReboundStrategy", {
            "N": [1.0, 1.2],
        })
        for check, ok in checks.items():
            if "WYCK" in check or "威科夫" in check:
                assert not ok, f"Constraint {check} should fail for N<1.5"
