"""strategy_progress 的汇总口径测试。"""
from __future__ import annotations

from qwen_tuning import strategy_progress as sp


def test_num_handles_percent_and_plain():
    assert sp._num("13.05%") == 13.05
    assert sp._num("-9.24%") == -9.24
    assert sp._num(0.79) == 0.79
    assert sp._num("") is None
    assert sp._num(None) is None
    assert sp._num("n/a") is None


def test_build_merges_baseline_candidate_and_tuning(monkeypatch):
    monkeypatch.setattr(sp, "baseline_strategy", lambda: {
        "name": "B1 原版0AMV（冻结规则）", "period": {"start": "2021-01-01", "end": "2026-09-04"},
        "annual_return": -6.68, "annual_range": [-7.28, -5.90], "total_trades": 1001,
        "win_rate": 39.5, "folds": [
            {"window": ["2021-01-01", "2022-12-30"], "annual_return": -6.85,
             "max_drawdown": -15.13, "sharpe": -1.2, "win_rate": 32.3, "trades": 195},
        ],
    })
    monkeypatch.setattr(sp, "ml_reference", lambda: {
        "name": "mlp_score", "period": {"start": "2024-01-01", "end": "2025-12-31"},
        "annual_return": 13.05, "max_drawdown": -23.95, "sharpe": 0.79,
    })
    monkeypatch.setattr(sp, "candidate_validation", lambda: {
        "name": "volatility_60_turnover",
        "best_in_sample": {"key": "2024_2025_top5", "annual_return": 19.62,
                           "max_drawdown": -9.24, "sharpe": 1.33},
        "best_oos": {"key": "oos_2026_top5", "annual_return": -1.96,
                     "max_drawdown": -14.85, "sharpe": -0.09},
    })
    monkeypatch.setattr(sp, "tuning_progress", lambda: {
        "rounds": 40, "promoted": 0, "max_score": 0.9042, "baseline_score": 0.9042,
        "gate": 0.02, "series": [], "identical_to_baseline": 20,
    })
    monkeypatch.setattr(sp, "sidechain_progress", lambda: {
        "overlay_count": 16, "loop_round": 24,
    })

    data = sp.build()

    assert data["baseline"]["annual_return"] == -6.68
    assert data["ml_reference"]["annual_return"] == 13.05
    assert data["candidate"]["best_oos"]["annual_return"] == -1.96
    assert data["verdict"]["tuning_improved"] is False
    assert data["verdict"]["baseline_negative"] is True
    assert data["verdict"]["candidate_in_sample_positive"] is True
    assert data["verdict"]["candidate_oos_positive"] is False
    assert any("样本外" in line and "没有通过" in line for line in data["verdict"]["lines"])
    assert any("晋升 0 轮" in line for line in data["verdict"]["lines"])
