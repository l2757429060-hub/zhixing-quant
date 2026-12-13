"""strategy_lab/loo_factors 的选因子与复算核对逻辑（不加载行情数据）。

这批数字的意义全在「剔谁」和「q-109 落盘的 ρ1 今天还能不能算出来」上，
所以这里锁死：排序的并列定序、缺因子、差值的容差三件事。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "strategy_lab" / "loo_factors")):
    if path not in sys.path:
        sys.path.insert(0, path)

import eval_loo  # noqa: E402


FITS = [
    {"factor": "a", "rho1": 0.020, "rho5": 0.010, "rho10": 0.010, "half_life": 1.0},
    {"factor": "b", "rho1": 0.012, "rho5": 0.003, "rho10": -0.004, "half_life": 1.0},
    {"factor": "c", "rho1": 0.012, "rho5": 0.009, "rho10": 0.013, "half_life": 1.0},
    {"factor": "d", "rho1": 0.030, "rho5": 0.027, "rho10": 0.028, "half_life": 1.0},
]


def test_choose_drop_takes_two_lowest_rho1():
    drop, ranking = eval_loo.choose_drop(FITS)
    assert drop == ["b", "c"]              # 0.012 并列，按 ρ5 定序（0.003 < 0.009）
    assert [r["factor"] for r in ranking][-1] == "d"


def test_choose_drop_single_when_asked():
    drop, _ = eval_loo.choose_drop(FITS, n_drop=1)
    assert drop == ["b"]


def test_choose_drop_is_deterministic_on_full_tie():
    same = [dict(r, rho1=0.012, rho5=0.009) for r in FITS]
    drop_a, _ = eval_loo.choose_drop(same)
    drop_b, _ = eval_loo.choose_drop(list(reversed(same)))
    assert drop_a == drop_b == ["a", "b"]  # 全并列时按因子名定序，换个输入顺序结果不变


def test_check_landed_passes_on_same_numbers():
    recomputed = pd.DataFrame(FITS)
    probe = eval_loo.check_landed(recomputed, FITS)
    assert probe["passed"] is True
    assert probe["rows"] and all(r["passed"] for r in probe["rows"])


def test_check_landed_rejects_drift_beyond_tolerance():
    recomputed = pd.DataFrame([dict(r, rho1=r["rho1"] + 0.005) for r in FITS])
    probe = eval_loo.check_landed(recomputed, FITS)
    assert probe["passed"] is False


def test_check_landed_rejects_missing_factor():
    recomputed = pd.DataFrame(FITS[:-1])
    probe = eval_loo.check_landed(recomputed, FITS)
    assert probe["passed"] is False
    assert any(r.get("missing") for r in probe["rows"])


def test_cost_anchors_unchanged_from_q109():
    assert eval_loo.COSTS_BP == (0.0, 16.0, 26.1, 27.2, 31.5)
    assert eval_loo.BASE_TURNOVER == 31.27
    assert eval_loo.BASE_HALF_LIFE == 3.60
