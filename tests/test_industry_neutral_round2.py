#!/usr/bin/env python
"""tests/test_industry_neutral_round2.py — q-433 第二轮独立验证的纯函数回归。

不加载面板、不跑回测：只守「窗口独立性、差值统计、集中度、预注册判决」四块口径，
防止判据被事后改写或指标算错。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load():
    path = ROOT / "strategy_lab" / "industry_neutral_round2.py"
    spec = importlib.util.spec_from_file_location("industry_neutral_round2", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


mod = _load()


def test_prereg_window_is_clean_against_oos():
    """预注册窗口必须与 q-403 的 OOS 段零重叠，且严格在它之前。"""
    info = mod.window_overlap(mod.PREREG["window"], mod.PREREG["oos_window"])
    assert info["overlap_days"] == 0
    assert info["independent"] is True
    assert info["window_strictly_before_oos"] is True


def test_window_overlap_detects_touch_and_overlap():
    a = ["2021-01-04", "2025-06-30"]
    assert mod.window_overlap(a, ["2025-07-01", "2026-12-04"])["overlap_days"] == 0
    hit = mod.window_overlap(a, ["2025-03-01", "2025-09-01"])
    assert hit["overlap_days"] > 0 and hit["independent"] is False
    # 端点日相同但无共同交易日区间，按 0 天记；真的挪进一天就记 1
    assert mod.window_overlap(a, ["2025-06-30", "2026-01-01"])["overlap_days"] == 0
    assert mod.window_overlap(a, ["2025-06-29", "2026-01-01"])["overlap_days"] == 1


def test_delta_stats_matches_manual_mean_and_t():
    deltas = [("2021-01", 0.01), ("2021-02", -0.005), ("2021-03", 0.02), ("2021-04", 0.001)]
    stats = mod.delta_stats(deltas)
    assert stats["n"] == 4
    assert stats["alpha_annual"] == pytest.approx(sum(v for _, v in deltas) / 4 * 12, abs=1e-6)
    assert stats["t_stat"] > 1.0          # 正均值、小方差
    neg = mod.delta_stats([(k, -v) for k, v in deltas])
    assert neg["t_stat"] == pytest.approx(-stats["t_stat"], abs=1e-9)


def test_delta_stats_empty_is_safe():
    assert mod.delta_stats([])["n"] == 0


def test_concentration_drops_two_best_moves():
    vals = [0.05, 0.04, 0.01, 0.0, -0.01, -0.02]
    deltas = [(f"2021-{i + 1:02d}", v) for i, v in enumerate(vals)]
    c = mod.concentration(deltas)
    assert c["n"] == 6
    assert c["annual_mean"] == pytest.approx(sum(vals) / 6 * 12, abs=1e-9)
    rest = sorted(vals)[:-2]              # 剔最强 2 期（按值排序后砍尾巴）
    assert c["drop_best2_annual"] == pytest.approx(sum(rest) / len(rest) * 12, abs=1e-9)
    assert c["top3_sum"] == pytest.approx(sum(sorted(vals)[-3:]), abs=1e-9)
    assert c["n_positive"] == 3 and c["n_negative"] == 2   # 0.0 不计入任何一侧


def test_concentration_requires_four_periods():
    assert mod.concentration([("2021-01", 0.01), ("2021-02", 0.02)])["n"] == 2
    assert "drop_best2_annual" not in mod.concentration([("2021-01", 0.01)])


def test_concentration_median_is_position_statistic():
    vals = [0.10, 0.02, 0.01, 0.0, -0.01]
    c = mod.concentration([(f"2021-{i + 1:02d}", v) for i, v in enumerate(vals)])
    assert c["annual_median"] == pytest.approx(0.01 * 12, abs=1e-9)


def _mk(alpha: float, t: float) -> dict:
    return {"alpha_annual": alpha, "t_stat": t}


def test_verdict_replicated_needs_t_and_positive_drop2():
    text = mod.verdict(_mk(0.02, 0.5), _mk(0.09, 1.8), {"t_stat": 2.2, "alpha_annual": 0.07},
                       {"drop_best2_annual": 0.03}, gate_ok=True)
    assert text["code"] == "replicated"


def test_verdict_extreme_driven_when_t_passes_but_concentration_fails():
    text = mod.verdict(_mk(0.03, 0.4), _mk(0.09, 1.6), {"t_stat": 2.1, "alpha_annual": 0.06},
                       {"drop_best2_annual": -0.045}, gate_ok=True)
    assert text["code"] == "extreme_driven"


def test_verdict_not_replicated_when_negative():
    text = mod.verdict(_mk(0.053, 1.2), _mk(-0.001, 0.0), {"t_stat": -1.6, "alpha_annual": -0.054},
                       {"drop_best2_annual": -0.078}, gate_ok=True)
    assert text["code"] == "not_replicated"
    assert "t=-1.60" in text["text"]


def test_verdict_blocked_never_concludes():
    text = mod.verdict(_mk(0.05, 1.0), _mk(0.09, 1.5), {"t_stat": 2.5}, {"drop_best2_annual": 0.02},
                       gate_ok=False)
    assert text["code"] == "blocked"
