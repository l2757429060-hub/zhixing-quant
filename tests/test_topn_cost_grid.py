"""q-150 的口径守门：30 格成本标签、两种打平点定义、负格计数、锚点容差。

不跑真实数据（面板 300 只 × 17 个月，单测要秒级）：用 12 个月 × 40 只的合成面板
验证脚本自己的机制——30 个格子一个不少、打平点与「还原毛超额」公式一致、
负格数按直接跑净值的符号数、锚点必须三项都对上才放行。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import topn_cost_grid as tg  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _panel(months: int = 12, n_codes: int = 40, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=months * 21)
    rows = []
    for code_i, code in enumerate(f"{i:06d}" for i in range(n_codes)):
        rets = rng.normal(0.0, 0.01, len(dates))
        close = 10.0 * np.cumprod(1.0 + rets)
        for k, d in enumerate(dates):
            factor = float(np.sin((code_i + 1) * (d.month + 1) * 0.7)) + rng.normal(0, 0.05)
            rows.append({"date": d, "code": code, "close": float(close[k]), "factor": factor})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def market() -> "hb.Market":
    return hb.Market.from_panel(_panel())


def test_cost_cells_is_full_grid_and_dedupable():
    cells = tg.cost_cells()
    assert len(cells) == 30
    labels = {(c["slippage_bp"], c["stamp_duty_bp"], c["impact_bp"]) for c in cells}
    assert len(labels) == 30
    costs = {c["turnover_cost_bp"] for c in cells}
    assert min(costs) == 3.0 and max(costs) == 48.0
    # 同一单位成本的重复格子：印花税10/冲击0 与 印花税0/冲击5 都是 8bp
    eight = [c for c in cells if c["turnover_cost_bp"] == 8.0]
    assert any(c["stamp_duty_bp"] == 10 and c["impact_bp"] == 0 for c in eight)
    assert any(c["stamp_duty_bp"] == 0 and c["impact_bp"] == 5 for c in eight)


def test_unit_cost_matches_cost_grid_formula():
    for c in tg.cost_cells():
        want = 3.0 + c["slippage_bp"] + c["impact_bp"] + c["stamp_duty_bp"] / 2.0
        assert c["turnover_cost_bp"] == pytest.approx(want)
        assert c["unit_cost"] == pytest.approx(want / 10000.0)


def test_breakeven_alpha_power_matches_anchor_values():
    # alpha_power 落盘：月度 25.8bp、季度 70.9bp
    assert tg.breakeven_alpha_power_bp(0.032696, 33.4192) == 25.8
    assert tg.breakeven_alpha_power_bp(0.057277, 10.4273) == 70.9
    assert tg.breakeven_alpha_power_bp(0.0, 10.0) == 16.0        # 净超额 0、换手 10 → 只还原出 16bp
    assert tg.breakeven_alpha_power_bp(-0.02, 10.0) is None       # 还原后毛超额为负
    assert tg.breakeven_alpha_power_bp(0.05, 0.0) is None          # 没换手


def test_breakeven_zero_cost_matches_rebalance_table():
    # rebalance_quarterly_2026.md：月度 20.2bp、季度 63.2bp
    assert tg.breakeven_zero_cost_bp(0.067612, 33.4192) == 20.2
    assert tg.breakeven_zero_cost_bp(0.065913, 10.4273) == 63.2
    assert tg.breakeven_zero_cost_bp(0.01, 3.0) == 33.3


def test_negative_cells_ignores_none_and_nan():
    nets = [0.01, -0.02, 0.0, None, float("nan"), -0.0001]
    assert tg.negative_cells(nets) == 2


def test_summarize_cells_counts_direct_runs():
    rows = [{"slippage_bp": 0, "stamp_duty_bp": 0, "impact_bp": 0,
             "turnover_cost_bp": 3.0, "net_excess": 0.05},
            {"slippage_bp": 10, "stamp_duty_bp": 0, "impact_bp": 0,
             "turnover_cost_bp": 13.0, "net_excess": 0.01},
            {"slippage_bp": 20, "stamp_duty_bp": 10, "impact_bp": 0,
             "turnover_cost_bp": 28.0, "net_excess": -0.01}]
    s = tg.summarize_cells(rows, gross_alpha=0.08, alpha_16bp=0.02, turnover_sum=10.0)
    assert s["negative_cells"] == 1 and s["n_cells"] == 3
    assert s["net_min"] == -0.01 and s["net_max"] == 0.05
    assert s["breakeven_bp"] == 36.0            # (0.02 + 10×0.0016)/10 ×1e4
    assert s["breakeven_zero_cost_bp"] == 80.0  # 0.08/10 ×1e4


def test_anchor_check_requires_all_three_numbers():
    good = [{"top_n": 30, "period_months": period,
             "turnover_sum": want["turnover"], "alpha_annual_16bp": want["alpha_16bp"],
             "breakeven_bp": want["breakeven_bp"]}
            for (_, period), want in tg.ANCHORS.items()]
    assert tg.anchor_check(good)["ok"] is True

    bad = [dict(r) for r in good]
    bad[0]["breakeven_bp"] = bad[0]["breakeven_bp"] + 1.0
    verdict = tg.anchor_check(bad)
    assert verdict["ok"] is False
    assert verdict["checks"][0]["breakeven_diff"] == pytest.approx(1.0)


def test_period_result_reproduces_its_own_summary(market):
    """合成面板跑一遍：30 个格子齐全、负格数与直接跑的符号一致、打平点公式自洽。"""
    panel = _panel()
    n_codes = int(panel["code"].nunique())
    cells = tg.cost_cells()
    cost_bps = sorted({0.0, tg.BASELINE_COST_BP, tg.CURRENT_COST_BP, tg.LEGACY_COST_BP}
                      | {float(c["turnover_cost_bp"]) for c in cells})
    bench = tg.bench_by_cost(panel, n_codes, cost_bps)

    row = tg.period_result(market, bench, top_n=5, period=1, cells=cells)

    assert len(row["cells"]) == 30
    assert all(c["net_excess"] is not None for c in row["cells"])
    assert row["negative_cells"] == sum(1 for c in row["cells"] if c["net_excess"] < 0)
    turnover = row["turnover_sum"]
    assert row["breakeven_bp"] == pytest.approx(
        tg.breakeven_alpha_power_bp(row["alpha_annual_16bp"], turnover))
    assert row["breakeven_zero_cost_bp"] == pytest.approx(
        tg.breakeven_zero_cost_bp(row["alpha_gross_0bp"], turnover))
    # 同一单位成本的重复格子必须给出同一个净超额（只跑一次净值）
    by_cost: dict[float, set] = {}
    for c in row["cells"]:
        by_cost.setdefault(c["turnover_cost_bp"], set()).add(round(c["net_excess"], 12))
    assert all(len(v) == 1 for v in by_cost.values())
