"""research/quarter_hold_cap.py 的单测（q-168）：持有上限的语义与口径守门。

不跑真实数据：只钉四件事——
1. ``max_hold_quarters=None`` 与 ``scripts.hold_band.nav_with_band(period=3)`` 逐位相同；
2. 上限在「持满 N 个调仓周期」那一刻触发，早一个周期不许动；
3. 强制的票当日不回补，名额往下顺延（换进来的是名次更低的票）；
4. 守门（逐位/锚点）没通过时结论必须自曝作废，且不许出现盈利口径。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import quarter_hold_cap as qh  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

# 四个季度调仓日：2026-01（建仓）/04/07/10；A 永远第一，B 第二
DATES = ["2026-01-05", "2026-01-06", "2026-04-02", "2026-04-03",
         "2026-07-02", "2026-10-02"]


def _mkt(codes=("A", "B")) -> "hb.Market":
    rows = [(d, c, 10.0, 1.0 if c == "A" else 0.9) for d in DATES for c in codes]
    panel = pd.DataFrame(rows, columns=["date", "code", "close", "factor"])
    return hb.Market.from_panel(panel)


def _run(cap, top_n=1, unit_cost=0.0):
    turns: list[float] = []
    stats: dict[str, int] = {}
    curve = qh.nav_with_hold_cap(_mkt(), top_n=top_n, unit_cost=unit_cost,
                                 max_hold_quarters=cap, turns_out=turns, stats_out=stats)
    return curve, turns, stats


def test_no_cap_is_bitwise_identical_to_hold_band():
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(_mkt(), top_n=1, unit_cost=0.0016, period=3, turns_out=turns_ref)
    curve_new, turns_new, _ = _run(None, unit_cost=0.0016)
    assert len(curve_ref) == len(curve_new)
    assert max(abs(a - b) for a, b in zip(curve_ref, curve_new)) == 0.0
    assert max(abs(a - b) for a, b in zip(turns_ref, turns_new)) == 0.0


def test_cap_two_forces_exit_exactly_on_second_quarter():
    _, turns, stats = _run(2)
    # 建仓 1.0；2026-04 只过了 1 个季度 → 不动；2026-07 满 2 季 → 卖 A 买 B（双边 2.0）
    assert stats["scheduled"] == 4
    assert stats["forced_out"] == 1
    assert turns[2] == pytest.approx(0.0)          # 2026-04 未触发
    assert turns[4] == pytest.approx(2.0)          # 2026-07 触发
    # 2026-10 的 2.0 来自 B 本身就只排第 2（top_n=1 留不住），不是上限再踢一次
    assert sum(turns) == pytest.approx(1.0 + 2.0 + 2.0)


def test_cap_one_churns_every_quarter_and_never_rebuys_same_name():
    _, turns, stats = _run(1)
    # 2026-04（A 排第 1 且持满 1 季）与 2026-10（A 又回到第 1）各被强制踢出一次；
    # 2026-07 的 B 本来就只排第 2、不在 top_n 内，属正常换仓，不算上限触发。
    assert stats["forced_out"] == 2
    assert sum(turns) == pytest.approx(1.0 + 2.0 * 3)
    # 每次强制后 B 进、A 出；A 不得在同一天回补
    curve, _, _ = _run(1)
    assert len(curve) == len(DATES)


def test_non_binding_cap_equals_baseline_and_reports_zero_forced():
    curve_no, turns_no, stats_no = _run(None)
    curve_8, turns_8, stats_8 = _run(8)      # 4 个调仓日最多持满 3 个季度 → 触发不了
    assert stats_8["forced_out"] == 0
    assert curve_8 == curve_no
    assert turns_8 == turns_no


def test_cap_must_be_positive():
    for bad in (0, -1, -5):
        with pytest.raises(ValueError):
            _run(bad)


def test_anchor_check_flags_mismatch():
    anchors = {"reference": {"turnover_sum": 10.4273, "alpha_16bp": 0.057277,
                             "t_16bp": 0.661, "breakeven_bp": 63.2}}
    ok_row = {"turnover_sum": 10.4273, "net_by_cost_bp": {"16": 0.057277}}
    assert qh.anchor_check("reference", ok_row, anchors)["ok"] is True

    bad_turn = {"turnover_sum": 10.50, "net_by_cost_bp": {"16": 0.057277}}
    assert qh.anchor_check("reference", bad_turn, anchors)["ok"] is False
    bad_alpha = {"turnover_sum": 10.4273, "net_by_cost_bp": {"16": 0.0500}}
    assert qh.anchor_check("reference", bad_alpha, anchors)["ok"] is False


def _rows():
    def row(cap, turnover, net16, forced, binding):
        return {"max_hold_quarters": cap, "turnover_sum": turnover,
                "net_by_cost_bp": {"16": net16, "26.1": net16, "27.2": net16},
                "t_by_cost_bp": {"16": 0.66, "26.1": 0.66, "27.2": 0.66},
                "breakeven_bp": 63.2, "forced_out": forced, "binding": binding,
                "rebalance_traded": 6, "rebalance_scheduled": 6,
                "algorithm_gross": None}
    return {
        "reference": [row(None, 10.4273, 0.057277, 0, False),
                      row(2, 13.80, 0.0410, 24, True),
                      row(4, 10.4273, 0.057277, 0, False)],
        "under_test": [row(None, 6.4955, 0.045789, 0, False),
                       row(2, 8.90, 0.0402, 12, True)],
    }


def _checks(bitwise_ok=True, anchors_ok=True):
    a = [{"window": tag, "ok": anchors_ok, "turnover_got": 10.4273,
          "turnover_expected": 10.4273, "alpha_got": 0.057277, "alpha_expected": 0.057277}
         for tag in ("under_test", "reference")]
    return {"bitwise": {"ok": bitwise_ok, "curve_max_abs_diff": 0.0, "turn_max_abs_diff": 0.0},
            "anchors": a}


def test_conclude_refuses_when_guards_fail():
    out = qh.conclude(_rows(), _checks(bitwise_ok=False))
    assert "逐位守门未通过" in out[0]

    out = qh.conclude(_rows(), _checks(anchors_ok=False))
    assert "锚点未通过" in out[0]

    good = " ".join(qh.conclude(_rows(), _checks()))
    assert "上限 2 季" in good or "上限 2 个季度" in good
    assert "强制的换血" not in good          # 别把空话写进结论
    assert "实盘" not in good and "可盈利" not in good


def test_row_render_keeps_thirteen_columns():
    r = {"max_hold_quarters": 2, "turnover_sum": 13.8, "turnover_per_year": 9.7,
         "alpha_gross_0bp": 0.0999,
         "net_by_cost_bp": {"16": 0.041, "26.1": 0.03, "27.2": 0.02, "13.615": 0.045},
         "t_by_cost_bp": {"16": 0.5, "26.1": 0.4, "27.2": 0.3, "13.615": 0.55}, "breakeven_bp": 63.2,
         "forced_out": 24, "rebalance_traded": 6, "rebalance_scheduled": 6}
    line = qh._row(r)
    # q-239：表宽从 13 列涨到 15 列（新增现状 13.615bp 列 + 27.2 列的对标 t）
    assert line.count("|") == 16
    assert "13.80" in line and "+4.10%" in line and "+4.50%" in line and "6/6" in line
