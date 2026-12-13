"""q-259 因子留一法的口径守卫（轻量、不读行情）。

真正的重活（8 因子 × 2 窗 × 18 次回测）在 `research/factor_leaveout.py` 的 run() 里，
这里只钉住四个纯函数的行为：剔除列、锚点对账、缩池候选筛选、以及渲染必须带窗口语义。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import factor_leaveout as fl  # noqa: E402


def _pieces() -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [["a", "b"], pd.date_range("2025-07-01", periods=3)], names=["code", "date"])
    return pd.DataFrame(
        {"f1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
         "f2": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
         "f3": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]}, index=idx)


def test_drop_factor_keeps_order_and_raises_on_unknown():
    pieces = _pieces()
    out = fl.drop_factor(pieces, "f2")
    assert list(out.columns) == ["f1", "f3"]
    got = fl.dfa.composite(out)
    want = (pieces["f1"] + pieces["f3"]) / 2
    pd.testing.assert_series_equal(got, want, check_names=False)
    with pytest.raises(KeyError):
        fl.drop_factor(pieces, "nope")


def test_check_anchors_pass_and_fail():
    base = dict(fl.ANCHORS)
    fl.check_anchors(base)  # 不抛即通过
    drifted = dict(base, turnover=base["turnover"] + 0.5)
    with pytest.raises(AssertionError, match="turnover"):
        fl.check_anchors(drifted)
    drifted = dict(base, net_16bp=base["net_16bp"] - 0.01)
    with pytest.raises(AssertionError, match="net_16bp"):
        fl.check_anchors(drifted)


def test_select_candidates_only_accepts_net_up_and_turn_not_up():
    base_net, base_turn = 0.032696, 33.4192
    rows = [
        {"factor": "good", "net_16bp": 0.10, "turnover": 33.0},
        {"factor": "flat", "net_16bp": base_net, "turnover": base_turn},   # 相等算通过
        {"factor": "turn_up", "net_16bp": 0.10, "turnover": 33.5},
        {"factor": "net_down", "net_16bp": 0.01, "turnover": 32.0},
    ]
    assert fl.select_candidates(rows, base_net, base_turn) == ["good", "flat"]


def test_anchors_are_the_documented_values():
    # 三锚点来自 q-253 落盘的数字，改动它们等于改口径
    assert fl.ANCHORS == {"turnover": 33.4192, "score_bucket": 32.3032, "net_16bp": 0.032696}
    assert fl.UNIT_COST == 0.0016
    assert fl.WINDOWS["reference"] == ("2025-07-01", "2026-12-04")
    assert fl.WINDOWS["independent"] == ("2024-07-01", "2025-06-30")


def test_independent_window_is_strictly_before_oos():
    from scripts import oos_validate as ov
    ind_end = fl.WINDOWS["independent"][1]
    # 2024-07~2025-06 全在 OOS 起点之前，属于样本内，报告里不得称「独立前瞻」
    assert pd.Timestamp(ind_end) < pd.Timestamp(ov.OOS_START)