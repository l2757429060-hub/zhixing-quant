"""tests/test_neutral_alpha_distribution.py — q-424 行业中性增量逐期分布的单测

覆盖点：
- 逐期对齐：按月份标签相减、缺月跳过、顺序保持、四舍五入；
- 胜率：0 不算胜、空序列 None、全胜/全负；
- 最长连亏：0 中断、尾部连亏、全负、空；
- 前 k 期贡献：占比与剩余年化、k 超过期数、k=0、总增量为负时占比 None；
- 截尾均值：剔 1/2 期、剩余不足 None、k=0 退化为均值；
- 中位数年化；
- 符号检验：11/17 的精确 p、全胜、n=0；
- 配对 t：与手算一致、常数序列 None、样本不足；
- 对账闸：与 +5.90pp 对上/超容差；
- 集中度判决：carried_by_few / broad / mixed 三条分支；
- 调仓日切片：区间数 = 调仓日数 - 1、差值为两臂比值变化之差；
- 累计差值路径：算术累加。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategy_lab import neutral_alpha_distribution as nd  # noqa: E402


# ---------------------------------------------------------------- 逐期对齐
def test_period_diff_aligns_by_label_and_skips_missing():
    treat = [("2025-08", 0.02), ("2025-09", -0.01), ("2025-10", 0.05)]
    control = [("2025-08", 0.01), ("2025-10", 0.02), ("2025-11", 0.03)]
    rows = nd.period_diff(treat, control)
    assert [r["period"] for r in rows] == ["2025-08", "2025-10"]
    assert rows[0]["diff"] == pytest.approx(0.01)
    assert rows[1]["diff"] == pytest.approx(0.03)


def test_period_diff_keeps_treat_order_and_rounds():
    treat = [("b", 1 / 3), ("a", 0.5)]
    control = [("a", 0.25), ("b", 0.0)]
    rows = nd.period_diff(treat, control)
    assert [r["period"] for r in rows] == ["b", "a"]
    assert rows[0]["diff"] == pytest.approx(0.333333, abs=1e-6)


def test_period_diff_empty_when_no_overlap():
    assert nd.period_diff([("a", 0.1)], [("b", 0.2)]) == []


# ---------------------------------------------------------------- 胜率 / 连亏
def test_hit_rate_zero_is_not_win():
    assert nd.hit_rate([0.1, 0.0, -0.1]) == pytest.approx(1 / 3, abs=1e-4)


def test_hit_rate_empty_and_extremes():
    assert nd.hit_rate([]) is None
    assert nd.hit_rate([0.1, 0.2]) == 1.0
    assert nd.hit_rate([-0.1, -0.2]) == 0.0


def test_longest_loss_streak_zero_breaks_run():
    assert nd.longest_loss_streak([-0.1, -0.2, 0.0, -0.3]) == 2


def test_longest_loss_streak_tail_and_all_negative():
    assert nd.longest_loss_streak([0.1, -0.1, -0.2, -0.3]) == 3
    assert nd.longest_loss_streak([-0.1, -0.2]) == 2
    assert nd.longest_loss_streak([]) == 0
    assert nd.longest_loss_streak([0.1, 0.2]) == 0


# ---------------------------------------------------------------- 前 k 期贡献
def test_top_k_contribution_share_and_rest():
    vals = [0.07, 0.069, 0.027, -0.079, 0.002, 0.001]
    out = nd.top_k_contribution(vals, 3)
    assert out["top_sum"] == pytest.approx(0.166)
    assert out["rest_n"] == 3
    assert out["share"] == pytest.approx(0.166 / (0.166 - 0.076), rel=1e-3)
    assert out["rest_annual"] == pytest.approx(sum(vals[3:]) / 3 * 12, rel=1e-6)


def test_top_k_contribution_k_gt_n_and_zero():
    vals = [0.01, 0.02]
    out = nd.top_k_contribution(vals, 5)
    assert out["k"] == 2 and out["rest_n"] == 0 and out["rest_annual"] is None
    out0 = nd.top_k_contribution(vals, 0)
    assert out0["top_sum"] == 0.0 and out0["share"] == 0.0


def test_top_k_contribution_negative_total_has_no_share():
    out = nd.top_k_contribution([0.05, -0.2, -0.3], 2)
    assert out["share"] is None          # 分母为负，占比无意义，不许硬算
    assert out["top_sum"] == pytest.approx(-0.15)


# ---------------------------------------------------------------- 截尾 / 中位数
def test_trimmed_annual_drops_best_and_worst():
    vals = [0.07, 0.02, -0.08]
    assert nd.trimmed_annual(vals, 1) == pytest.approx(0.02 * 12)


def test_trimmed_annual_too_short_returns_none():
    assert nd.trimmed_annual([0.1, 0.2], 1) is None
    assert nd.trimmed_annual([], 1) is None


def test_trimmed_annual_k_zero_is_plain_mean():
    vals = [0.01, 0.02, 0.03]
    assert nd.trimmed_annual(vals, 0) == pytest.approx(0.02 * 12)


def test_median_annual():
    assert nd.median_annual([0.01, 0.05, 0.02]) == pytest.approx(0.02 * 12)
    assert nd.median_annual([]) is None


# ---------------------------------------------------------------- 符号检验
def test_sign_test_p_matches_binomial():
    p = nd.sign_test_p(11, 17)
    tail = sum(math.comb(17, i) for i in range(11, 18)) / 2 ** 17
    assert p == pytest.approx(min(1.0, 2 * tail), abs=1e-4)


def test_sign_test_p_extremes():
    assert nd.sign_test_p(0, 0) == 1.0
    assert nd.sign_test_p(5, 5) == pytest.approx(2 / 32, abs=1e-4)


# ---------------------------------------------------------------- 配对 t
def test_paired_t_matches_numpy():
    vals = [0.01, -0.02, 0.03, 0.005]
    t = nd.paired_t(vals)
    arr = np.asarray(vals)
    expect = arr.mean() / (arr.std(ddof=1) / math.sqrt(len(vals)))
    assert t == pytest.approx(expect, abs=1e-3)


def test_paired_t_constant_and_short():
    assert nd.paired_t([0.01, 0.01, 0.01]) is None
    assert nd.paired_t([0.01]) is None


# ---------------------------------------------------------------- 对账闸
def test_reconcile_delta_pass_and_fail():
    ok = nd.reconcile_delta([0.059 / 12] * 17)
    assert ok["ok"] is True
    bad = nd.reconcile_delta([0.06 / 12] * 17)
    assert bad["ok"] is False
    assert nd.reconcile_delta([])["ok"] is False


# ---------------------------------------------------------------- 判决分支
def _summary(share, rest_annual, rest3, t=0.6):
    return {"k": 3, "share": share, "rest_annual": rest3, "paired_t": t}


def test_verdict_carried_by_few():
    v = nd.concentration_verdict(_summary(2.0, -4.52, -7.15), {"rest_annual": -4.52})
    assert v["code"] == "carried_by_few"


def test_verdict_broad():
    v = nd.concentration_verdict(_summary(0.4, 5.0, 4.0), {"rest_annual": 5.0})
    assert v["code"] == "broad"


def test_verdict_mixed():
    v = nd.concentration_verdict(_summary(0.8, 1.0, 0.5), {"rest_annual": 1.0})
    assert v["code"] == "mixed"
    v2 = nd.concentration_verdict(_summary(None, 1.0, 0.5), {"rest_annual": 1.0})
    assert v2["code"] == "mixed"


# ---------------------------------------------------------------- 切片 / 累计
def test_interval_diff_counts_and_arithmetic():
    treat = [1.0, 1.1, 1.21]
    control = [1.0, 1.0, 1.0]
    bench = [1.0, 1.0, 1.0]
    rows = nd.interval_diff(treat, control, bench, [0, 1, 2])
    assert len(rows) == 2                     # 调仓日数 - 1
    assert rows[0]["diff"] == pytest.approx(0.1)
    assert rows[1]["diff"] == pytest.approx(0.1)


def test_cumulative_path():
    rows = [{"diff": 0.01}, {"diff": -0.02}, {"diff": 0.03}]
    assert nd._cumulative(rows) == [0.01, -0.01, 0.02]


# ---------------------------------------------------------------- 行业归因
def test_weights_by_industry_equal_and_unknown():
    imap = {"a": "半导体", "b": "半导体", "c": "医药"}
    w = nd.weights_by_industry(["a", "b", "c", "d"], imap)
    assert w["半导体"] == pytest.approx(0.5)
    assert w["医药"] == pytest.approx(0.25)
    assert w["UNKNOWN"] == pytest.approx(0.25)     # 缺归属不丢票
    assert nd.weights_by_industry([], imap) == {}


def test_alloc_effect_arithmetic_and_zero():
    wa = {"半导体": 0.1, "医药": 0.0}
    wb = {"半导体": 0.0, "医药": 0.1}
    r = {"半导体": 0.2, "医药": -0.1}
    assert nd.alloc_effect(wa, wb, r) == pytest.approx(0.03)
    assert nd.alloc_effect(wa, wa, r) == 0.0
    # 收益表缺行业时按 0 计，不抛异常
    assert nd.alloc_effect(wa, wb, {"半导体": 0.2}) == pytest.approx(0.02)
