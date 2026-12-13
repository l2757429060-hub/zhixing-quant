"""tests/test_size_neutral_ir.py — q-445 市值中性增量逐期分布的单测

覆盖点：
- 分桶：等频、边界（同市值按代码破平）、市值无效不进桶、k>n、单只票；
- 桶内分位：单调递减、缺失票不给分、单票桶得 0；
- 取名单：top_n 截断、eligible 过滤、同分按全市场名次破平；
- 桶宽计数与 L1 偏离（完全一致 0、完全错开 2）；
- 桶权重：桶外票记 -1、不丢票；
- 配置效应：两臂同权重为 0、方向符号；
- 累计路径：算术累加；
- 判决：carried_by_few / broad / mixed 三条分支。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategy_lab import size_neutral_ir as sz  # noqa: E402


# ---------------------------------------------------------------- 分桶
def test_size_buckets_equal_frequency():
    caps = {f"S{i:02d}": float(i + 1) for i in range(30)}
    buckets = sz.size_buckets(caps, k=10)
    counts = sz.bucket_counts(buckets, k=10)
    assert sorted(counts.values()) == [3] * 10
    assert buckets["S00"] == 0 and buckets["S29"] == 9


def test_size_buckets_remainder_goes_to_lower_buckets():
    caps = {f"S{i}": float(i + 1) for i in range(7)}
    buckets = sz.size_buckets(caps, k=3)
    counts = sz.bucket_counts(buckets, k=3)
    # 7 只分 3 桶：3/2/2（前面的桶多一只），且每桶落差 ≤1
    assert counts == {0: 3, 1: 2, 2: 2}


def test_size_buckets_tie_breaks_by_code_and_ignores_invalid():
    caps = {"B": 5.0, "A": 5.0, "C": 1.0, "D": 0.0, "E": -1.0}
    buckets = sz.size_buckets(caps, k=2)
    assert "D" not in buckets and "E" not in buckets
    # 有效三只：C(1) 最小；A/B 同市值按代码升序 → A 的名次在 B 之前（桶号不会比 B 大）
    assert buckets["C"] == 0
    assert buckets["A"] <= buckets["B"]
    assert sz.bucket_counts(buckets, k=2) == {0: 2, 1: 1}


def test_size_buckets_k_larger_than_n_and_empty():
    caps = {"A": 1.0, "B": 2.0}
    buckets = sz.size_buckets(caps, k=5)
    assert buckets["A"] < buckets["B"]
    assert max(buckets.values()) <= 4           # 桶号不越界
    assert sz.size_buckets({}, k=10) == {}


# ---------------------------------------------------------------- 桶内分位
def test_size_quantile_scores_monotone_within_bucket():
    caps = {f"S{i}": float(i + 1) for i in range(10)}
    buckets = sz.size_buckets(caps, k=2)
    ranked = list(reversed(sorted(caps)))        # 故意让「大市值」排前面
    z = sz.size_quantile_scores(ranked, buckets)
    by_bucket: dict[int, list[float]] = {}
    for code, score in z.items():
        by_bucket.setdefault(buckets[code], []).append(score)
    for b, scores in by_bucket.items():
        assert scores == sorted(scores, reverse=True), f"桶 {b} 分数不随名次单调递减"


def test_size_quantile_scores_skip_codes_without_bucket():
    buckets = {"A": 0, "B": 0}
    z = sz.size_quantile_scores(["A", "X", "B"], buckets)
    assert set(z) == {"A", "B"}
    assert z["A"] > z["B"]


def test_size_quantile_scores_single_member_bucket_gets_zero():
    z = sz.size_quantile_scores(["A"], {"A": 0})
    assert z["A"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- 取名单
def test_size_picks_respects_bucket_quota_and_top_n():
    caps = {f"S{i}": float(i + 1) for i in range(30)}
    buckets = sz.size_buckets(caps, k=10)
    ranked = sorted(caps)                        # 名次与市值同序
    picks = sz.size_picks(ranked, buckets, top_n=10)
    got = sz.bucket_counts({c: buckets[c] for c in picks}, k=10)
    # 10 桶各先出 1 个头部（同分按全市场名次破平）→ 取 10 只就是每桶 1 只
    assert len(picks) == 10
    assert all(v == 1 for v in got.values())
    picks30 = sz.size_picks(ranked, buckets, top_n=30)
    got30 = sz.bucket_counts({c: buckets[c] for c in picks30}, k=10)
    assert all(v == 3 for v in got30.values())   # 满 30 只时每桶恰好 3 只


def test_size_picks_filters_eligible_before_truncation():
    caps = {f"S{i}": float(i + 1) for i in range(30)}
    buckets = sz.size_buckets(caps, k=10)
    ranked = sorted(caps)
    banned = set(ranked[:5])                     # 把最小市值桶全禁掉
    picks = sz.size_picks(ranked, buckets, top_n=10, eligible=set(ranked) - banned)
    assert all(c in set(ranked) - banned for c in picks)
    assert len(picks) == 10


def test_size_picks_tie_break_by_market_rank():
    caps = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}
    buckets = {"A": 0, "C": 0, "B": 1, "D": 1}
    ranked = ["D", "C", "B", "A"]                # 全市场名次：D 最好
    picks = sz.size_picks(ranked, buckets, top_n=2)
    assert picks == ["D", "C"]                   # 两桶各出 1，同分按全市场名次


# ---------------------------------------------------------------- 结构与归因
def test_bucket_dev_zero_when_picks_match_pool():
    buckets = {f"S{i}": 0 if i < 3 else 1 for i in range(6)}
    pool = {0: 3, 1: 3}
    picks = ["S0", "S1", "S2", "S3", "S4", "S5"]     # 与池内 50/50 同分布
    assert sz.bucket_dev(picks, buckets, pool, top_n=6) == 0.0


def test_bucket_dev_one_when_picks_all_in_one_bucket():
    buckets = {f"S{i}": 0 if i < 3 else 1 for i in range(6)}
    pool = {0: 3, 1: 3}
    picks = ["S3", "S4", "S5"]                        # 全挤在桶 1，池内 50/50 → L1 = 1.0
    assert sz.bucket_dev(picks, buckets, pool, top_n=3) == 1.0


def test_bucket_weights_marks_offbucket():
    buckets = {"A": 0, "B": 0, "C": 1}
    w = sz.bucket_weights(["A", "B", "C", "Z"], buckets)
    assert w[0] == pytest.approx(0.5) and w[1] == pytest.approx(0.25)
    assert w[-1] == pytest.approx(0.25)          # 桶外票单列，不丢


def test_alloc_effect_zero_on_same_weights_and_sign():
    ret = {0: 0.10, 1: -0.02}
    assert sz.alloc_effect({0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}, ret) == 0.0
    eff = sz.alloc_effect({0: 0.7, 1: 0.3}, {0: 0.3, 1: 0.7}, ret)
    assert eff == pytest.approx(0.4 * 0.10 + (-0.4) * (-0.02))


def test_cumulative_is_arithmetic_sum():
    assert sz.cumulative([0.01, -0.03, 0.02]) == [0.01, -0.02, 0.0]
    assert sz.cumulative([]) == []


# ---------------------------------------------------------------- 判决
def _summary(total: float, share: float | None, rest3: float | None, t: float | None,
             hit: float = 0.4706) -> dict:
    return {"n": 17, "k": 3, "total_sum": total, "share": share, "hit_rate": hit,
            "rest_annual": rest3, "paired_t": t}


def test_verdict_negative_when_total_increment_not_positive():
    """总增量为负时，「前 k 期占比」没有分母意义，判决必须先说「没有正增量」。"""
    v = sz.size_verdict(_summary(-0.0196, None, -0.0625, -0.301), {"rest_annual": -0.0546})
    assert v["code"] == "negative"
    assert "没有正向增量" in v["text"]
    assert "-5.46%" in v["text"] and "-0.30" in v["text"]


def test_verdict_carried_by_few_when_share_exceeds_one_and_rest2_negative():
    v = sz.size_verdict(_summary(0.084, 2.0, -0.03, 0.5), {"rest_annual": -0.0452})
    assert v["code"] == "carried_by_few"
    assert "size" in v["text"] and "-4.52%" in v["text"]


def test_verdict_broad_when_share_small_and_rest3_positive():
    v = sz.size_verdict(_summary(0.03, 0.4, 0.01, 1.2), {"rest_annual": 0.012})
    assert v["code"] == "broad"


def test_verdict_mixed_otherwise():
    v = sz.size_verdict(_summary(0.08, 1.2, 0.02, 0.8), {"rest_annual": 0.021})
    assert v["code"] == "mixed"
    assert "0.02" not in v["text"] or v["text"].count("%") >= 2
