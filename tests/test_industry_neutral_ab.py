"""tests/test_industry_neutral_ab.py — 行业中性打分 A/B 的口径契约（q-403）

钉三件事：
1. 行业内 rank → 正态分位是单调的，且「单一行业」时等价于全市场排名（不能偷偷加行业偏向）；
2. 行业缺失 / 单一成员 / 样本不足 三种脏数据都要有确定行为，不许抛异常、不许丢票；
3. 行业暴露（L1）与同分破平的口径固定，报告里的数字要能从这里复算。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ab = _load("industry_neutral_ab_under_test", "strategy_lab/industry_neutral_ab.py")

IMAP = {
    "A1": "银行", "A2": "银行", "A3": "银行", "A4": "银行",
    "B1": "半导体", "B2": "半导体",
    "C1": "钢铁",          # 单一成员行业
    # D1 故意不给行业归属 → UNKNOWN
}


# ---------------------------------------------------------------- 分位映射

def test_scores_are_monotone_within_industry():
    ranked = ["A1", "A2", "A3", "A4"]
    z = ab.industry_quantile_scores(ranked, IMAP)
    assert z["A1"] > z["A2"] > z["A3"] > z["A4"]


def test_scores_match_normal_quantile_exactly():
    ranked = ["A1", "A2", "A3", "A4"]
    z = ab.industry_quantile_scores(ranked, IMAP)
    nd = NormalDist()
    assert abs(z["A1"] - nd.inv_cdf(3.5 / 4)) < 1e-12
    assert abs(z["A4"] - nd.inv_cdf(0.5 / 4)) < 1e-12


def test_single_industry_is_identical_to_market_rank():
    """全池只有一个行业时，行业相对分位与全市场排名同序 —— 不允许引入额外偏向。"""
    ranked = ["A1", "A2", "A3", "A4"]
    imap = {c: "银行" for c in ranked}
    z = ab.industry_quantile_scores(ranked, imap)
    assert sorted(z, key=lambda c: -z[c]) == ranked
    assert ab.industry_picks(ranked, imap, top_n=2) == ["A1", "A2"]


def test_missing_industry_goes_to_unknown_and_is_not_dropped():
    ranked = ["A1", "D1", "A2"]
    z = ab.industry_quantile_scores(ranked, IMAP)
    assert "D1" in z and z["D1"] == 0.0          # UNKNOWN 里只有它一个 → 中位 0 分
    picks = ab.industry_picks(ranked, IMAP, top_n=3)
    assert set(picks) == {"A1", "D1", "A2"}      # 三只票都还在
    assert picks[0] == "A1"


def test_single_member_industry_scores_zero():
    ranked = ["A1", "A2", "C1"]
    z = ab.industry_quantile_scores(ranked, IMAP)
    assert z["C1"] == 0.0                        # n=1 的行业不偏不倚，不报错
    # 单成员行业落在中间：银行第 1 名 +0.674 > 0 > 银行第 2 名 -0.674
    assert z["A1"] > z["C1"] > z["A2"]


def test_thin_industry_still_bounded():
    """只有 2 只票的行业：分位是 ±0.6745，不会因为样本少就拿到无穷分。"""
    ranked = ["B1", "B2", "A1", "A2", "A3", "A4"]
    z = ab.industry_quantile_scores(ranked, IMAP)
    assert abs(z["B1"] - 0.6744897502) < 1e-6
    assert abs(z["B2"] + 0.6744897502) < 1e-6
    assert all(abs(v) < 3 for v in z.values())


# ---------------------------------------------------------------- 取票

def test_picks_respect_top_n_and_eligibility():
    ranked = ["A1", "B1", "A2", "B2", "A3", "A4", "C1", "D1"]
    picks = ab.industry_picks(ranked, IMAP, top_n=4)
    assert len(picks) == 4
    assert len(set(picks)) == 4
    picks2 = ab.industry_picks(ranked, IMAP, top_n=4, eligible=set(ranked) - {"B1", "A1"})
    assert "B1" not in picks2 and "A1" not in picks2


def test_ties_break_by_market_rank_deterministically():
    """UNKNOWN 里两只票 n=2 → ±0.674，单成员行业只得 0 分；同分按全市场名次破平。"""
    ranked = ["D1", "A1", "D2"]
    imap = {"A1": "银行"}                        # D1/D2 进 UNKNOWN（n=2），A1 单独一家（n=1）
    assert ab.industry_picks(ranked, imap, top_n=3) == ["D1", "A1", "D2"]
    assert ab.industry_picks(ranked, imap, top_n=3) == ab.industry_picks(ranked, imap, top_n=3)


# ---------------------------------------------------------------- 行业暴露

def test_industry_dev_zero_when_matching_pool_weights():
    from collections import Counter
    pool = Counter({"银行": 4, "半导体": 2})
    picks = ["A1", "A2", "B1"]                   # 4:2 池 → 3 个名额应 2:1
    assert ab.industry_dev(picks, IMAP, pool, top_n=3) == 0.0


def test_industry_dev_max_when_disjoint():
    from collections import Counter
    pool = Counter({"银行": 3})
    assert ab.industry_dev(["B1", "B2"], IMAP, pool, top_n=2) == 2.0


def test_industry_dev_handles_empty_inputs():
    from collections import Counter
    assert ab.industry_dev([], IMAP, Counter({"银行": 3}), top_n=3) == 0.0
    assert ab.industry_dev(["A1"], IMAP, Counter(), top_n=1) == 0.0


# ---------------------------------------------------------------- 判据

def test_verdict_paths():
    assert ab.verdict({"alpha_annual": 0.057}, {"alpha_annual": -0.01, "t_stat": -0.14})["code"] == "no_gain"
    assert ab.verdict({"alpha_annual": 0.01}, {"alpha_annual": 0.05, "t_stat": 0.9})["code"] == "candidate"
    assert ab.verdict({"alpha_annual": 0.02}, {"alpha_annual": 0.03, "t_stat": 0.2})["code"] == "unclear"
