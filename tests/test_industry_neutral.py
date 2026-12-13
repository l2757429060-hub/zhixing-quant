"""tests/test_industry_neutral.py — 行业中性化的名额分配、取票与判决口径（q-162）。

守四件事：

1. 名额分配必须是「池内占比 × 30 + 最大余数法」，合计恒等于 30（不能多也不能少）；
2. 取票在行业内部按当日排名，行业票数不足时用全局排名补齐并如实计数；
3. 判决三分支（tilt_only / residual / unclear）按阈值切换，措辞不能把噪声说成 alpha；
4. 门槛未过（NAV 对账或 q-086 复现失败）时报告 BLOCKED，不出对比表。
"""
from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("industry_neutral_under_test",
                                               ROOT / "research" / "industry_neutral.py")
ind = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ind)


def test_pool_quotas_sum_to_top_n_and_uses_largest_remainder():
    quotas = ind.pool_quotas(Counter({"A": 153, "B": 147}), top_n=10)
    assert sum(quotas.values()) == 10
    assert quotas == {"A": 5, "B": 5}          # 5.1/4.9 → 余位按小数部分给 B，floor 后各 5

    quotas = ind.pool_quotas(Counter({"半导体": 40, "医药": 40, "钢铁": 20}), top_n=30)
    assert sum(quotas.values()) == 30
    assert quotas["钢铁"] % 1 == 0

    assert ind.pool_quotas(Counter(), top_n=30) == {}


def test_pool_quotas_keeps_tiny_industries_when_remainder_wins():
    """占比不到 1/30 的行业也可能拿到 1 个名额（最大余数），不能被 floor 直接抹掉。"""
    quotas = ind.pool_quotas(Counter({"big": 290, "tiny": 10}), top_n=30)
    assert sum(quotas.values()) == 30
    assert quotas["tiny"] == 1


def test_neutral_picks_respects_industry_order():
    imap = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B"}
    rankings = ["b2", "a1", "b1", "a2", "a3"]
    picks, short = ind.neutral_picks(rankings, imap, {"A": 2, "B": 1})
    assert picks == ["a1", "a2", "b2"]   # 行业内按排名，不按全局顺序；总数=名额
    assert short == 0


def test_neutral_picks_fills_shortfall_by_global_rank_and_counts_it():
    imap = {"a1": "A", "b1": "B", "b2": "B"}
    picks, short = ind.neutral_picks(["b1", "b2", "a1"], imap, {"A": 2, "B": 1})
    assert picks == ["a1", "b1", "b2"]    # A 只取到 a1（差 1），B 取 b1，末位用全局排名 b2 补
    assert short == 1 and len(picks) == 3


def test_verdict_branches_and_wording():
    tilt = ind.verdict(0.0573, -0.0116, -0.144)
    assert tilt["code"] == "tilt_only" and "+5.73%" in tilt["text"] and "-1.16%" in tilt["text"]

    residual = ind.verdict(0.0573, 0.0310, 0.90)
    assert residual["code"] == "residual" and "不是 alpha" not in residual["text"]
    assert "不能当 alpha" in residual["text"]

    unclear = ind.verdict(0.0573, 0.0150, 0.55)
    assert unclear["code"] == "unclear" and "只记账" in unclear["text"]


def test_industry_dev_zero_when_matching_pool_and_positive_otherwise():
    pool = Counter({"A": 100, "B": 200})
    imap = {f"a{i}": "A" for i in range(10)} | {f"b{i}": "B" for i in range(20)}
    picks = [f"a{i}" for i in range(10)] + [f"b{i}" for i in range(20)]
    assert ind.industry_dev(picks[:30], imap, pool) == pytest.approx(0.0)

    only_a = [f"a{i}" for i in range(10)] + [f"a{i}" for i in range(10)] + [f"a{i}" for i in range(10)]
    dev = ind.industry_dev(only_a, imap, pool)
    assert dev == pytest.approx(1.3333, abs=1e-3)


def _payload(*, parity=True, landed=True) -> dict:
    block = lambda a0, a16, t16, a27, ret, turn, a136=0.0379, t136=0.36: {   # noqa: E731
        "0.0": {"alpha_annual": a0, "t_stat": t16},
        "16.0": {"alpha_annual": a16, "t_stat": t16, "annualized_return": ret,
                 "turnover_sum": turn, "n_months": 17},
        "27.2": {"alpha_annual": a27, "t_stat": t16},
        "13.615": {"alpha_annual": a136, "t_stat": t136, "n_months": 17},
    }
    return {
        "meta": {"generated_at": "2026-12-07T01:40:00+08:00",
                 "window": ["2025-07-01", "2026-12-04"], "n_codes": 300,
                 "top_n": 30, "period": 3, "costs_bp": [0.0, 16.0, 27.2, 13.615],
                 "promotion_allowed": False},
        "gate": {"parity": {"curve_max_abs_diff": 0.0, "turnover_max_abs_diff": 0.0,
                            "ok": parity},
                 "landed": {"passed": landed, "checks": {"alpha_16": landed, "t_16": landed,
                                                         "turnover_16": landed}}},
        "quotas": {"A": 2, "B": 1},
        "structure": {"overlap_actual_vs_neutral": [19, 18], "fill_by_global_rank": [0, 0],
                      "dev_actual": [0.88, 0.9], "dev_neutral": [0.4, 0.4]},
        "actual": block(0.0659, 0.0573, 0.661, 0.0512, 0.1088, 10.4273),
        "neutral": block(-0.0034, -0.0116, -0.144, -0.0174, 0.0367, 10.1177),
        "verdict": ind.verdict(0.0573, -0.0116, -0.144),
    }


def test_render_shows_both_rows_and_conclusion():
    text = ind.render(_payload())
    assert "| 原始季度 | +6.59% | +3.79% | 0.360 | +5.73% | 0.661 | +5.12% |" in text
    assert "| 行业中性 | -0.34% | +3.79% | 0.360 | -1.16% | -0.144 | -1.74% |" in text
    assert "季度超额几乎全部来自行业配比" in text
    assert "合计 3 个名额" in text
    assert "13.615bp 超额(现状)" in text and "旧乘子·对照" in text and "已重跑" in text


def test_render_blocks_when_parity_or_landed_fails():
    for kw in ({"parity": False}, {"landed": False}):
        text = ind.render(_payload(**kw))
        assert "BLOCKED" in text
        assert "| 口径 |" not in text
        assert "季度超额几乎全部来自行业配比" not in text
