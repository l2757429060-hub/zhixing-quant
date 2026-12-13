#!/usr/bin/env python
"""tests/test_industry_bet_attrib.py — q-437 归因口径的纯函数回归。

不加载面板、不跑回测：只钉四件事——Cariño 归属的**可加性**（逐月 Σ 桶 = 当月收益）、
置换对照保家数、月份切分、抵消表与规模桶的口径。任何一条破了，报告里的数字就不能相加。
"""
from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load():
    path = ROOT / "research" / "industry_bet_attrib.py"
    spec = importlib.util.spec_from_file_location("industry_bet_attrib", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


mod = _load()


def test_carino_additivity():
    """逐月 Σ 桶必须等于该月净值收益（Π(1+r)-1），否则不能把差值摊给行业。"""
    rets = np.array([0.010, -0.020, 0.030])
    daily = {
        "A": rets * 0.6,
        "B": rets * 0.3,
        "成本": rets * 0.1,
    }
    got = mod.carino_month_contrib(daily, [0, 1, 2], rets, np.ones(3))
    total = sum(got.values())
    expect = float(np.prod(1.0 + rets) - 1.0)
    assert total == pytest.approx(expect, abs=1e-14)


def test_carino_empty_bucket_dropped():
    rets = np.array([0.01, 0.02])
    daily = {"A": rets, "B": np.zeros(2)}
    got = mod.carino_month_contrib(daily, [0, 1], rets, np.ones(2))
    assert "B" not in got
    assert sum(got.values()) == pytest.approx(float(np.prod(1.0 + rets) - 1.0), abs=1e-14)


def test_month_groups_split_by_calendar_month():
    dates = pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-01", "2024-02-29",
                            "2024-03-01"])
    groups = mod.month_groups(dates)
    assert [len(g) for g in groups] == [2, 2, 1]
    assert groups[1] == [2, 3]


def test_permuted_map_preserves_sizes_and_unknown():
    codes = [f"{i:06d}" for i in range(20)]
    imap = {c: ("A" if i < 8 else "B" if i < 14 else "C" if i < 18 else "UNKNOWN")
            for i, c in enumerate(codes)}
    fake = mod.permuted_industry_map(imap, codes, seed=0)
    assert Counter(fake.values()) == Counter(imap.values())        # 家数（含 UNKNOWN）不变
    for c in codes:
        if imap[c] == "UNKNOWN":
            assert fake[c] == "UNKNOWN"                            # 缺行业票不参与置换
    assert fake == mod.permuted_industry_map(imap, codes, seed=0)   # 同种子可复算
    assert fake != mod.permuted_industry_map(imap, codes, seed=1)   # 换种子确实换身份


def test_top_bottom_offset_math():
    table = {"a": 0.010, "b": -0.020, "c": 0.030, "d": -0.004}
    out = mod.top_bottom(table, n=2)
    assert out["positive_sum_pp"] == pytest.approx(4.0, abs=1e-9)
    assert out["negative_sum_pp"] == pytest.approx(-2.4, abs=1e-9)
    assert out["net_pp"] == pytest.approx(1.6, abs=1e-9)
    assert out["offset_ratio"] == pytest.approx(0.6, abs=1e-9)
    assert out["top_positive"][0]["industry"] == "c"
    assert out["top_negative"][0]["industry"] == "b"


def test_size_buckets_grouping():
    counts = Counter({"a": 2, "b": 5, "c": 20, "d": 40})
    table = {"a": 0.01, "b": 0.02, "c": 0.03, "d": -0.04}
    out = mod.size_buckets(counts, table)
    assert out["1-3"]["annual_pp"] == pytest.approx(1.0)
    assert out["4-10"]["annual_pp"] == pytest.approx(2.0)
    assert out["11-30"]["annual_pp"] == pytest.approx(3.0)
    assert out["31+"]["annual_pp"] == pytest.approx(-4.0)


def test_cross_section_corr_sign():
    a = {"x": 1.0, "y": 2.0, "z": 3.0}
    b = {"x": -1.0, "y": -2.0, "z": -3.0}
    assert mod.cross_section_corr(a, b) == pytest.approx(-1.0, abs=1e-12)
    assert mod.cross_section_corr({"x": 1.0}, {"x": 1.0}) is None      # 样本不足不编数


def test_period_stats_concentration():
    pairs = [("2024-01", 0.03), ("2024-02", 0.02), ("2024-03", -0.01)]
    st = mod.period_stats(pairs)
    assert st["n"] == 3
    assert st["top2_sum"] == pytest.approx(0.05, abs=1e-9)
    assert st["top2_share_of_total_pct"] == pytest.approx(125.0, abs=1e-6)
    assert st["top2_names"] == ["2024-01", "2024-02"]
    assert st["n_positive"] == 2 and st["n_negative"] == 1
