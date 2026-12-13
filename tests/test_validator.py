"""DataValidator 分层抽样（q-063）：同一天可复现、跨日换一批、四板块都有覆盖。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_sources.validator import stratified_sample  # noqa: E402


def universe(n_per_stratum=90):
    codes = []
    for prefix in ("000", "300", "600", "830"):
        codes += [f"{prefix}{i:03d}.SZ" for i in range(n_per_stratum)]
    codes += [f"900{i:03d}.SH" for i in range(20)]  # B 股：落 other 桶
    return codes


def prefixes(sample):
    return {c[:1] for c in sample}


def test_same_day_is_reproducible():
    codes = universe()
    a = stratified_sample(codes, 30, "2026-12-04")
    b = stratified_sample(codes, 30, "2026-12-04")
    assert a == b


def test_different_day_changes_sample():
    codes = universe()
    a = stratified_sample(codes, 30, "2026-12-04")
    b = stratified_sample(codes, 30, "2026-12-05")
    assert a != b


def test_all_four_prefixes_covered():
    sample = stratified_sample(universe(), 30, "2026-12-04")
    assert len(sample) == 30
    assert {"0", "3", "6", "8"} <= prefixes(sample)
    # 四个主板各 7~8 只，other 桶不抢主板配额
    assert sum(1 for c in sample if c[:1] == "0") >= 7


def test_small_universe_returns_everything():
    codes = ["000001.SZ", "300750.SZ", "600519.SH"]
    assert stratified_sample(codes, 30, "2026-12-04") == sorted(codes)


def test_missing_stratum_redistributes_quota():
    codes = [f"600{i:03d}.SH" for i in range(50)] + [f"830{i:03d}.BJ" for i in range(10)]
    sample = stratified_sample(codes, 20, "2026-12-04")
    assert len(sample) == 20
    assert {"6", "8"} <= prefixes(sample)


def test_zero_or_empty_is_safe():
    assert stratified_sample([], 30, "2026-12-04") == []
    assert stratified_sample(["600519.SH"], 0, "2026-12-04") == []
