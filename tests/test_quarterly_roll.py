"""季度滚动窗口稳健性的口径守门（q-115）。

合成数据只验机制：6 个月窗口能切出 ≥10 段、符号翻转/少数派统计正确、
符号不稳时必须写「降频未获证，只是换手省下来了」。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import quarterly_roll as qr  # noqa: E402


def test_window_slices_are_monthly_and_long_enough():
    dates = pd.bdate_range("2025-07-01", "2026-12-04")
    wins = qr.window_slices(dates)
    assert len(wins) >= qr.MIN_WINDOWS
    for i0, i1 in wins:
        assert i1 > i0
        assert (dates[i1] - dates[i0]).days >= 150
        assert i1 - i0 + 1 >= qr.MIN_WIN_DAYS


def test_flip_stats_counts_changes_and_minority():
    st = qr.flip_stats([1, 1, 1, -1, -1, -1])
    assert st["changes"] == 1
    assert st["minority_share"] == 0.5
    assert st["positive"] == 3 and st["negative"] == 3
    assert st["segments"] == 6


def _row(start: str, sign: int) -> dict:
    net = {f"{c:g}": (0.02 if sign > 0 else -0.02) for c in qr.COSTS_BP}
    return {"start": start, "end": start, "days": 120, "turnover": 2.0,
            "strat_ret": 0.05, "bench_ret": 0.03, "net_by_cost_bp": net}


def test_unstable_signs_forbid_the_full_window_conclusion():
    starts = [f"2025-{m:02d}-01" for m in range(7, 13)] + [f"2026-{m:02d}-01" for m in range(1, 7)]
    rows = [_row(s, 1 if i % 2 == 0 else -1) for i, s in enumerate(starts)]
    out = qr.conclude(rows)
    text = " ".join(out)
    assert "降频未获证，只是换手省下来了" in text
    assert "不能当结论" in text


def test_stable_signs_still_refuse_to_claim_降频更优():
    starts = [f"2025-{m:02d}-01" for m in range(7, 13)] + [f"2026-{m:02d}-01" for m in range(1, 7)]
    rows = [_row(s, 1) for s in starts]
    out = qr.conclude(rows)
    text = " ".join(out)
    assert "符号较稳" in text
    assert "不能当降频更优的证明" in text
