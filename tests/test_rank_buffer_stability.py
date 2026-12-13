"""research/rank_buffer_stability.py 的单测：只看纯函数的口径对不对。

不碰真数据（真数据 = 24 秒 + 依赖 oos_ledger），用合成名次矩阵把三件事钉死：
    1. `_top_set` 取的是名次**最小**的 top_n（名次越小越好，和分数方向相反）；
    2. `bucket_stats` / `exit_profile` 的条件概率分母只算两日都有值的票；
    3. `buffer_sim` 在名次完全静止时只记一次建仓（换手 1.0、多留 0），
       且 cap 放宽不会凭空制造换手——这两种退化情形是判断重放逻辑有没有写反的最快方式。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import rank_buffer_stability as rb  # noqa: E402


def _static_ranks(n_dates: int = 40, n_codes: int = 40) -> pd.DataFrame:
    """名次完全静止：每只票始终是同一个名次。"""
    idx = pd.date_range("2026-01-01", periods=n_dates, freq="B")
    cols = [f"S{i:02d}" for i in range(n_codes)]
    data = np.tile(np.arange(1, n_codes + 1, dtype=float), (n_dates, 1))
    return pd.DataFrame(data, index=idx, columns=cols)


def test_top_set_takes_smallest_rank():
    row = np.array([5.0, 1.0, 3.0, np.nan, 2.0, 4.0])
    assert rb._top_set(row, 2) == {1, 4}      # 名次 1（列1）与名次 2（列4）
    assert rb._top_set(row, 3) == {1, 2, 4}
    assert rb._top_set(np.array([np.nan, np.nan]), 2) == set()


def test_bucket_stats_static_ranking():
    ranks = _static_ranks()
    stats = rb.bucket_stats(ranks, horizons=(1,))
    core = stats["1-10"]["h1"]
    band = stats["25-30"]["h1"]
    # 名次静止时核心永远在前 30；边界 25–30 也仍在前 30（名次没动），但在 35 以内也一样；
    # 31–35 永远进不了前 30——三个断言分别钉住「≤30」「≤35」「31+」的边界归属
    assert core["p_le30"] == 1.0
    assert band["p_le30"] == 1.0
    assert band["p_le35"] == 1.0
    assert stats["31-35"]["h1"]["p_le30"] == 0.0
    assert band["median_delta"] == 0.0
    assert core["n"] == 10 * (len(ranks) - 1)


def test_bucket_stats_ignores_missing():
    ranks = _static_ranks()
    ranks.iloc[5:, 0] = np.nan          # 名次 1 的票后半段缺数据
    stats = rb.bucket_stats(ranks, horizons=(1,))
    core = stats["1-10"]["h1"]
    # 缺数据不算「跌出」：分母少了这些配对，但留存率仍是 100%
    assert core["p_le30"] == 1.0
    assert core["n"] < 10 * (len(ranks) - 1)


def test_buffer_sim_static_is_free():
    ranks = _static_ranks()
    for cap in (30, 45, 60):
        sim = rb.buffer_sim(ranks, cap, step=10, top_n=30)
        assert sim["turn_sum"] == 1.0            # 只有首次建仓
        assert sim["extra_kept"] == 0
        assert sim["extra_kept_per_rebalance"] == 0.0


def test_buffer_sim_counts_extra_kept_within_cap():
    """调仓日「老票跌出前 30 但仍在带内」：cap=40 时留下（多留 1、零换手），
    cap=30 时照常卖出并补进新票（换手 2/30）——这是缓冲带语义的最小可判样本。"""
    ranks = _static_ranks()
    ranks.iloc[10, 0] = 32.0        # 原第 1 名跌到 32 名（跌出前 30、仍在 40 名带内）
    ranks.iloc[10, 31] = 1.0        # 原 32 名的票顶上来当第 1 名（新进前 30 的那只）
    base = rb.buffer_sim(ranks, 30, step=10, top_n=30)
    wide = rb.buffer_sim(ranks, 40, step=10, top_n=30)
    # 建仓 1.0 之后，第 10 日一进一出、第 20 日名次回归又一进一出 → 共 4/30
    assert base["turn_sum"] == round(1.0 + 4 / 30, 4)
    assert wide["turn_sum"] == 1.0                      # 留下的票占满 30 个位，不买新票
    assert wide["extra_kept"] == 1
    assert base["extra_kept"] == 0


def test_exit_profile_static_has_no_exit():
    ranks = _static_ranks()
    ex = rb.exit_profile(ranks, horizons=(1,), top_n=30)
    assert ex["1"]["n_exit"] == 0


def test_band_grid_flags_theoretical_ceiling():
    ranks = _static_ranks()
    ex = rb.exit_profile(ranks, horizons=(10,), top_n=30)
    grid = rb.band_grid(ranks, rb.KEEP_CAPS, step=10, top_n=30, exit_row=ex.get("10"))
    rows = {r["cap"]: r for r in grid["rows"]}
    # 没有出场票 → 理论可救应是 0 而不是 None（否则报表会写成分母缺失）
    assert rows[60]["theoretical_extra_per_rebalance"] == 0.0
    assert grid["reconcile"]["ok"] is False     # base 换手 1.0 ≠ 31.27，对账必须拒绝
