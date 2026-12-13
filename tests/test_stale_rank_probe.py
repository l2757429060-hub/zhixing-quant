"""老仓画像（q-187）的口径守门。

不跑真实数据，只钉住五件会改结论的事：
1. 名单切分必须互斥：老仓 = 上一季也在、这次还在；新进 = 只在这次；
2. 「下一季收益」是两端收盘价比值，任一端缺失/停牌即剔除，不许当 0 收益；
3. 任一组 <5 票的季度必须单列，不并入合并统计与 bootstrap；
4. 配对 block bootstrap 固定种子后必须逐位复现，且块数 = 合格季度数；
5. 名单守门失败时结论必须拒绝输出；报告必须自证「样本内、promotion_allowed=false」。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import stale_rank_probe as srp  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _mkt(codes: dict[str, float], days: int = 120) -> "hb.Market":
    """每个代码一条固定日收益的价格路径；分组由测试手工给 entries，factor 仅用于建 Market。"""
    dates = list(pd.bdate_range("2024-01-02", periods=days))
    rows = []
    for k, (code, rate) in enumerate(codes.items()):
        price = 10.0 * (1.0 + rate) ** np.arange(days)
        for i, d in enumerate(dates):
            rows.append({"date": d, "code": code, "factor": float(len(codes) - k),
                         "close": float(price[i])})
    return hb.Market.from_panel(pd.DataFrame(rows))


def _run(idxs: list[int], entries: list[list[str]]) -> dict:
    return {"idxs": idxs, "entries": entries}


# ------------------------------------------------------------------ 分组
def test_split_names_is_disjoint_and_ordered():
    old, new = srp.split_names(["A", "B", "C"], ["B", "C", "D", "E"])
    assert old == ["B", "C"]
    assert new == ["D", "E"]
    assert set(old) & set(new) == set()
    # 上一季名单为空（建仓日）→ 全部算新进，不产生「老仓」
    assert srp.split_names([], ["A", "B"]) == ([], ["A", "B"])


def test_hold_streak_counts_consecutive_quarters_only():
    entries = [["A", "B"], ["A", "C"], ["A", "C"], ["B", "C"]]
    assert srp.hold_streak(entries, 0, "A") == 1
    assert srp.hold_streak(entries, 2, "A") == 3
    assert srp.hold_streak(entries, 2, "C") == 2      # 第 0 季断过，从第 1 季重新数
    assert srp.hold_streak(entries, 3, "C") == 3
    assert srp.hold_streak(entries, 3, "B") == 1


# ------------------------------------------------------------------ 收益
def test_window_return_is_price_ratio_and_rejects_bad_ends():
    mkt = _mkt({"A": 0.01, "B": 0.0})
    i, j = 10, 40
    assert srp.window_return(mkt, i, j, "A") == pytest.approx(1.01 ** 30 - 1.0, rel=1e-12)
    assert srp.window_return(mkt, i, j, "NOPE") is None
    mkt.price = mkt.price.copy()                   # Market 的价格矩阵是只读视图
    mkt.price[j, mkt.cidx["B"]] = np.nan           # 下一季调仓日停牌/缺价
    assert srp.window_return(mkt, i, j, "B") is None
    got, missing = srp.group_returns(mkt, i, j, ["A", "B"])
    assert got["A"] == pytest.approx(1.01 ** 30 - 1.0, rel=1e-12)
    assert "B" in missing and "A" not in missing


def test_pool_mean_return_uses_only_computable_names():
    mkt = _mkt({"A": 0.01, "B": 0.0})
    i, j = 10, 40
    mkt.price = mkt.price.copy()
    mkt.price[j, mkt.cidx["B"]] = np.nan
    # 缺价的票不进基准，否则会把「算不出来」当成 0 收益，拉低基准
    assert srp.pool_mean_return(mkt, i, j) == pytest.approx(1.01 ** 30 - 1.0, rel=1e-12)


# ------------------------------------------------------------------ 逐季与小样本
def test_quarter_rows_skip_first_and_last_snapshot():
    mkt = _mkt({f"S{k}": 0.0 for k in range(6)})
    idxs = [0, 20, 40, 60, 80]
    entries = [["S0", "S1", "S2"], ["S0", "S1", "S2"], ["S0", "S3", "S4"],
               ["S0", "S1", "S2"], ["S0", "S1", "S2"]]
    rows = srp.quarter_rows(mkt, _run(idxs, entries), min_group=1)
    # k=1,2,3 可比；k=0 没有上一季、k=4 没有下一季
    assert len(rows) == 3
    first = rows[0]
    assert first["prev_date"] == str(mkt.dates[0].date())
    assert first["next_date"] == str(mkt.dates[40].date())
    assert first["n_old"] == 3 and first["n_new"] == 0
    assert first["diff_mean"] is None               # 没有新进组，不给差值
    second = rows[1]
    assert second["n_old"] == 1 and second["n_new"] == 2
    assert srp.split_names(entries[1], entries[2]) == (["S0"], ["S3", "S4"])


def test_small_group_quarters_are_listed_not_merged():
    mkt = _mkt({f"S{k}": 0.001 * k for k in range(8)})
    idxs = [0, 20, 40]
    entries = [
        ["S0", "S1", "S2", "S3", "S4"],                  # 上一季
        ["S0", "S1", "S2", "S3", "S4", "S5"],             # old=5, new=1 → 新进不足 5
        ["S0", "S1", "S2", "S3", "S4", "S5"],
    ]
    rows = srp.quarter_rows(mkt, _run(idxs, entries), min_group=5)
    agg = srp.aggregate(rows, min_group=5)
    assert agg["n_quarters_total"] == 1
    assert agg["n_quarters_valid"] == 0
    assert agg["small_quarters"] == [rows[0]["quarter"]]
    assert agg["old"]["n"] == 0 and agg["new"]["n"] == 0
    assert agg["bootstrap"]["n_blocks"] == 0


def test_aggregate_pools_only_valid_quarters():
    mkt = _mkt({f"S{k}": 0.002 * (k % 3) for k in range(12)})
    idxs = [0, 20, 40, 60]
    entries = [
        ["S0", "S1", "S2", "S3", "S4", "S5"],
        ["S0", "S1", "S2", "S6", "S7", "S8"],       # old=S0..2 (3)，new=S6..8 (3)
        ["S0", "S1", "S2", "S9", "S10", "S11"],     # old=3，new=3
    ]
    rows = srp.quarter_rows(mkt, _run(idxs, entries), min_group=3)
    agg = srp.aggregate(rows, min_group=3)
    assert agg["n_quarters_valid"] == 2
    assert agg["old"]["n"] == 6 and agg["new"]["n"] == 6
    assert len(agg["diff_by_quarter"]) == 2
    assert agg["bootstrap"]["n_blocks"] == 2
    for d in agg["diff_by_quarter"]:
        assert d["diff"] is not None


# ------------------------------------------------------------------ bootstrap
def test_block_bootstrap_is_reproducible_and_filters_none():
    diffs = [0.01, -0.005, 0.02, None, 0.0]
    a = srp.block_bootstrap_paired(diffs, n_iter=200, seed=7)
    b = srp.block_bootstrap_paired(diffs, n_iter=200, seed=7)
    assert a == b                                     # 同种子逐位复现
    assert a["n_blocks"] == 4                         # None 不进块
    assert a["lo"] < a["hi"]
    assert a["width"] == pytest.approx(a["hi"] - a["lo"], rel=1e-12)
    assert 0.0 <= a["share_le_zero"] <= 1.0
    c = srp.block_bootstrap_paired(diffs, n_iter=200, seed=8)
    assert abs(c["lo"] - a["lo"]) > 1e-15
    empty = srp.block_bootstrap_paired([None, None], n_iter=10, seed=1)
    assert empty["n_blocks"] == 0 and empty["lo"] is None


def test_bootstrap_interval_collapses_to_point_with_single_block():
    b = srp.block_bootstrap_paired([0.03], n_iter=50, seed=3)
    assert b["lo"] == pytest.approx(0.03) and b["hi"] == pytest.approx(0.03)
    assert b["share_le_zero"] == 0.0


# ------------------------------------------------------------------ 守门与结论
def test_gate_failure_refuses_conclusion():
    payload = {"gate": {"reference": {"ok": False, "window": ["a", "b"]},
                        "under_test": {"ok": True, "window": ["c", "d"]}},
               "windows": {}, "combined": {}}
    out = srp.conclude(payload)
    assert len(out) == 1
    assert "名单守门未通过" in out[0]
    assert "作废" in out[0]


def test_render_marks_sample_in_and_no_promotion():
    mkt = _mkt({f"S{k}": 0.001 for k in range(12)})
    idxs = [0, 20, 40, 60]
    entries = [
        ["S0", "S1", "S2", "S3", "S4", "S5"],
        ["S0", "S1", "S2", "S6", "S7", "S8"],
        ["S0", "S1", "S2", "S9", "S10", "S11"],
    ]
    rows = srp.quarter_rows(mkt, _run(idxs, entries), min_group=3)
    agg = srp.aggregate(rows, min_group=3)
    blk = {"window": ["2024-07-01", "2025-06-30"], "n_codes": 12,
           "rebalance_months": ["2024-07", "2024-10", "2025-01"],
           "rows": [srp._public(r) for r in rows], "summary": agg}
    gate = {"ok": True, "window": blk["window"], "n_entries": len(idxs),
            "n_days": len(mkt.dates), "curve_rel_diff": 0.0, "turn_diff": 0.0,
            "rebalance_months": blk["rebalance_months"]}
    payload = {
        "meta": {"run_at": "2026-12-07T00:00:00+08:00", "top_n": 30, "n_factors": 7,
                 "promotion_allowed": False, "limitations": ["样本内，不得实盘"]},
        "gate": {"reference": gate, "under_test": gate},
        "windows": {"reference": blk, "under_test": blk},
        "combined": agg, "conclusion": ["x"],
    }
    text = srp.render(payload)
    assert "promotion_allowed=false" in text
    assert "样本内" in text
    assert "2024-10" in text
    assert "小样本季度单列" in text
    assert "0 成本" in text
