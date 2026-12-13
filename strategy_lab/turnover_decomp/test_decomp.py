"""拆解模块的守门测试：恒等式、Shapley 相加、变体口径。

这些测试不联网、不读全量行情，只喂合成面板——它们守的是「三块相加必须等于总量」
这类口径错误，防止报告里出现看起来很专业但加不起来的数字。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategy_lab.turnover_decomp import decomp as dc  # noqa: E402


def _synthetic(n_codes: int = 40, n_dates: int = 30, seed: int = 7) -> pd.DataFrame:
    """两个行业、分数随日期漂移的合成面板。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-07-01", periods=n_dates)
    rows = []
    for d in dates:
        drift = rng.normal(0, 0.3, n_codes)
        score = pd.Series(rng.uniform(0, 1, n_codes) + drift).rank(pct=True).to_numpy()
        for i in range(n_codes):
            code = f"{i:06d}"
            rows.append({
                "date": d, "code": code, "close": 10 + i + rng.normal(0, 0.05),
                "factor": score[i],
                "industry": "银行" if i % 2 == 0 else "电池",
                "size_x": (i / n_codes) - 0.5,
                "ep_x": 0.3 - (i / n_codes),
            })
    return pd.DataFrame(rows)


def test_三块相加等于原分数() -> None:
    parts = dc.parts_by_date(_synthetic())
    gap = (parts["p_ind"] + parts["p_style"] + parts["p_idio"] - parts["factor"]).abs().max()
    assert gap < 1e-10, f"分解恒等式破坏，最大偏差 {gap}"


def test_幅度占比相加为一() -> None:
    frame = _synthetic()
    parts = dc.parts_by_date(frame)
    dec = dc.delta_shares(parts, dc.rebalance_dates(frame))
    assert abs(sum(dec["magnitude_share"].values()) - 1.0) < 1e-5
    assert dec["n_pairs"] >= 1


def test_方差贡献归一后相加为一() -> None:
    frame = _synthetic()
    parts = dc.parts_by_date(frame)
    dec = dc.delta_shares(parts, dc.rebalance_dates(frame))
    assert abs(sum(dec["variance_contrib"].values()) - 1.0) < 1e-5


def test_shapley_三块相加等于总换手() -> None:
    sh = dc.shapley(t_base=33.0, t_ind=33.2, t_style=33.1, t_both=33.3)
    total = sh["phi_industry"] + sh["phi_style"] + sh["residual_idio"]
    assert sh["identity_holds"] is True
    assert abs(total - 33.0) < 1e-9
    assert abs(sh["share_industry"] + sh["share_style"] + sh["share_idio"] - 1.0) < 1e-9


def test_行业中性变体等于原分数减行业均值() -> None:
    frame = _synthetic()
    parts = dc.parts_by_date(frame)
    variants = dc.variant_panels(parts, frame)
    merged = parts.merge(frame[["date", "code"]], on=["date", "code"], how="left")
    expected = merged["factor"].to_numpy() - merged["p_ind"].to_numpy()
    gap = np.abs(variants["industry_neutral"].to_numpy() - expected).max()
    assert gap < 1e-9, f"行业中性口径漂移，最大偏差 {gap}"
    # 去均值后每个行业内的均值应为 0（两行业各 20 只）
    grouped = pd.DataFrame({"date": frame["date"], "ind": frame["industry"],
                            "s": variants["industry_neutral"]}).groupby(["date", "ind"])["s"].mean()
    assert float(grouped.abs().max()) < 1e-9


def test_选股重合度在自比时为一() -> None:
    frame = _synthetic(n_codes=60, n_dates=5)
    frame["copy"] = frame["factor"]
    factors = {"base": frame["factor"], "copy": frame["copy"]}
    ov = dc.pick_overlap(frame, factors, dc.rebalance_dates(frame), top_n=10)
    assert ov["copy"]["mean_overlap"] == pytest.approx(1.0)
    assert ov["copy"]["mean_rank_corr"] == pytest.approx(1.0)
