"""两窗差异诊断的口径守门（q-207）。

不跑真实数据：只验证 1) 月块切分/IC/Jaccard 这三个描述量在边界上不出错；
2) 守门对不上落盘锚点时必须作废；3) 结论与报告都标了样本内与 promotion_allowed=false。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import window_drift as wd  # noqa: E402


def test_month_blocks_cover_every_date_once():
    dates = list(pd.bdate_range("2025-01-30", "2025-03-05"))
    blocks = wd.month_blocks(dates)
    assert [b[0] for b in blocks] == ["2025-01", "2025-02", "2025-03"]
    covered = [i for _, lo, hi in blocks for i in range(lo, hi + 1)]
    assert covered == list(range(len(dates)))          # 不重不漏


def test_ic_of_is_rank_correlation_and_ignores_missing():
    f = {"A": 1.0, "B": 2.0, "C": 3.0}
    r = {"A": 0.01, "B": 0.02, "C": 0.03}
    assert wd.ic_of(f, r) == pytest.approx(1.0, abs=1e-12)
    assert wd.ic_of(f, {"A": 0.03, "B": 0.02, "C": 0.01}) == pytest.approx(-1.0, abs=1e-12)
    # C 没有前瞻收益 → 只按 A/B 两对，不足 3 对就返回 None，不硬凑
    assert wd.ic_of(f, {"A": 0.01, "B": 0.02}) is None


def test_overlap_of_is_jaccard():
    assert wd.overlap_of(["A", "B"], ["B", "C"]) == pytest.approx(1 / 3)
    assert wd.overlap_of(["A"], ["A"]) == 1.0
    assert wd.overlap_of([], ["A"]) is None


def test_corr_of_drops_non_finite_pairs():
    xs = [1.0, 2.0, 3.0, float("nan")]
    ys = [2.0, 4.0, 6.0, 99.0]
    assert wd.corr_of(xs, ys) == pytest.approx(1.0)
    assert wd.corr_of([1.0, 2.0], [1.0, 2.0]) is None     # 不足 3 对


def _reports(alpha_ref: float, alpha_und: float) -> dict:
    def one(monthly: float, ic: float, disp: float, ovl: float, t: float, anchor: float) -> dict:
        return {"window": ["x", "y"], "n_codes": 300, "top_n": 30,
                "alpha": {"alpha_annual": anchor, "mean_monthly": monthly, "t_stat": t},
                "alpha_annual_anchor": anchor,
                "rows": [],
                "summary": {"n_months": 12, "mean_excess_monthly": monthly, "hit_rate": 0.6,
                            "mean_ic": ic, "ic_positive_share": 0.7, "mean_dispersion": disp,
                            "mean_overlap": ovl, "mean_selection_eq": monthly,
                            "corr_ic_excess": 0.5, "corr_disp_excess": 0.1,
                            "annual_to_monthly_ratio": 12.0},
                "entries": 12}
    return {"reference": one(0.0056, 0.053, 0.14, 0.027, 0.31, alpha_ref),
            "under_test": one(0.0223, 0.070, 0.115, 0.049, 3.06, alpha_und)}


def test_gate_flags_anchor_mismatch():
    reps = _reports(0.067612, 0.268134)
    reps["reference"]["alpha"]["alpha_annual"] = 0.067612
    reps["under_test"]["alpha"]["alpha_annual"] = 0.26          # 差 8pp，必须拦
    g = wd.gate(reps)
    assert g[0]["ok"] is True and g[1]["ok"] is False and g[1]["diff"] > 1e-3


def test_conclude_refuses_failed_gate():
    out = wd.conclude({"gate": [{"window": "reference", "ok": False}], "reports": {}})
    assert len(out) == 1 and "作废" in out[0]


def test_conclusion_and_render_mark_in_sample():
    reps = _reports(0.067612, 0.268134)
    reps["reference"]["alpha"]["alpha_annual"] = 0.067612
    reps["under_test"]["alpha"]["alpha_annual"] = 0.268134
    payload = {"meta": {"run_at": "2026-12-07T03:00+08:00", "top_n": 30, "n_factors": 8,
                        "limitations": ["样本内"]},
               "gate": wd.gate(reps), "reports": reps, "conclusion": []}
    payload["conclusion"] = wd.conclude(payload)
    text = " ".join(payload["conclusion"])
    assert "样本内解释" in text and "外推" in text
    assert "离散度反而是" in text                       # 这版数据的反向证据必须写出来
    md = wd.render(payload)
    assert "promotion_allowed=false" in md and "参照窗" in md and "独立窗" in md
    assert "可盈利" not in md
