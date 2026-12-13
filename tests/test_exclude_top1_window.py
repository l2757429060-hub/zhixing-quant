"""tests/test_exclude_top1_window.py — 剔除 top1 的 2024 窗复验（q-284）。

守五件事：

1. 窗口切片：面板只含 [start, end]，首日恰是 start（预热段不外泄进统计）；
2. 基准路径没被改写：`baseline` 与 `combo_cohort.buyhold_nav` 逐位相等；
3. 本窗算术上限：单票贡献 ≤ 总换手、份额在 (0, 1]，且路径总换手与组合路径≈0 差；
4. 结论判据：只有「省换手 < 算术上限的 30% + 两窗净超额都下降」才算结构性；
   没有参照窗时不得宣称结构性；
5. 真实面板：2024-07~2025-06 能建出来（同一批 8 个因子、293 只候选），
   且**不做** 2025-26 窗的 33.4192 / 3.2696% 锚点对账（本窗只记录自己的基准）。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import exclude_top1 as et
from research import exclude_top1_window as w
from scripts import combo_cohort as cc
from scripts import oos_validate as ov

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (ROOT / "data").exists()
HAS_RESULTS = (ROOT / "reports" / "oos_ledger_2026_results.json").exists()
START = w.WINDOW[0]


def _panel(n_codes: int = 40, days: int = 140) -> pd.DataFrame:
    """价格上行、因子随时间轮转的合成面板（日期从 2024-07-01 起）。"""
    dates = pd.bdate_range(START, periods=days)
    rows: list[dict] = []
    for c in range(n_codes):
        code = f"{c:06d}"
        price = 10.0
        for i, d in enumerate(dates):
            price *= 1.001
            rows.append({
                "date": d, "code": code, "name": f"测试{code}",
                "open": price, "high": price, "low": price, "close": price,
                "volume": 1e6, "amount": 1e7, "turnover": 1.0,
                "ret": 0.001, "adv20": 1e7,
                "factor": math.sin(i / 9.0 + c / 3.0),
            })
    return pd.DataFrame(rows)


def _spec(key: str) -> dict:
    return next(s for s in et.VARIANTS if s["key"] == key)


def _core(saved: float, alpha_pp: float) -> dict:
    return {"turn_saved": saved, "alpha_diff_pp": alpha_pp,
            "cost_saved_pp": saved / 1.0 * 0.0016 * 100}


# ── 1. 基准路径与 buyhold_nav 逐位相等 ─────────────────────────────────────

def test_baseline_path_matches_buyhold_nav():
    panel = _panel()
    base = et.rebalance_path(panel, _spec("baseline"))
    turns: list[float] = []
    curve = cc.buyhold_nav(panel, top_n=30, mode="buyhold", turns_out=turns)
    assert len(base["curve"]) == len(curve)
    assert base["curve"] == pytest.approx(curve, abs=1e-12)
    assert base["turns"] == pytest.approx(turns, abs=1e-12)
    assert base["turn_sum"] == pytest.approx(sum(turns), abs=1e-12)


# ── 2. 算术上限：单票 ≤ 总换手，份额合理 ───────────────────────────────────

def test_arithmetic_upper_is_a_share_of_total():
    panel = _panel()
    upper = w.arithmetic_upper(panel)
    assert upper["contribution"] > 0
    assert upper["contribution"] <= upper["turn_sum"] + 1e-9
    assert 0 < upper["share_of_turn"] <= 1
    assert upper["n_codes_contributing"] > 0
    assert upper["code"]


# ── 3. 结论判据：两窗同向才算结构性 ───────────────────────────────────────

def test_decide_structural_when_both_windows_same_direction():
    upper = {"contribution": 0.40, "turn_sum": 20.0}
    decision = w.decide(_core(0.05, -1.0), upper, _core(0.06, -1.5), 0.4095)
    assert decision["structural"] is True
    assert decision["same_direction"] is True
    assert decision["verdict"] == "不剔（结构性：两窗同向）"
    assert decision["saved_share_of_upper"] == pytest.approx(0.125)


def test_decide_not_structural_when_this_window_alpha_up():
    upper = {"contribution": 0.40, "turn_sum": 20.0}
    decision = w.decide(_core(0.05, +1.0), upper, _core(0.06, -1.5), 0.4095)
    assert decision["structural"] is False
    assert decision["same_direction"] is False
    assert decision["verdict"] == "可剔（本窗净超额没下降）"


def test_decide_not_structural_when_reference_alpha_up():
    upper = {"contribution": 0.40, "turn_sum": 20.0}
    decision = w.decide(_core(0.05, -1.0), upper, _core(0.06, +1.5), 0.4095)
    assert decision["same_direction"] is False
    assert decision["verdict"] == "不剔（仅本窗，未达结构性判据）"


def test_decide_not_structural_when_saved_share_too_large():
    # 真实省到上限的 50%：说明该窗确实有可下的刀，不能外推「省不动」
    upper = {"contribution": 0.40, "turn_sum": 20.0}
    decision = w.decide(_core(0.20, -1.0), upper, _core(0.06, -1.5), 0.4095)
    assert decision["same_direction"] is False
    assert decision["verdict"] == "不剔（仅本窗，未达结构性判据）"


def test_decide_without_reference_never_claims_structural():
    upper = {"contribution": 0.40, "turn_sum": 20.0}
    decision = w.decide(_core(0.05, -1.0), upper, None, None)
    assert decision["structural"] is False
    assert decision["verdict"] != "不剔（结构性：两窗同向）"


# ── 4. window_run：六变体 + 本窗基准 + 上限，锚点不参与 ─────────────────────

def test_window_run_six_variants_and_no_anchor_check():
    panel = _panel(days=200)
    result = w.window_run(panel, reference=None)
    assert [r["key"] for r in result["variants"]] == [s["key"] for s in et.VARIANTS]
    assert result["baseline"]["turn_saved"] == 0.0
    assert result["upper_turn_diff"] == pytest.approx(0.0, abs=1e-6)
    assert abs(float(result["upper"]["turn_sum"]) - float(result["baseline"]["turn_sum"])) < 1e-6
    assert result["promotion_allowed"] is False
    assert result["n_months"] >= 2
    # 本窗基准只记录、不对 33.4192 / 3.2696% 做断言：run 能跑通本身就是这一点
    assert result["window"] == [panel["date"].min().date().isoformat(),
                                panel["date"].max().date().isoformat()]


def test_window_run_rank1_saves_only_a_fraction():
    panel = _panel(days=200)
    result = w.window_run(panel, reference=None)
    core = next(r for r in result["variants"] if r["key"] == "rank1")
    assert core["n_drops"] == core["n_rebalances"]
    assert abs(core["turn_saved"]) <= float(result["upper"]["contribution"]) + 1e-9


# ── 5. 真实面板：2024 窗能建出来，且不跑 2025-26 锚点 ──────────────────────

@pytest.mark.skipif(not (HAS_DATA and HAS_RESULTS), reason="缺本地面板或 OOS 账本")
def test_build_panel_window_real_bounds():
    built = w.build_panel_window()
    panel = built["panel"]
    assert panel["date"].min() == pd.Timestamp(w.WINDOW[0])
    assert panel["date"].max() == pd.Timestamp(w.WINDOW[1])
    assert len(built["items"]) == 8
    assert panel["code"].nunique() >= 200
    assert panel["factor"].notna().sum() > 0
