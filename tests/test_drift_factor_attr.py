"""tests/test_drift_factor_attr.py — 打分漂移的因子层归因（q-237）。

守六件事：
1. 权重路径没被改写：`simulate` 的四桶与总换手必须与 `turnover_attr.decompose` 逐条对账。
2. 打分桶明细只出现在「进榜 / 出榜」两种边界穿越上，不混入首次建仓与权重复位。
3. 分摊守恒：Σ 因子贡献 = 打分桶换手，残差为 0；进榜票优先吃正贡献、出榜票优先吃负贡献。
4. 进榜票自身分数全跌（正贡献为零）时退化为按绝对变动兜底，不许把整笔 Δw 丢进残差。
5. ρ 口径：排名恒定的因子 ρ=1，逐日互换的因子 ρ=-1；单因子综合分 ρ 等于该因子 ρ。
6. 真实账本复算：打分桶对账 32.3032、综合分 ρ 与 score_stability 差 ≤0.02、top3 有可复算数字。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import drift_factor_attr as dfa
from scripts import oos_validate as ov
from scripts import turnover_attr as ta

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (ROOT / "data").exists()
HAS_RESULTS = (ROOT / "reports" / "oos_ledger_2026_results.json").exists()


def _panel(n_codes: int = 40, days: int = 126) -> pd.DataFrame:
    """价格上行、因子随时间轮转的合成面板（与 test_turnover_attr 同风格）。"""
    dates = pd.bdate_range(ov.OOS_START, periods=days)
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


def _pieces(panel: pd.DataFrame, n_factors: int = 2) -> pd.DataFrame:
    """把合成面板变成 n 个因子的 pct rank 矩阵，索引 (code, date)，口径同 composite_panel。"""
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    cols = {}
    for j in range(n_factors):
        key = f"f{j + 1}"
        vals = (np.sin(frame["date"].map(pd.Timestamp.toordinal) / (9.0 + 3 * j)
                       + frame["code"].astype(str).str[-2:].astype(int) / (3.0 + j)))
        frame[key] = vals
        cols[key] = frame.set_index(["code", "date"])[key].groupby(level="date").rank(pct=True)
    return pd.concat(cols.values(), axis=1, keys=list(cols))


def _close(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    return frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")


# ── 1. 权重路径 / 分桶守恒 ───────────────────────────────────────────────────

def test_simulate_matches_turnover_attr_decompose():
    panel = _panel()
    sim = dfa.simulate(panel, top_n=30)
    ref = ta.decompose(panel, top_n=30)
    assert len(sim["records"]) == len(ref)
    for a, b in zip(sim["records"], ref):
        assert a["date"] == b["date"]
        assert a["turn"] == pytest.approx(b["turn"], abs=1e-6)
        for k in ta.BUCKETS:
            assert a["buckets"][k] == pytest.approx(b["buckets"][k], abs=1e-6)
    assert sim["turn_sum"] == pytest.approx(sum(r["turn"] for r in ref), abs=1e-5)
    assert sum(sim["buckets"].values()) == pytest.approx(sim["turn_sum"], abs=1e-9)


def test_score_detail_only_boundary_crossings():
    sim = dfa.simulate(_panel(), top_n=30)
    score_rows = [r for r in sim["detail"] if r["bucket"] == "score"]
    assert score_rows, "合成面板应当产生打分漂移"
    for r in score_rows:
        assert r["prev"] is not None, "首次建仓不应记成打分漂移"
        assert r["delta_w"] > 0


# ── 2. 分摊守恒 ─────────────────────────────────────────────────────────────

def test_attribution_sums_to_score_bucket():
    panel = _panel()
    pieces = _pieces(panel, n_factors=3)
    comp = dfa.composite(pieces)
    frame = panel.drop(columns=["factor"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame = frame.merge(comp.rename("factor"), left_on=["code", "date"], right_index=True, how="left")
    sim = dfa.simulate(frame, top_n=30)
    attr = dfa.attribute_by_factor(sim, pieces, _close(frame))
    assert sum(attr["totals"].values()) == pytest.approx(sim["buckets"]["score"], abs=1e-6)
    assert attr["residual"] == pytest.approx(0.0, abs=1e-9)
    assert sum(attr["drivers"].values()) == len(attr["rows"])


def _toy_pieces() -> tuple[pd.DataFrame, pd.DataFrame]:
    d0, d1 = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-08-01")
    rows = [
        ("A", d0, 0.2, 0.8),
        ("A", d1, 0.5, 0.7),
        ("B", d0, 0.6, 0.4),
        ("B", d1, 0.6, 0.4),
    ]
    pieces = pd.DataFrame(rows, columns=["code", "date", "f1", "f2"]).set_index(["code", "date"])
    close = pd.DataFrame({"A": [10.0, 11.0], "B": [10.0, 10.5]}, index=[d0, d1])
    return pieces, close


def test_entry_allocation_uses_positive_contributions():
    pieces, close = _toy_pieces()
    d1 = pd.Timestamp("2025-08-01")
    sim = {"detail": [{"date": d1, "prev": pd.Timestamp("2025-07-01"), "code": "A",
                       "bucket": "score", "delta_w": 0.06}]}
    attr = dfa.attribute_by_factor(sim, pieces, close)
    assert attr["totals"]["f1"] == pytest.approx(0.06, abs=1e-12)
    assert attr["totals"]["f2"] == pytest.approx(0.0, abs=1e-12)
    assert attr["residual"] == pytest.approx(0.0, abs=1e-12)


def test_exit_allocation_uses_negative_contributions():
    pieces, close = _toy_pieces()
    sim = {"detail": [{"date": pd.Timestamp("2025-08-01"),
                       "prev": pd.Timestamp("2025-07-01"), "code": "A",
                       "bucket": "score", "delta_w": -0.04}]}
    attr = dfa.attribute_by_factor(sim, pieces, close)
    assert attr["totals"]["f2"] == pytest.approx(0.04, abs=1e-12)
    assert attr["totals"]["f1"] == pytest.approx(0.0, abs=1e-12)
    assert attr["residual"] == pytest.approx(0.0, abs=1e-12)


def test_fallback_when_no_signed_contribution():
    """进榜票自身分数全在跌：按绝对变动兜底，不许落进残差。"""
    d0, d1 = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-08-01")
    pieces = pd.DataFrame(
        [("A", d0, 0.6, 0.6), ("A", d1, 0.4, 0.2), ("B", d0, 0.5, 0.5), ("B", d1, 0.5, 0.5)],
        columns=["code", "date", "f1", "f2"]).set_index(["code", "date"])
    close = pd.DataFrame({"A": [10.0, 10.0], "B": [10.0, 10.0]}, index=[d0, d1])
    sim = {"detail": [{"date": d1, "prev": d0, "code": "A", "bucket": "score",
                       "delta_w": 0.03}]}
    attr = dfa.attribute_by_factor(sim, pieces, close)
    # f1: -0.2, f2: -0.4 → 按 1:2 分摊
    assert attr["totals"]["f1"] == pytest.approx(0.01, abs=1e-12)
    assert attr["totals"]["f2"] == pytest.approx(0.02, abs=1e-12)
    assert attr["residual"] == pytest.approx(0.0, abs=1e-12)


# ── 3. ρ 口径 ───────────────────────────────────────────────────────────────

def test_rank_rho_is_one_for_constant_ranks():
    dates = pd.bdate_range("2025-07-01", periods=30)
    rows = []
    for c in range(24):          # ρ 逐日计算要求 ≥20 只共同标的
        for d in dates:
            rows.append({"code": f"C{c:02d}", "date": d, "f1": 0.02 + c / 25.0})
    pieces = pd.DataFrame(rows).set_index(["code", "date"])
    out = dfa.rank_rho(pieces, horizons=(1, 5))
    assert out["f1"][1] == pytest.approx(1.0, abs=1e-12)
    assert out["f1"][5] == pytest.approx(1.0, abs=1e-12)


def test_composite_rho_matches_single_factor():
    dates = pd.bdate_range("2025-07-01", periods=30)
    rows = []
    for i, d in enumerate(dates):
        for c in range(24):
            base = 0.02 + c / 25.0
            # 单双日互换名次：h=1 时 ρ=-1
            v = base if (i % 2 == 0) else 1.0 - base
            rows.append({"code": f"C{c:02d}", "date": d, "f1": v})
    pieces = pd.DataFrame(rows).set_index(["code", "date"])
    single = dfa.rank_rho(pieces, horizons=(1,))
    comp = dfa.composite_rho(pieces, horizons=(1,))
    assert single["f1"][1] == pytest.approx(-1.0, abs=1e-9)
    assert comp[1] == pytest.approx(-1.0, abs=1e-9)


# ── 4. 真实账本 ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(not (HAS_DATA and HAS_RESULTS), reason="缺本地面板或 OOS 账本")
def test_real_run_reconciles_and_reports_top3():
    result = dfa.run()
    rc = result["reconcile"]
    assert rc["score_bucket"] == pytest.approx(rc["score_ref"], abs=1e-3)
    assert rc["score_bucket"] == pytest.approx(32.3032, abs=1e-3)
    assert rc["turn_sum"] == pytest.approx(rc["turn_ref"], abs=1e-3)
    assert abs(rc["score_diff"]) <= 1e-4
    assert result["residual"] == pytest.approx(0.0, abs=1e-6)
    assert sum(r["contribution"] for r in result["factors"]) == pytest.approx(
        result["score_drift_total"], abs=1e-3)
    for h, diff in result["rho_alignment_diff"].items():
        assert abs(diff) <= 0.02, f"h={h} 与 score_stability 的 ρ 差过大：{diff}"
    assert len(result["top3"]) == 3
    assert result["factors"][0]["factor"] == result["top3"][0]
    assert result["factors"][0]["share_of_score_drift"] > result["factors"][-1]["share_of_score_drift"]
    assert result["concentration"]["effective_n"] < result["n_factors"]
    assert result["promotion_allowed"] is False
    md = dfa.render(result)
    assert "promotion_allowed=false" in md
    assert result["top3"][0] in md
