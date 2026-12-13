"""tests/test_exclude_top1.py — 剔除 top1 的真实重跑（q-264）。

守六件事：

1. 权重路径没被改写：`baseline` 的曲线与逐日换手必须与 `combo_cohort.buyhold_nav`
   逐位相等（否则「剔票」的差就分不清是剔票带来的还是实现漂移带来的）。
2. `rank1` 每期剔的确实是综合分第 1 名，持仓变 29 只，且剔掉的票不在持仓里。
3. `*_fill` 保持 30 只，用第 31 名补位，被剔票同样不在持仓里。
4. `turn_top` 选的是当期目标权重下 |Δw| 最大的在榜票；并列取名单靠前的。
5. 固定代码变体只在它当期进前 30 时才剔；不在榜时整条路径与基准逐日相等。
6. 真实账本：锚点逐位对上 33.4192 / 3.2696%，且任何变体都没跑赢基准 → 结论「不剔」。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import exclude_top1 as et
from scripts import alpha_power as ap
from scripts import combo_cohort as cc
from scripts import oos_validate as ov

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (ROOT / "data").exists()
HAS_RESULTS = (ROOT / "reports" / "oos_ledger_2026_results.json").exists()


def _panel(n_codes: int = 40, days: int = 126) -> pd.DataFrame:
    """价格上行、因子随时间轮转的合成面板（与 test_drift_factor_attr 同风格）。"""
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


def _spec(key: str) -> dict:
    return next(s for s in et.VARIANTS if s["key"] == key)


def _top_codes(panel: pd.DataFrame, date: pd.Timestamp, n: int = 30) -> list[str]:
    sub = panel[panel["date"] == pd.Timestamp(date)].sort_values("factor", ascending=False)
    return list(sub["code"].head(n))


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
    assert all(r["drop"] is None for r in base["records"])


# ── 2. rank1：每期剔综合分第 1 名 ───────────────────────────────────────────

def test_rank1_drops_top_pick_each_rebalance():
    panel = _panel()
    var = et.rebalance_path(panel, _spec("rank1"))
    assert len(var["records"]) >= 3, "合成面板应跨多个月"
    for rec in var["records"]:
        assert rec["drop"] == _top_codes(panel, rec["date"], 1)[0]
        assert rec["drop_applied"] is True
        assert rec["n_picks"] == 29
        assert rec["drop"] not in rec["held"]
        assert rec["held"] == _top_codes(panel, rec["date"], 30)[1:]


# ── 3. fill：保持 30 只、第 31 名补位 ───────────────────────────────────────

def test_fill_variant_keeps_30_with_next_ranked():
    panel = _panel()
    var = et.rebalance_path(panel, _spec("rank1_fill"))
    for rec in var["records"]:
        full = _top_codes(panel, rec["date"], 31)
        assert rec["drop"] == full[0]
        assert rec["n_picks"] == 30
        assert rec["drop"] not in rec["held"]
        assert rec["held"] == full[1:]


# ── 4. turn_top：选当期 |Δw| 最大的在榜票 ───────────────────────────────────

def test_turn_top_rule_picks_largest_weight_move():
    vals = np.array([0.02, 0.0, 0.01])
    cidx = {"A": 0, "B": 1, "C": 2}
    max_delta = max(abs(1.0 / 3.0 - vals[cidx[c]]) for c in ("A", "B", "C"))
    picked = et._drop_for({"mode": "turn_top"}, ["A", "B", "C"], vals, cidx, 1.0)
    assert abs(1.0 / 3.0 - vals[cidx[picked]]) == pytest.approx(max_delta, abs=1e-12)
    # 并列时取名单靠前的
    assert et._drop_for({"mode": "rank1"}, ["A", "B", "C"], vals, cidx, 1.0) == "A"
    assert et._drop_for({"mode": "none"}, ["A", "B", "C"], vals, cidx, 1.0) is None
    assert et._drop_for({"mode": "rank1"}, ["A"], vals, cidx, 1.0) is None


# ── 5. 固定代码：只在榜时生效，不在榜时路径不变 ─────────────────────────────

def _panel_with_floor() -> pd.DataFrame:
    """在轮转面板上再加一只因子恒为负的票：它永远不会进前 30。"""
    panel = _panel()
    dates = sorted(panel["date"].unique())
    rows = [{"date": d, "code": "999999", "name": "测试999999",
             "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
             "volume": 1e6, "amount": 1e7, "turnover": 1.0,
             "ret": 0.0, "adv20": 1e7, "factor": -100.0} for d in dates]
    return pd.concat([panel, pd.DataFrame(rows)], ignore_index=True)


def test_code_policy_drops_only_when_present():
    panel = _panel_with_floor()
    held_any = {c for rec in et.rebalance_path(panel, _spec("baseline"))["records"]
                for c in rec["held"]}
    absent = [c for c in panel["code"].unique() if c not in held_any]
    assert absent, "应有从未进前 30 的票"
    baseline = et.rebalance_path(panel, _spec("baseline"))
    var = et.rebalance_path(panel, {"mode": "code", "code": absent[0]})
    assert all(rec["drop"] is None for rec in var["records"])
    assert var["curve"] == pytest.approx(baseline["curve"], abs=1e-12)
    assert var["turn_sum"] == pytest.approx(baseline["turn_sum"], abs=1e-12)


def test_code_policy_drops_when_held():
    panel = _panel()
    code = et.rebalance_path(panel, _spec("baseline"))["records"][0]["held"][0]
    var = et.rebalance_path(panel, {"mode": "code", "code": code})
    first = var["records"][0]
    assert first["drop"] == code and first["drop_applied"] is True
    assert first["n_picks"] == 29


# ── 6. 锚点闸门与真实账本 ───────────────────────────────────────────────────

def test_check_anchors_rejects_drift():
    with pytest.raises(AssertionError):
        et.check_anchors(33.42, et.ANCHOR_ALPHA)
    with pytest.raises(AssertionError):
        et.check_anchors(et.ANCHOR_TURN, 0.0327)
    got = et.check_anchors(et.ANCHOR_TURN, et.ANCHOR_ALPHA)
    assert got["turn_sum"] == et.ANCHOR_TURN
    assert got["alpha_annual"] == et.ANCHOR_ALPHA


def test_monthly_series_keeps_precision_and_turns():
    panel = _panel()
    base = et.rebalance_path(panel, _spec("baseline"))
    bench = cc.buyhold_nav(panel, top_n=int(panel["code"].nunique()), mode="buyhold")
    months = et.monthly_series(base["dates"], base["curve"], bench)
    et.attach_turn(months, base["records"])
    assert len(months) >= 3
    assert all(set(row) == {"month", "excess", "turn"} for row in months)
    # 落盘前不许先四舍五入：值必须与 alpha_power 的逐月序列逐位相同
    pairs = ap.excess(ap.monthly_returns(base["dates"], base["curve"]),
                      ap.monthly_returns(base["dates"], bench))
    assert [row["excess"] for row in months] == pytest.approx([v for _, v in pairs], abs=0.0)


@pytest.mark.skipif(not (HAS_DATA and HAS_RESULTS), reason="缺本地面板或 OOS 账本")
def test_real_run_anchors_and_verdict():
    result = et.run()
    assert result["anchors"]["turn_sum"] == pytest.approx(et.ANCHOR_TURN, abs=1e-4)
    assert result["anchors"]["alpha_annual"] == pytest.approx(et.ANCHOR_ALPHA, abs=1e-6)

    base = result["variants"][0]
    core = next(v for v in result["variants"] if v["key"] == "rank1")
    assert core["alpha_annual"] < base["alpha_annual"], "剔第 1 名应当掉净超额"
    assert 0 < core["turn_saved"] < et.Q253_REMOVE["contribution"], \
        "真实省下的换手必须小于 q-253 的算术上限"
    assert core["t_stat"] < abs(base["t_stat"]), "显著性不应变好"
    assert result["verdict"] == "不剔"
    assert all(v["alpha_annual"] <= base["alpha_annual"] + 1e-9
               for v in result["variants"]), "没有任何变体跑赢基准"
    assert all(len(v["months"]) == base["n_months"] for v in result["variants"])
    md = et.render(result)
    assert "promotion_allowed=false" in md
    assert "不剔" in md
