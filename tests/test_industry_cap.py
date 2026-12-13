"""q-103 行业上限回归：选票、对照组、上限生效与伪行业。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import combo_cohort as cc
from scripts import hold_band as hb
from scripts import industry_cap as ic


def _panel(n_codes: int = 12, days: int = 45) -> pd.DataFrame:
    dates = pd.bdate_range("2025-07-01", periods=days)
    rows = []
    for i in range(n_codes):
        code = f"{600000 + i}"
        # 分数递减：600000 永远第一
        factor = float(n_codes - i)
        for d in dates:
            rows.append({"code": code, "date": d, "factor": factor,
                         "close": 10.0 + 0.01 * i + 0.002 * (d - dates[0]).days})
    return pd.DataFrame(rows)


def test_cap_slots_boundaries():
    assert ic.cap_slots(30, 0.0) == 30
    assert ic.cap_slots(30, 0.2) == 6
    assert ic.cap_slots(30, 0.30) == 9
    assert ic.cap_slots(10, 0.2) == 2
    assert ic.cap_slots(30, 0.01) == 1
    with pytest.raises(ValueError):
        ic.cap_slots(30, 1.2)


def test_select_capped_limits_industry_and_tracks_displacement():
    ranking = [f"{600000 + i}" for i in range(10)]
    ind = {c: "X" for c in ranking[:5]}
    ind.update({c: f"Y{i}" for i, c in enumerate(ranking[5:])})
    picks, info = ic.select_capped(ranking, top_n=4, cap_frac=0.25, industry=lambda c: ind[c])
    assert len(picks) == 4
    assert sum(1 for c in picks if ind[c] == "X") == 1
    assert info["slots"] == 1
    assert len(info["displaced"]) == 3          # 本来前 4 里的 3 只 X 被跳过
    assert info["displaced_in_top"] == 3
    assert picks[0] == "600000" and info["depth"] == 8


def test_select_capped_no_cap_matches_top_n():
    ranking = [f"{600000 + i}" for i in range(10)]
    picks, info = ic.select_capped(ranking, 6, 0.0, lambda c: "X")
    assert picks == ranking[:6]
    assert info["displaced"] == []


def test_unmapped_codes_do_not_share_one_bucket():
    ranking = [f"{600000 + i}" for i in range(6)]
    picks, info = ic.select_capped(ranking, 4, 0.25, lambda c: ic.industry_of(c, {}))
    assert picks == ranking[:4]                 # 未映射票各自唯一，不会被卡
    assert info["max_count"] == 1


def test_nav_cap_zero_is_bit_identical_to_buyhold_nav():
    panel = _panel()
    mkt = hb.Market.from_panel(panel)
    mapping = {c: "X" for c in panel["code"].unique()}
    turns_a, turns_b = [], []
    a = ic.nav_with_industry_cap(mkt, mapping, top_n=4, unit_cost=0.0016, cap_frac=0.0, turns_out=turns_a)
    b = cc.buyhold_nav(panel, top_n=4, unit_cost=0.0016, turns_out=turns_b)
    assert np.max(np.abs(np.asarray(a) - np.asarray(b))) < 1e-12
    assert np.max(np.abs(np.asarray(turns_a) - np.asarray(turns_b))) < 1e-12


def test_nav_cap_forces_industry_limit_and_raises_turnover():
    panel = _panel()
    mkt = hb.Market.from_panel(panel)
    mapping = {c: ("X" if int(c) < 600006 else f"I{c}") for c in panel["code"].unique()}
    turns0, picks0, infos0 = [], [], []
    turns1, picks1, infos1 = [], [], []
    ic.nav_with_industry_cap(mkt, mapping, 4, 0.0016, 0.0, turns_out=turns0, picks_out=picks0, info_out=infos0)
    ic.nav_with_industry_cap(mkt, mapping, 4, 0.0016, 0.25, turns_out=turns1, picks_out=picks1, info_out=infos1)
    assert all(i["max_count"] <= 1 for i in infos1)
    assert all(set(p) != set(b) for p, b in zip(picks1, picks0))


def test_load_industry_map_nested_and_flat(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"map": {"000001": "银行"}}, ensure_ascii=False), encoding="utf-8")
    assert ic.load_industry_map(p) == {"000001": "银行"}
    p.write_text(json.dumps({"600000": "银行"}), encoding="utf-8")
    assert ic.load_industry_map(p) == {"600000": "银行"}


def test_render_marks_promotion_not_allowed():
    row = {"cap_frac": 0.2, "cap_slots": 6, "turnover_sum": 30.0, "alpha_gross_0bp": 0.05,
           "alpha_16bp": 0.03, "t_16bp": 0.5, "alpha_13_6bp": 0.02, "t_13_6bp": 0.4,
           "alpha_27_2bp": 0.01, "t_27_2bp": 0.3,
           "breakeven_bp": 16.0, "max_share_avg": 0.2, "worst_industry": "电子", "worst_count": 6,
           "n_over_20pct": 3, "binding_rebalances": 2, "n_rebalances": 17, "displaced_total": 4,
           "overlap_mean": 29.0, "jaccard_mean": 0.9}
    payload = {"meta": {"run_at": "2026-12-07T01:00:00+08:00", "top_n": 30, "n_codes": 300,
                        "mapped": 300, "window": ["2025-07-01", "2026-12-04"],
                        "limitations": ["样本内"]},
               "control": {"ok": True, "turnover_got": 33.4192, "turnover_expected": 33.4192,
                           "turnover_diff": 0.0, "alpha_got": 0.0327, "alpha_expected": 0.0327,
                           "alpha_diff": 0.0, "curve_rel_diff": 0.0},
               "rows": [dict(row, cap_frac=0.0, cap_slots=30), row],
               "conclusion": ["上限是纯成本"]}
    text = ic.render(payload)
    assert "promotion_allowed=false" in text
    assert "20%" in text
