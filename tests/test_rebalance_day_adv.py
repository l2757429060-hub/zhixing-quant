"""research/rebalance_day_adv.py 的单测（q-192）：日历、篮子成交额、比值与参与率换算。

不跑真实数据，只钉七件事：
1. 季度/月度调仓日与 hold_band 同规则（月变化且 month_idx % period == 0），且不含窗口首日建仓；
2. 篮子名单就是当日排名前 top_n（buffer=0 的唯一结果），缺行不补、不插值；
3. ``event_profile`` 的「当日 / 同月中位」与「ADV20 / 当日」都是按固定篮子逐日算的，
   分母只用同月的其它交易日（不含当日）；
4. 符号检验是双侧精确二项分布，p 值有手算基准；
5. 参与率换算只做乘法：名义 × (ADV20/当日) − 名义；
6. 判据阈值（中位 <0.95 且 ≥70% 低于 1）写在函数里，不随数据改话；
7. 守门不过时结论必须自曝作废，且报告尾部保留 ``promotion_allowed=false``。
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

from research import rebalance_day_adv as rd  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def _dates() -> list[pd.Timestamp]:
    return [pd.Timestamp(x) for x in (
        "2026-01-05", "2026-02-02", "2026-03-02", "2026-04-01",
        "2026-05-04", "2026-06-01", "2026-07-01", "2026-08-03",
        "2026-09-01", "2026-10-08", "2026-11-02", "2026-12-01")]


def _mkt(codes=("A", "B", "C"), top_n=2) -> "hb.Market":
    rows = []
    for d in _dates():
        for k, c in enumerate(codes):
            rows.append((d, c, 10.0 + k, float(len(codes) - k)))
    panel = pd.DataFrame(rows, columns=["date", "code", "close", "factor"])
    return hb.Market.from_panel(panel)


# --------------------------------------------------------------------------- 日历


def test_first_trading_day_by_month():
    firsts = rd.first_trading_day_by_month(_dates())
    assert firsts[(2026, 1)] == pd.Timestamp("2026-01-05")
    assert firsts[(2026, 4)] == pd.Timestamp("2026-04-01")
    assert len(firsts) == 12


def test_quarter_rebalance_days_are_quarter_starts_without_inception():
    got = rd.rebalance_days(_dates(), rd.PERIOD_QUARTER)
    assert got == [pd.Timestamp(x) for x in ("2026-04-01", "2026-07-01", "2026-10-08")]
    assert pd.Timestamp("2026-01-05") not in got          # 窗口首日 = 建仓日


def test_month_rebalance_days_skip_inception():
    got = rd.rebalance_days(_dates(), rd.PERIOD_MONTH)
    assert len(got) == 11
    assert got[0] == pd.Timestamp("2026-02-02")
    assert got[-1] == pd.Timestamp("2026-12-01")


def test_gap_days_and_long_holiday():
    dates = [pd.Timestamp("2026-02-27"), pd.Timestamp("2026-03-04")]
    assert rd.gap_days(dates, dates[0]) == -1
    assert rd.gap_days(dates, dates[1]) == 5


# --------------------------------------------------------------------------- 篮子


def test_basket_picks_is_top_n_by_ranking():
    mkt = _mkt()
    day = pd.Timestamp("2026-04-01")
    assert rd.basket_picks(mkt, day, top_n=2) == ["A", "B"]
    assert rd.basket_picks(mkt, day, top_n=3) == ["A", "B", "C"]


def test_basket_total_skips_missing_and_nan():
    frame = pd.DataFrame(
        [[10.0, np.nan, 30.0]],
        index=[pd.Timestamp("2026-03-04")], columns=["A", "B", "C"])
    total, n = rd.basket_total(frame, pd.Timestamp("2026-03-04"), ["A", "B", "C"])
    assert total == 40.0 and n == 2
    total, n = rd.basket_total(frame, pd.Timestamp("2026-03-05"), ["A", "B", "C"])
    assert total == 0.0 and n == 0


# --------------------------------------------------------------------------- 事件


def _event_fixture():
    dates = [pd.Timestamp(x) for x in (
        "2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06")]
    # 固定篮子 3 只；当日各 10/20/30 亿，其它日合计分别是 40/50/60/70 亿
    amount = pd.DataFrame(
        [[10, 15, 15], [20, 15, 15], [10, 20, 30], [10, 20, 30], [10, 20, 40]],
        index=dates, columns=["A", "B", "C"]).astype(float) * 1e8
    adv20 = pd.DataFrame(
        [[10, 15, 15], [20, 15, 15], [5, 10, 15], [10, 20, 30], [10, 20, 40]],
        index=dates, columns=["A", "B", "C"]).astype(float) * 1e8
    return dates, amount, adv20


def test_event_profile_ratio_uses_other_days_of_same_month():
    dates, amount, adv20 = _event_fixture()
    day = dates[2]
    row = rd.event_profile(dates, amount, adv20, ["A", "B", "C"], day)
    # 当日 60 亿；其它日 40/50/60/70 亿 → 中位 (50+60)/2 = 55 亿
    assert row["day_yi"] == pytest.approx(60.0)
    assert row["median_yi"] == pytest.approx(55.0)
    assert row["ratio_median"] == pytest.approx(60 / 55, abs=1e-4)
    # ADV20 合计 30 亿 → ADV20/当日 = 0.5
    assert row["adv_over_day"] == pytest.approx(30 / 60, abs=1e-4)
    # 其它日的 adv20 与 amount 相等，所以「当日/ADV20」= 1.0
    assert row["day_vs_adv_median"] == pytest.approx(1.0, abs=1e-4)
    assert row["others_n"] == 4
    assert row["post_holiday"] is False


def test_event_profile_long_holiday_flag_and_missing_adv():
    dates = [pd.Timestamp("2026-02-27"), pd.Timestamp("2026-03-04"), pd.Timestamp("2026-03-05")]
    amount = pd.DataFrame([[10, 10], [20, 30], [10, 10]], index=dates, columns=["A", "B"]).astype(float) * 1e8
    adv20 = pd.DataFrame([[np.nan, np.nan], [np.nan, np.nan], [10, 10]],
                         index=dates, columns=["A", "B"]).astype(float) * 1e8
    row = rd.event_profile(dates, amount, adv20, ["A", "B"], dates[1])
    assert row["post_holiday"] is True
    assert row["gap_days"] == 5
    assert row["adv_over_day"] is None
    # 同月只有 03-05 一个其它交易日
    assert row["ratio_median"] == pytest.approx(50 / 20, abs=1e-4)


# --------------------------------------------------------------------------- 统计与换算


def test_sign_test_matches_hand_calculation():
    assert rd.sign_test(0, 8) == pytest.approx(2 / 256, rel=1e-12)
    assert rd.sign_test(4, 8) == pytest.approx(1.0, rel=1e-12)
    assert rd.sign_test(3, 8) == pytest.approx(0.7266, abs=1e-4)
    assert np.isnan(rd.sign_test(0, 0))


def test_summarize_reports_median_worst_and_share():
    rows = [
        {"date": "a", "ratio_median": 0.9, "adv_over_day": 1.2, "day_vs_adv_median": 1.1,
         "day_over_adv20": 0.83, "post_holiday": False},
        {"date": "b", "ratio_median": 1.3, "adv_over_day": 0.9, "day_vs_adv_median": 1.0,
         "day_over_adv20": 1.11, "post_holiday": True},
        {"date": "c", "ratio_median": 0.8, "adv_over_day": 1.5, "day_vs_adv_median": 1.2,
         "day_over_adv20": 0.67, "post_holiday": True},
    ]
    s = rd.summarize(rows)
    assert s["n"] == 3
    assert s["median_ratio"] == pytest.approx(0.9)
    assert s["worst_date"] == "c" and s["best_date"] == "b"
    assert s["below_one"] == 2 and s["below_one_share"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["max_adv_over_day"] == pytest.approx(1.5) and s["max_adv_date"] == "c"
    assert s["min_adv_over_day"] == pytest.approx(0.9)
    assert s["post_holiday_share"] == pytest.approx(2 / 3, abs=1e-4)


def test_participation_scales_are_linear_offsets():
    s = {"median_adv_over_day": 1.5, "max_adv_over_day": 2.0}
    rows = {r["base_pct"]: r for r in rd.participation_scales(s)}
    assert rows[1.0]["median_true_pct"] == pytest.approx(1.5)
    assert rows[1.0]["median_pp"] == pytest.approx(0.5)
    assert rows[1.0]["worst_true_pct"] == pytest.approx(2.0)
    assert rows[2.0]["worst_pp"] == pytest.approx(2.0)


def test_verdict_threshold_is_fixed():
    assert rd.verdict_from({"median_ratio": 0.9, "below_one_share": 0.75}) == "系统性偏低"
    assert rd.verdict_from({"median_ratio": 1.05, "below_one_share": 0.3}) == "看不到系统性折价"
    assert rd.verdict_from({"median_ratio": 0.97, "below_one_share": 0.9}) == "看不到系统性折价"
    assert rd.verdict_from({"median_ratio": None, "below_one_share": None}) == "样本不足"


# --------------------------------------------------------------------------- 全池对照


def test_market_profile_groups_quarter_and_other_month_starts(monkeypatch):
    monkeypatch.setattr(rd, "MARKET_MIN_CODES", 2)
    monkeypatch.setattr(rd, "MARKET_START", "2026-01-01")
    dates = [pd.Timestamp(x) for x in (
        "2026-01-05", "2026-01-06", "2026-01-07",
        "2026-02-02", "2026-02-03", "2026-02-04",
        "2026-03-02", "2026-03-03", "2026-03-04")]
    amounts = [50, 50, 50, 30, 40, 40, 20, 30, 30]
    rows = []
    for d, amt in zip(dates, amounts):
        for c in ("A", "B"):
            rows.append((d, c, amt / 2))
    raw = pd.DataFrame(rows, columns=["date", "code", "amount"])
    prof = rd.market_profile(raw)
    q = prof["groups"]["quarter_start"]
    m = prof["groups"]["other_month_start"]
    # 1 月 5 日 50 vs 同月 50/50 → 1.0；2 月 2 日 30 vs 40/40 → 0.75；3 月 2 日 20 vs 30/30 → 0.67
    assert q["n"] == 1 and q["median_ratio"] == pytest.approx(1.0)
    assert m["n"] == 2 and m["median_ratio"] == pytest.approx((0.75 + 20 / 30) / 2, abs=1e-3)
    assert prof["n_month_starts"] == 3


# --------------------------------------------------------------------------- 结论与渲染


def _summary(median, below, n, p, adv_med, adv_max, day_adv=1.0):
    return {
        "n": n, "median_ratio": median, "mean_ratio": median, "min_ratio": median,
        "max_ratio": median, "worst_date": "2026-04-01", "best_date": "2026-10-08",
        "below_one": below, "below_one_share": below / n, "sign_test_p": p,
        "median_adv_over_day": adv_med, "max_adv_over_day": adv_max,
        "max_adv_date": "2025-04-01", "min_adv_over_day": 0.2, "min_adv_date": "2024-10-08",
        "median_day_vs_adv": day_adv, "median_day_over_adv20": day_adv,
        "post_holiday_share": 0.5,
    }


def _payload(guard_ok=True):
    q = _summary(1.06, 3, 8, 0.73, 1.05, 1.58)
    m = _summary(0.98, 14, 28, 1.0, 0.98, 1.58)
    return {
        "meta": {"run_at": "2026-12-07T02:30:00+08:00", "top_n": 30, "n_factors": 8,
                 "limitations": ["不得作为晋升或实盘依据；promotion_allowed=false。"]},
        "guards": {"ok": guard_ok, "windows": []},
        "windows": {
            "under_test": {"window": ["2024-07-01", "2025-06-30"], "n_codes": 293,
                           "quarterly_rows": [], "quarterly_summary": q,
                           "monthly_rows": [], "monthly_summary": m},
            "reference": {"window": ["2025-07-01", "2026-12-04"], "n_codes": 300,
                          "quarterly_rows": [], "quarterly_summary": q,
                          "monthly_rows": [], "monthly_summary": m},
        },
        "pooled": {"quarterly_summary": q, "monthly_summary": m,
                   "participation_scales": rd.participation_scales(q),
                   "quarterly_rows": [], "monthly_rows": []},
        "market": {"start": "2021-07-01", "min_codes": 200, "n_month_starts": 66,
                   "groups": {"quarter_start": q, "other_month_start": m}},
        "conclusion": [],
    }


def test_conclude_refuses_when_guard_fails():
    out = rd.conclude(_payload(guard_ok=False))
    assert "守门未通过" in out[0]
    assert len(out) == 1


def test_conclude_answers_the_task_question_and_keeps_boundary():
    p = _payload()
    out = rd.conclude(p)
    text = " ".join(out)
    assert "不是低流动性日" in text
    assert "ADV20" in text and "参与率" in text
    assert "promotion_allowed=false" in text
    assert "可盈利" not in text


def test_row_render_column_counts():
    row = {"date": "2026-04-01", "n_amount": 30, "n_picks": 30, "day_yi": 100.0,
           "median_yi": 90.0, "ratio_median": 1.1, "adv20_yi": 80.0,
           "day_over_adv20": 1.25, "adv_over_day": 0.8, "day_vs_adv_median": 1.2,
           "gap_days": 1, "post_holiday": False}
    assert rd._event_row(row).count("|") == 12
    q = _summary(1.06, 3, 8, 0.73, 1.05, 1.58)
    assert rd._summary_rows("组", q).count("|") == 10
    assert "小计" in rd._summary_text("组", q)


def test_render_contains_tables_and_boundary():
    p = _payload()
    p["conclusion"] = rd.conclude(p)
    md = rd.render(p)
    assert "## 表 1" in md and "## 表 4" in md
    assert "promotion_allowed=false" in md
    assert "季末后第一个交易日" in md
