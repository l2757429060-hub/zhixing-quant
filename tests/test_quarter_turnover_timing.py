"""季度换手时点分解的口径守门（q-167）。

不跑真实数据：只验证调仓日判定、距季末交易日距离、占比与集中度、
与落盘数字的对账容差，以及「最大单日占比越 40% 必须写明」这条文字纪律。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import quarter_turnover_timing as qtt  # noqa: E402


def _dates() -> list[pd.Timestamp]:
    return list(pd.bdate_range("2024-07-01", "2025-06-30"))


def test_scheduled_indices_are_quarter_starts_plus_build():
    dates = _dates()
    idxs = qtt.scheduled_indices(dates, 3)
    assert idxs[0] == 0                                    # 首根日线建仓
    months = [f"{dates[i].year}-{dates[i].month:02d}" for i in idxs[1:]]
    assert months == ["2024-10", "2025-01", "2025-04"]
    # 月度是每月第一个交易日 + 建仓（7 月起 12 个月份边界 → 1 建仓 + 11 次换月）
    m = qtt.scheduled_indices(dates, 1)
    assert len(m) == 12 and m[0] == 0


def test_prev_quarter_last_index_is_one_trading_day_before():
    dates = _dates()
    idx = next(i for i, d in enumerate(dates) if (d.year, d.month) == (2024, 10))
    gap = qtt.prev_quarter_last_index(dates, idx)
    assert gap == idx - 1                                  # 季初第一个交易日，紧接季末
    assert dates[gap].month == 9


def test_decompose_shares_sum_to_one_and_flags_replaced():
    dates = _dates()
    idxs = qtt.scheduled_indices(dates, 3)
    turns = [0.0] * len(dates)
    turns[idxs[0]] = 1.0
    turns[idxs[1]] = 2.0
    turns[idxs[2]] = 3.0
    entries = [["A"], ["A", "B"], ["C", "D"], ["C"]]
    rows = qtt.decompose(dates, turns, 3, 2, entries)
    assert len(rows) == 4
    assert rows[0]["build"] is True and rows[0]["days_since_quarter_end"] is None
    assert [r["days_since_quarter_end"] for r in rows[1:]] == [1, 1, 1]
    assert rows[1]["kept"] == 1 and rows[2]["kept"] == 0   # 与上一期持仓求交
    assert rows[3]["kept"] == 1
    assert rows[2]["replaced_implied"] == pytest.approx(3.0 * 2 / 2)
    assert sum(r["share"] for r in rows) == pytest.approx(1.0)
    assert rows[-1]["cum_share"] == pytest.approx(1.0)

    s = qtt.summarize(rows)
    assert s["total"] == pytest.approx(6.0)
    assert s["max_date"] == rows[2]["date"]
    assert s["max_share"] == pytest.approx(0.5)
    assert s["max_over_flag"] is True                      # 50% > 40% 阈值
    assert s["days_to_cover"]["50"] == 1
    # 建仓日不算进「季末 ±N 交易日」
    assert s["build_share"] == pytest.approx(1 / 6)
    assert s["near_quarter_end_share"] == pytest.approx(5 / 6)


def test_summarize_low_concentration_is_not_flagged():
    dates = _dates()
    idxs = qtt.scheduled_indices(dates, 1)
    turns = [0.0] * len(dates)
    for i in idxs[1:]:
        turns[i] = 1.0
    rows = qtt.decompose(dates, turns, 1, 30, [["A"]] * len(idxs))
    s = qtt.summarize(rows)
    assert s["max_share"] == pytest.approx(1 / len(idxs[1:]))
    assert s["max_over_flag"] is False


@pytest.mark.parametrize("window,period,got,ok", [
    ("reference", 3, 10.4273, True),
    ("reference", 3, 10.50, False),
    ("under_test", 1, 21.1192, True),
])
def test_reconcile_matches_stored_turnover(window, period, got, ok):
    assert qtt.reconcile(window, period, got)["ok"] is ok


def test_conclude_refuses_failed_control():
    out = qtt.conclude({"control": [{"window": "reference", "period": 3, "ok": False}]})
    assert "对照组未通过" in out[0] and "作废" in out[0]
    assert len(out) == 1


def _payload(max_share: float) -> dict:
    def blk(period: int, share: float) -> dict:
        rows = [{"date": "2025-07-01", "quarter": "2025Q3", "turnover": 1.5, "share": share,
                 "cum_share": share, "build": True, "days_since_quarter_end": None,
                 "held": 30, "kept": 0, "replaced_implied": share * 30,
                 "first_trading_day_of_month": True}]
        return {"rows": rows, "summary": qtt.summarize(rows), "n_codes": 300,
                "window": ["2024-07-01", "2025-06-30"],
                "rebalance_months": ["2025-07"]}

    def summ(share: float) -> dict:
        return {"n_days": 6, "n_traded": 6, "total": 10.4273, "mean_traded_turnover": 1.73,
                "mean_rebalance_turnover": 1.88, "rebalance_range": [1.82, 1.95],
                "max_date": "2025-10-08",
                "max_turnover": 3.0, "max_share": share, "max_over_flag": share > 0.4,
                "max_one_way_nav_pct": 150.0, "days_to_cover": {"50": 2, "80": 4, "90": 5},
                "near_quarter_end_share": 0.9, "near_quarter_end_days": 5,
                "build_share": 0.1, "median_turnover": 1.6}

    def block(share: float) -> dict:
        period_3 = blk(3, share)
        period_3["summary"] = summ(share)
        return {"window": ["2025-07-01", "2026-12-04"], "n_codes": 300,
                "rebalance_months": ["2025-07"], "period_3": period_3,
                "period_1": blk(1, 0.05)}

    p = {"meta": {"run_at": "2026-12-07T02:00+08:00", "top_n": 30, "n_factors": 3,
                  "limitations": ["样本内"]},
         "control": [{"window": "reference", "period": 1, "got": 33.4192,
                      "expected": 33.4192, "diff": 0.0, "ok": True},
                     {"window": "reference", "period": 3, "got": 10.4273,
                      "expected": 10.4273, "diff": 0.0, "ok": True},
                     {"window": "under_test", "period": 1, "got": 21.1192,
                      "expected": 21.1192, "diff": 0.0, "ok": True},
                     {"window": "under_test", "period": 3, "got": 6.4955,
                      "expected": 6.4955, "diff": 0.0, "ok": True}],
         "windows": {"reference": block(max_share), "under_test": block(max_share)},
         "conclusion": []}
    p["conclusion"] = qtt.conclude(p)
    return p


def test_conclusion_states_flag_and_refuses_profit_claims():
    text = " ".join(qtt.conclude(_payload(0.6)))
    assert "> 40% 阈值" in text
    assert "降频省的是**总量**，不是**峰值**" in text
    assert "实盘" not in text and "可盈利" not in text

    low = " ".join(qtt.conclude(_payload(0.2)))
    assert "未越 40% 线" in low
    # 未越线时不许就此说「不集中」：必须点明分母摊薄 + 时间上 100% 集中
    assert "不是「不集中」" in low and "100% 集中" in low


def test_render_contains_both_windows_and_peak_table():
    text = qtt.render(_payload(0.6))
    assert "参照窗" in text and "独立窗" in text
    assert "峰值集中度" in text
    assert "覆盖 50% 需几日" in text
    assert "promotion_allowed=false" in text
