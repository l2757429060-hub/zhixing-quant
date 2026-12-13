"""scripts/turnover_attr.py 的单测：分桶守恒、与 buyhold_nav 对账、池子进出识别。

不读真实行情、不联网；合成面板直接驱动 decompose/summarize/render。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from scripts import combo_cohort as cc
from scripts import oos_validate as ov
from scripts import turnover_attr as ta


def _panel(n_codes: int = 40, days: int = 126, adv: float = 1e7,
           drop_code_after: int | None = None) -> pd.DataFrame:
    """价格上行、因子随时间轮转；drop_code_after 用来模拟某只票中途从池子消失。"""
    dates = pd.bdate_range(ov.OOS_START, periods=days)
    rows: list[dict] = []
    for c in range(n_codes):
        code = f"{c:06d}"
        price = 10.0
        for i, d in enumerate(dates):
            if drop_code_after is not None and c == 0 and i >= drop_code_after:
                continue
            price *= 1.001
            rows.append({
                "date": d, "code": code, "name": f"测试{code}",
                "open": price, "high": price, "low": price, "close": price,
                "volume": 1e6, "amount": adv, "turnover": 1.0,
                "ret": 0.001, "adv20": adv,
                "factor": math.sin(i / 9.0 + c / 3.0),
            })
    return pd.DataFrame(rows)


def test_buckets_sum_to_turn_per_rebalance():
    records = ta.decompose(_panel(), top_n=30)
    assert records
    for r in records:
        assert sum(r["buckets"].values()) == pytest.approx(r["turn"], abs=1e-9)


def test_total_matches_buyhold_nav_turn_series():
    panel = _panel()
    records = ta.decompose(panel, top_n=30)
    turns: list[float] = []
    cc.buyhold_nav(panel, top_n=30, unit_cost=ta.UNIT_COST, mode="buyhold", turns_out=turns)
    # 单条记录保留 6 位小数，累计误差允许 1e-5（调仓次数越多误差越大，但不会变号）
    assert sum(r["turn"] for r in records) == pytest.approx(float(sum(turns)), abs=1e-5)


def test_first_rebalance_is_initial_bucket():
    records = ta.decompose(_panel(), top_n=30)
    first = records[0]["buckets"]
    assert first["initial"] == pytest.approx(1.0, abs=1e-6)
    assert first["score"] == 0 and first["universe"] == 0 and first["drift"] == 0


def test_missing_code_counts_as_universe_bucket():
    # 代码 000000 在第 40 天后从面板消失 → 掉出持仓的理由应记到池子进出
    records = ta.decompose(_panel(drop_code_after=40), top_n=40)
    universe = sum(r["buckets"]["universe"] for r in records)
    assert universe > 0


def test_summarize_shares_sum_to_one():
    s = ta.summarize(ta.decompose(_panel(), top_n=30))
    assert s["check_buckets_sum_to_turn"] is True
    assert sum(v for v in s["share"].values() if v is not None) == pytest.approx(1.0, abs=1e-6)
    assert s["turn_sum"] == pytest.approx(sum(s["totals"].values()), abs=1e-9)


def test_render_reports_buckets_and_reconciliation():
    s = ta.summarize(ta.decompose(_panel(), top_n=30))
    payload = {
        "meta": {"run_at": "2026-12-06T18:00:00+08:00", "window": [ov.OOS_START, ov.OOS_END],
                 "top_n": 30, "n_factors": 8, "alpha_power_check": {"turnover_sum": 33.4192}},
        "summary": s,
        "records": [],
    }
    text = ta.render(payload)
    assert "换手归因" in text
    for label in ta.BUCKET_LABELS.values():
        assert label.split("（")[0] in text
    assert "对账" in text
    assert "一致" in text
    assert "不是实盘成交记录" in text
