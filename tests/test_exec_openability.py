"""tests/test_exec_openability.py — 开盘可执行性审计的口径守卫（q-197）。

守五件事：

1. 板别涨停阈值：主板 9.8%、创业板/科创 19.5%、ST 4.8%；
2. 买不到判定：停牌 / 一字 / 开盘涨停，能买必须返回 None；
3. 替代规则：一字票在 substitute 模式换下一名、在 delay 模式用收盘价；
4. 比例判定：≤2% 才写「原假设可保留」，超过 2% 必须写「material」；
5. 报告带 promotion_allowed=false，守门不过写 BLOCKED。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import hold_band as hb  # noqa: E402

_spec = importlib.util.spec_from_file_location("exec_openability_under_test",
                                               ROOT / "research" / "exec_openability.py")
xop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xop)

DATES = [pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-02"),
         pd.Timestamp("2026-07-31"), pd.Timestamp("2026-08-03"),
         pd.Timestamp("2026-08-04")]


def _mkt(codes, price, rankings=None):
    return hb.Market(dates=list(DATES[: len(price)]), codes=codes,
                     price=np.asarray(price, dtype=float),
                     rankings=rankings or {d: list(codes) for d in DATES[: len(price)]},
                     cidx={c: i for i, c in enumerate(codes)})


def test_limit_threshold_by_board():
    assert xop.limit_threshold("600000") == pytest.approx(0.098)
    assert xop.limit_threshold("300750") == pytest.approx(0.195)
    assert xop.limit_threshold("688981") == pytest.approx(0.195)
    assert xop.limit_threshold("600000", "*ST某某") == pytest.approx(0.048)


def test_buy_block_reason_cases():
    assert xop.buy_block_reason(10.0, 10.5, 9.5, 10.0, 0.098) is None
    assert xop.buy_block_reason(np.nan, 10.0, 9.5, 10.0, 0.098) == "suspended"
    assert xop.buy_block_reason(10.0, 10.0, 10.0, 10.0, 0.098) == "one_price"
    assert xop.buy_block_reason(11.0, 11.0, 10.4, 10.0, 0.098) == "limit_up_open"
    # 创业板 19.5% 阈值：主板 10% 的涨幅不算涨停
    assert xop.buy_block_reason(11.0, 11.2, 10.4, 10.0, 0.195) is None


def test_plan_execution_substitute_and_delay():
    codes = ["c0", "c1", "c2"]
    price = np.array([[10.0, 10.0, 10.0], [10.0, 10.0, 10.0],
                      [10.0, 10.0, 10.0], [10.0, 10.0, 10.0], [10.0, 10.0, 10.0]])
    opens = price.copy()
    highs = price * 1.01
    lows = price * 0.99
    highs[1][1] = lows[1][1] = 10.0  # c1 执行日一字
    mats = {"open": opens, "high": highs, "low": lows}
    names = {c: "" for c in codes}
    mkt = _mkt(codes, price, {DATES[0]: ["c0", "c1", "c2"]})

    sub = xop.plan_execution(mkt, mats, names, {0: ["c0", "c1"]}, "substitute")
    assert sub["targets"][0] == ["c0", "c2"]
    assert sub["blocks"][0]["out"] == "c1" and sub["blocks"][0]["into"] == "c2"

    dly = xop.plan_execution(mkt, mats, names, {0: ["c0", "c1"]}, "delay")
    assert dly["targets"][0] == ["c0", "c1"]
    assert np.isfinite(dly["px"][1, mkt.cidx["c1"]])
    assert dly["blocks"][0]["action"] == "delay_close"

    raw = xop.plan_execution(mkt, mats, names, {0: ["c0", "c1"]}, "open")
    assert raw["targets"][0] == ["c0", "c1"]   # 原假设不处理，不删票


def test_nav_adaptive_matches_exec_open_when_all_buyable():
    codes = ["c0", "c1"]
    price = np.array([[10.0, 10.0], [11.0, 12.0], [11.5, 12.5],
                      [12.0, 13.0], [12.2, 13.2]])
    mkt = _mkt(codes, price)
    targets = {0: ["c0", "c1"], 2: ["c1", "c0"]}
    px = price.copy()
    curve, turns = xop.nav_adaptive(mkt, targets, px, price, hb.BASELINE_COST)
    ref, ref_turns, _ = xop.eo.nav_with_open_exec(mkt, targets, price, hb.BASELINE_COST)
    assert np.allclose(curve, ref, atol=1e-12)
    assert np.allclose(turns, ref_turns, atol=1e-12)


def test_audited_verdict_threshold():
    rows = {"a": {"blocked_ratio": 0.019}, "b": {"blocked_ratio": 0.001}}
    assert xop.audited_verdict(rows)["code"] == "negligible"
    rows = {"a": {"blocked_ratio": 0.03}, "b": {"blocked_ratio": 0.01}}
    out = xop.audited_verdict(rows)
    assert out["code"] == "material" and "3.0%" in out["text"]


def _payload(gate_ok: bool = True) -> dict:
    def block(alpha, t, turn):
        return {"alpha_annual": alpha, "t_stat": t, "turnover_sum": turn}

    rows = {}
    for tag in ("reference", "independent"):
        rows[tag] = {
            "counts": {"new_buys": 540, "suspended": 0, "one_price": 1,
                       "limit_up_open": 0, "no_prev_close": 0},
            "blocked": 1, "blocked_ratio": 0.0019,
            "close": {"16": block(0.0327, 0.31, 33.4192),
                      "13.615": block(0.0379, 0.36, 33.4192),
                      "27.2": block(0.0083, 0.08, 33.4192)},
            "variants": {
                "open": {"16": block(0.0325, 0.33, 33.4),
                         "13.615": block(0.0377, 0.38, 33.4),
                         "27.2": block(0.0081, 0.08, 33.4)},
                "delay": {"16": block(0.0325, 0.33, 33.4),
                          "13.615": block(0.0377, 0.38, 33.4),
                          "27.2": block(0.0081, 0.08, 33.4)},
                "substitute": {"16": block(0.0282, 0.29, 33.4),
                               "13.615": block(0.0334, 0.34, 33.4),
                               "27.2": block(0.0038, 0.04, 33.4)},
            },
            "blocks": [],
        }
    return {
        "meta": {"run_at": "2026-12-07T02:35:00+08:00", "top_n": 30,
                 "windows": {"reference": ["2025-07-01", "2026-12-04"],
                             "independent": ["2024-07-01", "2025-06-30"]},
                 "costs_bp": [16.0, 13.615, 27.2], "promotion_allowed": False},
        "gate": {"reference": {"passed": gate_ok, "alpha_got": 0.032696,
                               "alpha_expected": 0.032696, "turnover_got": 33.4192,
                               "turnover_expected": 33.4192},
                 "independent": {"passed": gate_ok, "alpha_got": 0.232549,
                                 "alpha_expected": 0.232549, "turnover_got": 21.1192,
                                 "turnover_expected": 21.1192}},
        "rows": rows,
        "blocks": [{"decision": "2026-05-06", "out": "002323", "reason": "one_price",
                    "action": "substitute", "into": "301298"}],
        "verdict": {"code": "negligible", "text": "低于 2%：原假设可以保留。"},
    }


def test_render_keeps_sample_label_and_gate():
    text = xop.render(_payload())
    assert "promotion_allowed=false" in text
    assert "低于 2%" in text
    assert "| reference | PASS |" in text
    assert "002323" in text

    blocked = xop.render(_payload(gate_ok=False))
    assert "BLOCKED" in blocked
