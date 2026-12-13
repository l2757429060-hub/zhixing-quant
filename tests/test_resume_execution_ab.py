"""`research/resume_execution_ab.py` 的单测：合成盘面上钉死「停牌→复牌」的成交口径。

覆盖：
1. 无停牌时 `impute` 必须与 `hold_band.nav_with_band(buffer=0)` 逐点、逐日换手相同；
2. 调仓日停牌的老仓：`resume_open` / `resume_close` 与基线差出来的方向由复牌跳空决定；
3. 窗口内一直不复牌：不假装成交，期末仍有未成交仓位；
4. `resume_next_close` 的成交日比复牌日晚一个交易日；
5. 决策日口径下买入侧不可能被停牌挡（名单要求当日因子）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research import exec_open as eo  # noqa: E402
from research import resume_execution_ab as rx  # noqa: E402
from scripts import hold_band as hb  # noqa: E402


def make_panel(dates: list[str], codes: list[str], closes: dict[str, list[float]],
               factors: dict[str, float], drops: set[tuple[str, str]] = ()) -> pd.DataFrame:
    rows = []
    for code in codes:
        for k, d in enumerate(dates):
            if (code, d) in drops:
                continue
            c = closes[code][k]
            rows.append({"date": pd.Timestamp(d), "code": code, "name": code,
                         "open": c * 0.99, "high": c * 1.02, "low": c * 0.98,
                         "close": c, "volume": 1e6, "amount": c * 1e6,
                         "turnover": 1.0, "factor": factors[code]})
    return pd.DataFrame(rows)


def opens_of(panel: pd.DataFrame, mkt: hb.Market) -> np.ndarray:
    arr, _ = rx.open_matrix(panel, mkt)
    return arr


def targets_of(mkt: hb.Market, top_n: int = 30) -> dict[int, list[str]]:
    return {d: eo.pick_blocks(mkt, [d], top_n)[0] for d in eo.decision_indices(mkt.dates)}


@pytest.fixture()
def base_market():
    codes = [f"0000{i:02d}" for i in range(1, 36)]
    dates = ["2024-07-01", "2024-07-02", "2024-07-31", "2024-08-01",
             "2024-08-02", "2024-08-30", "2024-09-02", "2024-09-30"]
    closes = {c: [10.0 + 0.01 * k + 0.001 * i for k in range(len(dates))]
              for i, c in enumerate(codes)}
    factors = {c: float(100 - i) for i, c in enumerate(codes)}   # 排名固定
    panel = make_panel(dates, codes, closes, factors)
    mkt = hb.Market.from_panel(panel)
    return {"panel": panel, "mkt": mkt, "codes": codes, "dates": dates, "closes": closes,
            "factors": factors}


def test_impute_matches_nav_with_band(base_market):
    mkt = base_market["mkt"]
    opens = opens_of(base_market["panel"], mkt)
    targets = targets_of(mkt)
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=30, unit_cost=hb.BASELINE_COST, buffer=0.0,
                                min_hold_days=0, period=1, turns_out=turns_ref)
    curve, turns = rx.nav_resume(mkt, opens, targets, "impute", hb.BASELINE_COST)
    assert len(curve) == len(curve_ref) == len(turns) == len(turns_ref)
    assert np.max(np.abs(np.asarray(curve) - np.asarray(curve_ref))) < 1e-12
    assert np.max(np.abs(np.asarray(turns) - np.asarray(turns_ref))) < 1e-12


def test_resume_open_and_close_use_resume_price(base_market):
    """停牌票复牌价跳空 +10%：开盘/收盘成交都应把这段价差算进去，且方向一致。"""
    mkt = base_market["mkt"]
    codes, dates, closes, factors = (base_market["codes"], base_market["dates"],
                                     base_market["closes"], base_market["factors"])
    victim = codes[29]                    # 排名第 30，调仓日若停牌就会被卖出
    susp = "2024-08-01", "2024-08-02"     # 8 月首个交易日及次日停牌
    patch = {c: list(v) for c, v in closes.items()}
    patch[victim] = [patch[victim][k] for k in range(len(dates))]
    for k, d in enumerate(dates):
        if d >= susp[0]:
            patch[victim][k] = patch[victim][k] * 1.10      # 复牌后整体高 10%
    panel = make_panel(dates, codes, patch, factors, drops={(victim, d) for d in susp})
    mkt2 = hb.Market.from_panel(panel)
    opens = opens_of(panel, mkt2)
    targets = targets_of(mkt2)

    impute, _ = rx.nav_resume(mkt2, opens, targets, "impute", hb.BASELINE_COST)
    log = {}
    ropen, _ = rx.nav_resume(mkt2, opens, targets, "resume_open", hb.BASELINE_COST, log)
    rclose, _ = rx.nav_resume(mkt2, opens, targets, "resume_close", hb.BASELINE_COST)
    events = log["sell_events"]
    assert len(events) == 1
    assert events[0]["code"] == victim
    assert 0.085 < events[0]["gap_vs_last_close"] < 0.105
    # 复牌价更高 → 晚卖反而多赚这段价差（净值高于基线）
    assert rclose[-1] > impute[-1]
    assert ropen[-1] < rclose[-1]          # 合成盘面 open=0.99*close
    assert log["blocked_sell"] == 1


def test_never_resumes_is_not_faked(base_market):
    mkt = base_market["mkt"]
    codes, dates, closes, factors = (base_market["codes"], base_market["dates"],
                                     base_market["closes"], base_market["factors"])
    victim = codes[29]
    drops = {(victim, d) for d in dates if d >= "2024-08-01"}
    panel = make_panel(dates, codes, closes, factors, drops=drops)
    mkt2 = hb.Market.from_panel(panel)
    opens = opens_of(panel, mkt2)
    targets = targets_of(mkt2)
    log = {}
    curve, _ = rx.nav_resume(mkt2, opens, targets, "resume_close", hb.BASELINE_COST, log)
    assert log["blocked_sell"] >= 1
    assert log["unfilled_final"] == 1
    assert log["sell_events"] == []
    assert np.isfinite(curve[-1])


def test_resume_next_close_fills_one_day_later(base_market):
    mkt = base_market["mkt"]
    codes, dates, closes, factors = (base_market["codes"], base_market["dates"],
                                     base_market["closes"], base_market["factors"])
    victim = codes[29]
    susp = "2024-08-01"
    drops = {(victim, susp)}
    patch = {c: list(v) for c, v in closes.items()}
    for k, d in enumerate(dates):
        if d >= susp:
            patch[victim][k] *= 1.05
    panel = make_panel(dates, codes, patch, factors, drops=drops)
    mkt2 = hb.Market.from_panel(panel)
    opens = opens_of(panel, mkt2)
    targets = targets_of(mkt2)
    log = {}
    rx.nav_resume(mkt2, opens, targets, "resume_next_close", hb.BASELINE_COST, log)
    ev = log["sell_events"]
    assert len(ev) == 1
    fill_idx = list(mkt2.dates).index(pd.Timestamp(ev[0]["fill"]))
    reb_idx = list(mkt2.dates).index(pd.Timestamp(ev[0]["rebalance"]))
    assert fill_idx == reb_idx + 2        # 复牌日 +1 个交易日


def test_no_blocked_buys_in_decision_day_convention(base_market):
    mkt = base_market["mkt"]
    opens = opens_of(base_market["panel"], mkt)
    targets = targets_of(mkt)
    for mode in ("resume_open", "resume_close", "resume_next_close"):
        log = {}
        rx.nav_resume(mkt, opens, targets, mode, hb.BASELINE_COST, log)
        assert log["blocked_buy"] == 0
        assert log["blocked_sell"] == 0
