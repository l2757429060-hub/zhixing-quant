"""长窗延伸的守门（q-419）：相位/分年/对照组/文字纪律。

不跑真实数据：用合成行情验证「同一实现、只换相位」的读数口径，
以及「对照组没对账就不许出结论」「t<1.96 不许写成 alpha」。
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

from research import quarterly_net_alpha as qna  # noqa: E402
from research import quarterly_oos_extend as qoe  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402


def _market(n_codes: int = 6, days: int = 70) -> tuple[hb.Market, dict[float, list[float]]]:
    dates = list(pd.bdate_range("2021-07-01", periods=days))
    codes = [f"60000{i}" for i in range(n_codes)]
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0005, 0.02, size=(days, n_codes))
    price = 10.0 * np.cumprod(1.0 + rets, axis=0)
    rankings = {}
    for i, d in enumerate(dates):
        order = list(rng.permutation(n_codes))
        rankings[d] = [codes[j] for j in order]
    mkt = hb.Market(dates=dates, codes=codes, price=price, rankings=rankings,
                    cidx={c: i for i, c in enumerate(codes)})
    rows = [{"date": d, "code": c, "close": float(price[i, j]), "factor": 1.0}
            for i, d in enumerate(dates) for j, c in enumerate(codes)]
    panel = pd.DataFrame(rows)
    bench = {cb: rf.bench_at(panel, n_codes, cb) for cb in qna.COSTS_BP}
    bench[0.0] = rf.bench_at(panel, n_codes, 0.0)
    return mkt, bench


def test_rebalance_months_phase_matches_period_offset():
    dates = list(pd.bdate_range("2021-07-01", "2022-06-30"))
    # 相位 0：季初月 7/10/1/4；-1：季末月 9/12/3/6；+1：季中月 8/11/2/5
    assert qoe.rebalance_months(dates, 3, 0)[:4] == ["2021-07", "2021-10", "2022-01", "2022-04"]
    assert qoe.rebalance_months(dates, 3, -1)[:4] == ["2021-07", "2021-09", "2021-12", "2022-03"]
    assert qoe.rebalance_months(dates, 3, 1)[:4] == ["2021-07", "2021-08", "2021-11", "2022-02"]
    assert len(qoe.rebalance_months(dates, 1, 0)) == 12


def test_phase_average_aligns_months_and_drops_missing():
    a = [("2021-07", 0.01), ("2021-08", 0.02), ("2021-09", 0.03)]
    b = [("2021-07", 0.03), ("2021-08", 0.00), ("2021-10", 0.05)]
    out = qoe.phase_average([a, b])
    assert [k for k, _ in out] == ["2021-07", "2021-08"]
    assert out[0][1] == pytest.approx(0.02)
    assert out[1][1] == pytest.approx(0.01)


def test_yearly_table_is_arithmetic_sum_per_year():
    pairs = [("2021-07", 0.01), ("2021-08", -0.02), ("2022-01", 0.03), ("2022-02", 0.03)]
    out = qoe.yearly_table(pairs)
    assert [r["year"] for r in out] == [2021, 2022]
    assert out[0]["n_months"] == 2 and out[0]["excess_pp"] == pytest.approx(-1.0)
    assert out[1]["excess_pp"] == pytest.approx(6.0)


def test_run_offset_reproduces_qna_when_phase_zero():
    """offset=0 的月度必须与 qna.run_period 逐位一致，否则两份表不可并排。"""
    mkt, bench = _market()
    base = qna.run_period(mkt, bench, 2, 1)
    got = qoe.run_offset(mkt, bench, 2, 1, 0)
    assert got["turnover_sum"] == pytest.approx(base["turnover_sum"], rel=1e-12)
    for cb in qna.COSTS_BP:
        k = f"{cb:g}"
        assert got["net"][k] == pytest.approx(base["net_by_cost_bp"][k], rel=1e-12, abs=1e-12)
    assert got["breakeven_bp"] == pytest.approx(base["breakeven_bp"], rel=1e-9)


def test_quarterly_turnover_drops_below_monthly():
    mkt, bench = _market(days=200)
    m = qoe.run_offset(mkt, bench, 2, 1, 0)
    q = qoe.run_offset(mkt, bench, 2, 3, 0)
    assert q["turnover_sum"] < m["turnover_sum"]


def _row(net13: float, t13: float, turn: float, gross: float, months: int = 65) -> dict:
    return {"period_months": 3, "turnover_sum": turn, "alpha_gross_0bp": gross,
            "net_by_cost_bp": {"13.615": net13, "16": net13, "26.1": net13, "27.2": net13},
            "t_by_cost_bp": {"13.615": t13, "16": t13, "26.1": t13, "27.2": t13},
            "breakeven_bp": gross / turn * 1e4 if turn else None, "n_months": months}


def _payload(**override) -> dict:
    ext_q = _row(0.0024, 0.06, 39.03, 0.0103)
    ext_m = _row(0.0655, 1.51, 123.08, 0.0952, months=65)
    oos_q = _row(0.0586, 0.68, 10.43, 0.0659, months=17)
    oos_m = _row(0.0379, 0.36, 33.42, 0.0676, months=17)
    rob_q = _row(0.0002, 0.01, 32.19, 0.0084, months=53)
    rob_m = _row(0.0854, 1.72, 100.60, 0.1151, months=53)
    other = _row(-0.0414, -0.78, 20.41, -0.0341, months=35)
    phase_runs = [{"offset": -1, "turnover_sum": 40.03, "gross": -0.0147, "breakeven_bp": None,
                   "net": {"13.615": -0.0230, "16": -0.0245, "26.1": -0.0307},
                   "t": {"13.615": -0.68, "16": -0.72, "26.1": -0.90}},
                  {"offset": 0, "turnover_sum": 39.03, "gross": 0.0103, "breakeven_bp": 2.6,
                   "net": {"13.615": 0.0024, "16": 0.0010, "26.1": -0.0049},
                   "t": {"13.615": 0.06, "16": 0.03, "26.1": -0.13}},
                  {"offset": 1, "turnover_sum": 41.37, "gross": 0.0117, "breakeven_bp": 2.8,
                   "net": {"13.615": 0.0025, "16": 0.0009, "26.1": -0.0059},
                   "t": {"13.615": 0.06, "16": 0.02, "26.1": -0.14}}]
    payload = {
        "meta": {"extended_months": 65},
        "control": {"ok": True, "turnover_got": 33.4192, "turnover_expected": 33.4192,
                    "alpha_got": 0.032696, "alpha_expected": 0.032696, "alpha_diff": 0.0},
        "windows": {
            "extended": {"rows": [ext_m, ext_q]},
            "oos": {"rows": [oos_m, oos_q]},
            "robust": {"rows": [rob_m, rob_q]},
            "train": {"rows": [ext_m, other]},
            "holdout": {"rows": [_row(0.2379, 3.13, 21.12, 0.2681, months=11), other]},
        },
        "phases": {
            "extended": {"runs": phase_runs,
                         "phase_avg": {"13.615": {"alpha_annual": -0.0061, "t_stat": -0.31}}},
            "oos": {"runs": [{"offset": -1, "turnover_sum": 11.77, "gross": -0.0559,
                              "breakeven_bp": None,
                              "net": {"13.615": -0.0642, "16": -0.0657},
                              "t": {"13.615": -0.70, "16": -0.72}},
                             {"offset": 0, "turnover_sum": 10.43, "gross": 0.0659,
                              "breakeven_bp": 63.2,
                              "net": {"13.615": 0.0586, "16": 0.0573},
                              "t": {"13.615": 0.68, "16": 0.66}},
                             {"offset": 1, "turnover_sum": 12.34, "gross": 0.0036,
                              "breakeven_bp": 2.9,
                              "net": {"13.615": -0.0063, "16": -0.0080},
                              "t": {"13.615": -0.07, "16": -0.09}}],
                    "phase_avg": {"13.615": {"alpha_annual": -0.0040, "t_stat": -0.07},
                                  "16": {"alpha_annual": -0.0055, "t_stat": -0.10}}},
        },
        "yearly": {
            "quarterly": {"13.615": [{"year": 2021, "excess_pp": 0.46, "n_months": 5},
                                     {"year": 2022, "excess_pp": 1.89, "n_months": 12},
                                     {"year": 2023, "excess_pp": -7.83, "n_months": 12},
                                     {"year": 2024, "excess_pp": 3.75, "n_months": 12}]},
            "monthly": {"13.615": [{"year": 2021, "excess_pp": -5.59, "n_months": 5},
                                   {"year": 2022, "excess_pp": 18.91, "n_months": 12},
                                   {"year": 2023, "excess_pp": -12.31, "n_months": 12},
                                   {"year": 2024, "excess_pp": 22.90, "n_months": 12}]},
        },
    }
    payload.update(override)
    return payload


def test_conclusion_refuses_when_control_fails():
    bad = _payload()
    bad["control"] = {"ok": False, "turnover_got": 30.0, "turnover_expected": 33.4192,
                      "alpha_diff": 0.01}
    out = qoe.conclusion(bad)
    assert len(out) == 1
    assert "对照组未通过" in out[0]


def test_conclusion_states_phase_average_kills_two_window_claim():
    out = qoe.conclusion(_payload())
    text = " ".join(out)
    assert "相位平均后 OOS 也是负的" in text
    assert "两窗同为正" in text


def test_conclusion_never_calls_sub_196_alpha():
    out = qoe.conclusion(_payload())
    text = " ".join(out)
    assert "低于 1.96" in text and "不能把任一条读成 alpha" in text
    assert "可盈利" not in text and "实盘" not in text


def test_conclusion_judgement_is_derived_not_fixed():
    """毛超额损耗小于省下的成本时，判读不许写成「代价大于收益」。"""
    p = _payload()
    cheap = _row(0.0600, 1.2, 39.03, 0.0900)   # 季度毛超额接近月度
    p["windows"] = dict(p["windows"])
    p["windows"]["extended"] = {"rows": [p["windows"]["extended"]["rows"][0], cheap]}
    text = " ".join(qoe.conclusion(p))
    assert "代价大于收益" not in text
