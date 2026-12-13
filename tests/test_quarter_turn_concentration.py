"""tests/test_quarter_turn_concentration.py — 季度换手的月度集中度（q-269）方法学。

守七件事：

1. |r| 三分位只按绝对值排、同值按月份升序、缺月份直接抛错（不静默丢期）；
2. 分组统计的合计/均值/年化与 savings 恒等式（savings=月度−季度）；
3. 集中度把建仓月单列：建仓月不计入换仓月数，也不进非建仓分母；
4. 省下的换手在换仓月/非换仓月、|r| 组之间的拆分必须恰好加总；
5. 落盘表解析要吃下 "+1.21%" 与 "+0.99pp" 两种写法，占位符不能当 0；
6. 对账闸门缺月份/超差都判 FAIL，13.615bp 锚点偏离 1e-6 判 FAIL；
7. 对账不过时结论必须写「作废」，通过时才允许给出「集中度是否依赖少数月份」的答案。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import quarter_turn_concentration as qtc  # noqa: E402


def _rows() -> list[dict]:
    """两窗各 3 期；季度格只在 2024-10 / 2025-10 换仓。"""
    windows = ["independent"] * 3 + ["reference"] * 3
    months = ["2024-08", "2024-09", "2024-10", "2025-08", "2025-09", "2025-10"]
    q_turn = [0.0, 0.0, 1.5, 0.0, 0.0, 1.6]
    m_turn = [1.8, 1.7, 2.0, 1.9, 1.8, 2.0]
    q_net = [0.02, -0.01, 0.03, 0.05, -0.03, 0.01]
    m_net = [0.00, 0.01, -0.02, 0.00, 0.01, -0.01]
    return [{"month": mo, "window": w, "q_turn": q, "m_turn": m,
             "q_net": qn, "m_net": mn, "diff": qn - mn}
            for mo, w, q, m, qn, mn in zip(months, windows, q_turn, m_turn, q_net, m_net)]


def _bench_r() -> dict[str, float]:
    return {"2024-08": 0.01, "2024-09": -0.02, "2024-10": 0.03,
            "2025-08": 0.05, "2025-09": -0.04, "2025-10": 0.02}


def _turn_map(rows: list[dict]) -> dict[str, dict]:
    """季度/月度逐月换手，窗口首月（建仓）1.0。"""
    return {
        "independent": {"q": {"2024-07": 1.0, "2024-08": 0.0, "2024-09": 0.0, "2024-10": 1.5},
                        "m": {"2024-07": 1.0, "2024-08": 1.8, "2024-09": 1.7, "2024-10": 2.0},
                        "build": "2024-07"},
        "reference": {"q": {"2025-07": 1.0, "2025-08": 0.0, "2025-09": 0.0, "2025-10": 1.6},
                      "m": {"2025-07": 1.0, "2025-08": 1.9, "2025-09": 1.8, "2025-10": 2.0},
                      "build": "2025-07"},
    }


# ── 三分位 ──────────────────────────────────────────────────────────────────


def test_assign_terciles_counts_10_9_9():
    rows = [{"month": f"2024-{i + 1:02d}", "q_turn": 0.0, "m_turn": 1.0,
             "q_net": 0.0, "m_net": 0.0, "diff": 0.0} for i in range(28)]
    r = {r["month"]: (i + 1) / 100.0 for i, r in enumerate(rows)}
    got = qtc.assign_terciles(rows, r)
    counts = {g: sum(1 for x in got if x["group"] == g) for g in qtc.GROUP_ORDER}
    assert counts == {"low": 10, "mid": 9, "high": 9}


def test_assign_terciles_orders_by_abs_then_month():
    rows = [{"month": "2024-09", "q_turn": 0.0, "m_turn": 1.0, "q_net": 0.0,
             "m_net": 0.0, "diff": 0.0},
            {"month": "2024-08", "q_turn": 0.0, "m_turn": 1.0, "q_net": 0.0,
             "m_net": 0.0, "diff": 0.0},
            {"month": "2024-10", "q_turn": 0.0, "m_turn": 1.0, "q_net": 0.0,
             "m_net": 0.0, "diff": 0.0}]
    r = {"2024-08": -0.03, "2024-09": 0.03, "2024-10": 0.01}
    got = qtc.assign_terciles(rows, r)
    # 前两名 |r| 同为 0.03，按月份升序：2024-08 先
    assert [x["month"] for x in sorted(got, key=lambda x: x["group_rank"])] == \
        ["2024-10", "2024-08", "2024-09"]
    assert [x["group"] for x in got] == ["high", "mid", "low"]
    assert got[0]["abs_r"] == pytest.approx(0.03)


def test_assign_terciles_rejects_missing_bench():
    with pytest.raises(ValueError):
        qtc.assign_terciles(_rows(), {"2024-08": 0.01})


# ── 分组统计 ────────────────────────────────────────────────────────────────


def test_group_stats_identity_and_annualize():
    rows = qtc.assign_terciles(_rows(), _bench_r())
    g = qtc.group_stats(rows)
    assert sum(v["n"] for v in g.values()) == len(rows)
    for key in qtc.GROUP_ORDER:
        v = g[key]
        if not v["n"]:
            continue
        assert v["q_net_sum"] == pytest.approx(v["q_net_mean"] * v["n"])
        assert v["diff_sum"] == pytest.approx(v["q_net_sum"] - v["m_net_sum"])
        assert v["savings_sum"] == pytest.approx(sum(
            r["m_turn"] - r["q_turn"] for r in rows if r["group"] == key))
        assert v["q_net_annual"] == pytest.approx(v["q_net_mean"] * 12.0)
        assert v["rebalance_n"] == sum(1 for r in rows
                                       if r["group"] == key and r["q_turn"] > 0)


# ── 集中度 ──────────────────────────────────────────────────────────────────


def test_concentration_separates_build_month():
    rows = _rows()
    conc = qtc.concentration(rows, _turn_map(rows))
    assert conc["rebalance_n"] == 2
    assert conc["build_q"] == pytest.approx(2.0)
    assert conc["nonbuild_q"] == pytest.approx(1.5 + 1.6)
    assert conc["total_q"] == pytest.approx(1.0 + 1.0 + 1.5 + 1.6)
    assert conc["build_share_of_total"] == pytest.approx(2.0 / conc["total_q"])
    # 两期就是全部非建仓换手，top3 占比 100%
    assert conc["top3_share_of_nonbuild"] == pytest.approx(1.0)
    assert conc["top3_share_of_total"] == pytest.approx(3.1 / conc["total_q"])
    assert conc["rebalance_max_min_ratio"] == pytest.approx(1.6 / 1.5)


def test_concentration_savings_equals_monthly_minus_quarterly():
    rows = _rows()
    turn = _turn_map(rows)
    conc = qtc.concentration(rows, turn)
    assert conc["savings_total"] == pytest.approx(
        sum(sum(v["m"].values()) - sum(v["q"].values()) for v in turn.values()))


def test_concentration_top3_caps_at_rebalance_count():
    rows = _rows()
    conc = qtc.concentration(rows, _turn_map(rows))
    assert len(conc["top3"]) == 2
    assert conc["top3"][0]["month"] == "2025-10"     # 1.6 > 1.5


# ── 省下的换手 ──────────────────────────────────────────────────────────────


def test_savings_split_and_group_shares_add_up():
    rows = qtc.assign_terciles(_rows(), _bench_r())
    conc = qtc.concentration(rows, _turn_map(rows))
    sav = qtc.savings_analysis(rows, conc)
    assert sav["rebalance"] + sav["nonrebalance"] == pytest.approx(sav["total"])
    assert sav["rebalance_share"] + sav["nonrebalance_share"] == pytest.approx(1.0)
    assert sum(sav["by_group"].values()) == pytest.approx(sav["total"])
    assert sum(sav["by_group_share"].values()) == pytest.approx(1.0)
    # 换仓月的 savings 只来自 1.8−1.5 / 1.9−1.6 等小额差
    assert sav["nonrebalance"] == pytest.approx(1.8 + 1.7 + 1.8 + 1.9)


def test_savings_top_abs_months_and_corr():
    rows = qtc.assign_terciles(_rows(), _bench_r())
    conc = qtc.concentration(rows, _turn_map(rows))
    sav = qtc.savings_analysis(rows, conc)
    assert sav["top_abs_months"][0] == "2025-08"      # |−0.05| 最大
    assert sav["top_abs_rebalance_n"] <= 3
    assert sav["corr_abs_r"] is None or math.isfinite(sav["corr_abs_r"])


# ── 落盘表解析 ──────────────────────────────────────────────────────────────


def test_parse_md_rows_reads_pct_and_pp():
    text = "\n".join([
        "| 月份 | 窗口 | 季度换手 | 季度净超额 | 月度换手 | 月度净超额 | 差(季−月) | 标记 |",
        "|---|---|---|---|---|---|---|---|",
        "| 2024-10 | independent | 1.741 | +3.44% | 2.000 | +6.21% | -2.77pp | — |",
        "| 2025-05 | independent | 0.000 | -3.97% | 1.874 | +3.40% | -7.37pp | 极端·差 |",
    ])
    got = qtc.parse_md_rows(text)
    assert [r["month"] for r in got] == ["2024-10", "2025-05"]
    assert got[0]["q_net"] == pytest.approx(0.0344)
    assert got[0]["diff"] == pytest.approx(-0.0277)
    assert got[1]["m_turn"] == pytest.approx(1.874)


def test_pct_and_pp_placeholders_are_nan():
    assert math.isnan(qtc._pct_to_frac("—"))
    assert math.isnan(qtc._pp_to_frac("—"))


# ── 对账 ────────────────────────────────────────────────────────────────────


def test_compare_row_sets_flags_missing_and_tolerance():
    a = [{"month": "2024-08", "q_turn": 1.23456, "m_turn": 2.0},
         {"month": "2024-09", "q_turn": 0.0, "m_turn": 1.9}]
    b = [{"month": "2024-08", "q_turn": 1.2345, "m_turn": 2.0001}]
    got = qtc.compare_row_sets(a, b, ("q_turn", "m_turn"), tol=1e-3)
    assert got["n_compared"] == 1
    assert got["missing_months"] == ["2024-09"]
    assert not got["ok"]


def test_compare_row_sets_reports_worst_cell():
    a = [{"month": "2024-08", "q_turn": 1.0}]
    b = [{"month": "2024-08", "q_turn": 1.000002}]
    got = qtc.compare_row_sets(a, b, ("q_turn",), tol=1e-6)
    assert not got["ok"] and got["month"] == "2024-08" and got["field"] == "q_turn"


def test_gate_13bp_anchors_pass_and_fail():
    rows = _rows()
    live = {"pooled": qtc.cps.diff_annual(rows),
            "independent": qtc.cps.diff_annual([r for r in rows if r["window"] == "independent"]),
            "reference": qtc.cps.diff_annual([r for r in rows if r["window"] == "reference"])}
    assert qtc.gate_13bp_anchors(rows, live)["ok"]
    bad = dict(live, pooled=live["pooled"] + 1e-3)
    assert not qtc.gate_13bp_anchors(rows, bad)["ok"]


# ── 结论与报告 ────────────────────────────────────────────────────────────


def _conclusion_fixture():
    rows = qtc.assign_terciles(_rows(), _bench_r())
    rows = [{**r, "savings": r["m_turn"] - r["q_turn"]} for r in rows]
    conc = qtc.concentration(rows, _turn_map(rows))
    sav = qtc.savings_analysis(rows, conc)
    groups = qtc.group_stats(rows)
    gates = {"ok": True}
    return gates, groups, conc, sav, rows


def test_conclude_refuses_when_gate_fails():
    gates, groups, conc, sav, rows = _conclusion_fixture()
    out = qtc.conclude({"ok": False}, groups, conc, sav)
    assert len(out) == 1 and "作废" in out[0]


def test_conclude_answers_concentration_question():
    gates, groups, conc, sav, rows = _conclusion_fixture()
    out = qtc.conclude(gates, groups, conc, sav)
    text = "".join(out)
    assert "集中度不让" in text
    assert "依赖少数月份" in text
    assert "建仓月" in text


def test_render_contains_required_sections():
    gates, groups, conc, sav, rows = _conclusion_fixture()
    payload = {
        "meta": {
            "run_at": "2026-12-07T07:30:00+08:00",
            "top_n": 30,
            "n_codes": {"independent": 293, "reference": 300},
            "windows": {"independent": ["2024-07-01", "2025-06-30"],
                        "reference": ["2025-07-01", "2026-12-04"]},
            "primary_cost_bp": "13.615",
            "benchmark": "池内等权买入持有（零成本口径）月收益 |r| 三分位",
            "group_rule": "按 (|r|, month) 升序",
        },
        "gates": {
            "ok": True,
            "gate16": {"ok": True, "checks": {
                "independent:monthly:alpha": {"got": 0.2325, "expected": 0.2325,
                                              "abs_diff": 0.0, "ok": True},
                "independent:monthly:turnover": {"got": 21.1192, "expected": 21.1192,
                                                 "abs_diff": 0.0, "ok": True},
                "pooled:quarterly_detail": {"ok": True, "max_abs_diff": 4.55e-07,
                                            "worst_month": "2024-11", "n_compared": 28},
            }},
            "gate_pooled_16": {"got": -0.0584, "expected": -0.0584,
                               "abs_diff": 6.41e-07, "ok": True},
            "anchors_13bp": {"ok": True, "checks": {
                "pooled": {"got": -0.0624, "expected": -0.0624,
                           "abs_diff": 6.57e-07, "ok": True},
                "independent": {"got": -0.1908, "expected": -0.1908,
                                "abs_diff": 1.58e-07, "ok": True},
                "reference": {"got": 0.0207, "expected": 0.0207,
                              "abs_diff": 4.33e-07, "ok": True},
            }},
            "md_turn": {"ok": True, "n_compared": 6, "abs_diff": 4.9e-04,
                        "month": "2025-01", "field": "q_turn", "tol": 6e-4,
                        "missing_months": []},
            "md_ret": {"ok": True, "n_compared": 6, "abs_diff": 5.0e-05,
                       "month": "2025-05", "field": "q_net", "tol": 6e-5,
                       "missing_months": []},
            "exact": {"ok": True, "skipped": False, "n_compared": 6,
                      "abs_diff": 0.0, "month": "", "field": "", "tol": 1e-6,
                      "upstream_gate_ok": True},
        },
        "rows": rows,
        "groups": groups,
        "concentration": conc,
        "savings": sav,
        "conclusion": qtc.conclude(gates, groups, conc, sav),
    }
    text = qtc.render(payload)
    for token in ("对账闸门", "三分组", "换仓月的集中度", "建仓月", "省下的换手",
                  "结论", "口径与局限", "promotion_allowed=false"):
        assert token in text
