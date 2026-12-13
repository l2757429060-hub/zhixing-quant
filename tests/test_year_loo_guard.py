"""tests/test_year_loo_guard.py — q-730 逐年集中度护栏的纯函数与对账逻辑覆盖。

覆盖任务 accept 要求的三类：**缺年**（结构护栏）、**算术/权重口径**（不是几何、不是市值加权）、
**恒等式**（超额=算术差、年化=月均*12、delta_pp、成本=换手*16bp、剩余月数边界损耗）。
最后一组直接拿仓库里的四份落盘做真实对账，并做「改一个数就报漂移」的反向验证。
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import year_loo_guard as g  # noqa: E402


# ---------------------------------------------------------------- 口径：算术 vs 几何
def test_excess_is_arithmetic_not_geometric():
    port, bench = 0.21, 0.10
    assert g.arithmetic_excess_pp(port, bench) == pytest.approx(11.0)
    assert g.geometric_excess_pp(port, bench) == pytest.approx(10.0)
    # 差 1pp：两种口径绝不能混用（报告印的是 11.0）
    assert g.arithmetic_excess_pp(port, bench) - g.geometric_excess_pp(port, bench) == pytest.approx(1.0)


def test_geometric_guard_negative_denominator():
    assert g.geometric_excess_pp(0.1, -1.0) is None


def test_equal_weight_return_and_cap_weight_differ():
    rets = [0.10, 0.20, 0.30]
    assert g.equal_weight_return(rets) == pytest.approx(0.20)
    assert g.equal_weight_return(rets) != pytest.approx(
        sum(w * r for w, r in zip([0.5, 0.3, 0.2], rets)))   # 市值加权 0.17 ≠ 等权 0.20
    with pytest.raises(ValueError):
        g.equal_weight_return([])


def test_equal_weight_book_sums_to_one():
    n = 30
    assert sum([1.0 / n] * n) == pytest.approx(1.0)


# ---------------------------------------------------------------- 恒等式
def test_annualize_is_arithmetic():
    assert g.annualize_monthly(0.005) == pytest.approx(0.06)
    geo = (1.005 ** 12) - 1.0
    assert geo != pytest.approx(0.06)          # 几何年化 6.17%，与算术 6.00% 差 0.17pp
    assert g.annualize_monthly(None) is None


def test_delta_pp_identity():
    assert g.delta_pp(0.041035, 0.076921) == pytest.approx(-3.5886, abs=1e-4)
    assert g.delta_pp(None, 0.076921) is None


def test_turnover_annual_identity():
    # q-435 主表 2022：剩余换手 90.8466 / 973 个交易日 → 年化 22.688
    assert g.turnover_annual(90.8466, 973) == pytest.approx(22.6883, abs=1e-4)
    assert g.turnover_annual(90.8466, 0) is None


def test_months_slack_boundary_loss():
    mb = g.window_months(["2021-12-01", "2026-12-04"])
    assert mb == {2021: 1, 2022: 12, 2023: 12, 2024: 12, 2025: 12, 2026: 11}
    assert sum(mb.values()) == 60
    assert g.months_slack(47, 2022, mb) == 1        # 中间年份：多丢 1 个边界月 → 59
    assert g.months_slack(48, 2026, mb) == 1        # 末年只有 11 个月（写死的 12 会算成 0，掩掉边界损耗）
    assert g.months_slack(59, 2021, mb) == 0        # 残月年只有 12 月一个月 → 60
    assert g.months_slack(34, 2022, mb) == 14       # 两年同剔不是单年口径，缺口必须 >1 → 判失败
    assert g.months_gap_ok(0) and g.months_gap_ok(1)
    assert not g.months_gap_ok(14) and not g.months_gap_ok(-1)
    with pytest.raises(g.GuardError):
        g.months_slack(47, 2027, mb)                # 窗口外年份直接报错，不兜 0


# ---------------------------------------------------------------- 窗口自适配（q-740）
def test_window_months_cross_start_year():
    """跨起始年：2023-06 起 → 起始年只有 7 个月，末月 2028-05 覆盖到月末计 5 个月。"""
    mb = g.window_months(["2023-06-01", "2028-05-31"])
    assert mb == {2023: 7, 2024: 12, 2025: 12, 2026: 12, 2027: 12, 2028: 5}
    assert sum(mb.values()) == 60
    assert g.years_split(mb) == ((2023, 2024, 2025, 2026, 2027, 2028), ())
    total = sum(mb.values())
    for y, m in mb.items():
        assert g.months_slack(total - m, y, mb) == 0          # 无边界损耗
        assert g.months_slack(total - m - 1, y, mb) == 1      # 丢 1 个边界月仍在容差内
        assert not g.months_gap_ok(g.months_slack(total - m - 2, y, mb))


def test_window_months_full_year_and_partial_tail():
    """起始 1 月整年；末月不满（2026-03-15 只到 3 月中）不计入，覆盖到 3-31 才计入。"""
    mb = g.window_months(["2024-01-01", "2026-03-15"])
    assert mb == {2024: 12, 2025: 12, 2026: 2}
    assert sum(mb.values()) == 26
    mb_full = g.window_months(["2024-01-01", "2026-03-31"])
    assert mb_full == {2024: 12, 2025: 12, 2026: 3}
    assert sum(mb_full.values()) == 27
    assert g.years_split(mb) == ((2024, 2025, 2026), ())
    for bad in (["2024-01-01"], ["2024-01-01", "2024-01-15"], ["2026-01-01", "2024-01-01"],
                ["2024-13-01", "2026-01-01"]):
        with pytest.raises(g.GuardError):
            g.window_months(bad)


def test_window_months_real_meta_equals_report(docs):
    mb = g.window_months(docs[0]["meta"]["window"])
    assert mb == {2021: 1, 2022: 12, 2023: 12, 2024: 12, 2025: 12, 2026: 11}
    assert sum(mb.values()) == docs[1]["full"]["n_months"] == 60
    primary, appendix = g.years_split(mb)
    assert appendix == (2021,)
    assert list(primary) == [int(y) for y in docs[1]["meta"]["years_primary"]]


def test_audit_reads_meta_window_not_hardcoded_table(docs):
    """换窗口不再依赖年份写死表：合成窗口不 KeyError，月数对不上就 FAIL。"""
    yearly, loo = copy.deepcopy(docs[0]), copy.deepcopy(docs[1])
    synth = ["2023-06-01", "2028-05-31"]
    yearly["meta"]["window"], loo["meta"]["window"] = synth, synth
    res = g.audit(yearly, loo, docs[2], docs[3])          # 不许抛 KeyError(2027/2028)
    assert not res["ok"]
    assert any(not c["ok"] for c in res["audit"].checks if c["group"] == "window")
    assert any("MISSING_YEAR:2028" in i for i in res["audit"].issues)
    # 只把结束日挪到 12-31（2026 变整月 → 61 个月），就必须在窗口检查上报漂移
    yearly, loo = copy.deepcopy(docs[0]), copy.deepcopy(docs[1])
    yearly["meta"]["window"] = ["2021-12-01", "2026-12-31"]
    loo["meta"]["window"] = ["2021-12-01", "2026-12-31"]
    res2 = g.audit(yearly, loo, docs[2], docs[3])
    assert not res2["ok"]
    bad = [c for c in res2["audit"].checks
           if c["group"] == "window" and c["label"].startswith("meta.window 推导的整窗月数")]
    assert bad and bad[0]["expected"] == 61 and bad[0]["got"] == 60


def test_share_denominator_includes_appendix_year():
    years = [{"year": 2021, "excess_pp": 1.458}, {"year": 2022, "excess_pp": 16.677},
             {"year": 2023, "excess_pp": -13.232}, {"year": 2024, "excess_pp": 22.649},
             {"year": 2025, "excess_pp": -3.712}, {"year": 2026, "excess_pp": 11.174}]
    sh = g.share_of_positive_years(years)
    assert sh["year"] == 2024 and sh["n_positive"] == 4
    assert sh["share"] == pytest.approx(22.649 / (1.458 + 16.677 + 22.649 + 11.174), abs=1e-6)


def test_minimal_flip_prefers_fewer_years():
    combos = [
        {"removed": [2022, 2024, 2026], "alpha_annual": -0.09},
        {"removed": [2022, 2024], "alpha_annual": -0.014},
        {"removed": [2022, 2024], "alpha_annual": -0.001},
        {"removed": [2024], "alpha_annual": 0.04},
    ]
    mf = g.minimal_flip(combos)
    assert mf["found"] and mf["min_size"] == 2
    assert mf["subsets"][0]["alpha_annual"] == -0.014      # 同一规模里取最低 alpha


# ---------------------------------------------------------------- md 解析
def test_parse_num_units_and_signs():
    assert g.parse_num("+16.68pp") == pytest.approx(16.68)
    assert g.parse_num("-14.58%") == pytest.approx(-14.58)
    assert g.parse_num("1.000") == pytest.approx(1.0)
    assert g.parse_num("样本内") is None
    assert g.parse_num("") is None


def test_parse_md_tables_skips_separator():
    md = "\n".join(["文字", "| 年份 | 超额 |", "|---|---|", "| 2024 | +22.65pp |", "",
                    "| 窗口 | 年化超额 |", "|---|---|", "| 2023-12-01~2026-12-01 | +10.90% |"])
    tables = g.parse_md_tables(md)
    assert len(tables) == 2
    assert g.md_rows(tables[0]) == [["2024", "+22.65pp"]]
    assert g.pick_table(tables, "窗口")[1][0] == "2023-12-01~2026-12-01"


def test_pick_table_missing_raises():
    with pytest.raises(g.GuardError):
        g.pick_table([[["年份"]], [["别"]]], "窗口")


# ---------------------------------------------------------------- 真实落盘：对账 + 反向验证
REPORTS = PROJECT_ROOT / "reports"
_Y = REPORTS / "yearly_stability_2026.json"
_L = REPORTS / "leave_one_year_out_2026.json"
_YM = REPORTS / "yearly_stability_2026.md"
_LM = REPORTS / "leave_one_year_out_2026.md"


@pytest.fixture(scope="module")
def docs():
    if not all(p.exists() for p in (_Y, _L, _YM, _LM)):
        pytest.skip("四份落盘不齐，跳过真实对账")
    import json
    return (json.loads(_Y.read_text(encoding="utf-8")), json.loads(_L.read_text(encoding="utf-8")),
            _YM.read_text(encoding="utf-8"), _LM.read_text(encoding="utf-8"))


def test_real_reports_pass_and_render_clean(docs):
    res = g.audit(*docs)
    assert res["ok"], [c for c in res["audit"].failed()][:5]
    assert not res["audit"].issues
    md = g.render(res, {"yearly_json": str(_Y), "loo_json": str(_L),
                        "yearly_md": str(_YM), "loo_md": str(_LM)})
    assert "PASS" in md and "- 无。" in md and "promotion_allowed=false" in md
    # 逐年表各主表年都在（年份表由 meta.window 推导），且 2024 占比 43.6% 在容差内
    primary, appendix = g.years_split(g.window_months(docs[0]["meta"]["window"]))
    assert appendix == (2021,)
    for y in primary:
        assert f"| {y} |" in md


def test_missing_year_is_flagged(docs):
    yearly, loo, ym, lm = copy.deepcopy(docs[0]), docs[1], docs[2], docs[3]
    yearly["years"] = [r for r in yearly["years"] if r["year"] != 2024]
    res = g.audit(yearly, loo, ym, lm)
    assert not res["ok"]
    assert any("MISSING_YEAR:2024:yearly.years" in i for i in res["audit"].issues)


def test_json_drift_over_001pp_is_flagged(docs):
    yearly, loo, ym, lm = copy.deepcopy(docs[0]), copy.deepcopy(docs[1]), docs[2], docs[3]
    for r in loo["years"]:
        if r["year"] == 2024:
            r["excess_pp"] += 0.02          # 只动 loo JSON 0.02pp
    res = g.audit(yearly, loo, ym, lm)
    assert not res["ok"]
    bad = [c for c in res["audit"].failed() if c["group"] == "year"]
    assert bad and max(c["diff"] for c in bad if c["diff"] is not None) > g.DRIFT_PP


def test_md_number_drift_is_flagged(docs):
    yearly, loo, ym, lm = docs[0], docs[1], docs[2], docs[3]
    assert "+22.65pp" in ym
    res = g.audit(yearly, loo, ym.replace("+22.65pp", "+22.75pp"), lm)   # md 手改 0.10pp
    assert not res["ok"]
    assert any("2024 md 超额(算术)" in c["label"] for c in res["audit"].failed())


def test_gate_mismatch_is_flagged(docs):
    yearly, loo, ym, lm = copy.deepcopy(docs[0]), docs[1], docs[2], docs[3]
    yearly["gate"]["got"]["alpha_16"] += 1e-4
    res = g.audit(yearly, loo, ym, lm)
    assert not res["ok"]
    assert any("yearly alpha_16 got == expected" == c["label"] for c in res["audit"].failed())
