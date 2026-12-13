"""tests/test_year_attr_guard.py — q-734 分年归因守卫的三态覆盖。

覆盖任务 accept 要求的三态：
- **干净**：每年残差 0、逐年连乘 = 全窗口（gap ≤1e-3pp）→ rc=0；
- **坏 dump**：人为改一天 nav，倍数分解的恒等式被打破（残差超 0.01pp）→ rc=3；
  注：单点改值不会破坏「连乘一致」——望远镜恒等式本身就等于末/首净值，
  连乘缺口只能由**结构破坏**（漏一天 / 两臂日期集不一致 / 缺整臂）制造；
- **缺臂**：dump 只有 cash 或只有 nav → rc=3；文件/JSON 坏 → rc=1。

最后一组拿仓库里真实的 q-387 dump 复核 q-728 报告的分年数字（只读，缺文件就 skip）。
"""
from __future__ import annotations

import copy
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import year_attr_guard as g  # noqa: E402

REAL_DUMP = g.DEFAULT_DUMP


# ---------------------------------------------------------------- 合成 dump
def _weekdays(start: date, n: int) -> list[str]:
    out: list[str] = []
    d = start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _make_dump(years: tuple[int, ...] = (2022, 2023), days_per_year: int = 30,
               e_cash: float = 0.5, e_nav: float = 0.8) -> dict:
    """两条臂逐日净值：敞口恒定、收益确定，结构上可解析，便于断言恒等式。"""
    dates: list[str] = []
    for y in years:
        dates.extend(_weekdays(date(y, 1, 3), days_per_year))
    cash_val = nav_val = 1_000_000.0
    cash_rows, nav_rows = [], []
    for i, d in enumerate(dates):
        if i:
            r_c = 0.001 if i % 3 else -0.002
            r_n = 1.6 * r_c + 0.0003
            cash_val *= 1.0 + r_c
            nav_val *= 1.0 + r_n
        cash_rows.append({"date": f"{d} 00:00:00", "nav": cash_val,
                          "cash": cash_val * (1.0 - e_cash)})
        nav_rows.append({"date": f"{d} 00:00:00", "nav": nav_val,
                         "cash": nav_val * (1.0 - e_nav)})
    return {"at": "synthetic", "meta": {"days": len(dates)},
            "rows": [], "navs": {"cash": cash_rows, "nav": nav_rows}}


def _write(tmp_path: Path, dump: dict, name: str = "dump.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
    return p


# ---------------------------------------------------------------- 干净态
def test_clean_dump_rc0_residual_zero_chain_zero():
    result = g.audit_dump(_make_dump())
    assert result["rc"] == 0
    assert result["days"] == 60
    assert len(result["years"]) == 2
    assert result["max_residual_pp"] <= g.RESIDUAL_TOL_PP
    assert result["chain_gap_pp"] <= g.CHAIN_TOL_PP
    for row in result["years"]:
        assert abs(row["residual_pct"]) <= g.RESIDUAL_TOL_PP
        # 三项相加 = 相对差（字段只留 6 位，容差 1e-5）
        s = row["exposure_pct"] + row["selection_pct"] + row["interaction_pct"]
        assert s == pytest.approx(row["rel_diff_pct"], abs=1e-5)


def test_clean_chain_equals_overall():
    result = g.audit_dump(_make_dump(years=(2022, 2023, 2024)))
    chain_cash = 1.0
    chain_nav = 1.0
    for row in result["years"]:
        chain_cash *= 1.0 + row["cash_pct"] / 100.0
        chain_nav *= 1.0 + row["nav_pct"] / 100.0
    o = result["overall"]
    assert chain_cash == pytest.approx(1.0 + o["cash_pct"] / 100.0, abs=1e-5)
    assert chain_nav == pytest.approx(1.0 + o["nav_pct"] / 100.0, abs=1e-5)
    assert result["rc"] == 0


def test_mult_decomposition_identity_is_exact():
    """m_expo·m_sele = 净值倍数：这是顺序分解能报残差 0 的根本原因。"""
    result = g.audit_dump(_make_dump())
    o = result["overall"]
    assert o["exposure_mult"] * o["selection_mult"] == pytest.approx(
        o["wealth_ratio"], rel=1e-5)


def test_max_residual_threshold_boundary():
    """阈值是 0.01pp：只把噪声量级写错仍应 pass，不能把浮点末位当失败。"""
    assert g.RESIDUAL_TOL_PP == 0.01
    assert g.CHAIN_TOL_PP == 1e-3
    result = g.audit_dump(_make_dump())
    assert result["max_residual_pp"] < 1e-9


# ---------------------------------------------------------------- 坏 dump：改一天 nav
def test_bad_dump_tampered_nav_day_breaks_identity():
    dump = _make_dump()
    # 第 10 天 cash 臂净值塌到 1e-6（相对前值 -100%），倍数分解那天不成立
    dump["navs"]["cash"][10]["nav"] = 1e-6
    dump["navs"]["cash"][10]["cash"] = 0.0
    result = g.audit_dump(dump)
    assert result["rc"] == 3
    assert result["degenerate_days"]
    assert any("退化" in p for p in result["problems"])
    assert result["max_residual_pp"] > g.RESIDUAL_TOL_PP


def test_bad_dump_tampered_nav_pct_field_caught_as_file_error():
    """净值字段被改成非数（如 "abc"）是文件坏，不是恒等式破 → rc=1。"""
    dump = _make_dump()
    dump["navs"]["nav"][7]["nav"] = "abc"
    result = g.audit_dump(dump)
    assert result["rc"] == 1
    assert "字段读不出来" in result["problems"][0] or "不是" in result["problems"][0]


# ---------------------------------------------------------------- 结构破坏：连乘缺口/缺臂
def test_bad_dump_dropped_day_breaks_arm_date_sets():
    dump = _make_dump()
    removed = dump["navs"]["nav"].pop(5)
    result = g.audit_dump(dump)
    assert result["rc"] == 3
    assert result["date_mismatch"]["cash_only"] == [g._iso_day(removed["date"])]


def test_bad_dump_missing_arm_rc3():
    dump = _make_dump()
    dump["navs"].pop("nav")
    result = g.audit_dump(dump)
    assert result["rc"] == 3
    assert result["years"] == []
    assert "缺臂" in result["problems"][0]


def test_bad_dump_missing_cash_arm_rc3():
    dump = _make_dump()
    dump["navs"].pop("cash")
    assert g.audit_dump(dump)["rc"] == 3


def test_bad_dump_year_only_in_one_arm_rc3():
    dump = _make_dump(years=(2022, 2023))
    # nav 臂多出一整个 2024（cash 臂没有）→ 年份只有单臂
    extra = _weekdays(date(2024, 1, 3), 5)
    last_nav = dump["navs"]["nav"][-1]["nav"]
    for d in extra:
        last_nav *= 1.001
        dump["navs"]["nav"].append({"date": f"{d} 00:00:00", "nav": last_nav,
                                    "cash": last_nav * 0.2})
    result = g.audit_dump(dump)
    assert result["rc"] == 3
    assert result["missing_years"] == [{"year": "2024", "only": "nav"}]


def test_bad_dump_non_positive_nav_rc1():
    dump = _make_dump()
    dump["navs"]["nav"][3]["nav"] = 0.0
    assert g.audit_dump(dump)["rc"] == 1


def test_bad_dump_unsorted_dates_rc1():
    dump = _make_dump()
    dump["navs"]["cash"][1], dump["navs"]["cash"][2] = (
        dump["navs"]["cash"][2], dump["navs"]["cash"][1])
    assert g.audit_dump(dump)["rc"] == 1


# ---------------------------------------------------------------- CLI / --json
def test_cli_json_is_machine_readable(tmp_path, capsys):
    p = _write(tmp_path, _make_dump())
    rc = g.main(["--dump", str(p), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["rc"] == 0
    assert payload["thresholds"] == {"residual_pp": 0.01, "chain_gap_pp": 1e-3}
    assert {"years", "overall", "chain_gap_pp", "max_residual_pp",
            "problems"} <= set(payload)
    assert len(payload["years"]) == 2


def test_cli_human_table(tmp_path, capsys):
    p = _write(tmp_path, _make_dump())
    rc = g.main(["--dump", str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("rc=0")
    assert "| 2022 |" in out and "| 全窗 |" in out


def test_cli_missing_file_rc1(tmp_path):
    assert g.main(["--dump", str(tmp_path / "nope.json")]) == 1


def test_cli_bad_json_rc1(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert g.main(["--dump", str(bad)]) == 1


def test_cli_missing_arm_rc3(tmp_path, capsys):
    dump = _make_dump()
    dump["navs"].pop("nav")
    p = _write(tmp_path, dump)
    assert g.main(["--dump", str(p), "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["rc"] == 3


# ---------------------------------------------------------------- 真实 dump 复核 q-728
@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-387 dump 不在仓库")
def test_real_dump_matches_q728_report():
    result = g.audit_dump(json.loads(REAL_DUMP.read_text(encoding="utf-8")),
                          source=str(REAL_DUMP))
    assert result["rc"] == 0
    assert result["days"] == 1213
    assert [r["year"] for r in result["years"]] == [
        "2021", "2022", "2023", "2024", "2025", "2026"]
    o = result["overall"]
    # q-728 报告表末行：cash -56.39 / nav -76.79 / 相对差 -46.78 / 敞口 -51.65 / 选股 10.08 / 交互 -5.21
    assert o["cash_pct"] == pytest.approx(-56.39, abs=0.01)
    assert o["nav_pct"] == pytest.approx(-76.79, abs=0.01)
    assert o["rel_diff_pct"] == pytest.approx(-46.78, abs=0.01)
    assert o["exposure_pct"] == pytest.approx(-51.65, abs=0.01)
    assert o["selection_pct"] == pytest.approx(10.08, abs=0.01)
    assert o["interaction_pct"] == pytest.approx(-5.21, abs=0.01)
    # 分年表首行/2022 与 q-728 逐位一致
    assert result["years"][0]["cash_pct"] == pytest.approx(-0.43, abs=0.01)
    assert result["years"][1]["rel_diff_pct"] == pytest.approx(-24.71, abs=0.01)
    assert result["chain_gap_pp"] <= g.CHAIN_TOL_PP
    assert result["max_residual_pp"] <= g.RESIDUAL_TOL_PP


@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-387 dump 不在仓库")
def test_real_dump_tampered_day_breaks_identity():
    """在真实 dump 上改一天 cash 臂净值：守卫必须从 rc=0 翻成 rc=3。"""
    dump = copy.deepcopy(json.loads(REAL_DUMP.read_text(encoding="utf-8")))
    dump["navs"]["cash"][600]["nav"] = 1e-6
    dump["navs"]["cash"][600]["cash"] = 0.0
    result = g.audit_dump(dump)
    assert result["rc"] == 3
    assert result["max_residual_pp"] > g.RESIDUAL_TOL_PP
