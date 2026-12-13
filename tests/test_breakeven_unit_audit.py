"""tests/test_breakeven_unit_audit.py — q-736 打平点单一口径审计的单测。

覆盖 accept 要求的三类：**两套口径**（窗口累计 / 年化）、**缺键**、**除零**，
外加旧表复现、×1.42 来源算式、半年档符号翻转、cost_grid 往返单位、CLI 退出码。
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import breakeven_unit_audit as be  # noqa: E402

Q_PATH = PROJECT_ROOT / "reports" / "quarterly_cost_grid_2026.json"
AP_PATH = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
CG_PATH = PROJECT_ROOT / "reports" / "cost_grid_2026.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_window_and_annual_conventions_identical():
    """「窗口毛超额 ÷ 窗口 Σ|Δw|」与「年化毛超额 ÷ 年化 Σ|Δw|」必须逐位相等。"""
    t, a_ann, n_months = 33.4192, 0.067612, 17
    yrs = n_months / 12
    w = be.breakeven_window(a_ann * yrs, t)
    a = be.breakeven_annual(a_ann, t, n_months)
    assert w == pytest.approx(a, rel=1e-12)
    assert w == pytest.approx(28.66, abs=0.01)


def test_reproduces_quarterly_grid_reported_breakevens():
    """旧表 20.2 / 63.2 必须能被「年化分子 ÷ 窗口分母」原样复现（±0.2bp）。"""
    r = be.audit_quarterly(_load(Q_PATH))
    assert [row["reported_bp"] for row in r["rows"]] == [20.2, 63.2]
    assert [row["reproduced_mixed_bp"] for row in r["rows"]] == pytest.approx([20.23, 63.21], abs=0.02)
    assert all(row["reported_reproduced"] for row in r["rows"])
    assert r["n_months"] == 17


def test_ratio_is_exactly_window_years_and_in_band():
    """两套口径之比 = n_months/12 = 1.4167，落在 1.2~1.8 区间——这就是 ×1.2~1.8 的来源。"""
    r = be.audit_quarterly(_load(Q_PATH))
    for row in r["rows"]:
        assert row["ratio"] == pytest.approx(17 / 12, abs=5e-4)
        assert be.RATIO_BAND[0] <= row["ratio"] <= be.RATIO_BAND[1]
        assert row["ratio_in_band"] and row["conventions_agree"]
        # 单一口径恒等于「旧混用式 × 窗口年数」
        assert row["window_bp"] == pytest.approx(row["reported_bp"] * 17 / 12, abs=0.05)


def test_zero_turnover_returns_none_not_inf():
    """除零必须返回 None，不能抛 ZeroDivisionError 或算出 inf。"""
    assert be.breakeven_window(0.1, 0.0) is None
    assert be.breakeven_annual(0.1, 0.0, 17) is None
    assert be.breakeven_mixed_reported(0.1, 0.0) is None
    assert be.breakeven_window(0.1, -1.0) is None


def test_missing_key_and_illegal_window_raise():
    """缺 turnover_16bp / n_months 非正 / 非数字都要变成 AuditError。"""
    broken = {"meta": {"n_months": 17},
              "periods": [{"period": 1, "alpha_gross_0bp": 0.06, "breakeven_bp": 20.0}]}
    with pytest.raises(be.AuditError, match="turnover_16bp"):
        be.audit_quarterly(broken)
    with pytest.raises(be.AuditError, match="n_months"):
        be.window_years(0)
    with pytest.raises(be.AuditError, match="不是数字"):
        be.window_years("x")
    with pytest.raises(be.AuditError, match="缺字段"):
        be.audit_alpha_power({"cost": {"current_cost_bp": 16.0}}, 17)


def test_alpha_power_reproduces_and_flags_half_year_sign_flip():
    """25.8 / 70.9 照旧复现；半年档毛超额为负（q-744：落盘改为 null，旧混用式仍能算出假 3.6）。"""
    r = be.audit_alpha_power(_load(AP_PATH), 17)
    by = {row["label"]: row for row in r["rows"]}
    assert by["月度"]["reported_bp"] == 25.8
    assert by["月度"]["reproduced_mixed_bp"] == pytest.approx(25.8, abs=0.1)
    assert by["月度"]["ratio"] == pytest.approx(1.16, abs=0.02)
    assert by["季度"]["reproduced_mixed_bp"] == pytest.approx(70.9, abs=0.1)
    half = by["半年"]
    assert half["reported_bp"] is None                 # q-744：毛超额为负 → null
    assert half["reproduced_mixed_bp"] == pytest.approx(3.6, abs=0.1)   # 旧混用式的假值仍可复算
    assert half["gross_sign_flip"] is True
    assert half["window_bp"] is None        # 同口径下毛超额已为负，没有打平点
    assert r["any_sign_flip"] is True


def test_cost_grid_turnover_is_round_trip_unit():
    """cost_grid 的 turnover_annualized 是往返口径（≈年化双边 Σ|Δw| 的一半），不能与 25.8 混用。"""
    r = be.audit_cost_grid(_load(CG_PATH), 33.4192, 17)
    assert r["turnover_annualized_round_trip"] == 12.0107
    assert r["turnover_annual_two_sided"] == pytest.approx(23.59, abs=0.01)
    assert r["round_trip_vs_two_sided"] == pytest.approx(1.964, abs=0.005)
    assert r["unit_looks_round_trip"] is True
    assert r["naive_gross_bp_if_divided"] == pytest.approx(131.9, abs=0.1)
    assert r["comparable"] is False


def test_cli_exit_codes_on_real_and_broken_inputs(tmp_path):
    """真文件 rc0；旧表漂移 rc1；坏 JSON rc2；缺字段 rc3；--json-out 落盘可读。"""
    assert be.main(["--quarterly", str(Q_PATH), "--alpha-power", str(AP_PATH),
                    "--cost-grid", str(CG_PATH)]) == 0

    drifted = _load(Q_PATH)
    drifted["periods"][0]["breakeven_bp"] = 25.0
    q_bad = tmp_path / "q_drift.json"
    q_bad.write_text(json.dumps(drifted, ensure_ascii=False), encoding="utf-8")
    assert be.main(["--quarterly", str(q_bad), "--alpha-power", str(AP_PATH),
                    "--cost-grid", str(CG_PATH)]) == 1

    q_broken = tmp_path / "q_broken.json"
    q_broken.write_text("{not json", encoding="utf-8")
    assert be.main(["--quarterly", str(q_broken), "--alpha-power", str(AP_PATH),
                    "--cost-grid", str(CG_PATH)]) == 2

    missing = copy.deepcopy(_load(Q_PATH))
    del missing["periods"][1]["turnover_16bp"]
    q_missing = tmp_path / "q_missing.json"
    q_missing.write_text(json.dumps(missing, ensure_ascii=False), encoding="utf-8")
    assert be.main(["--quarterly", str(q_missing), "--alpha-power", str(AP_PATH),
                    "--cost-grid", str(CG_PATH)]) == 3

    out = tmp_path / "audit.json"
    assert be.main(["--quarterly", str(Q_PATH), "--alpha-power", str(AP_PATH),
                    "--cost-grid", str(CG_PATH), "--json-out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["decision"] == be.DECISION


def test_decision_is_single_convention():
    """判定文本里只能出现一个口径，并且写明旧数不对外。"""
    assert "唯一口径" in be.DECISION
    assert "不对外引用" in be.DECISION
    assert "分别报" not in be.DECISION
