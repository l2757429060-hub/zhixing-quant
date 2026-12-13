"""季度成本网格的单测：打平点口径标注（q-744）与格子级 null 闸门。

重跑 30 格 × 2 频率要几分钟，这里只测纯函数与可打桩的边界，不跑真实净值。
"""
from __future__ import annotations

from research import quarterly_cost_grid as qg


class _FakeMkt:
    """只提供 run_cell/run_period 需要的 .dates。"""

    dates = ["2026-01-05"]


def test_annotate_payload_adds_fields_without_touching_numbers():
    payload = {"meta": {"n_months": 17}, "periods": [{"period": 1, "breakeven_bp": 20.2}]}
    qg.annotate_payload(payload, ["2025-07-01", "2026-12-04"], 17)
    assert payload["breakeven_convention"] == "bp_per_unit_two_sided_turnover_same_window"
    assert payload["breakeven_window_years"] == 1.4167
    assert payload["breakeven_deprecated"] is True
    assert payload["periods"][0]["breakeven_bp"] == 20.2   # 原数值逐位不变


def _stub_run_cell(monkeypatch, turnover: float = 33.4192):
    """把净值计算打桩：换手固定，alpha_net 固定，打平点只由传入的 gross 决定。"""

    def fake_nav(mkt, **kwargs):
        turns_out = kwargs.get("turns_out")
        if turns_out is not None:
            turns_out.append(turnover)
        return [1.0]

    def fake_alpha(curve, bench, dates):
        return {"alpha_annual": 0.0, "t_stat": 0.0, "n_months": 17}, None

    monkeypatch.setattr(qg.hb, "nav_with_band", fake_nav)
    monkeypatch.setattr(qg.hb, "alpha_of", fake_alpha)


def test_run_cell_negative_gross_gives_null_breakeven(monkeypatch):
    _stub_run_cell(monkeypatch)
    row = qg.run_cell(_FakeMkt(), {0.0: [1.0]}, 30, 1, 0.0, -0.01)
    assert row["breakeven_bp"] is None


def test_run_cell_positive_gross_keeps_bp_value(monkeypatch):
    _stub_run_cell(monkeypatch)
    row = qg.run_cell(_FakeMkt(), {0.0: [1.0]}, 30, 1, 0.0, 0.067612)
    # 0.067612 / 33.4192 * 1e4 = 20.2bp（与落盘一致）
    assert row["breakeven_bp"] == 20.2


def test_run_period_carries_convention_fields(monkeypatch):
    _stub_run_cell(monkeypatch)

    def fake_run_cell(mkt, bench, top_n, period, cost_bp, gross):
        return {"turnover_cost_bp": round(cost_bp, 4), "turnover_sum": 10.4273,
                "alpha_net": 0.05, "t_stat": 0.5, "breakeven_bp": None, "n_months": 17}

    monkeypatch.setattr(qg, "run_cell", fake_run_cell)
    row = qg.run_period(_FakeMkt(), {0.0: [1.0]}, 30, 3,
                        window=["2025-07-01", "2026-12-04"])
    assert row["breakeven_convention"] == qg.ap.BREAKEVEN_CONVENTION
    assert row["breakeven_window_years"] == 1.4167
    assert row["breakeven_deprecated"] is True
    assert "年化分子除窗口分母" in row["breakeven_deprecated_reason"]
    assert row["n_months"] == 17


def test_render_mentions_deprecated_convention():
    """md 里必须写出打平点口径（用源码断言，避免铺一整套 payload 夹具）。"""
    import inspect

    src = inspect.getsource(qg.render)
    assert "breakeven_convention" in src
    assert "breakeven_window_years" in src
    assert "deprecated" in src
