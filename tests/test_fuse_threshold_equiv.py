"""b-115 熔断阈值等价表的单测：换算、边界、同触发日、默认值不动。

守四件事：
1. 敞口换算公式与 `research/sizing_mechanism.py` 的逐仓累加一致（65.13% 不是手填的常数）；
2. 净值↔持仓端换算是可逆的、边界会报错（敞口 0/1 之外、阈值 0/1 之外）；
3. 路径按敞口缩放后，仍用生产 15%/3% 时，V 反弹在 65% 敞口下**一次都不触发**——
   这是本任务的核心发现，必须被单测钉住；
4. 本脚本不碰任何默认：引擎仍是 15%/3%/permanent。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import fuse_stress_ab as stress  # noqa: E402
from research import fuse_threshold_equiv as mod  # noqa: E402
from research import sizing_mechanism as sizing  # noqa: E402


# ---------------------------------------------------------------- 敞口与换算
def test_cash_exposure_formula_matches_slot_sum():
    """1-(1-0.1)^10 必须等于逐仓累加出来的敞口，否则换算基数就是错的。"""
    formula = mod.cash_exposure(10, 0.10)
    summed = sum(sizing.path_cash(10, 0.10))
    assert formula == pytest.approx(0.65132, abs=5e-6)
    assert formula == pytest.approx(summed, abs=1e-9)


def test_cash_exposure_rejects_bad_input():
    with pytest.raises(ValueError):
        mod.cash_exposure(0, 0.1)
    with pytest.raises(ValueError):
        mod.cash_exposure(10, 0.0)
    with pytest.raises(ValueError):
        mod.cash_exposure(10, 1.2)


def test_nav_sleeve_conversion_round_trip():
    e = mod.EXPOSURES["cash65"]
    for sleeve in (0.12, 0.15, 0.20):
        nav = mod.nav_limit_from_sleeve(sleeve, e)
        assert mod.sleeve_limit_from_nav(nav, e) == pytest.approx(sleeve, rel=1e-12)
    # 满敞口时两者相等，这是口径自洽的锚点
    assert mod.nav_limit_from_sleeve(0.15, 1.0) == pytest.approx(0.15)


def test_conversion_boundaries_raise():
    for bad_e in (0.0, -0.3, 1.01):
        with pytest.raises(ValueError):
            mod.nav_limit_from_sleeve(0.15, bad_e)
        with pytest.raises(ValueError):
            mod.sleeve_limit_from_nav(0.15, bad_e)
    for bad_sleeve in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            mod.nav_limit_from_sleeve(bad_sleeve, 0.65)
    for bad_nav in (0.0, 1.0, 2.0):
        with pytest.raises(ValueError):
            mod.sleeve_limit_from_nav(bad_nav, 0.65)


def test_sleeve_equivalent_of_current_default():
    """生产 15%/3% 在 65.13% 敞口下等价于持仓端 23.03% / 4.61%。"""
    payload = mod.build_payload()
    cur = payload["sleeve_equivalent_of_current_default"]
    assert cur["cash65"]["dd"] == pytest.approx(0.2303, abs=5e-4)
    assert cur["cash65"]["daily"] == pytest.approx(0.0461, abs=5e-4)
    assert cur["nav100"]["dd"] == pytest.approx(mod.PROD_DD_LIMIT)
    assert cur["nav100"]["daily"] == pytest.approx(mod.PROD_DAILY_LIMIT)


# ---------------------------------------------------------------- 路径缩放
def test_scale_path_keeps_dates_and_scales_returns():
    path = stress.build_path(stress.SCENARIOS["V反弹"])
    scaled = mod.scale_path(path, 0.5)
    assert len(scaled) == len(path)
    assert [bar["date"] for bar in scaled] == [bar["date"] for bar in path]
    for a, b in zip(path, scaled):
        assert b["r"] == pytest.approx(a["r"] * 0.5)
        assert b["sleeve_r"] == pytest.approx(a["r"])


def test_scale_path_boundaries():
    path = stress.build_path(stress.SCENARIOS["V反弹"])
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError):
            mod.scale_path(path, bad)
    assert mod.scale_path(path, 1.0)[0]["r"] == pytest.approx(path[0]["r"])


def test_threshold_series_matches_path_drawdown():
    path = stress.build_path(stress.SCENARIOS["V反弹"])
    series = mod.threshold_series(path)
    worst = max(row["dd"] for row in series)
    assert -worst * 100 == pytest.approx(stress.path_drawdown_pct(path), abs=1e-6)


def test_first_hit_is_strictly_greater():
    """引擎是严格不等号：恰好等于阈值不算触发。"""
    path = stress.build_path(stress.SCENARIOS["V反弹"])
    series = mod.threshold_series(path)
    row = max(series, key=lambda r: r["dd"])
    assert mod.first_hit(series, row["dd"], 1.0) is None
    assert mod.first_hit(series, row["dd"] - 1e-9, 1.0)["i"] == row["i"]


# ---------------------------------------------------------------- 核心发现
def test_v_path_never_freezes_at_cash_exposure_with_production_limits():
    """65.13% 敞口 + 生产 15%/3%：V 反弹路径的净值回撤只有 13.5%，回撤线整段不响。"""
    path = stress.build_path(stress.SCENARIOS["V反弹"])
    scaled = mod.scale_path(path, mod.EXPOSURES["cash65"])
    res = stress.simulate(scaled, "permanent")
    assert res.freeze_events == []
    assert res.frozen_days == 0
    assert res.end_nav > 0.99


def test_full_exposure_reproduces_published_pressure_test():
    """缩放系数 1.0 时必须与 reports/fuse_stress_2026.md 的数字一致。"""
    path = stress.build_path(stress.SCENARIOS["V反弹"])
    summary = mod.path_summary(path, mod.PROD_DD_LIMIT, mod.PROD_DAILY_LIMIT)
    assert summary["frozen_at"] == "2026-03-06"
    assert summary["frozen_days"] == 55
    assert summary["gap_vs_research_pct"] == pytest.approx(-25.97, abs=0.01)
    assert summary["events"] == 1


def test_cash_exposure_hits_later_or_not_at_all():
    """同一组阈值下，缩放后的触发日不得早于满敞口。"""
    for name in ("V反弹", "双底", "闪崩"):
        path = stress.build_path(stress.SCENARIOS[name])
        full = mod.path_summary(path, mod.PROD_DD_LIMIT, mod.PROD_DAILY_LIMIT)
        cash = mod.path_summary(mod.scale_path(path, mod.EXPOSURES["cash65"]), mod.PROD_DD_LIMIT, mod.PROD_DAILY_LIMIT)
        assert cash["events"] <= full["events"]
        if cash["frozen_at"] and full["frozen_at"]:
            assert cash["frozen_at"] >= full["frozen_at"]


def test_same_day_equivalence_contains_analytic():
    """同触发日区间必须包含解析值 15%×e / 3%×e——这是线性换算成立的判据。"""
    payload = mod.build_payload()
    rows = [r for v in payload["same_day_equivalence"].values() for r in v]
    assert rows, "三条压力路径至少应各给出一个触发点"
    for row in rows:
        assert row["window"][0] < row["window"][1]
        assert row["analytic_in_window"] is True, row


def test_same_day_window_bounds():
    path = stress.build_path(stress.SCENARIOS["双底"])
    series = mod.threshold_series(mod.scale_path(path, mod.EXPOSURES["cash65"]))
    hit = mod.first_hit(mod.threshold_series(path), mod.PROD_DD_LIMIT, mod.PROD_DAILY_LIMIT)
    window = mod.same_day_window(series, hit["i"], "drawdown")
    assert window[1] == pytest.approx(series[hit["i"]]["dd"])
    assert window[0] < window[1]
    with pytest.raises(ValueError):
        mod.same_day_window(series, len(series), "drawdown")


# ---------------------------------------------------------------- 三档建议
def test_tier_table_monotone_and_bounded():
    rows = mod.tier_table()
    assert [r["tier"] for r in rows] == ["保守", "中性", "激进"]
    assert [r["sleeve_dd"] for r in rows] == sorted(r["sleeve_dd"] for r in rows)
    for r in rows:
        assert r["nav_dd_cash"] < r["nav_dd_full"]
        # payload 里保留 6 位小数，换算关系允许 1e-5 的取整误差
        assert r["nav_dd_cash"] == pytest.approx(r["sleeve_dd"] * mod.EXPOSURES["cash65"], abs=1e-5)
        assert r["nav_daily_cash"] == pytest.approx(r["sleeve_daily"] * mod.EXPOSURES["cash65"], abs=1e-5)


def test_exposure_sensitivity_monotone():
    rows = mod.exposure_sensitivity()
    exposures = [r["exposure"] for r in rows]
    assert exposures == sorted(exposures)
    sleeve = [r["sleeve_dd_at_15"] for r in rows]
    assert sleeve == sorted(sleeve, reverse=True), "敞口越低，15% 净值线对应的持仓端阈值越松"


def test_tiers_on_paths_all_trigger_somewhere():
    payload = mod.build_payload()
    for tier, per_exp in payload["tiers_on_paths"].items():
        for exp_name, per_path in per_exp.items():
            assert set(per_path) == {"V反弹", "双底", "闪崩"}
            for r in per_path.values():
                if r["events"]:
                    assert r["first_reason"] in ("drawdown", "daily_loss")


# ---------------------------------------------------------------- 历史扫描
def test_scan_history_separates_long_and_smoke(tmp_path):
    long_doc = {
        "result": {
            "final_nav": 1.2,
            "frozen_at": "2026-08-26",
            "frozen_days": 2,
            "by_year": {"2021": "1%", "2022": "2%"},
        }
    }
    smoke_doc = {
        "result": {
            "final_nav": 0.9,
            "frozen_at": "2026-08-25",
            "frozen_days": 3,
            "risk_frozen": True,
            "by_year": {"2026": "-6.73%"},
        }
    }
    clean_doc = {"result": {"final_nav": 1.0, "frozen_at": None, "by_year": {"2023": "0%", "2024": "1%"}}}
    (tmp_path / "long.json").write_text(json.dumps(long_doc), encoding="utf-8")
    (tmp_path / "smoke.json").write_text(json.dumps(smoke_doc), encoding="utf-8")
    (tmp_path / "clean.json").write_text(json.dumps(clean_doc), encoding="utf-8")

    stats = mod.scan_history_frozen([tmp_path])
    assert stats["json_files_scanned"] == 3
    assert stats["backtest_summaries"] == 3
    assert stats["multi_year_summaries"] == 2
    assert stats["multi_year_frozen"] == 1
    assert stats["short_window_frozen"] == 1
    assert stats["risk_frozen_true"] == 1
    assert stats["examples"]


def test_scan_history_skips_broken_json(tmp_path):
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    stats = mod.scan_history_frozen([tmp_path])
    assert stats["json_files_scanned"] == 0
    assert stats["backtest_summaries"] == 0


# ---------------------------------------------------------------- 默认值与可序列化
def test_engine_defaults_untouched():
    from backtest.engine import BacktestEngine

    eng = BacktestEngine()
    assert eng.max_drawdown_limit == pytest.approx(mod.PROD_DD_LIMIT)
    assert eng.daily_loss_limit == pytest.approx(mod.PROD_DAILY_LIMIT)
    assert eng.fuse_mode == mod.PROD_FUSE_MODE
    payload = mod.build_payload()
    assert payload["production_defaults"]["unchanged"] is True


def test_payload_is_serialisable_and_renders():
    payload = mod.build_payload()
    json.dumps(payload, ensure_ascii=False)
    assert set(payload["current_behaviour"]) == {"V反弹", "双底", "闪崩"}
    assert set(payload["tiers_on_paths"]) == {"保守", "中性", "激进"}
    text = mod.render(payload)
    assert "不改任何默认" in text
    assert "| 中性 |" in text
    assert "```json" in text
