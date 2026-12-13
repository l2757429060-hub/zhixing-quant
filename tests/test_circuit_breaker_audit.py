"""q-639 熔断三档对照表的单测：三档顺序、触发日/冻结延迟、噪声误冻结、生产参数守卫。

守五件事：
1. 三档就是 fuse_threshold_equiv 的 TIERS，且阈值单调「紧→松」（12/15/20）；
2. 三档 × 两敞口 × 三路径 全部触发，冻结延迟都是 1 个交易日（引擎口径）；
3. 保守档的触发日不晚于激进档（线更紧就更早离场），否则表的读法就站不住；
4. 噪声路径预筛后不含真实回撤，误冻结率 保守 > 激进，且同种子可复现；
5. backtest/engine.py 的 15%/3%/permanent/cooldown=0 一字未改（只读校验）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import circuit_breaker_audit as mod  # noqa: E402
from research import fuse_stress_ab as stress  # noqa: E402
from research import fuse_threshold_equiv as eq  # noqa: E402


@pytest.fixture(scope="module")
def payload():
    return mod.build_payload()


def test_tiers_are_tight_to_loose():
    tiers = [t for t, _dd, _d, _desc in eq.TIERS]
    assert tiers == ["保守", "中性", "激进"]
    dd = [dd for _t, dd, _d, _desc in eq.TIERS]
    daily = [d for _t, _dd, d, _desc in eq.TIERS]
    assert dd == [0.12, 0.15, 0.20]
    assert daily == [0.025, 0.030, 0.040]


def test_every_tier_on_every_path_triggers_with_one_day_lag(payload):
    rows = [
        r for tier in payload["tier_paths"].values()
        for exp in tier.values() for r in exp.values()
    ]
    assert len(rows) == 3 * 2 * len(mod.PATHS) == 18
    for r in rows:
        assert r["frozen_at"] is not None, r
        assert r["events"] >= 1, r
        assert r["freeze_lag"] == 1, r  # 触发日收盘置位、次日起走平
        assert r["flat_days"] >= 1, r


def test_conservative_triggers_no_later_than_aggressive(payload):
    con, agg = payload["tier_paths"]["保守"], payload["tier_paths"]["激进"]
    for exp in con:
        for name in mod.PATHS:
            assert con[exp][name]["frozen_at"] <= agg[exp][name]["frozen_at"], (exp, name)


def test_thresholds_scale_with_exposure(payload):
    cash = payload["params"]["exposures"]["cash65"]
    for exp_name, e in (("cash65", cash), ("nav100", 1.0)):
        for tier, sleeve_dd, sleeve_daily, _d in eq.TIERS:
            r = payload["tier_paths"][tier][exp_name]["V反弹"]
            assert r["dd_limit"] == pytest.approx(sleeve_dd * e, abs=1e-6)
            assert r["daily_limit"] == pytest.approx(sleeve_daily * e, abs=1e-6)


def test_noise_paths_have_no_real_drawdown_after_screening():
    batch, discarded = mod.noise_batch(mod.NOISE_SIGMAS[0])
    assert discarded >= 0
    assert len(batch) + discarded == mod.NOISE_PATHS
    floor = min(
        eq.nav_limit_from_sleeve(dd, e)
        for _t, dd, _d, _desc in eq.TIERS
        for e in eq.EXPOSURES.values()
    )
    worst = min(stress.path_drawdown_pct(p) for p in batch)
    assert worst > -floor * 100.0, worst


def test_noise_paths_are_deterministic():
    a = mod.noise_path(0.015, mod.NOISE_SEED)
    b = mod.noise_path(0.015, mod.NOISE_SEED)
    c = mod.noise_path(0.015, mod.NOISE_SEED + 1)
    assert [x["r"] for x in a] == [x["r"] for x in b]
    assert [x["r"] for x in a] != [x["r"] for x in c]


def test_conservative_false_freezes_more_than_aggressive(payload):
    cash = payload["params"]["exposures"]["cash65"]
    agg = {(r["tier"], r["exposure"]): r for r in payload["noise_false_freeze_at_sigma_min"]}
    con = agg[("保守", round(cash, 6))]["frozen_share"]
    neu = agg[("中性", round(cash, 6))]["frozen_share"]
    aggv = agg[("激进", round(cash, 6))]["frozen_share"]
    assert con > neu > aggv
    assert con > 0.3  # 65% 敞口把单日线压到 1.63%，和日波动同量级


def test_noise_drawdown_stays_inside_every_tier_line(payload):
    for r in payload["noise_false_freeze"]:
        assert r["worst_noise_dd_pct"] > -r["dd_limit"] * 100.0, r


def test_production_defaults_untouched():
    guard = mod.production_guard()
    assert all(guard["checks"].values()), guard
    assert guard["found"]["max_drawdown_limit"] == 0.15
    assert guard["found"]["daily_loss_limit"] == 0.03
    assert guard["found"]["fuse_mode"] == "permanent"


def test_render_keeps_five_year_caveat(payload):
    text = mod.render(payload)
    assert "仍缺五年样本" in text
    assert "一字未改" in text
    assert "fuse_mode=permanent" in text
    assert text.startswith("<!-- 本文件由 research/circuit_breaker_audit.py")
