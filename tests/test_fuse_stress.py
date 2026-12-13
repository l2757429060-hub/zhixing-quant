"""b-021 熔断压力测试的单测：状态机语义 + 冷却复位。

重点守两件事：
1. 三条路径的峰谷回撤是可控的（-20% / 双底 / 闪崩），否则「对照」没有意义；
2. 冷却复位必须把峰值基准移到解冻日——不复位时解冻当天会立刻二次熔断。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import fuse_stress_ab as mod  # noqa: E402


@pytest.fixture(scope="module")
def v_path():
    return mod.build_path(mod.SCENARIOS["V反弹"])


def test_v_path_drawdown_is_controlled_20pct(v_path):
    assert mod.path_drawdown_pct(v_path) == pytest.approx(-20.0, abs=0.1)


def test_permanent_freezes_once_and_stays_flat(v_path):
    res = mod.simulate(v_path, "permanent")
    assert len(res.freeze_events) == 1
    assert res.revives == 0
    assert res.thaw_dates == []
    # 冻结日之后每一天都在冻结里
    assert res.frozen_days == len(v_path) - res.freeze_events[0]["index"] - 1
    # 清仓后净值走平：期末净值 = 熔断当日净值
    assert res.nav[-1] == pytest.approx(res.freeze_events[0]["nav"])


def test_cooldown_thaws_after_exactly_five_days(v_path):
    res = mod.simulate(v_path, "cooldown", cooldown_days=mod.COOLDOWN_DAYS)
    assert res.frozen_days == mod.COOLDOWN_DAYS
    assert res.revives == 1
    # 引擎口径把解冻当日也算进 frozen_days（当天其实已恢复交易）：
    # 真正走平的是 4 天，第 5 天解冻并吃到当日收益。
    assert len(res.flat_days) == mod.COOLDOWN_DAYS - 1
    assert res.thaw_dates and res.thaw_dates[0] == v_path[res.freeze_days[-1]]["date"]
    # 解冻后净值重新随路径变化
    assert res.nav[-1] > res.nav[res.freeze_days[-1]]


def test_research_mode_never_freezes(v_path):
    res = mod.simulate(v_path, "research")
    assert res.frozen_days == 0
    assert res.freeze_events == []
    assert res.frozen_at is None


def test_reset_peak_is_required_to_avoid_same_day_refreeze(v_path):
    with_reset = mod.simulate(v_path, "cooldown", reset_peak=True)
    without = mod.simulate(v_path, "cooldown", reset_peak=False)
    assert with_reset.immediate_refreeze == 0
    assert without.immediate_refreeze >= 1, "不复位峰值时应在解冻当天立刻再次熔断"
    assert len(without.freeze_events) > len(with_reset.freeze_events)
    # 第二次熔断发生在第一个解冻日：旧峰值没被重置
    assert without.freeze_events[1]["date"] == without.thaw_dates[0]
    # 解冻当日净值仍在旧峰值下方 15% 之外
    event = without.freeze_events[1]
    assert event["nav"] < event["peak"] * (1 - mod.DD_LIMIT)


def test_double_dip_revives_twice():
    res = mod.simulate(mod.build_path(mod.SCENARIOS["双底"]), "cooldown")
    assert res.revives == 2
    assert len(res.freeze_events) == 2
    assert len(res.thaw_dates) == 2


def test_single_day_shock_uses_daily_loss_branch():
    path = mod.build_path(mod.SCENARIOS["闪崩"])
    res = mod.simulate(path, "permanent")
    assert res.freeze_events[0]["reason"] == "daily_loss"
    # 闪崩触发时回撤还远没到 15%，证明单日线先响
    assert res.freeze_events[0]["dd_pct"] < mod.DD_LIMIT * 100


def test_shadow_stats_only_counts_frozen_windows(v_path):
    res = mod.simulate(v_path, "cooldown")
    stats = mod.shadow_stats(res, v_path)
    # 5 日冻结窗恰好覆盖纯下跌段：躲掉的下跌为负，错失上涨为 0
    assert stats["avoided_down_pct"] < 0
    assert stats["missed_up_pct"] == pytest.approx(0.0)
    research = mod.simulate(v_path, "research")
    assert mod.shadow_stats(research, v_path) == {
        "missed_up_pct": 0.0,
        "avoided_down_pct": 0.0,
    }


def test_matches_engine_defaults():
    from backtest.engine import BacktestEngine

    eng = BacktestEngine(fuse_mode="cooldown", fuse_cooldown_days=5)
    assert eng.max_drawdown_limit == pytest.approx(mod.DD_LIMIT)
    assert eng.daily_loss_limit == pytest.approx(mod.DAILY_LIMIT)
    # 生产默认仍是永久冻结，本压力测试不改默认
    assert BacktestEngine().fuse_mode == "permanent"


def test_grid_payload_is_serialisable():
    import json

    payload = mod.run_grid()
    json.dumps(payload, ensure_ascii=False)
    assert set(payload["scenarios"]) == {"V反弹", "双底", "闪崩"}
    for sc in payload["scenarios"].values():
        assert {r["mode"] for r in sc["rows"]} == set(mod.MODES)
    assert payload["reset_proof"]["with_reset"]["immediate_refreeze"] == 0
