"""b-106 冲击路径分布的单测：路径族生成 + 分布统计口径。

守四件事：
1. 12 条路径 = 3 族 × 4 档，参数确实按族变化（不是复制 12 遍同一条）；
2. 分位数/汇总口径与 numpy 默认 linear 一致（否则报告里的 P50 不可复现）；
3. 永久冻结的相对代价至少一半为负（accept 硬断言）；
4. 状态机复用 q-388 的实现，不另写一份熔断语义。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import fuse_paths as mod  # noqa: E402
from research import fuse_stress_ab as base  # noqa: E402


@pytest.fixture(scope="module")
def payload():
    return mod.run_grid()


def test_twelve_paths_three_families_four_levels():
    assert len(mod.PATHS) == 12
    by_family: dict[str, list[mod.PathSpec]] = {}
    for spec in mod.PATHS:
        by_family.setdefault(spec.family, []).append(spec)
    assert set(by_family) == {"drop_speed", "rebound_strength", "double_bottom"}
    for fam, specs in by_family.items():
        assert [s.level for s in specs] == [1, 2, 3, 4], fam
        assert len({s.key for s in specs}) == 4, fam


def test_family_params_actually_vary():
    speed = [s.params["drop_days"] for s in mod.PATHS if s.family == "drop_speed"]
    assert speed == list(mod.SPEED_DAYS) == [5, 10, 20, 40]
    rebound = [s.params["rebound_total"] for s in mod.PATHS if s.family == "rebound_strength"]
    assert rebound == list(mod.REBOUND_TOTALS) == [0.10, 0.25, 0.40, 0.60]
    dip2 = [s.params["dip2_total"] for s in mod.PATHS if s.family == "double_bottom"]
    assert dip2 == list(mod.DIP2_TOTALS) == [-0.10, -0.14, -0.18, -0.24]


def test_single_shock_drawdown_is_controlled_20pct():
    for spec in mod.PATHS:
        if spec.family == "double_bottom":
            continue
        path = base.build_path(spec.segments)
        assert base.path_drawdown_pct(path) == pytest.approx(-20.0, abs=0.2), spec.key


def test_double_bottom_deepens_with_second_dip():
    depths = [
        base.path_drawdown_pct(base.build_path(spec.segments))
        for spec in mod.PATHS
        if spec.family == "double_bottom"
    ]
    assert len(depths) == 4
    assert depths == sorted(depths, reverse=True), "二次冲击越深，路径回撤应该越大（数值越小）"
    assert depths[0] == pytest.approx(-20.0, abs=0.2)
    assert depths[-1] <= -28.0


def test_percentile_matches_linear_interpolation():
    assert mod.percentile([1, 2, 3, 4, 5], 50) == pytest.approx(3.0)
    assert mod.percentile([0, 10], 50) == pytest.approx(5.0)
    assert mod.percentile([1, 2, 3, 4, 5], 0) == pytest.approx(1.0)
    assert mod.percentile([1, 2, 3, 4, 5], 100) == pytest.approx(5.0)
    assert mod.percentile([1, 2, 3, 4], 25) == pytest.approx(1.75)
    assert mod.percentile([7], 42) == pytest.approx(7.0)
    with pytest.raises(ValueError):
        mod.percentile([], 50)
    with pytest.raises(ValueError):
        mod.percentile([1, 2], 120)


def test_summarize_reports_p50_worst_best():
    s = mod.summarize([-30, -20, -10, 0])
    assert s["n"] == 4
    assert s["p50"] == pytest.approx(-15.0)
    assert s["worst"] == pytest.approx(-30.0)
    assert s["best"] == pytest.approx(0.0)
    assert s["mean"] == pytest.approx(-15.0)
    assert s["negative"] == 3
    assert s["negative_share"] == pytest.approx(0.75)
    with pytest.raises(ValueError):
        mod.summarize([])


def test_permanent_gap_is_at_least_half_negative(payload):
    """accept 硬断言：至少一半路径 permanent 相对 research 为负。"""
    ass = payload["assertions"]
    assert ass["n_paths"] == 12
    assert ass["n_permanent_negative"] >= 6
    assert ass["at_least_half_permanent_negative"] is True
    assert payload["distribution"]["permanent_gap_pp"]["negative"] >= 6


def test_permanent_freezes_once_and_flat_days_not_exceed_frozen(payload):
    for row in payload["paths"]:
        p = row["cells"]["permanent"]
        assert p["events"] == 1, row["key"]
        assert p["revives"] == 0, row["key"]
        # 永久冻结后一直走平：空仓天数 = 冻结天数（没有解冻日可扣）
        assert p["flat_days"] == p["frozen_days"], row["key"]
        # 期末净值就是冻结当日的净值水平，之后不再随路径变化
        assert p["end_nav"] == pytest.approx(p["freeze_nav"]), row["key"]


def test_cooldown_flat_days_is_one_less_per_freeze(payload):
    for row in payload["paths"]:
        c = row["cells"]["cooldown"]
        # 引擎口径把解冻当日算进 frozen_days，真正走平天数 = 冻结 - 复活次数
        assert c["flat_days"] == c["frozen_days"] - c["revives"], row["key"]
        # 冷却解冻后还能吃到反弹：期末净值高于冻结当日净值
        assert c["end_nav"] > c["freeze_nav"], row["key"]


def test_research_mode_has_zero_gap(payload):
    for row in payload["paths"]:
        assert row["cells"]["research"]["gap_pp"] == 0.0
        assert row["cells"]["research"]["flat_days"] == 0
        assert row["cells"]["research"]["frozen_days"] == 0


def test_cooldown_beats_permanent_on_every_path(payload):
    """12 条路径上冷却都不劣于永久——与 q-388 三路径结论方向一致。"""
    assert payload["assertions"]["permanent_worse_than_cooldown_count"] == 12
    for row in payload["paths"]:
        assert row["cells"]["permanent"]["gap_pp"] < row["cells"]["cooldown"]["gap_pp"]


def test_reuses_q388_state_machine():
    """状态机不另写一份：本脚本必须直接复用 q-388 的函数对象。"""
    assert mod.simulate is base.simulate
    assert mod.build_path is base.build_path
    assert mod.path_drawdown_pct is base.path_drawdown_pct
    assert mod.DD_LIMIT == base.DD_LIMIT
    assert mod.COOLDOWN_DAYS == base.COOLDOWN_DAYS
    assert mod.MODES == base.MODES


def test_payload_is_serialisable_and_complete(payload):
    import json

    json.dumps(payload, ensure_ascii=False)
    assert set(payload["distribution"]) == {
        "permanent_gap_pp", "cooldown_gap_pp", "permanent_flat_days",
        "permanent_frozen_days", "cooldown_flat_days",
    }
    assert set(payload["by_family"]) == {"drop_speed", "rebound_strength", "double_bottom"}
    for row in payload["paths"]:
        assert set(row["cells"]) == set(mod.MODES)
