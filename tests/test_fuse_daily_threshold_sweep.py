"""q-769 tests：五档日损线的档位边界、单调性、两套口径、独立贡献与真实 dump 端到端。

全部离线：小 JSON 夹具 + 只读真实 dump；不跑回测、不写正式报告（只用 tmp_path）。
守四件事：
1. 档位边界：恰好踩线（-1.00%/-3.00%/-5.00%）不触发，刚刚过线才触发——
   这是「1/2/3/4/5% 五档」能不能区分开的前提；
2. 阈值放松触发必单调非增（两套口径都要成立）；
3. 独立贡献：回撤已跌破 15% 那天的日损触发必须计入 overlap 而不是 exclusive，
   回撤未到 15% 的那天必须计入 exclusive；
4. 真实 dump 上 3% 档与 q-750（fuse_gate_history）逐项重合，且扫描不改 dump。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fuse_daily_threshold_sweep as m  # noqa: E402
import fuse_gate_history as fgh  # noqa: E402
from drawdown_exposure_audit import load_dump  # noqa: E402

REAL_DUMP = ROOT / "data" / "logs" / "q387_b020_engine.json"


# ---------- 夹具 ----------

def _row(date, nav, cash=0.0):
    return {"date": date, "nav": float(nav), "cash": float(cash)}


def _rows(navs, start_day=1):
    """连续日线：2021-12-{start_day+i}，cash=0（只关心净值判定）。"""
    return [_row(f"2021-12-{start_day + i:02d}", n) for i, n in enumerate(navs)]


# ---------- 档位边界：恰好踩线不算触发 ----------

@pytest.mark.parametrize("tier", [0.01, 0.02, 0.03, 0.04, 0.05])
def test_exact_threshold_is_not_a_trigger(tier):
    """单日恰好 -tier → 严格小于判定，不触发。"""
    rows = _rows([100.0, 100.0 * (1.0 - tier)])
    static = m.sweep_static(rows, (tier,), start="2021-12-01", end=None)
    assert static[0]["trigger_count"] == 0
    assert static[0]["flat_days"] == 0


@pytest.mark.parametrize("tier", [0.01, 0.02, 0.03, 0.04, 0.05])
def test_just_past_threshold_triggers_this_tier_only(tier):
    """刚刚过线（再多跌 0.001 元）→ 本档触发；比它更松的下一档不触发。"""
    rows = _rows([100.0, 100.0 * (1.0 - tier) - 0.001])
    looser = round(tier + 0.01, 2)
    static = m.sweep_static(rows, (tier, looser), start="2021-12-01", end=None)
    got = {x["tier"]: x["trigger_count"] for x in static}
    assert got[tier] == 1
    assert got[looser] == 0


def test_tier_ladder_separates_1pct_from_5pct():
    """同一条 -1.5% 的单日跌幅：1% 档触发，2%/5% 档不触发。"""
    rows = _rows([100.0, 98.5])
    static = m.sweep_static(rows, (0.01, 0.02, 0.05), start="2021-12-01", end=None)
    assert [x["trigger_count"] for x in static] == [1, 0, 0]


def test_peak_excludes_current_row_across_tiers():
    """当日新高不与自己比：120 那天回撤 0%，次日才以 120 为峰。"""
    rows = _rows([100, 120, 116.5])  # 116.5/120-1 = -2.917% → 3% 档不触发
    assert m.sweep_static(rows, (0.03,), start="2021-12-01", end=None)[0]["trigger_count"] == 0
    rows = _rows([100, 120, 116.3])  # -3.083% → 触发，且峰是 120 那天
    r = m.sweep_static(rows, (0.03,), start="2021-12-01", end=None)[0]
    assert r["trigger_count"] == 1
    assert r["first_trigger"] == "2021-12-03"


# ---------- 单调性 ----------

def test_counts_monotonic_non_increasing_as_tier_loosens():
    rows = _rows([100, 98.4, 99.5, 96.3, 97.0, 92.1, 94.0, 93.2, 95.5])
    static = m.sweep_static(rows, m.TIERS, start="2021-12-01", end=None)
    dynamic = m.sweep_dynamic(rows, m.TIERS, start="2021-12-01", end=None)
    counts = [x["trigger_count"] for x in static]
    assert all(a >= b for a, b in zip(counts, counts[1:]))
    mono = m.monotonic_tiers(static, dynamic)
    assert mono["static_monotonic"] is True
    assert mono["dynamic_monotonic"] is True


# ---------- 独立贡献 ----------

def test_exclusive_counts_only_days_before_15pct_drawdown():
    """回撤 -21% 那天的日损触发计入 overlap；回撤 -6% 那天计入 exclusive。"""
    # 回撤 -6%、单日 -4.57% → exclusive（前一天跌幅只有 -1.5%，不到 2%）
    rows = _rows([100, 98.5, 94.0])
    r = m.sweep_static(rows, (0.02,), start="2021-12-01", end=None)[0]
    assert r["trigger_count"] == 1
    assert r["overlap_dd_line"] == 0 and r["exclusive"] == 1
    # 回撤 -16%、单日 -16% → overlap
    rows = _rows([100, 84.0])
    r = m.sweep_static(rows, (0.02,), start="2021-12-01", end=None)[0]
    assert r["trigger_count"] == 1
    assert r["overlap_dd_line"] == 1 and r["exclusive"] == 0


def test_dynamic_exclusive_uses_counterfactual_peak():
    """动态口径的 overlap 用反事实路径的 dd（触发时相对反事实峰）。"""
    rows = _rows([100, 96.5, 97.0, 92.0])
    dyn = m.sweep_dynamic(rows, (0.03,), start="2021-12-01", end=None)[0]
    assert dyn["trigger_count"] == 2
    assert dyn["overlap_dd_line"] == 0
    assert dyn["exclusive"] == 2


# ---------- 静态跳过 / 动态重建 ----------

def test_static_skip_freezes_next_day_return_only():
    """静态口径只把触发日的次日收益记 0，其余日照原路径。"""
    rows = _rows([100, 96.9, 100, 100])
    s = m.sweep_static(rows, (0.03,), start="2021-12-01", end=None)[0]
    assert s["trigger_count"] == 1 and s["flat_days"] == 1
    # 跳过 96.9→100 的 +3.20%，期末净值停在 96.9
    assert s["terminal_nav"] == pytest.approx(96.9, abs=0.01)
    assert s["up_days"] == 1 and s["down_days"] == 0


def test_dynamic_rebuild_flats_exactly_one_day_per_trigger():
    """动态口径：每次触发只空一天，次日就重建（不连带空两天）。"""
    rows = _rows([100, 96.5, 97.5, 96.0, 97.0])
    d = m.sweep_dynamic(rows, (0.03,), start="2021-12-01", end=None)[0]
    assert d["trigger_count"] == 1
    assert d["flat_days"] == d["trigger_count"]


def test_window_filter_excludes_days_before_start():
    """窗口外的日子不判闸、不进触发集合。"""
    rows = [_row("2021-11-29", 100), _row("2021-11-30", 96.0),
            _row("2021-12-01", 97.0), _row("2021-12-02", 98.0)]
    s = m.sweep_static(rows, (0.03,), start="2021-12-01", end=None)[0]
    assert s["trigger_count"] == 0


# ---------- 报告渲染 ----------

def test_render_contains_tiers_and_two_modes():
    rows = _rows([100, 98.4, 99.5, 96.3, 97.0, 92.1, 94.0, 93.2, 95.5])
    static = m.sweep_static(rows, m.TIERS, start="2021-12-01", end=None)
    dynamic = m.sweep_dynamic(rows, m.TIERS, start="2021-12-01", end=None)
    base = m.baseline(rows)
    text = m.render(static, dynamic, base, None, m.monotonic_tiers(static, dynamic), {
        "dump": "x.json", "sha256": "a" * 40, "sha256_read_before": "a" * 40,
        "size": 1, "mtime": "t", "at": "t", "fuse_override": "research", "frozen": False,
    })
    assert "## 结论" in text and "## 一、五档并排" in text
    assert "静态跳过" in text and "动态次日重建" in text
    assert "跳过（本次未扫 3% 档）" in text


# ---------- 真实 dump 端到端 ----------

@pytest.mark.skipif(not REAL_DUMP.exists(), reason="真实 dump 不在盘上")
def test_real_dump_3pct_matches_q750_and_is_readonly():
    before = fgh.sha_of(str(REAL_DUMP))
    rows = load_dump(str(REAL_DUMP))["navs"]["nav"]
    static = m.sweep_static(rows)
    dynamic = m.sweep_dynamic(rows)
    xc = m.gate_history_cross_check(static, dynamic)
    assert xc["match"] is True, xc["diffs"]
    s3 = next(x for x in static if abs(x["tier"] - 0.03) < 1e-12)
    d3 = next(x for x in dynamic if abs(x["tier"] - 0.03) < 1e-12)
    assert s3["trigger_count"] == m.GATE_HISTORY_3PCT["static_triggers"]
    assert s3["terminal_nav"] == pytest.approx(m.GATE_HISTORY_3PCT["static_terminal_nav"], abs=0.01)
    assert d3["trigger_count"] == m.GATE_HISTORY_3PCT["dynamic_triggers"]
    assert d3["terminal_nav"] == pytest.approx(m.GATE_HISTORY_3PCT["dynamic_terminal_nav"], abs=0.01)
    assert fgh.sha_of(str(REAL_DUMP)) == before


@pytest.mark.skipif(not REAL_DUMP.exists(), reason="真实 dump 不在盘上")
def test_real_dump_monotonic_and_exclusive_collapse():
    rows = load_dump(str(REAL_DUMP))["navs"]["nav"]
    static = m.sweep_static(rows)
    mono = m.monotonic_tiers(static, m.sweep_dynamic(rows))
    assert mono["static_monotonic"] is True and mono["dynamic_monotonic"] is True
    exc = [x["exclusive"] for x in static]
    assert exc == sorted(exc, reverse=True)          # 独立贡献随档位放松单调收窄
    assert static[2]["exclusive"] <= 1               # 3% 档至多 1 天
    assert static[3]["exclusive"] == 0 and static[4]["exclusive"] == 0
