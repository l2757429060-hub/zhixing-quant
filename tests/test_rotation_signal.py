"""tests/test_rotation_signal.py —— 换手信号的验收口径（q-215）。

守六件事：① 调仓日历（周度步长 / 自然月边界）与 `hold_band` 一致；② 换手序列在
`buffer=0` 下与 `hold_band.nav_with_band` **逐位相同**；③ 合成数据上的「新进/被换掉/新旧差」
手算得到；④ 配对 t 与单边 t 的口径；⑤ 非重叠子样本的 stride 规则；⑥ 判据：任一组
t<1.96 必须写「无区分度」，守门未过整份作废。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import hold_band as hb  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "rotation_signal_under_test", ROOT / "research" / "rotation_signal.py")
rs = importlib.util.module_from_spec(_spec)
sys.modules["rotation_signal_under_test"] = rs
_spec.loader.exec_module(rs)


# ── 合成窗口 ────────────────────────────────────────────────────────────────
def _panel(n_days: int = 60, n_codes: int = 40, seed: int = 7,
           start: str = "2025-07-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    codes = [f"C{i:03d}" for i in range(n_codes)]
    rets = rng.normal(0.0005, 0.02, size=(n_days, n_codes))
    close = 10.0 * np.cumprod(1.0 + rets, axis=0)
    factor = rng.normal(size=(n_days, n_codes))
    rows = []
    for i, d in enumerate(dates):
        for j, c in enumerate(codes):
            rows.append({"date": d, "code": c, "close": float(close[i, j]),
                         "factor": float(factor[i, j])})
    return pd.DataFrame(rows)


def _window(**kw) -> "rs.Window":
    return rs.Window.from_panel(_panel(**kw), "合成窗")


# ── ① 调仓日历 ─────────────────────────────────────────────────────────────
def test_event_indices_step():
    assert rs.event_indices(12, 5) == [0, 5, 10]
    assert rs.event_indices(10, 5) == [0, 5]
    with pytest.raises(ValueError):
        rs.event_indices(10, 0)


def test_monthly_indices_are_month_boundaries():
    dates = [pd.Timestamp(d) for d in
             ("2025-01-30", "2025-01-31", "2025-02-03", "2025-02-28", "2025-03-03")]
    assert rs.monthly_event_indices(dates) == [0, 2, 4]


def test_monthly_gap_is_a_month_not_five_days():
    w = _window(n_days=60)
    ev = rs.monthly_event_indices(w.dates)
    assert ev[0] == 0
    assert np.diff(ev).min() >= 15, "月度调仓间隔应在一个月量级，不能退化成 5 日"


# ── ② 换手序列与 hold_band 逐位一致 ───────────────────────────────────────
def test_turnover_series_matches_hold_band_nav():
    w = _window(n_days=80)
    ev = rs.monthly_event_indices(w.dates)
    mine = rs.turnover_series(w, ev)
    parity = rs.bench_parity(w, ev, mine)
    assert parity["max_abs_diff"] < 1e-12
    assert parity["n"] == len(w.dates)


def test_first_day_turnover_is_one_and_then_bounded():
    """首日建仓 Σ|Δw| = 1.0（空仓→满仓）；之后每次 ≤ 2.0（满仓对倒上限）。"""
    w = _window(n_days=10, n_codes=40, seed=3)
    turns = rs.turnover_series(w, [0, 5])
    assert turns[0] == pytest.approx(1.0)
    assert 0.0 <= turns[5] <= 2.0


# ── ③ 新进/被换掉/新旧差（手算） ─────────────────────────────────────────
def test_rotation_sets_keep_order_and_disjoint():
    entered, dropped = rs.rotation_sets(["A", "B", "C"], ["C", "D", "E"])
    assert entered == ["D", "E"]
    assert dropped == ["A", "B"]


def test_forward_excess_equals_stock_minus_pool_mean():
    w = _window(n_days=12, n_codes=4, seed=11)
    i, h = 2, 3
    p0, p1 = w.price[i], w.price[i + h]
    pool = float(np.mean(p1 / p0 - 1.0))
    got = rs.forward_excess(w, i, h, w.codes)
    want = [float(p1[j] / p0[j] - 1.0) - pool for j in range(4)]
    assert got == pytest.approx(want, abs=1e-12)
    assert float(np.mean(got)) == pytest.approx(0.0, abs=1e-12)


def test_forward_excess_truncates_at_window_end():
    w = _window(n_days=10, n_codes=4)
    assert rs.forward_excess(w, 9, 1, w.codes) == []
    out, cov = rs.forward_excess(w, 9, 1, w.codes, with_coverage=True)
    assert out == [] and cov["measured"] == 0 and cov["asked"] == 4


def test_forward_excess_drops_unpriced_code():
    w = _window(n_days=12, n_codes=4)
    w.price = np.array(w.price, dtype=float, copy=True)
    w.price[7, 0] = np.nan          # 终点缺价 → 该票必须剔除
    out = rs.forward_excess(w, 4, 3, [w.codes[0], w.codes[1]])
    assert len(out) == 1, "缺价的票必须剔除，不能被当成 0 收益"


# ── ④ 聚合与配对 t ─────────────────────────────────────────────────────────
def test_agg_t_and_single_sample():
    assert rs.agg([])["n"] == 0
    assert rs.agg([0.01])["t"] is None
    a = rs.agg([0.01, 0.02, 0.03, 0.04])
    assert a["n"] == 4
    assert a["mean"] == pytest.approx(0.025)
    sd = float(np.std([0.01, 0.02, 0.03, 0.04], ddof=1))
    assert a["t"] == pytest.approx(0.025 / (sd / 2.0))


def test_horizon_stats_pairs_entered_with_dropped():
    rows = [{"by_h": {"5": {"e": 0.01, "d": 0.00}},
             "turn": 1.0, "n_entered": 30, "n_dropped": 30},
            {"by_h": {"5": {"e": 0.02, "d": 0.00}},
             "turn": 1.0, "n_entered": 30, "n_dropped": 30}]
    c = rs.horizon_stats(rows, 5)
    assert c["spread"]["mean"] == pytest.approx(0.015)
    assert c["spread"]["n"] == 2
    assert c["trade"]["cost_bp"] == pytest.approx(2 * rs.BREAKEVEN_TURN_UNIT_BP, abs=1e-6)
    assert c["spread_ratio"] == pytest.approx(150.0 / rs.BREAKEVEN_SPREAD_BP, rel=1e-6)


def test_breakeven_bar_is_twice_unit_cost():
    assert rs.BREAKEVEN_TURN_UNIT_BP == pytest.approx(13.615)
    assert rs.BREAKEVEN_SPREAD_BP == pytest.approx(27.23, abs=1e-9)


# ── ⑤ 非重叠子样本 ─────────────────────────────────────────────────────────
def test_nonoverlap_stride():
    assert rs.nonoverlap_stride(5, 5) == 1
    assert rs.nonoverlap_stride(5, 10) == 2
    assert rs.nonoverlap_stride(5, 20) == 4
    assert rs.nonoverlap_stride(21, 20) == 1
    assert rs.nonoverlap_stride(0, 20) == 1


# ── ⑥ 判据：任一组 t<1.96 就是「无区分度」 ────────────────────────────────
def _fake_blocks(t_weekly: float = 0.8, t_monthly: float = 0.5) -> dict:
    rng = np.random.default_rng(0)

    def rows_for(t_spread: float) -> list[dict]:
        """构造一列「新旧差」，使其样本 t **恰好**等于 t_spread（确定式，不靠随机）。"""
        n, sd = 20, 0.004
        s = sd * np.sqrt((n - 1) / n)            # 交替 ±s 的样本标准差正好是 sd
        mu = t_spread * sd / np.sqrt(n)          # 均值取到这个位置，t 就是 t_spread
        rows = []
        for k in range(n):
            sign = 1.0 if k % 2 else -1.0
            base = 0.001 + sign * 0.0005
            spread = mu + sign * s
            rows.append({"by_h": {str(h): {"e": base, "d": base - spread}
                                  for h in rs.HORIZONS},
                         "turn": 1.5, "n_entered": 23, "n_dropped": 23})
        return rows

    def block(t: float) -> dict:
        def freq(rows: list[dict], gap: float, n_ev: int) -> dict:
            by_h = {str(h): rs.horizon_stats(rows, h) for h in rs.HORIZONS}
            return {"n_events": n_ev, "n_trades": len(rows), "turnover_sum": 30.0,
                    "turnover_avg_per_trade": 1.5, "median_gap_days": gap,
                    "avg_entered": 23, "avg_dropped": 23, "rotation_share": 0.78,
                    "by_h": by_h, "coverage": {}, "truncated": {}}

        return {"label": "合成窗 2025-01-01~2025-12-31", "window": ["2025-01-01", "2025-12-31"],
                "n_days": 200, "n_codes": 40,
                "freq": {"weekly": freq(rows_for(t_weekly), 5, 21),
                         "monthly": freq(rows_for(t_monthly), 21, 10)},
                "stability": {str(h): {"rho": 0.5, "n_pairs": 100, "keep": 30.0}
                              for h in rs.HORIZONS}}

    return {"reference": block(t_weekly), "under_test": block(t_weekly)}


def test_verdict_says_no_discrimination_when_any_group_below_crit():
    blocks = _fake_blocks()
    tests = rs.group_tests(blocks)
    assert all(not t["pass"] for t in tests), "t<1.96 的组不能被记成『站住』"
    text = "\n".join(rs.conclusions(blocks, tests, gates_ok=True))
    assert "无区分度" in text


def test_verdict_blocks_everything_when_gate_fails():
    blocks = _fake_blocks()
    text = "\n".join(rs.conclusions(blocks, rs.group_tests(blocks), gates_ok=False))
    assert "作废" in text and "无区分度" not in text


def test_group_tests_marks_pass_only_above_crit():
    blocks = _fake_blocks(t_weekly=4.0, t_monthly=0.2)
    tests = rs.group_tests(blocks)
    assert any(t["pass"] for t in tests) and not all(t["pass"] for t in tests)
    text = "\n".join(rs.conclusions(blocks, tests, gates_ok=True))
    assert "无区分度" in text, "只要还有组 t<1.96，整体仍要写无区分度"


# ── 报告契约 ───────────────────────────────────────────────────────────────
def test_render_smoke_mentions_gates_and_promotion_flag():
    blocks = _fake_blocks()
    tests = rs.group_tests(blocks)
    payload = {"meta": {"run_at": "2025-01-01T00:00:00", "top_n": 30,
                        "horizons": list(rs.HORIZONS), "weekly_step": 5,
                        "promotion_allowed": False},
               "windows": blocks, "gates": [], "gates_ok": True, "tests": tests,
               "conclusion": rs.conclusions(blocks, tests, gates_ok=True)}
    md = rs.render(payload)
    assert "promotion_allowed=false" in md
    assert "无区分度" in md
    assert f"{rs.BREAKEVEN_SPREAD_BP:.2f}bp" in md


def test_window_matches_hold_band_market():
    panel = _panel(n_days=30)
    w = rs.Window.from_panel(panel, "x")
    mkt = hb.Market.from_panel(panel)
    assert list(w.dates) == list(mkt.dates)
    assert list(w.codes) == list(mkt.codes)
    assert np.allclose(w.price, mkt.price, equal_nan=True)
    for d in w.dates:
        assert w.rankings[d] == mkt.rankings[d]
