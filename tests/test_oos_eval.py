"""样本外评测模块的回归测试。

只用合成数据，不依赖项目真实行情，单个测试在 2 秒内跑完。
重点是那些"算错了会让报告更好看"的地方：净值恒等、成本方向、退市清算、
基准与手算一致。
"""

from __future__ import annotations

import csv
import math

from oos_eval.bars import load_bars, load_market
from oos_eval.benchmark import equal_weight_nav
from oos_eval.factors import momentum, random_baseline
from oos_eval.metrics import max_drawdown, total_return, yearly_returns
from oos_eval.portfolio import CostModel, MonthlyPortfolioBacktest
from oos_eval.universe import UniverseConfig, build_meta, eligible_codes, month_end_days

HEADER = ["date", "open", "high", "low", "close", "volume", "amount", "turnover", "market_cap"]


def pytest_approx(value, tol=1e-9):
    """``pytest.approx`` 的轻量替代。

    这个模块要能在没装 pytest 的机器上直接跑（评测机常常只有 Python），
    所以断言不依赖第三方库；装了 pytest 时行为完全一致。
    """

    class _Approx:
        def __eq__(self, other):
            return math.isclose(other, value, rel_tol=tol, abs_tol=tol)

    return _Approx()


def write_csv(root, code, rows):
    path = root / code[:2]
    path.mkdir(parents=True, exist_ok=True)
    with (path / f"{code}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for day, open_price, close in reversed(rows):
            writer.writerow([day, open_price, max(open_price, close), min(open_price, close),
                             close, 1_000_000, 10_000_000, 1.0, 0])


def test_max_drawdown_math():
    nav = [100.0, 120.0, 90.0, 110.0]
    drawdown, peak, trough = max_drawdown(nav, [20250101, 20250102, 20250103, 20250106])
    assert math.isclose(drawdown, -0.25)
    assert (peak, trough) == (20250102, 20250103)
    assert math.isclose(total_return(nav, 100.0), 0.10)


def test_yearly_returns_split():
    days = [20241231, 20250102, 20250630, 20251231, 20260105]
    values = [1.0, 1.10, 1.10, 1.21, 1.331]
    yearly = yearly_returns(values, days)
    assert math.isclose(yearly[2025], 0.21)
    assert math.isclose(yearly[2026], 0.10)


def test_bars_roundtrip(tmp_path):
    write_csv(tmp_path, "000001", [("2025-01-02", 10.0, 10.5), ("2025-01-03", 10.5, 11.0)])
    bars = load_bars(tmp_path / "00" / "000001.csv")
    assert bars is not None
    assert bars.dates == [20250102, 20250103]
    assert bars.close_at(20250103) == 11.0
    # 停牌日取最近一次收盘
    assert bars.close_at(20250104) == 11.0
    assert bars.index_of(20250104) is None


def test_empty_portfolio_nav_is_constant(tmp_path):
    write_csv(tmp_path, "000001", [("2025-01-02", 10.0, 10.0), ("2025-01-03", 10.0, 10.0),
                                   ("2025-01-31", 10.0, 10.0), ("2025-02-03", 10.0, 11.0)])
    market = load_market(tmp_path)
    meta = build_meta(market, {})
    days = sorted({day for bars in market.values() for day in bars.dates})
    engine = MonthlyPortfolioBacktest(
        market, meta, selector=lambda bars, code, day: None, top_n=1,
        universe_config=UniverseConfig(min_listed_days=1, min_avg_amount=0),
    )
    result = engine.run(days, 20250101, 20251231)
    assert min(result.nav) == max(result.nav) == 1_000_000.0
    assert result.trades == []


def test_hand_computed_nav(tmp_path):
    """一月末信号、二月首个交易日开盘买入，净值必须能纸笔算出。"""
    write_csv(tmp_path, "000001", [
        ("2025-01-02", 10.0, 10.0),
        ("2025-01-03", 10.0, 10.0),
        ("2025-01-31", 10.0, 10.0),
        ("2025-02-03", 10.0, 11.0),
        ("2025-02-04", 11.0, 12.0),
    ])
    market = load_market(tmp_path)
    meta = build_meta(market, {})
    engine = MonthlyPortfolioBacktest(
        market, meta, selector=lambda bars, code, day: 1.0, top_n=1,
        universe_config=UniverseConfig(min_listed_days=1, min_avg_amount=0),
        cost=CostModel(enabled=False),
    )
    days = sorted({day for bars in market.values() for day in bars.dates})
    result = engine.run(days, 20250101, 20251231)
    nav = dict(zip(result.days, result.nav))
    assert nav[20250131] == 1_000_000.0
    assert nav[20250203] == 1_100_000.0
    assert nav[20250204] == 1_200_000.0
    buy = [trade for trade in result.trades if trade.side == "buy"]
    assert buy[0].shares == 100_000
    assert result.monthly[0]["turnover"] == pytest_approx(0.5)


def test_cost_reduces_returns(tmp_path):
    for code in ("000001", "000002"):
        write_csv(tmp_path, code, [
            ("2025-01-02", 10.0, 10.0), ("2025-01-31", 10.0, 10.5),
            ("2025-02-03", 10.5, 11.0), ("2025-02-28", 11.0, 12.0),
            ("2025-03-03", 12.0, 12.5), ("2025-03-31", 12.5, 13.0),
        ])
    market = load_market(tmp_path)
    meta = build_meta(market, {})
    days = sorted({day for bars in market.values() for day in bars.dates})
    common = dict(
        selector=momentum(2), top_n=1,
        universe_config=UniverseConfig(min_listed_days=1, min_avg_amount=0),
    )
    with_cost = MonthlyPortfolioBacktest(
        market, meta, cost=CostModel(enabled=True), **common).run(days, 20250101, 20251231)
    without = MonthlyPortfolioBacktest(
        market, meta, cost=CostModel(enabled=False), **common).run(days, 20250101, 20251231)
    assert with_cost.final_nav < without.final_nav


def test_delisted_position_is_liquidated(tmp_path):
    rows = [("2025-01-02", 10.0, 10.0), ("2025-01-31", 10.0, 10.0),
            ("2025-02-03", 10.0, 11.0), ("2025-02-04", 11.0, 12.0)]
    write_csv(tmp_path, "000001", rows)
    write_csv(tmp_path, "000002", [
        ("2025-01-02", 10.0, 10.0), ("2025-01-31", 10.0, 10.0),
        ("2025-02-03", 10.0, 10.0), ("2025-02-04", 10.0, 10.0),
        ("2025-03-03", 10.0, 10.0),
    ])
    market = load_market(tmp_path)
    meta = build_meta(market, {})
    days = sorted({day for bars in market.values() for day in bars.dates})
    engine = MonthlyPortfolioBacktest(
        market, meta,
        selector=lambda bars, code, day: 1.0 if code == "000001" else 0.0,
        top_n=1,
        universe_config=UniverseConfig(min_listed_days=1, min_avg_amount=0),
        cost=CostModel(enabled=False),
    )
    result = engine.run(days, 20250101, 20251231)
    exits = [trade for trade in result.trades if trade.reason == "delisted"]
    assert exits, "退市持仓没有被清算"
    assert exits[0].price == pytest_approx(12.0)
    assert "000001" not in {item["code"] for item in result.final_positions}


def test_benchmark_matches_hand_calc(tmp_path):
    write_csv(tmp_path, "000001", [
        ("2025-01-02", 10.0, 10.0), ("2025-01-31", 10.0, 10.0),
        ("2025-02-03", 10.0, 11.0), ("2025-02-04", 11.0, 12.0),
    ])
    market = load_market(tmp_path)
    meta = build_meta(market, {})
    days = sorted({day for bars in market.values() for day in bars.dates})
    bench_days, bench_nav, _ = equal_weight_nav(
        market, meta, days, 20250101, 20251231,
        UniverseConfig(min_listed_days=1, min_avg_amount=0),
    )
    nav = dict(zip(bench_days, bench_nav))
    assert nav[20250203] == pytest_approx(1.10)
    assert nav[20250204] == pytest_approx(1.20)


def test_universe_excludes_st_and_new(tmp_path):
    write_csv(tmp_path, "000001", [("2025-01-02", 10.0, 10.0), ("2025-01-31", 10.0, 10.0)])
    write_csv(tmp_path, "000002", [("2025-01-02", 10.0, 10.0), ("2025-01-31", 10.0, 10.0)])
    market = load_market(tmp_path)
    meta = build_meta(market, {"000002": "ST测试"})
    config = UniverseConfig(min_listed_days=1, min_avg_amount=0)
    codes = eligible_codes(market, meta, 20250131, config)
    assert codes == ["000001"]
    # 上市天数门槛抬高后两只都被剔除
    assert eligible_codes(market, meta, 20250131,
                          UniverseConfig(min_listed_days=50, min_avg_amount=0)) == []


def test_random_baseline_is_deterministic(tmp_path):
    write_csv(tmp_path, "000001", [("2025-01-02", 10.0, 10.0)])
    bars = load_market(tmp_path)["000001"]
    first = random_baseline(1)(bars, "000001", 20250102)
    second = random_baseline(1)(bars, "000001", 20250102)
    assert first == second


def test_month_end_days():
    days = [20250102, 20250103, 20250131, 20250203, 20250228, 20250303]
    assert month_end_days(days) == [20250131, 20250228, 20250303]

