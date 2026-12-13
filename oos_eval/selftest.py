"""自检：用合成数据把每一条数学关系钉死。

不依赖 pytest，``python -m oos_eval selftest`` 直接跑。检查的都是"错了会
让报告好看但没意义"的地方：净值恒等、回撤计算、成本方向、退市清算、
停牌不成交。
"""

from __future__ import annotations

import tempfile
from pathlib import Path


class Checker:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        if condition:
            self.passed += 1
            print(f"  [PASS] {name}")
        else:
            self.failed.append(name)
            print(f"  [FAIL] {name} {detail}")


def _check_metrics(checker: Checker) -> None:
    from .metrics import max_drawdown, total_return, yearly_returns

    print("\n[1] 指标数学")
    nav = [100.0, 120.0, 90.0, 110.0]
    drawdown, peak, trough = max_drawdown(nav, [20250101, 20250102, 20250103, 20250106])
    checker.check("最大回撤 = -25%", abs(drawdown + 0.25) < 1e-9, f"实际 {drawdown}")
    checker.check("回撤峰值/谷值日期", peak == 20250102 and trough == 20250103, f"{peak} {trough}")
    checker.check("总收益 = 10%", abs(total_return(nav, 100.0) - 0.10) < 1e-9)

    days = [20241231, 20250102, 20250630, 20251231, 20260105]
    values = [1.0, 1.10, 1.10, 1.21, 1.331]
    yearly = yearly_returns(values, days)
    checker.check("按年切分 2025 = 21%", abs(yearly.get(2025, 0) - 0.21) < 1e-9, str(yearly))
    checker.check("按年切分 2026 = 10%", abs(yearly.get(2026, 0) - 0.10) < 1e-9, str(yearly))


def _check_bars(checker: Checker, meta: dict) -> None:
    from .bars import load_market, trading_days

    print("\n[2] 行情读取")
    market = load_market(meta["dir"])
    checker.check("读取股票数一致", len(market) == len(meta["codes"]),
                  f"{len(market)} vs {len(meta['codes'])}")
    sample = market[meta["codes"][0]]
    checker.check("日期升序", sample.dates == sorted(sample.dates))
    checker.check("价格数组等长", len(sample.dates) == len(sample.close))

    if meta["delisted"]:
        code = meta["delisted"][0]
        last = market[code].last_date
        checker.check("退市股提前终止", last < int(meta["days"][-1].replace("-", "")), str(last))

    days = trading_days(market)
    checker.check("交易日并集非空", len(days) > 100, str(len(days)))
    return market


def _check_engine(checker: Checker, market: dict) -> None:
    from .factors import momentum
    from .portfolio import CostModel, MonthlyPortfolioBacktest
    from .universe import UniverseConfig, build_meta

    print("\n[3] 组合引擎")
    meta = build_meta(market, {})
    days = sorted({day for bars in market.values() for day in bars.dates})
    start, end = days[30], days[-1]

    # 无候选 → 全程空仓，净值必须恒等于初始资金
    engine = MonthlyPortfolioBacktest(
        market, meta, selector=lambda bars, code, day: None, top_n=5,
        universe_config=UniverseConfig(min_listed_days=20, min_avg_amount=0),
        initial_cash=1_000_000.0,
    )
    empty = engine.run(days, start, end)
    checker.check("空仓净值恒定", min(empty.nav) == max(empty.nav) == 1_000_000.0,
                  f"{min(empty.nav)}~{max(empty.nav)}")
    checker.check("空仓无成交", len(empty.trades) == 0, str(len(empty.trades)))

    # 有成本 vs 零成本：零成本期末净值必须不低于含成本
    common = dict(
        selector=momentum(20), top_n=5,
        universe_config=UniverseConfig(min_listed_days=20, min_avg_amount=0),
        initial_cash=1_000_000.0,
    )
    with_cost = MonthlyPortfolioBacktest(market, meta, cost=CostModel(enabled=True), **common).run(days, start, end)
    no_cost = MonthlyPortfolioBacktest(market, meta, cost=CostModel(enabled=False), **common).run(days, start, end)
    checker.check("成本吞噬收益", no_cost.final_nav >= with_cost.final_nav,
                  f"{no_cost.final_nav:.2f} vs {with_cost.final_nav:.2f}")
    checker.check("有实际成交", len(with_cost.trades) > 0, str(len(with_cost.trades)))

    # 成交必须发生在有成交量的日子
    bad = [
        trade for trade in with_cost.trades
        if market[trade.code].volume[market[trade.code].d2i[trade.date]] <= 0
    ]
    checker.check("停牌日无成交", not bad, f"{len(bad)} 笔落在停牌日")

    # 每个卖出都必须能配上买入
    buys = sum(1 for t in with_cost.trades if t.side == "buy")
    sells = sum(1 for t in with_cost.trades if t.side == "sell")
    checker.check("买入笔数 ≥ 卖出笔数", buys >= sells, f"{buys} / {sells}")


def _check_delisting(checker: Checker, meta: dict, market: dict) -> None:
    from .portfolio import CostModel, MonthlyPortfolioBacktest
    from .universe import UniverseConfig, build_meta

    print("\n[4] 退市清算")
    if not meta["delisted"]:
        print("  [SKIP] 合成数据里没有退市股")
        return

    target = meta["delisted"][0]
    names = build_meta(market, {})

    def only_target(bars, code, day):
        return 1.0 if code == target else 0.0

    days = sorted({day for bars in market.values() for day in bars.dates})
    engine = MonthlyPortfolioBacktest(
        market, names,
        selector=only_target, top_n=1,
        universe_config=UniverseConfig(min_listed_days=5, min_avg_amount=0),
        cost=CostModel(enabled=False),
        initial_cash=1_000_000.0,
    )
    result = engine.run(days, days[5], days[-1])
    exit_trades = [trade for trade in result.trades if trade.reason == "delisted"]
    checker.check("退市持仓被强制清算", len(exit_trades) >= 1, str(len(exit_trades)))
    checker.check("清算后不再持有该股", target not in {p["code"] for p in result.final_positions})
    checker.check("清算用最后收盘价",
                  all(abs(trade.price - market[target].close[-1]) < 1e-9 for trade in exit_trades))


def _check_benchmark(checker: Checker, market: dict, meta: dict) -> None:
    from .benchmark import equal_weight_nav
    from .universe import UniverseConfig, build_meta

    print("\n[5] 等权基准")
    names = build_meta(market, {})
    days = sorted({day for bars in market.values() for day in bars.dates})
    bench_days, bench_nav, stats = equal_weight_nav(
        market, names, days, days[30], days[-1],
        UniverseConfig(min_listed_days=20, min_avg_amount=0),
    )
    checker.check("基准净值点非空", len(bench_nav) > 100, str(len(bench_nav)))
    checker.check("基准净值全为正", all(value > 0 for value in bench_nav))
    checker.check("基准有成分股", stats["成分股数(最近)"] > 0, str(stats))


def _check_report(checker: Checker, market: dict) -> None:
    from .report import build_verdict, render_markdown
    from .runner import evaluate

    print("\n[6] 端到端报告")
    days = sorted({day for bars in market.values() for day in bars.dates})
    payload = evaluate(
        market, start=days[40], end=days[-1], factor_spec="momentum:20", top_n=5,
    )
    checker.check("报告含策略指标", payload["strategy"]["期末净值"] != 0)
    checker.check("报告含基准", payload["benchmark"]["期末净值"] != 0)
    checker.check("报告含逐年对比", bool(payload.get("comparison")))
    verdict = build_verdict(payload["strategy"], payload.get("comparison"), payload.get("benchmark_meta"))
    checker.check("自动结论非空", len(verdict) > 0)
    markdown = render_markdown({**payload, "verdict": verdict})
    checker.check("Markdown 渲染", "样本外评测报告" in markdown and "核心指标" in markdown)


def _write_tiny_market(root: Path, rows_by_code: dict[str, list[tuple]]) -> None:
    """写一份极小的行情目录，用于手算对账。"""
    import csv

    for code, rows in rows_by_code.items():
        subdir = root / code[:2]
        subdir.mkdir(parents=True, exist_ok=True)
        with (subdir / f"{code}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["date", "open", "high", "low", "close", "volume", "amount", "turnover", "market_cap"])
            for day, open_price, close in reversed(rows):
                writer.writerow([day, open_price, max(open_price, close), min(open_price, close),
                                 close, 1_000_000, 10_000_000, 1.0, 0])


def _check_hand_computed(checker: Checker) -> None:
    """5 个交易日、价格全已知：净值必须能被纸笔算出来。

    这是整套自检里最重要的一条。合成随机数据的检查只能证明"不崩"，
    只有手算对账能证明"算对"。
    """
    from .bars import load_market
    from .benchmark import equal_weight_nav
    from .portfolio import CostModel, MonthlyPortfolioBacktest
    from .universe import UniverseConfig, build_meta

    print("\n[7] 手算对账")
    # 2025-01-31 是 1 月最后一个交易日 → 2025-02-03 开盘执行
    # A: 2/3 开盘 10 收盘 11，2/4 收盘 12 → 100 万满仓买 10 万股
    rows = {
        "000001": [
            ("2025-01-02", 10.0, 10.0),
            ("2025-01-03", 10.0, 10.0),
            ("2025-01-31", 10.0, 10.0),
            ("2025-02-03", 10.0, 11.0),
            ("2025-02-04", 11.0, 12.0),
        ],
    }

    with tempfile.TemporaryDirectory(prefix="oos_hand_") as tmp:
        root = Path(tmp)
        _write_tiny_market(root, rows)
        market = load_market(root)
        meta = build_meta(market, {})
        config = UniverseConfig(min_listed_days=1, min_avg_amount=0)

        engine = MonthlyPortfolioBacktest(
            market, meta,
            selector=lambda bars, code, day: 1.0,
            top_n=1, universe_config=config,
            cost=CostModel(enabled=False),
            initial_cash=1_000_000.0,
        )
        days = sorted({day for bars in market.values() for day in bars.dates})
        result = engine.run(days, 20250101, 20251231)

        expected = {
            20250102: 1_000_000.0,
            20250103: 1_000_000.0,
            20250131: 1_000_000.0,
            20250203: 1_100_000.0,   # 开盘买 10 万股，收盘 11
            20250204: 1_200_000.0,   # 收盘 12
        }
        actual = dict(zip(result.days, result.nav))
        for day, value in expected.items():
            checker.check(f"净值 {day} = {value:,.0f}", abs(actual.get(day, -1) - value) < 0.01,
                          f"实际 {actual.get(day)}")

        buy = [trade for trade in result.trades if trade.side == "buy"]
        checker.check("买入股数 = 100,000", len(buy) == 1 and buy[0].shares == 100_000, str(buy))
        checker.check("买入价 = 开盘价 10", len(buy) == 1 and abs(buy[0].price - 10.0) < 1e-9)

        # 单边换手 = 买入额/2/期初资产 = 0.5
        checker.check("单边换手 50%", abs(result.monthly[0]["turnover"] - 0.5) < 1e-6,
                      str(result.monthly[0]["turnover"]))

        bench_days, bench_nav, _ = equal_weight_nav(market, meta, days, 20250101, 20251231, config)
        bench = dict(zip(bench_days, bench_nav))
        checker.check("等权基准 2/3 = 1.10", abs(bench.get(20250203, -1) - 1.10) < 1e-9,
                      str(bench.get(20250203)))
        checker.check("等权基准 2/4 = 1.20", abs(bench.get(20250204, -1) - 1.20) < 1e-9,
                      str(bench.get(20250204)))

        # 策略与基准在同一只股票、零成本下必须完全重合
        same = all(
            abs(actual[day] / 1_000_000.0 - bench[day]) < 1e-9
            for day in (20250203, 20250204)
        )
        checker.check("零成本单一持仓 = 基准净值", same,
                      f"{actual.get(20250204)} vs {bench.get(20250204)}")


def run_selftest() -> int:
    from .synth import make_synthetic_market, write_names_file

    print("=" * 60)
    print("oos_eval 自检（合成数据，不接触真实行情）")
    print("=" * 60)

    checker = Checker()
    with tempfile.TemporaryDirectory(prefix="oos_eval_") as tmp:
        root = Path(tmp) / "market"
        meta = make_synthetic_market(root, n_stocks=60, n_days=300, seed=7)
        write_names_file(Path(tmp) / "names.json", meta["codes"], meta["codes"][:2])
        print(f"\n合成数据: {len(meta['codes'])} 只 × {len(meta['days'])} 交易日，"
              f"退市 {len(meta['delisted'])} 只，停牌 {meta['suspended_days']} 个股票日")

        _check_metrics(checker)
        market = _check_bars(checker, meta)
        _check_engine(checker, market)
        _check_delisting(checker, meta, market)
        _check_benchmark(checker, market, meta)
        _check_report(checker, market)
        _check_hand_computed(checker)

    print("\n" + "=" * 60)
    if checker.failed:
        print(f"自检失败：{len(checker.failed)} 项")
        for name in checker.failed:
            print(f"  - {name}")
        return 1
    print(f"自检通过：{checker.passed} 项全部通过")
    return 0
