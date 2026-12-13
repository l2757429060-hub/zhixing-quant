"""把读取、股票池、回测、基准、指标串成一次完整评测。"""

from __future__ import annotations

from .bars import StockBars, trading_days
from .benchmark import equal_weight_nav, index_nav
from .factors import resolve
from .metrics import compare_with_benchmark, monthly_returns, summarize
from .portfolio import CostModel, MonthlyPortfolioBacktest
from .universe import (
    StockMeta,
    UniverseConfig,
    build_meta,
    load_names,
)

KNOWN_LIMITS = [
    "退市股按最后一条行情的收盘价清算。真实退市整理期通常还有 50% 以上跌幅，"
    "这一处理会让策略收益偏高，属于已知乐观偏差。",
    "停牌期间持仓按最后有效收盘价估值、且无法买卖，组合净值在停牌期是平滑的。",
    "涨跌停用开盘价与昨收的比例近似判断（主板 10%、创业板/科创板 20%、北交所 30%），"
    "真实的一字板、封单情况可能更严格。",
    "价格为数据源原始口径。若本地行情未做前复权，除权日会出现假跌，"
    "因子和收益都会受影响——跑之前务必确认复权口径。",
    "基准不计成本，策略计成本。报告中的超额是保守下限，不是上限。",
]


def _window(days: list[int], start: int, lookback: int = 150) -> list[int]:
    """裁剪交易日到评测区间，并保留足够的因子回看窗口。"""
    if not days:
        return []
    anchor = 0
    for position, day in enumerate(days):
        if day >= start:
            anchor = position
            break
    return days[max(0, anchor - lookback):]


def evaluate(
    market: dict[str, StockBars],
    *,
    start: int,
    end: int,
    selector=None,
    factor_spec: str = "momentum:20",
    top_n: int = 20,
    universe_config: UniverseConfig | None = None,
    cost: CostModel | None = None,
    initial_cash: float = 1_000_000.0,
    names_path=None,
    index_code: str | None = "000300",
    data_dir=None,
) -> dict:
    """跑一次策略与基准的完整对比，返回报告 payload。"""
    if not market:
        raise ValueError("行情为空，无法评测")

    universe_config = universe_config or UniverseConfig()
    cost = cost or CostModel()

    if selector is None:
        name, _, spec = factor_spec.partition(":")
        selector = resolve(name, spec or None)

    names = load_names(names_path) if names_path else {}
    meta: dict[str, StockMeta] = build_meta(market, names)

    days = trading_days(market)
    scoped_days = _window(days, start)
    scoped_days = [day for day in scoped_days if day <= end]
    if not scoped_days:
        raise ValueError(f"评测区间内没有交易日: {start}~{end}")

    engine = MonthlyPortfolioBacktest(
        market,
        meta,
        selector=selector,
        top_n=top_n,
        universe_config=universe_config,
        cost=cost,
        initial_cash=initial_cash,
        label=factor_spec,
    )
    result = engine.run(scoped_days, start, end)
    if len(result.days) < 2:
        raise ValueError("评测区间内净值点不足，检查行情覆盖范围")

    strategy_stats = summarize(result.nav, result.days, initial_cash, result.trades, result.monthly)

    # ---- 等权全市场基准 -------------------------------------------------
    bench_days, bench_nav, bench_meta = equal_weight_nav(
        market, meta, scoped_days, start, end, universe_config
    )
    bench_stats = summarize(bench_nav, bench_days, 1.0)

    comparison = None
    if bench_days == result.days:
        comparison = compare_with_benchmark(
            strategy_stats, bench_stats, result.nav, bench_nav, result.days
        )
    else:
        # 日期不一致时按策略日期重采样，宁可少算也不硬对齐
        mapping = dict(zip(bench_days, bench_nav))
        if all(day in mapping for day in result.days):
            aligned = [mapping[day] for day in result.days]
            comparison = compare_with_benchmark(
                strategy_stats, bench_stats, result.nav, aligned, result.days
            )

    # ---- 宽基指数（可选） -----------------------------------------------
    index_block = None
    if index_code and data_dir:
        loaded = index_nav(data_dir, index_code, start, end)
        if loaded:
            index_days, index_values = loaded
            index_stats = summarize(index_values, index_days, 1.0)
            index_block = {"code": index_code, "stats": index_stats}
        else:
            index_block = {"code": index_code, "stats": None, "note": "本地缺少该指数文件"}

    # ---- 月度明细 -------------------------------------------------------
    strategy_monthly = dict(monthly_returns(result.nav, result.days))
    bench_monthly = dict(monthly_returns(bench_nav, bench_days))
    monthly_table = []
    for month in sorted(set(strategy_monthly) & set(bench_monthly)):
        monthly_table.append(
            {
                "月份": month,
                "策略": round(strategy_monthly[month], 4),
                "基准": round(bench_monthly[month], 4),
                "超额": round(strategy_monthly[month] - bench_monthly[month], 4),
            }
        )

    periods = max(1, len(result.monthly))
    filter_stats = {
        "通过初选(累计)": engine._filter_stats.passed,
        "平均每期通过": round(engine._filter_stats.passed / periods, 1),
        "未上市/已退市(累计)": engine._filter_stats.not_alive,
        "次新剔除(累计)": engine._filter_stats.too_new,
        "ST剔除(累计)": engine._filter_stats.st,
        "低价剔除(累计)": engine._filter_stats.low_price,
        "流动性不足(累计)": engine._filter_stats.illiquid,
    }

    return {
        "generated_at": _now(),
        "label": factor_spec,
        "range": f"{result.days[0]}~{result.days[-1]}",
        "universe_summary": _describe_universe(universe_config),
        "cost_summary": _describe_cost(cost),
        "strategy": strategy_stats,
        "benchmark": bench_stats,
        "benchmark_meta": bench_meta,
        "comparison": comparison,
        "index": index_block,
        "monthly_table": monthly_table,
        "filter_stats": filter_stats,
        "blocked": result.blocked,
        "final_positions": result.final_positions,
        "limits": KNOWN_LIMITS,
        "config": {
            "top_n": top_n,
            "factor": factor_spec,
            "universe": universe_config.describe(),
            "cost": cost.describe(),
            "initial_cash": initial_cash,
        },
    }


def _now() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _describe_universe(config: UniverseConfig) -> str:
    return (
        f"主板/中小/创业板；上市满 {config.min_listed_days} 日；股价≥{config.min_price}；"
        f"近{config.liquidity_window}日均额≥{config.min_avg_amount/1e4:.0f}万；"
        f"{'剔除' if config.exclude_st else '保留'}ST"
    )


def _describe_cost(cost: CostModel) -> str:
    if not cost.enabled:
        return "零成本"
    return (
        f"佣金 {cost.commission*100:.3f}% (最低{cost.min_commission:.0f}元)、"
        f"印花税 {cost.stamp_tax*100:.3f}%(卖)、滑点 {cost.slippage*100:.2f}%(单边)"
    )


def random_benchmark_distribution(
    market: dict[str, StockBars],
    *,
    start: int,
    end: int,
    top_n: int = 20,
    runs: int = 10,
    universe_config: UniverseConfig | None = None,
    cost: CostModel | None = None,
    names_path=None,
    initial_cash: float = 1_000_000.0,
) -> dict:
    """随机选股 N 次的年化收益分布。

    用来回答一个很朴素的问题：随便抓 20 只票，能做到多少？如果自研因子
    落在这个分布中间，它就没有信息量。
    """
    import statistics

    from .factors import random_baseline

    universe_config = universe_config or UniverseConfig()
    cost = cost or CostModel()
    names = load_names(names_path) if names_path else {}
    meta = build_meta(market, names)
    days = [day for day in _window(trading_days(market), start) if day <= end]

    returns: list[float] = []
    for seed in range(runs):
        engine = MonthlyPortfolioBacktest(
            market,
            meta,
            selector=random_baseline(seed),
            top_n=top_n,
            universe_config=universe_config,
            cost=cost,
            initial_cash=initial_cash,
            label=f"random_{seed}",
        )
        result = engine.run(days, start, end)
        returns.append(summarize(result.nav, result.days, initial_cash)["年化收益"])

    if not returns:
        return {}
    returns.sort()
    return {
        "runs": runs,
        "年化收益_最小": round(returns[0], 4),
        "年化收益_中位": round(statistics.median(returns), 4),
        "年化收益_最大": round(returns[-1], 4),
        "年化收益_均值": round(statistics.mean(returns), 4),
        "样本": [round(value, 4) for value in returns],
    }
