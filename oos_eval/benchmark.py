"""基准组合。

两个基准：

* **等权全市场**：每期把当期可交易池等权买入、持有到下一个执行日。它代表
  "什么都不想，把整个市场买一遍"的收益。任何选股策略连这个都赢不了，
  就不值得投入资金。
* **宽基指数**：本地有 ``000300.csv`` / ``000905.csv`` 这类指数文件时直接
  用收盘价归一，作为第二参照。没有就在报告里明确写"不可用"，不猜。

等权基准默认不计成本（指数口径）。这个选择对策略是**不利**的：策略扣了
佣金、印花税和滑点，基准一分没扣。也就是说，报告里的超额是保守下限。
"""

from __future__ import annotations

from pathlib import Path

from .bars import StockBars
from .universe import StockMeta, UniverseConfig, eligible_codes, month_end_days


def equal_weight_nav(
    market: dict[str, StockBars],
    meta: dict[str, StockMeta],
    days: list[int],
    start: int,
    end: int,
    universe_config: UniverseConfig | None = None,
) -> tuple[list[int], list[float], dict]:
    """等权全市场基准的日频净值。返回 (交易日, 净值, 统计)。"""
    config = universe_config or UniverseConfig()
    index = {day: position for position, day in enumerate(days)}
    signal_days = [day for day in days if start <= day <= end and _is_month_end(days, index[day])]
    exec_days = [days[index[day] + 1] for day in signal_days if index[day] + 1 < len(days)]
    exec_set = set(exec_days)

    nav_days: list[int] = []
    nav_values: list[float] = []
    membership: list[tuple[str, float]] = []   # [(code, 期初价)]
    last_price: dict[str, float] = {}
    nav = 1.0
    rebalance_count = 0

    for day in days:
        if day < start or day > end:
            continue
        if day in exec_set:
            codes = eligible_codes(market, meta, day, config)
            prices: list[tuple[str, float]] = []
            for code in codes:
                bars = market[code]
                position = bars.d2i.get(day)
                price = bars.open[position] if position is not None and bars.open[position] > 0 else bars.close_at(day)
                if price > 0:
                    prices.append((code, price))
            membership = prices
            last_price = {code: price for code, price in prices}
            rebalance_count += 1
            # 执行日开盘建仓，当日收盘计入第一天的收益（与策略的换仓时点一致）
            if membership:
                total = 0.0
                for code, entry in membership:
                    bars = market[code]
                    position = bars.d2i.get(day)
                    close = bars.close[position] if position is not None else entry
                    last_price[code] = close
                    total += close / entry if entry > 0 else 1.0
                nav *= total / len(membership)
            nav_days.append(day)
            nav_values.append(nav)
            continue

        if membership:
            # 每日按"相对昨收"的收益复利，不能用"相对期初"的累计涨幅，
            # 否则次日会把前一天的涨幅再乘一遍。
            total = 0.0
            for code, entry in membership:
                bars = market[code]
                position = bars.d2i.get(day)
                price = bars.close[position] if position is not None else last_price.get(code, entry)
                previous = last_price.get(code, entry)
                total += price / previous if previous > 0 else 1.0
                last_price[code] = price
            nav *= total / len(membership)

        nav_days.append(day)
        nav_values.append(nav)

    stats = {
        "成分股数(最近)": len(membership),
        "换仓次数": rebalance_count,
        "成本假设": "未计成本（指数口径，对策略不利）",
    }
    return nav_days, nav_values, stats


def index_nav(
    data_dir: str | Path,
    code: str = "000300",
    start: int | None = None,
    end: int | None = None,
) -> tuple[list[int], list[float]] | None:
    """读本地指数文件，返回归一后的 (交易日, 净值)；文件不存在返回 None。"""
    from .bars import load_bars

    root = Path(data_dir)
    for candidate in (root / code[:2] / f"{code}.csv", root / f"{code}.csv"):
        if candidate.exists():
            bars = load_bars(candidate, code)
            if bars is None or len(bars) < 2:
                return None
            pairs = [
                (day, price)
                for day, price in zip(bars.dates, bars.close)
                if price > 0 and (start is None or day >= start) and (end is None or day <= end)
            ]
            if len(pairs) < 2:
                return None
            base = pairs[0][1]
            return [day for day, _ in pairs], [price / base for _, price in pairs]
    return None


def _is_month_end(days: list[int], index: int) -> bool:
    if index + 1 >= len(days):
        return True
    return days[index] // 100 != days[index + 1] // 100


def align(nav_a: list[float], days_a: list[int], days_b: list[int]) -> list[float] | None:
    """把 b 的日期对齐到 a：只在 a 存在的日期上取 b 的值。"""
    mapping = dict(zip(days_a, nav_a))
    aligned = []
    for day in days_b:
        if day not in mapping:
            return None
        aligned.append(mapping[day])
    return aligned
