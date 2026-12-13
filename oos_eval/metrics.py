"""指标计算。纯函数，输入净值序列，输出可写进报告的数字。

A 股年均交易日约 242 天，年化统一用 242，不用 252——用 252 会把年化
收益系统性高估约 4%。
"""

from __future__ import annotations

import math

TRADING_DAYS_PER_YEAR = 242


def daily_returns(nav: list[float]) -> list[float]:
    returns: list[float] = []
    for previous, current in zip(nav, nav[1:]):
        if previous > 0:
            returns.append(current / previous - 1.0)
    return returns


def total_return(nav: list[float], initial: float) -> float:
    if not nav or initial <= 0:
        return 0.0
    return nav[-1] / initial - 1.0


def annualized_return(nav: list[float], initial: float) -> float:
    """按交易日数量折算年化，少于 20 个交易日不年化，直接返回区间收益。"""
    if not nav or initial <= 0 or len(nav) < 20:
        return total_return(nav, initial)
    years = len(nav) / TRADING_DAYS_PER_YEAR
    growth = nav[-1] / initial
    if growth <= 0:
        return -1.0
    return growth ** (1.0 / years) - 1.0


def max_drawdown(nav: list[float], days: list[int] | None = None) -> tuple[float, int | None, int | None]:
    """返回 (最大回撤, 峰值日, 谷值日)。回撤为负数。"""
    peak = float("-inf")
    peak_day = None
    worst = 0.0
    worst_peak = None
    worst_trough = None
    for index, value in enumerate(nav):
        day = days[index] if days and index < len(days) else None
        if value > peak:
            peak = value
            peak_day = day
        drawdown = value / peak - 1.0 if peak > 0 else 0.0
        if drawdown < worst:
            worst = drawdown
            worst_peak = peak_day
            worst_trough = day
    return worst, worst_peak, worst_trough


def volatility(returns: list[float]) -> float:
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    variance = sum((value - mean) ** 2 for value in returns) / (len(returns) - 1)
    return math.sqrt(variance) * math.sqrt(TRADING_DAYS_PER_YEAR)


def sharpe(returns: list[float], risk_free: float = 0.0) -> float:
    if len(returns) < 2:
        return 0.0
    daily_rf = risk_free / TRADING_DAYS_PER_YEAR
    excess = [value - daily_rf for value in returns]
    mean = sum(excess) / len(excess)
    variance = sum((value - mean) ** 2 for value in excess) / (len(excess) - 1)
    std = math.sqrt(variance)
    if std <= 0:
        return 0.0
    return mean / std * math.sqrt(TRADING_DAYS_PER_YEAR)


def yearly_returns(nav: list[float], days: list[int]) -> dict[int, float]:
    """按自然年切分，返回 {年份: 该年收益}。首年从初始净值开始。"""
    result: dict[int, float] = {}
    if not nav:
        return result
    start_value = nav[0]
    current_year = days[0] // 10000 if days else 0
    year_start = start_value
    for index in range(1, len(nav)):
        year = days[index] // 10000 if index < len(days) else current_year
        if year != current_year:
            if year_start > 0:
                result[current_year] = nav[index - 1] / year_start - 1.0
            current_year = year
            year_start = nav[index - 1]
    if year_start > 0 and nav:
        result[current_year] = nav[-1] / year_start - 1.0
    return result


def monthly_returns(nav: list[float], days: list[int]) -> list[tuple[int, float]]:
    """按自然月切分，返回 [(YYYYMM, 收益)]。"""
    result: list[tuple[int, float]] = []
    if not nav:
        return result
    current = days[0] // 100
    start_value = nav[0]
    for index in range(1, len(nav)):
        month = days[index] // 100
        if month != current:
            if start_value > 0:
                result.append((current, nav[index - 1] / start_value - 1.0))
            current = month
            start_value = nav[index - 1]
    if start_value > 0 and nav:
        result.append((current, nav[-1] / start_value - 1.0))
    return result


def round_trips(trades) -> list[dict]:
    """把买入/卖出按代码配对成完整交易，用于算胜率和盈亏比。

    本引擎对同一只股票在持有期内不会加仓，因此"每只股票同一时刻最多
    一笔买入"，可以用简单的栈配对，不需要 FIFO 队列。
    """
    open_books: dict[str, list] = {}
    trips: list[dict] = []
    for trade in trades:
        if trade.side == "buy":
            open_books.setdefault(trade.code, []).append(trade)
        elif trade.side == "sell":
            stack = open_books.get(trade.code)
            if not stack:
                continue
            entry = stack.pop(0)
            cost = entry.gross + entry.fee
            proceeds = trade.gross - trade.fee
            trips.append(
                {
                    "code": trade.code,
                    "entry_date": entry.date,
                    "exit_date": trade.date,
                    "pnl": proceeds - cost,
                    "return": (proceeds / cost - 1.0) if cost > 0 else 0.0,
                    "reason": trade.reason,
                    "days": _trading_span(entry.date, trade.date),
                }
            )
    return trips


def _trading_span(start: int, end: int) -> int:
    """粗算持有自然日数（报告展示用）。"""
    from datetime import date

    def parse(value: int) -> date:
        return date(value // 10000, value // 100 % 100, value % 100)

    try:
        return (parse(end) - parse(start)).days
    except ValueError:
        return 0


def turnover_stats(monthly: list[dict]) -> dict:
    """换手统计：月均单边换手、年化换手。"""
    values = [record.get("turnover", 0.0) for record in monthly]
    if not values:
        return {"月均换手": 0.0, "年化换手": 0.0, "月数": 0}
    average = sum(values) / len(values)
    return {
        "月均换手": round(average, 4),
        "年化换手": round(average * 12, 4),
        "月数": len(values),
    }


def excess_t_stat(excess_series: list[float]) -> float:
    """月度超额收益的 t 值。样本不到 6 个月不给结论，返回 0。"""
    if len(excess_series) < 6:
        return 0.0
    mean = sum(excess_series) / len(excess_series)
    variance = sum((value - mean) ** 2 for value in excess_series) / (len(excess_series) - 1)
    std = math.sqrt(variance)
    if std <= 0:
        return 0.0
    return mean / (std / math.sqrt(len(excess_series)))


def summarize(
    nav: list[float],
    days: list[int],
    initial: float,
    trades=None,
    monthly=None,
) -> dict:
    """一次算完全部核心指标。"""
    returns = daily_returns(nav)
    drawdown, peak_day, trough_day = max_drawdown(nav, days)
    annual = annualized_return(nav, initial)
    stats = {
        "区间": f"{days[0]}~{days[-1]}" if days else "",
        "交易日数": len(nav),
        "期末净值": round(nav[-1] / initial, 4) if nav and initial else 0.0,
        "总收益": round(total_return(nav, initial), 4),
        "年化收益": round(annual, 4),
        "年化波动": round(volatility(returns), 4),
        "Sharpe": round(sharpe(returns), 3),
        "最大回撤": round(drawdown, 4),
        "回撤峰值日": peak_day,
        "回撤谷值日": trough_day,
        "Calmar": round(annual / abs(drawdown), 3) if drawdown < 0 else 0.0,
        "正收益日占比": round(sum(1 for value in returns if value > 0) / len(returns), 4) if returns else 0.0,
    }
    if trades:
        trips = round_trips(trades)
        if trips:
            wins = [trip for trip in trips if trip["pnl"] > 0]
            losses = [trip for trip in trips if trip["pnl"] <= 0]
            average_win = sum(trip["pnl"] for trip in wins) / len(wins) if wins else 0.0
            average_loss = sum(trip["pnl"] for trip in losses) / len(losses) if losses else 0.0
            stats.update(
                {
                    "完整交易笔数": len(trips),
                    "胜率": round(len(wins) / len(trips), 4),
                    "平均盈利": round(average_win, 2),
                    "平均亏损": round(average_loss, 2),
                    "盈亏比": round(abs(average_win / average_loss), 3) if average_loss < 0 else 0.0,
                    "平均持有天数": round(sum(trip["days"] for trip in trips) / len(trips), 1),
                }
            )
    if monthly:
        stats.update(turnover_stats(monthly))
    return stats


def compare_with_benchmark(strategy: dict, benchmark: dict, strategy_nav: list[float],
                           benchmark_nav: list[float], days: list[int]) -> dict:
    """策略与基准的逐年、整体对比。两条净值序列必须同日期。"""
    result = {
        "总超额": round(strategy["总收益"] - benchmark["总收益"], 4),
        "年化超额": round(strategy["年化收益"] - benchmark["年化收益"], 4),
        "最大回撤差": round(strategy["最大回撤"] - benchmark["最大回撤"], 4),
    }
    strategy_yearly = yearly_returns(strategy_nav, days)
    benchmark_yearly = yearly_returns(benchmark_nav, days)
    rows = []
    for year in sorted(set(strategy_yearly) & set(benchmark_yearly)):
        rows.append(
            {
                "年份": year,
                "策略": round(strategy_yearly[year], 4),
                "基准": round(benchmark_yearly[year], 4),
                "超额": round(strategy_yearly[year] - benchmark_yearly[year], 4),
            }
        )
    result["逐年"] = rows

    # 月度超额 t 值：判断超额是稳定还是靠某一个月
    strategy_monthly = dict(monthly_returns(strategy_nav, days))
    benchmark_monthly = dict(monthly_returns(benchmark_nav, days))
    shared = sorted(set(strategy_monthly) & set(benchmark_monthly))
    excess = [strategy_monthly[key] - benchmark_monthly[key] for key in shared]
    result["月度超额t值"] = round(excess_t_stat(excess), 2)
    result["月度样本数"] = len(excess)
    result["月度胜率"] = round(sum(1 for value in excess if value > 0) / len(excess), 4) if excess else 0.0
    return result
