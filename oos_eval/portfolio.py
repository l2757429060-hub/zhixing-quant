"""月度换仓组合引擎。

口径（改任何一条都要同步改 ``docs/样本外评测.md``）：

1. 信号日 = 每月最后一个交易日收盘后。因子只使用当日及更早的数据。
2. 执行日 = 信号日的下一个交易日。**一律按开盘价成交**，不允许用信号日
   收盘价成交——那是回测里最常见的未来函数。
3. 买入按 100 股整手向下取整；现金不足则减少手数，仍不足则放弃该票。
4. 成本：佣金双边 0.03%（单笔最低 5 元）、印花税卖出 0.05%、滑点单边 0.2%。
5. 当日停牌（无记录或成交量为 0）不成交；开盘价触及涨停不买、触及跌停不卖。
6. 交集中的老持仓继续持有，不为了"回到等权"额外买卖，避免虚增换手与成本。
7. 退市：在最后一条行情之后的第一个交易日，按最后收盘价强制清算。
   真实退市整理期往往还有 50%+ 的跌幅，这里的处理偏乐观，报告会标注。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .bars import StockBars
from .universe import (
    FilterStats,
    StockMeta,
    UniverseConfig,
    eligible_codes,
    limit_ratio,
)

Selector = Callable[[StockBars, str, int], float | None]


@dataclass(slots=True)
class CostModel:
    """交易成本。``enabled=False`` 时退化为零成本，用于观察成本吃掉多少收益。"""

    commission: float = 0.0003
    stamp_tax: float = 0.0005
    slippage: float = 0.002
    min_commission: float = 5.0
    enabled: bool = True

    def buy_fee(self, gross: float) -> float:
        if not self.enabled:
            return 0.0
        return max(gross * self.commission, self.min_commission)

    def sell_fee(self, gross: float) -> float:
        if not self.enabled:
            return 0.0
        return max(gross * self.commission, self.min_commission) + gross * self.stamp_tax

    def buy_price(self, open_price: float) -> float:
        return open_price * (1.0 + (self.slippage if self.enabled else 0.0))

    def sell_price(self, open_price: float) -> float:
        return open_price * (1.0 - (self.slippage if self.enabled else 0.0))

    def describe(self) -> dict:
        return {
            "佣金(双边)": self.commission,
            "最低佣金": self.min_commission,
            "印花税(卖出)": self.stamp_tax,
            "滑点(单边)": self.slippage,
            "启用成本": self.enabled,
        }


@dataclass(slots=True)
class Position:
    code: str
    shares: int
    entry_date: int
    entry_price: float
    cost: float


@dataclass(slots=True)
class Trade:
    date: int
    code: str
    side: str          # buy / sell
    shares: int
    price: float
    gross: float
    fee: float
    reason: str


@dataclass
class BacktestResult:
    label: str
    days: list[int] = field(default_factory=list)
    nav: list[float] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    monthly: list[dict] = field(default_factory=list)
    holdings: dict[int, list[str]] = field(default_factory=dict)
    blocked: dict[str, int] = field(default_factory=dict)
    initial_cash: float = 1_000_000.0
    final_positions: list[dict] = field(default_factory=list)
    config: dict = field(default_factory=dict)

    @property
    def final_nav(self) -> float:
        return self.nav[-1] if self.nav else self.initial_cash


class MonthlyPortfolioBacktest:
    """等权、月度换仓、次日开盘成交的组合回测。"""

    def __init__(
        self,
        market: dict[str, StockBars],
        meta: dict[str, StockMeta],
        *,
        selector: Selector,
        top_n: int = 20,
        universe_config: UniverseConfig | None = None,
        cost: CostModel | None = None,
        initial_cash: float = 1_000_000.0,
        label: str = "strategy",
    ) -> None:
        self.market = market
        self.meta = meta
        self.selector = selector
        self.top_n = max(1, int(top_n))
        self.universe = universe_config or UniverseConfig()
        self.cost = cost or CostModel()
        self.initial_cash = float(initial_cash)
        self.label = label

        self.cash = self.initial_cash
        self.positions: dict[str, Position] = {}
        self._trades: list[Trade] = []
        self._monthly: list[dict] = []
        self._holdings: dict[int, list[str]] = {}
        self._blocked: dict[str, int] = {}
        self._filter_stats = FilterStats()
        self._delisted_cleared: set[str] = set()

    # ---- 工具 -----------------------------------------------------------
    def _block(self, reason: str) -> None:
        self._blocked[reason] = self._blocked.get(reason, 0) + 1

    def _equity(self, date_int: int, price_field: str = "close") -> float:
        """按指定价格口径估算总资产。停牌股用最近一次有效价。"""
        total = self.cash
        for position in self.positions.values():
            bars = self.market[position.code]
            if price_field == "open":
                idx = bars.d2i.get(date_int)
                price = bars.open[idx] if idx is not None and bars.open[idx] > 0 else bars.close_at(date_int)
            else:
                price = bars.close_at(date_int)
            total += position.shares * price
        return total

    # ---- 成交 -----------------------------------------------------------
    def _sell(self, code: str, date_int: int, reason: str) -> float:
        """按执行日开盘卖出全部持仓，返回成交金额（含费用前）。"""
        position = self.positions.get(code)
        if position is None:
            return 0.0
        bars = self.market[code]
        idx = bars.d2i.get(date_int)
        if idx is None or bars.volume[idx] <= 0:
            self._block("sell_suspended")
            return 0.0
        open_price = bars.open[idx]
        prev = bars.prev_close(date_int)
        limit = limit_ratio(code)
        if prev > 0 and open_price <= prev * (1.0 - limit + 0.002):
            self._block("sell_limit_down")
            return 0.0

        price = self.cost.sell_price(open_price)
        gross = position.shares * price
        fee = self.cost.sell_fee(gross)
        self.cash += gross - fee
        self._trades.append(
            Trade(date_int, code, "sell", position.shares, price, gross, fee, reason)
        )
        del self.positions[code]
        return gross

    def _buy(self, code: str, date_int: int, budget: float, reason: str) -> float:
        """按执行日开盘买入，返回成交金额（含费用前）。"""
        if budget <= 0:
            return 0.0
        bars = self.market[code]
        idx = bars.d2i.get(date_int)
        if idx is None or bars.volume[idx] <= 0:
            self._block("buy_suspended")
            return 0.0
        open_price = bars.open[idx]
        prev = bars.prev_close(date_int)
        limit = limit_ratio(code)
        if prev > 0 and open_price >= prev * (1.0 + limit - 0.002):
            self._block("buy_limit_up")
            return 0.0

        price = self.cost.buy_price(open_price)
        if price <= 0:
            return 0.0
        # 预算与现金双重约束，按整手向下取整。关闭成本时不能在现金上限里
        # 预留佣金，否则零成本回测会凭空少买一手。
        fee_rate = self.cost.commission if self.cost.enabled else 0.0
        by_budget = int(budget // (price * 100)) * 100
        by_cash = int(self.cash // (price * 100 * (1.0 + fee_rate))) * 100
        shares = min(by_budget, by_cash)
        while shares > 0:
            gross = shares * price
            fee = self.cost.buy_fee(gross)
            if gross + fee <= self.cash + 1e-9:
                break
            shares -= 100
        if shares <= 0:
            self._block("buy_no_cash")
            return 0.0

        gross = shares * price
        fee = self.cost.buy_fee(gross)
        self.cash -= gross + fee
        self.positions[code] = Position(code, shares, date_int, price, gross + fee)
        self._trades.append(Trade(date_int, code, "buy", shares, price, gross, fee, reason))
        return gross

    # ---- 换仓 -----------------------------------------------------------
    def _pick_targets(self, signal_date: int) -> list[str]:
        candidates = eligible_codes(
            self.market, self.meta, signal_date, self.universe, self._filter_stats
        )
        scored: list[tuple[float, str]] = []
        for code in candidates:
            value = self.selector(self.market[code], code, signal_date)
            if value is None:
                continue
            if value != value:  # NaN 保护
                continue
            scored.append((float(value), code))
        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [code for _, code in scored[: self.top_n]]

    def _rebalance(self, signal_date: int, exec_date: int) -> dict:
        equity = self._equity(exec_date, price_field="open")
        targets = self._pick_targets(signal_date)
        target_set = set(targets)

        buy_gross = 0.0
        sell_gross = 0.0

        # 先卖后买：卖出释放现金，顺序反过来会导致"有钱却买不进"
        for code in list(self.positions):
            if code in target_set:
                continue
            sell_gross += self._sell(code, exec_date, "rebalance")

        if targets:
            budget = equity / len(targets)
            for code in targets:
                if code in self.positions:
                    continue
                buy_gross += self._buy(code, exec_date, budget, "rebalance")

        turnover = (buy_gross + sell_gross) / 2.0 / equity if equity > 0 else 0.0
        record = {
            "signal_date": signal_date,
            "exec_date": exec_date,
            "equity_before": round(equity, 2),
            "targets": len(targets),
            "holdings": len(self.positions),
            "buy_gross": round(buy_gross, 2),
            "sell_gross": round(sell_gross, 2),
            "turnover": round(turnover, 4),
            "cash": round(self.cash, 2),
        }
        self._holdings[exec_date] = sorted(self.positions)
        return record

    def _liquidate_delisted(self, date_int: int) -> None:
        """持仓股在最后一条行情之后强制清算。"""
        for code in list(self.positions):
            bars = self.market[code]
            if bars.last_date < date_int and code not in self._delisted_cleared:
                position = self.positions[code]
                price = bars.close[-1]
                gross = position.shares * price
                fee = self.cost.sell_fee(gross)
                self.cash += gross - fee
                self._trades.append(
                    Trade(date_int, code, "sell", position.shares, price, gross, fee, "delisted")
                )
                del self.positions[code]
                self._delisted_cleared.add(code)
                self._block("forced_delist")

    # ---- 主循环 ---------------------------------------------------------
    def run(self, days: list[int], start: int, end: int) -> BacktestResult:
        """``days`` 为全市场交易日升序；``start``/``end`` 为净值统计区间。"""
        index = {day: i for i, day in enumerate(days)}
        signal_days = [day for day in days if start <= day <= end and _is_month_end(days, index[day])]
        exec_map: dict[int, int] = {}
        for signal_date in signal_days:
            pos = index[signal_date] + 1
            if pos < len(days):
                exec_map[days[pos]] = signal_date

        nav_days: list[int] = []
        nav_values: list[float] = []

        for day in days:
            if day < start or day > end:
                continue
            if day in exec_map:
                self._monthly.append(self._rebalance(exec_map[day], day))
            self._liquidate_delisted(day)
            nav_days.append(day)
            nav_values.append(self._equity(day, price_field="close"))

        # 最后一个月若没有下一个交易日可执行，保持空仓结算，不做造假成交
        final_positions = [
            {
                "code": code,
                "shares": position.shares,
                "close": round(self.market[code].close_at(end), 2),
                "value": round(position.shares * self.market[code].close_at(end), 2),
            }
            for code, position in self.positions.items()
        ]

        return BacktestResult(
            label=self.label,
            days=nav_days,
            nav=nav_values,
            trades=self._trades,
            monthly=self._monthly,
            holdings=self._holdings,
            blocked=dict(self._blocked),
            initial_cash=self.initial_cash,
            final_positions=final_positions,
            config={
                "top_n": self.top_n,
                "universe": self.universe.describe(),
                "cost": self.cost.describe(),
            },
        )


def _is_month_end(days: list[int], index: int) -> bool:
    """该交易日之后的下一个交易日是否已进入新的自然月。"""
    if index + 1 >= len(days):
        return True
    return days[index] // 100 != days[index + 1] // 100
