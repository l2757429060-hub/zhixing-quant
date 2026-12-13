"""
模拟券商 — 信号→买入→持仓跟踪→策略离场。

策略离场规则（与回测引擎一致）：
  - 通用: 止盈+15% / 止损-5% / 持仓20自然日到期
  - B2: 次日开盘清仓（除非B1共振）
  - 低波红利: 周线J>80 / DIF<0 / MA破位
  - 涨跌停保护: 涨停买不到 / 跌停卖不掉
"""
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from .account import SimAccount
from core.execution import ExecutionPolicy
from utils.technical import get_lot_size
from utils.trading_calendar import is_trading_day, trading_days_between

logger = logging.getLogger(__name__)


class SimBroker:
    """模拟券商 — 执行交易指令。"""

    def __init__(self, account: SimAccount,
                 max_positions: int = 10,
                 position_size_pct: float = 0.1,
                 take_profit: float = 0.15,
                 stop_loss: float = -0.05,
                 hold_days: int = 20, slippage: float = 0.002, strategies=None,
                 max_drawdown_limit: float = .15, daily_loss_limit: float = .03,
                 sizing_base: str = "nav", execution=None):
        if sizing_base not in ("cash", "nav"):
            raise ValueError(f"sizing_base 只支持 cash/nav，收到 {sizing_base!r}")
        self.account = account
        self.sizing_base = sizing_base
        # 与 backtest/engine.py 保持同一口径：nav=按当日开盘价估值的总资产定仓；
        # cash=按剩余现金定仓（旧口径，连续开仓几何缩水，仅保留作对照）。
        self.sizing_valuation_mark = 'open' if sizing_base == 'nav' else 'cash'
        self.max_positions = max_positions
        self.position_size_pct = position_size_pct
        self.take_profit = take_profit
        self.stop_loss = stop_loss
        self.hold_days = hold_days
        self.slippage = slippage
        self.strategies = strategies
        self.max_drawdown_limit = max_drawdown_limit
        self.daily_loss_limit = daily_loss_limit
        self.execution = execution or ExecutionPolicy()
        self.b1_resonance_enabled = True  # 仅使用上一完成日线的B1确认

    def execute_signals(self, consensus: list, date_str: str = None) -> int:
        """从协同评分结果中执行买入。

        Args:
            consensus: ScoreStage输出的协同评分列表
            date_str: 信号日期

        Returns: 已排入下一交易日开盘执行的委托数量
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        self.account._assert_ready()
        if self.account.risk_frozen:
            return 0
        slots = self.max_positions - len(self.account.positions) - len(self.account.pending_orders)
        if slots <= 0:
            return 0

        queued = 0
        pending_codes = {item.get('code') for item in self.account.pending_orders}
        for item in consensus:
            if queued >= slots:
                break
            code = item.get('code', '')
            name = item.get('name', '')
            if not code or code in self.account.positions or code in pending_codes:
                continue
            # AI否决的不买
            if item.get('ai_veto'):
                continue
            # 得分<50的不买
            if item.get('composite_score', 0) < 50:
                continue

            strategy = item.get('strategies', ['unknown'])[0] if item.get('strategies') else 'unknown'
            category = item.get('strongest_signal', '')
            self.account.pending_orders.append({
                'code': code,
                'name': name,
                'signal_date': date_str,
                'strategy': strategy,
                'category': category,
                'reasons': item.get('reasons', []),
                'composite_score': item.get('composite_score', 0),
            })
            pending_codes.add(code)
            queued += 1

        if queued:
            logger.info(f"模拟盘排单: {queued}只，下一交易日开盘执行")
        return queued

    def _execute_pending_orders(self, data_context, date_str: str) -> int:
        """只尝试信号后的下一市场交易日；错过执行日撤单，不回填过去。"""
        self.account._assert_ready()
        if self.account.risk_frozen:
            self.account.pending_orders.clear()
            return 0
        today = pd.Timestamp(date_str)
        price_cache: dict = {}   # 当日开盘价只取一次，同一批订单共用
        executed = 0
        remaining = []
        for order in self.account.pending_orders:
            signal_date = pd.Timestamp(order['signal_date'])
            if signal_date >= today:
                remaining.append(order)
                continue
            if trading_days_between(signal_date, today) != 1:
                logger.warning("模拟盘撤销过期委托 %s", order['code'])
                continue
            code = order['code']
            current, previous = self.execution.market_rows(data_context.get_stock_data(code), today)
            if not self.execution.can_fill(code, current, previous, 'buy'):
                continue
            if len(self.account.positions) >= self.max_positions or code in self.account.positions:
                continue
            price = float(current['open']) * (1 + self.execution.slippage_rate(previous, self.slippage))
            lot = get_lot_size(code)
            budget = (self._open_nav(data_context, today, price_cache)
                      if self.sizing_base == "nav" else self.account.cash) * self.position_size_pct
            shares = int(budget / price / lot) * lot
            while shares >= lot and price * shares + self.account._commission(price * shares) > self.account.cash:
                shares -= lot
            if shares < lot:
                continue
            if self.account.open_position(
                code, order.get('name', code), date_str, price, shares,
                order.get('strategy', ''), order.get('category', ''), order.get('reasons', [])
            ):
                executed += 1
        self.account.pending_orders = remaining
        return executed

    def _open_nav(self, data_context, today, price_cache=None) -> float:
        """按当日开盘价估值总资产（与 backtest/engine.py 的 mark='open' 同一口径）。

        为什么不能直接用 account.total_value：它用的是上次结算的收盘市值，
        等于拿收盘价决定开盘买入的仓位（未来函数）。停牌或缺当日行情时沿用
        上次市值，避免停牌股被估成 0 而把仓位放大。
        """
        cache = price_cache if price_cache is not None else {}
        value = float(self.account.cash)
        for code, pos in self.account.positions.items():
            shares = int(pos.get('shares', 0) or 0)
            if shares <= 0:
                continue
            price = cache.get(code)
            if price is None:
                price = 0.0
                try:
                    current, _ = self.execution.market_rows(
                        data_context.get_stock_data(code), today)
                    if current is not None and float(current['open']) > 0:
                        price = float(current['open'])
                except (KeyError, TypeError, ValueError, IndexError):
                    price = 0.0
                cache[code] = price
            if price <= 0:
                value += float(pos.get('market_value', 0) or 0)
            else:
                value += shares * price
        return value

    def _b1_confirmed(self, code, df, previous_date):
        if not self.b1_resonance_enabled:
            return False
        if self.strategies is None:
            from core.engines import create_strategy
            self.strategies = [create_strategy('BowlReboundStrategy')]
        history = df.copy()
        history['date'] = pd.to_datetime(history['date'])
        history = history[history['date'] <= pd.Timestamp(previous_date)].sort_values('date', ascending=False)
        if len(history) < 60:
            return False
        for strategy in self.strategies:
            if strategy and ('BowlRebound' in self.execution.strategy_key(strategy) or 'B1' in self.execution.strategy_key(strategy)):
                if strategy.select_stocks(history.reset_index(drop=True), code):
                    return True
        return False

    def check_exits(self, data_context, date_str: str = None) -> int:
        """只统计真正成交的全平；受限卖单保留在持仓内等待下次开盘。"""
        self.account._assert_ready()
        date_str = date_str or datetime.now().strftime('%Y-%m-%d')
        exited = 0
        for code, pos in list(self.account.positions.items()):
            if not self.execution.sell_date_allowed(pos['entry_date'], date_str):
                continue
            df = data_context.get_stock_data(code)
            current, previous = self.execution.market_rows(df, date_str)
            if not current or not previous:
                continue
            b1 = (pos.get('strategy') in ('SingleNeedleStrategy', 'BrickChartStrategy')
                  and self._b1_confirmed(code, df, previous['date']))
            reason, half = self.execution.exit_decision(
                pos.get('strategy', ''), pos['entry_price'], previous, current.get('open', 0),
                (pd.Timestamp(date_str) - pd.Timestamp(pos['entry_date'])).days,
                self.hold_days, self.take_profit, self.stop_loss, True, b1)
            reason = pos.get('pending_exit') or reason
            if reason:
                pos['pending_exit'] = reason
            if not self.execution.can_fill(code, current, previous, 'sell', pos['entry_date'], date_str):
                continue
            price = float(current['open']) * (1 - self.execution.slippage_rate(previous, self.slippage))
            if reason:
                exited += int(self.account.close_position(code, date_str, price, reason))
            elif half and pos['shares'] > pos.get('initial_shares', pos['shares']) // 2:
                shares = (pos['shares'] // 2 // 100) * 100
                if shares:
                    self.account.reduce_position(code, date_str, price, shares, 'dynamic_half_fly')
        return exited

    def update_market_prices(self, data_context, date_str=None):
        """截至结算日估值，不读取未来行，停牌沿用最后已知价格。"""
        date_str = date_str or datetime.now().strftime('%Y-%m-%d')
        prices = {}
        for code in self.account.positions:
            df = data_context.get_stock_data(code)
            if df is None or df.empty:
                continue
            frame = df.copy()
            frame['date'] = pd.to_datetime(frame['date'])
            frame = frame[frame['date'] <= pd.Timestamp(date_str)].sort_values('date')
            if not frame.empty:
                prices[code] = float(frame.iloc[-1]['close'])
        self.account.update_market_values(prices)

    def daily_settle(self, data_context, date_str: str = None):
        """同一日期可重复调用但不能重复成交；禁止回填已结算历史。"""
        self.account._assert_ready()
        date_str = date_str or datetime.now().strftime('%Y-%m-%d')
        if not is_trading_day(date_str):
            return
        last = self.account.last_settled_date
        if last and pd.Timestamp(date_str) < pd.Timestamp(last):
            raise ValueError('不能回填已结算历史')
        if last == date_str:
            self.account.save()
            return
        previous_nav = self.account.daily_nav[-1]['nav'] if self.account.daily_nav else self.account.initial_cash
        peak = max([self.account.initial_cash] + [row['nav'] for row in self.account.daily_nav])
        self.check_exits(data_context, date_str)
        self._execute_pending_orders(data_context, date_str)
        self.update_market_prices(data_context, date_str)
        nav = self.account.total_value
        drawdown = nav < peak * (1 - self.max_drawdown_limit)
        daily_loss = nav < previous_nav * (1 - self.daily_loss_limit)
        if drawdown or daily_loss:
            self.account.risk_frozen = True
            self.account.pending_orders.clear()
            for pos in self.account.positions.values():
                pos['pending_exit'] = pos.get('pending_exit') or (
                    'risk_drawdown' if drawdown else 'risk_daily_loss')
        self.account.record_nav(date_str)
        self.account.last_settled_date = date_str
        self.account.save()
