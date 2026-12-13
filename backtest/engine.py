"""
回测引擎 — 事件驱动，逐日模拟

参考 miki 的 Schedule 事件循环模式：
  - 按交易日迭代
  - before_trading → onBar → after_trading
  - 收盘信号排单、后续开盘成交；受限卖单递延，期末未平仓按市值报告

性能优化：指标预计算一次，各交易日只做索引查询。
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import sys
import time
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.technical import get_board_from_code, is_at_limit_up, is_at_limit_down, calculate_atr, get_lot_size

from utils.execution_policy import (
    can_fill, market_rows, exit_decision, slippage_rate, stamp_tax_rate,
    commission as trade_commission, positive, sell_date_allowed,
    strategy_key, invalid_session_dates,
)

logger = logging.getLogger(__name__)


class Position:
    """单笔持仓"""
    def __init__(self, code, name, entry_date, entry_price, shares,
                 strategy_name, signal_reasons, entry_cost=None):
        self.code = code
        self.name = name
        self.entry_date = entry_date
        self.entry_price = entry_price
        self.shares = shares
        self.remaining_shares = shares  # 动态离场后剩余
        self.strategy = strategy_name
        self.signal_reasons = signal_reasons
        self.exit_date = None
        self.exit_price = None
        self.exit_reason = None
        self.pnl_pct = 0.0
        self.pnl_amount = 0.0
        self.partial_exits = []  # [{date, price, shares, pnl_pct}]
        # 包含买入佣金的实际成本，用于在部分平仓后计算整笔交易盈亏。
        self.entry_cost = entry_cost if entry_cost is not None else entry_price * shares

    def close(self, date, price, reason, net_proceeds):
        """结清剩余仓位，并汇总所有部分平仓的真实净回款。"""
        self.exit_date = date
        self.exit_price = price
        self.exit_reason = reason
        total_proceeds = net_proceeds + sum(
            item['net_proceeds'] for item in self.partial_exits
        )
        self.pnl_amount = total_proceeds - self.entry_cost
        self.pnl_pct = self.pnl_amount / self.entry_cost if self.entry_cost else 0.0
        self.remaining_shares = 0


from utils.research_journal import journaled_run


class BacktestEngine:
    """事件驱动回测引擎"""

    def __init__(self, initial_cash=1_000_000, commission=0.0003,
                 stamp_tax=None, hold_days=10, take_profit=0.15,
                 stop_loss=-0.04, max_positions=10, position_size=0.1,  # 离场参数 2026-09-05 三窗口 walk-forward 重调优 (reports/b1_tune2_20260905.json)
                 slippage=0.002, max_industry_pct=0.30,
                 industry_classifier=None, use_atr_sizing=False,
                 atr_volatility_cap=0.03, market_caps: dict = None,
                 dynamic_exit_enabled=False,
                 sizing_base: str = "nav", fuse_mode: str = "permanent",
                 fuse_cooldown_days: int = 0):
        self.initial_cash = initial_cash
        self.commission = commission
        self.stamp_tax = stamp_tax
        self.hold_days = hold_days
        self.take_profit = take_profit
        self.stop_loss = stop_loss
        self.max_positions = max_positions
        self.position_size = position_size
        self.slippage = slippage
        self.max_industry_pct = max_industry_pct
        self.industry_classifier = industry_classifier
        self.use_atr_sizing = use_atr_sizing
        self.atr_volatility_cap = atr_volatility_cap
        self.market_caps = market_caps or {}
        self.dynamic_exit_enabled = dynamic_exit_enabled
        self.b1_resonance_enabled = True  # B1确认砖型图/B2信号→转B1持仓
        self.strategy_tilt = {}  # {strategy_name: position_size_multiplier}

        # ── 风控参数 ──
        self.max_drawdown_limit = 0.15     # 总账户回撤熔断: 净值<峰值×0.85 → 清仓
        self.daily_loss_limit = 0.03       # 单日最大亏损: 当日浮亏>总资金×3% → 尾盘强平
        self.volatility_position_cap = 0.03  # ATR/价格>3% → 仓位减半
        self.risk_frozen = False           # 熔断后冻结交易（本次 run 内不自动恢复）
        self.frozen_at = None              # 首次熔断日期（str，未熔断为 None）
        self.frozen_days = 0               # 熔断后又冻结的交易日数（用来量化截断程度）

        # ── 仓位口径 / 熔断语义（b-020 已定：默认按净值；b-021 实盘侧仍永久冻结）──
        # sizing_base: cash=按剩余现金（旧口径，第 n 仓 10%×0.9^(n-1)，10 仓合计仅 65.13%，属定义缺陷）
        #              nav =按总净值（2026-12-07 用户拍板改为默认；单仓恒为净值 10%，10 仓满仓 100%）
        # 估值时点：nav 口径必须用「决策当天开盘价」估值（_total_nav(mark='open')），
        #           不能用当日收盘价，否则是用收盘价定开盘买入仓位（未来函数）。
        if sizing_base not in ("cash", "nav"):
            raise ValueError(f"sizing_base 只支持 cash/nav，收到 {sizing_base!r}")
        if fuse_mode not in ("permanent", "cooldown", "research"):
            raise ValueError(f"fuse_mode 只支持 permanent/cooldown/research，收到 {fuse_mode!r}")
        self.sizing_base = sizing_base
        self.sizing_valuation_mark = 'open' if sizing_base == 'nav' else 'cash'
        self.fuse_mode = fuse_mode
        self.fuse_cooldown_days = int(fuse_cooldown_days or 0)
        self.cooldown_count = 0            # 冷却复位发生了多少次
        self._peak_from = 0                # 峰值基准从 daily_nav 的哪一条开始算（冷却复位后重置）
        self._frozen_streak = 0            # 连续冻结天数（冷却复位用；frozen_days 仍记总天数）

        # b-021（2026-12-07 用户拍板）：研究侧两个阈值统一置 1.0（显式写入状态与 summary，
        # 避免报告里出现 15%/3% 却在 research 模式下从不熔断的口径误读）；
        # 实盘侧保持原阈值、保持永久冻结；冷却复位只作实验开关，默认关闭（fuse_cooldown_days=0）。
        if self.fuse_mode == "research":
            self.max_drawdown_limit = 1.0
            self.daily_loss_limit = 1.0

        # 参数校验
        if self.position_size * self.max_positions > 1.0:
            logger.warning(f"max total exposure "
                  f"{self.position_size * self.max_positions:.0%} > 100%")

        # 状态
        self.cash = initial_cash
        self.positions: list[Position] = []
        self.closed_trades: list[Position] = []
        self.daily_nav: list[dict] = []
        self.pending_orders = []
        self.data = {}
        self.trading_days = []
        self.nav_trade_dates = []  # 记录每日净值（用于最后的 report）

        # 预计算指标缓存: {code: DataFrame with all indicators}
        self.indicators: dict = {}
        # 信号准备段用：{code: 升序日期 ndarray}（不可 searchsorted 的帧记 None）
        self._ind_dates: dict = {}
        # 日期索引：{date: {code: {col: val}}} — O(1) 逐日取值，大幅降低内存扫描
        self.daily_idx: dict = {}

    # ------------------------------------------------------------------
    # 数据准备 — 双路径：归档优先，CSV兜底
    # ------------------------------------------------------------------
    def load_data(self, csv_manager, stock_codes, start_date, end_date,
                  strategies: list, evaluation_start=None):
        """加载数据。归档路径优先（已有共享指标），CSV兜底（历史回测）。"""
        from utils.shared_indicators import SharedIndicators

        self.data = {}
        self.indicators = {}
        self._ind_dates = {}
        self.daily_idx = {}
        self.evaluation_start = pd.Timestamp(evaluation_start) if evaluation_start is not None else None
        self.trading_days = set()
        self._from_archive = set()  # 记录哪些 code 来自归档
        self._data_rejections = {}

        t0 = time.time()
        has_data_at_start = 0
        has_data_at_end = 0
        si = SharedIndicators(str(self.data_dir) if hasattr(self, 'data_dir') else "data")
        archive_dates = si.list_dates()  # 所有已归档日期
        latest_archive = archive_dates[0] if archive_dates else None

        archive_hit = 0
        csv_fallback = 0

        for code in stock_codes:
            df = None
            source = "csv"

            # 路径1: 尝试从归档加载（如果回测区间在归档覆盖范围内）
            if latest_archive:
                try:
                    df = si.load_daily(code, csv_manager=None, date_str=latest_archive)
                    if df is not None and not df.empty:
                        df = df.copy()
                        df['date'] = pd.to_datetime(df['date']).dt.normalize()
                        df = df.sort_values('date')
                        df = df[(df['date'] >= pd.Timestamp(start_date)) &
                                (df['date'] <= pd.Timestamp(end_date))]
                        if invalid_session_dates(df['date']) or df['date'].duplicated().any():
                            df = None  # 无效归档尝试CSV，不改写用户行情
                            continue_archive = False
                        else:
                            continue_archive = True
                        if continue_archive and len(df) >= 60:
                            source = "archive"
                            self._from_archive.add(code)
                        else:
                            df = None
                except Exception:
                    df = None

            # 路径2: CSV 兜底（历史回测无归档）
            if df is None or df.empty:
                df = csv_manager.read_stock(code)
                if df is None or df.empty or len(df) < 120:
                    continue
                df = df.copy()
                df['date'] = pd.to_datetime(df['date']).dt.normalize()
                df = df.sort_values('date')
                df = df[(df['date'] >= pd.Timestamp(start_date)) &
                        (df['date'] <= pd.Timestamp(end_date))]

            if df.empty or len(df) < 60:
                continue
            invalid_dates = invalid_session_dates(df['date'])
            if invalid_dates or df['date'].duplicated().any():
                self._data_rejections[code] = {
                    'invalid_session_dates': invalid_dates[:5],
                    'invalid_count': len(invalid_dates),
                    'duplicate_dates': int(df['date'].duplicated().sum()),
                }
                logger.warning("回测拒绝异常日期行情 %s: %s", code, self._data_rejections[code])
                continue

            if source == "archive":
                archive_hit += 1
            else:
                csv_fallback += 1

            if df['date'].min() <= pd.Timestamp(start_date) + pd.Timedelta(days=5):
                has_data_at_start += 1
            if df['date'].max() >= pd.Timestamp(end_date) - pd.Timedelta(days=5):
                has_data_at_end += 1
            self.data[code] = df.reset_index(drop=True)
            self.trading_days.update(df['date'].tolist())

        self.trading_days = sorted(self.trading_days)
        self._survivorship = {
            'loaded': len(self.data),
            'at_start': has_data_at_start,
            'at_end': has_data_at_end,
            'attrition_pct': round(
                (has_data_at_start - has_data_at_end) / max(has_data_at_start, 1) * 100, 1
            ) if has_data_at_start > 0 else 0,
        }
        logger.info(f"加载 {len(self.data)} 只 (归档{archive_hit} CSV{csv_fallback}), "
                     f"{len(self.trading_days)} 交易日 ({time.time()-t0:.1f}s)")
        if self._survivorship['attrition_pct'] > 2:
            logger.info(f"  ⚠ 幸存者偏差: {self._survivorship['attrition_pct']}% "
                        f"股票消失({has_data_at_start}→{has_data_at_end})")

    def _build_daily_index(self):
        """只索引本次指标，禁止复用未绑定数据/参数版本的外部索引。"""
        self.daily_idx = {}
        for code, df in self.indicators.items():
            for row in df.to_dict('records'):
                self.daily_idx.setdefault(pd.Timestamp(row['date']), {})[code] = row

    def precompute_indicators(self, strategies: list):
        """预计算指标。归档路径的跳过共享指标（已有），只补策略特有列。
        CSV路径的完整计算共享+特有指标。"""
        t0 = time.time()
        total = len(self.data)
        from utils.shared_indicators import SharedIndicators

        skip_shared = 0

        for i, (code, df) in enumerate(self.data.items()):
            if code in self._from_archive:
                # 归档路径：已有全部共享指标，只需补策略特有列
                df_ind = df.copy()
                skip_shared += 1
            else:
                # CSV 路径：完整计算
                try:
                    # MA/EMA/REF底层约定最新在前，计算后按日期恢复升序。
                    df_ind = SharedIndicators._compute(df.sort_values('date', ascending=False).reset_index(drop=True))
                    df_ind = df_ind.sort_values('date').reset_index(drop=True)
                except Exception:
                    df_ind = df.copy()

            # ── 策略特有指标（两种路径都需补）──
            for strategy in strategies:
                try:
                    # 回测历史不能把今天的实时市值快照带回过去；没有逐日
                    # point-in-time 市值源时，让策略走其历史数据/无数据降级路径。
                    ind = strategy.calculate_indicators(
                        df_ind.sort_values('date', ascending=False).reset_index(drop=True).copy(),
                        realtime_caps=None)
                    # 各策略返回顺序不同，必须按日期对齐，不能按数组位置覆盖。
                    aligned = ind.assign(date=pd.to_datetime(ind['date'])).drop_duplicates('date').set_index('date')
                    raw = {'date', 'open', 'high', 'low', 'close', 'volume', 'amount'}
                    for col in ind.columns:
                        if col not in raw:
                            df_ind[col] = pd.to_datetime(df_ind['date']).map(aligned[col])
                except Exception:
                    continue
            self.indicators[code] = df_ind
            if (i + 1) % 100 == 0:
                logger.info(f"  预计算: [{i+1}/{total}] 归档复用{skip_shared} ({time.time()-t0:.1f}s)")
        self._ind_dates = {}  # 指标帧换了，信号准备段的日期缓存必须失效
        logger.info(f"预计算完成: {total} 只 (归档复用{skip_shared}, {time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def reset_run_state(self):
        """重置单次回测的运行状态（资金/持仓/成交/净值/风控熔断）。

        供复用同一引擎实例做多参数组合回测时调用。历史缺陷：risk_frozen
        一旦在上一轮 run 中被熔断置 True 便永不复位，导致同一引擎后续
        所有 run 静默零交易（组合扫描类工具全量失真）。
        """
        self.cash = self.initial_cash
        self.positions = []
        self.closed_trades = []
        self.daily_nav = []
        self.pending_orders = []
        self.risk_frozen = False
        self.frozen_at = None
        self.frozen_days = 0
        self.nav_trade_dates = []

    @journaled_run
    def run(self, strategies: list):
        """收盘产单→后续开盘成交→收盘估值/风控；末日未平仓按市值报告。"""
        if len(self.trading_days) <= 60:
            logger.warning("交易日不足（需要60日预热及至少1个执行日）")
            return 'insufficient_history'
        # 每轮 run 开始时解除熔断：熔断状态只属于上一轮回测，
        # 若带入本轮会导致复用引擎的组合扫描静默零交易。
        self.risk_frozen = False
        self.frozen_at = None
        self.frozen_days = 0
        self._frozen_streak = 0
        self.cooldown_count = 0
        self._peak_from = 0
        self._frozen_streak = 0
        self.pending_orders = []
        self._build_daily_index()
        trade_days = self.trading_days[60:]
        if getattr(self, 'evaluation_start', None) is not None:
            trade_days = [day for day in trade_days if day >= self.evaluation_start]
        if not trade_days:
            logger.warning("评估区间内没有可执行交易日")
            return 'empty_window'
        self.nav_trade_dates = trade_days
        baseline = self.trading_days[self.trading_days.index(trade_days[0]) - 1]
        self._record_nav(baseline)
        if getattr(self, 'evaluation_start', None) is not None:
            self._on_bar(-1, baseline, strategies)
        for i, today in enumerate(trade_days):
            previous_nav = self.daily_nav[-1]['nav']
            peak = max(row['nav'] for row in self.daily_nav[self._peak_from:])
            if self.risk_frozen:
                self.frozen_days += 1
                self._frozen_streak += 1
                # 冷却复位：冻满 N 日后解冻，并把峰值基准重置到解冻日，
                # 否则旧峰值还在，解冻当天就会立刻再次熔断（等于没复位）。
                if (self.fuse_mode == "cooldown" and self.fuse_cooldown_days > 0
                        and self._frozen_streak >= self.fuse_cooldown_days):
                    self.risk_frozen = False
                    self._frozen_streak = 0
                    self.cooldown_count += 1
                    self._peak_from = len(self.daily_nav)
                    peak = previous_nav
            self._before_trading(today, strategies)
            if not self.risk_frozen:
                self._execute_pending_orders(today)
            nav = self._total_nav(today)
            drawdown_hit = nav < peak * (1 - self.max_drawdown_limit)
            daily_hit = previous_nav > 0 and nav < previous_nav * (1 - self.daily_loss_limit)
            if self.fuse_mode != "research" and (drawdown_hit or daily_hit):
                if not self.risk_frozen:
                    # 只在这一天响一次：之后每天都会命中，重复刷屏没有信息量。
                    self.frozen_at = pd.Timestamp(today).date().isoformat()
                    dd_pct = (1 - nav / peak) * 100 if peak else 0.0
                    day_pct = (1 - nav / previous_nav) * 100 if previous_nav else 0.0
                    logger.warning(
                        "风控熔断 @ %s：回撤 %.1f%%（阈值 %.0f%%）/ 单日 %.1f%%（阈值 %.0f%%）。"
                        "本次 run 内不再开仓，之后只剩平仓——回测读数会被截断；"
                        "研究口径请显式设 max_drawdown_limit=1.0。",
                        self.frozen_at, dd_pct, self.max_drawdown_limit * 100,
                        day_pct, self.daily_loss_limit * 100,
                    )
                # 收盘才知道的损失不能倒填到今日开盘/收盘强平。
                self.risk_frozen = True
                self.pending_orders.clear()
                for pos in self.positions:
                    pos.pending_exit = getattr(pos, 'pending_exit', None) or (
                        'risk_drawdown' if drawdown_hit else 'risk_daily_loss')
            if not self.risk_frozen:
                self._on_bar(i, today, strategies)
            self._record_nav(today)

    def _get_row(self, code: str, date):
        return self.daily_idx.get(pd.Timestamp(date), {}).get(code)

    def _rows(self, code, today):
        if self.daily_idx:
            current = self._get_row(code, today)
            for day in reversed(self.trading_days):
                if day < today:
                    previous = self._get_row(code, day)
                    if previous:
                        return current, previous
            return current, None
        return market_rows(self.data.get(code), today)

    def _get_prev_close(self, code: str, today):
        _, previous = self._rows(code, today)
        return previous.get('close') if previous else None

    def _before_trading(self, today, strategies=None):
        # 可选的目标组合钩子：策略在再平衡日返回目标代码集合，非目标持仓
        # 在开盘卖出。默认不实现该方法的策略完全不受影响。
        target_map = {}
        for strategy in strategies or []:
            provider = getattr(strategy, "target_codes", None)
            if callable(provider):
                targets = provider(today)
                if targets is not None:
                    target_map[strategy_key(strategy)] = targets

        for pos in list(self.positions):
            current, previous = self._rows(pos.code, today)
            if not current or not previous or not sell_date_allowed(pos.entry_date, today):
                continue
            b1 = False
            if self.b1_resonance_enabled and pos.strategy in ('SingleNeedleStrategy', 'BrickChartStrategy'):
                # 只用上一根日线的真实B1信号，不能用当日收盘或简化代理。
                for strategy in strategies or []:
                    if 'BowlRebound' in strategy_key(strategy) or 'B1' in strategy_key(strategy):
                        b1 |= any(sig['code'] == pos.code for sig in self._get_signals(strategy, previous['date']))
            reason, half = exit_decision(
                pos.strategy, pos.entry_price, previous, current.get('open', 0),
                (pd.Timestamp(today) - pd.Timestamp(pos.entry_date)).days,
                self.hold_days, self.take_profit, self.stop_loss,
                self.dynamic_exit_enabled, b1)
            if getattr(pos, 'b1_rule_version', None) == 'reference_v1':
                # B1采用结构离场；固定止盈/持有天数不再冒充参考战法。
                from strategy.b1_reference import reference_exit
                history = self.indicators.get(pos.code, pd.DataFrame())
                history = history[history['date'] < today] if 'date' in history else history
                reason, half = reference_exit(pos, history, current['open'])
            reason = getattr(pos, 'pending_exit', None) or reason
            if not reason:
                targets = target_map.get(pos.strategy)
                if targets is not None and pos.code not in targets:
                    reason = 'factor_rebalance'
            if reason:
                pos.pending_exit = reason
                self._close_position(pos, today, current['open'], reason)
            elif half and pos.remaining_shares > pos.shares // 2:
                shares = (pos.remaining_shares // 2 // 100) * 100
                if shares:
                    self._partial_close(pos, today, current['open'], shares, 'dynamic_half_fly')

    def _partial_close(self, pos, date, price, shares, reason):
        if not positive(price):
            return False
        if shares <= 0 or shares >= pos.remaining_shares:
            raise ValueError(f"部分平仓数量无效: {shares}")
        current, previous = self._rows(pos.code, date)
        if pos not in self.positions or not can_fill(pos.code, current, previous, 'sell', pos.entry_date, date):
            return False
        price *= 1 - self._get_slippage(previous)
        gross = price * shares
        net = gross - trade_commission(gross, self.commission) - gross * stamp_tax_rate(date, self.stamp_tax)
        pos.remaining_shares -= shares
        pos.partial_exits.append({
            'date': date, 'price': price, 'shares': shares, 'reason': reason,
            'pnl_pct': (price / pos.entry_price - 1) * 100, 'net_proceeds': net,
        })
        self.cash += net
        return True

    def _on_bar(self, idx, today, strategies):
        """收盘仅生成委托；不读取任何未来行、不扣现金、不建立未来持仓。"""
        reserved = {p.code for p in self.positions} | {o['code'] for o in self.pending_orders}
        for strategy in strategies:
            for sig in self._get_signals(strategy, today):
                if len(reserved) >= self.max_positions:
                    return
                code = sig['code']
                if code in reserved:
                    continue
                atr = None
                if self.use_atr_sizing:
                    try:
                        df = self.data[code]
                        atr = float(calculate_atr(df[df['date'] <= today], period=14).iloc[-1])
                    except (KeyError, ValueError, IndexError):
                        pass
                self.pending_orders.append({**sig, 'signal_date': today, 'atr': atr})
                reserved.add(code)

    def _execute_pending_orders(self, today):
        remaining = []
        for order in self.pending_orders:
            if pd.Timestamp(order['signal_date']) >= pd.Timestamp(today):
                remaining.append(order)
                continue
            code = order['code']
            current, previous = self._rows(code, today)
            # 开盘单仅在下一市场交易日尝试一次；停牌/涨停撤单，不无限追单。
            if not can_fill(code, current, previous, 'buy'):
                continue
            if order.get('b1_rule_version') == 'reference_v1' and current['open'] < order['entry_floor']:
                continue
            if len(self.positions) >= self.max_positions or any(p.code == code for p in self.positions):
                continue
            if not self._check_industry_limit(code, today, mark='open'):
                continue
            self._open_position(code, order.get('name', code), today,
                current['open'] * (1 + self._get_slippage(previous)),
                order.get('strategy', ''), order.get('reasons', []), order.get('atr'))
            if order.get('b1_rule_version') == 'reference_v1':
                for pos in self.positions:
                    if pos.code == code and pos.entry_date == today:
                        pos.b1_rule_version = 'reference_v1'
                        pos.b1_stop_price = order['b1_stop_price']
        self.pending_orders = remaining

    # ------------------------------------------------------------------
    # 信号生成 — 使用预计算指标，仅做索引查找
    # ------------------------------------------------------------------
    def _indicator_dates(self):
        """每只股票的日期数组缓存（升序才可用 searchsorted 定位）。

        指标帧按 code 建一次、run 内复用；帧被重算（precompute_indicators）时
        缓存已清空。日期非严格升序的帧记 None，该股退回旧的布尔掩码路径，
        保证「排序异常的数据不会切错行」。
        """
        if len(self._ind_dates) != len(self.indicators):
            cache = {}
            for code, df in self.indicators.items():
                if 'date' not in df.columns or len(df) == 0:
                    cache[code] = None
                    continue
                arr = pd.to_datetime(df['date']).values
                ordered = bool(arr.size == 0) or not bool(np.any(arr[1:] < arr[:-1]))
                if ordered and arr.dtype.kind == 'M' and bool(np.isnat(arr).any()):
                    ordered = False
                cache[code] = arr if ordered and arr.ndim == 1 else None
            self._ind_dates = cache
        return self._ind_dates

    @staticmethod
    def _as_datetime64(value):
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        return ts.to_datetime64()

    def _signal_frame(self, code, df_ind, today, date_arrays=None):
        """准备段：截到 today（含），按时间倒序交给策略；不足 60 行返回 None。

        原来每只股票每个交易日都做一次「全历史布尔掩码 + 整段 copy + 反转 +
        reset_index」，成本 O(历史长度)。改为「日期数组 searchsorted 定位 + iloc
        切片」后只做一次二分，单次约 1.8ms → 0.2ms（scripts/bench_signal_prep.py）。
        pandas 3 默认写时复制，切片视图传给策略不会污染指标帧；策略侧只用
        iloc/位置取值（无 .loc 标签索引），所以索引不再是 0..n-1 也不影响结果。
        """
        if date_arrays is None:
            date_arrays = self._indicator_dates()
        dates = date_arrays.get(code)
        if dates is None:
            mask = df_ind['date'] <= today
            if int(mask.sum()) < 60:
                return None
            return df_ind[mask].copy().iloc[::-1].reset_index(drop=True)
        k = int(np.searchsorted(dates, self._as_datetime64(today), side='right'))
        if k < 60:
            return None
        return df_ind.iloc[:k].iloc[::-1]

    def _get_signals(self, strategy, today) -> list:
        """在指定日期运行策略选股（使用预计算指标，极快）"""
        results = []
        strategy_name = strategy_key(strategy)
        date_arrays = self._indicator_dates()

        for code, df_ind in self.indicators.items():
            df_view = self._signal_frame(code, df_ind, today, date_arrays)
            if df_view is None:
                continue

            try:
                signals = strategy.select_stocks(df_view, code)
                if signals:
                    for s in signals:
                        s['code'] = code
                        s['strategy'] = strategy_name
                    results.extend(signals)
            except Exception:
                continue

        return results

    def _check_industry_limit(self, code: str, date=None, mark='close') -> bool:
        """检查买入该股票是否会导致单一行业集中度超限。"""
        if (self.industry_classifier is None
                or self.max_industry_pct >= 1.0):
            return True

        industry = self.industry_classifier.get_industry(code)
        if industry in ("未知", "沪市主板", "深市主板", "创业板",
                        "科创板", "北交所"):
            return True  # 无法确定申万行业 → 不限制

        total_nav = self._total_nav(date, mark=mark)
        if total_nav <= 0:
            return True

        # 计算当前该行业已占用的市值（截至 date，无未来信息）
        industry_value = 0.0
        for pos in self.positions:
            if self.industry_classifier.get_industry(pos.code) == industry:
                df = self.data.get(pos.code)
                if df is not None:
                    row = df[df['date'] <= date] if date is not None else df
                    if not row.empty:
                        last = row.iloc[-1]
                        price_key = 'open' if mark == 'open' and last['date'] == date else 'close'
                        last_price = float(last[price_key])
                        industry_value += pos.remaining_shares * last_price

        # 新买入将增加的市值
        new_position_value = total_nav * self.position_size
        projected = (industry_value + new_position_value) / total_nav

        return projected <= self.max_industry_pct

    # ------------------------------------------------------------------
    # 分层滑点：基于换手率动态计算，替代固定滑点
    # ------------------------------------------------------------------
    def _get_slippage(self, previous_row):
        return slippage_rate(previous_row, self.slippage)

    # ------------------------------------------------------------------
    # 订单执行
    # ------------------------------------------------------------------
    def _open_position(self, code, name, entry_date, entry_price,
                       strategy_name, signal_reasons, atr: float = None):
        # 停牌保护：价格或成交量为0则无法买入
        if (not positive(entry_price) or entry_date is None
                or len(self.positions) >= self.max_positions
                or any(p.code == code for p in self.positions)):
            return

        # 策略仓位倾斜 + 波动率自适应
        position_size = self.position_size * self.strategy_tilt.get(strategy_name, 1.0)
        if atr and atr > 0 and entry_price > 0:
            vol_pct = atr / entry_price
            if vol_pct > self.volatility_position_cap:
                position_size *= self.volatility_position_cap / vol_pct
                position_size = max(position_size, 0.02)

        lot = get_lot_size(code)
        if self.sizing_base == "nav":
            base_value = float(self._total_nav(entry_date, mark='open') or 0.0)
        else:
            base_value = self.cash
        trade_value = base_value * position_size
        shares = int(trade_value / entry_price / lot) * lot
        if shares < lot:
            return

        cost = shares * entry_price + trade_commission(shares * entry_price, self.commission)
        while cost > self.cash and shares >= lot:
            shares -= lot
            cost = shares * entry_price + trade_commission(shares * entry_price, self.commission)
        if shares < lot:
            return

        self.cash -= cost
        self.positions.append(Position(
            code=code, name=name, entry_date=entry_date,
            entry_price=entry_price, shares=shares,
            strategy_name=strategy_name, signal_reasons=signal_reasons,
            entry_cost=cost,
        ))

    def _close_position(self, pos, date, price, reason):
        if pos not in self.positions or not positive(price):
            return False
        current, previous = self._rows(pos.code, date)
        if not can_fill(pos.code, current, previous, 'sell', pos.entry_date, date):
            pos.pending_exit = reason
            return False
        price *= 1 - self._get_slippage(previous)
        gross = pos.remaining_shares * price
        proceeds = gross - trade_commission(gross, self.commission) - gross * stamp_tax_rate(date, self.stamp_tax)
        self.cash += proceeds
        pos.close(date, price, reason, proceeds)
        self.positions.remove(pos)
        self.closed_trades.append(pos)
        return True

    def _force_close_all(self, date):
        """显式盘前清仓请求也必须经过共同可成交性门禁。"""
        for pos in list(self.positions):
            pos.pending_exit = 'force_close'
            current, _ = self._rows(pos.code, date)
            if current:
                self._close_position(pos, date, current['open'], 'force_close')

    # ------------------------------------------------------------------
    # 净值
    # ------------------------------------------------------------------
    def _total_nav(self, date, mark='close'):
        positions_value = 0
        for pos in self.positions:
            df = self.data.get(pos.code)
            if pos.entry_date is not None and date is not None and pos.entry_date > date:
                continue
            if df is None:
                positions_value += pos.remaining_shares * pos.entry_price
                continue
            row = df[df['date'] <= date] if date is not None else df
            if row.empty:
                continue
            last = row.iloc[-1]
            price_key = 'open' if mark == 'open' and last['date'] == date else 'close'
            positions_value += pos.remaining_shares * float(last[price_key])
        return self.cash + positions_value

    def _record_nav(self, date):
        self.daily_nav = [r for r in self.daily_nav if r['date'] != date]
        self.daily_nav.append({
            'date': date, 'nav': self._total_nav(date),
            'cash': self.cash
        })

    def _win_rate(self):
        if not self.closed_trades:
            return 0
        return sum(1 for t in self.closed_trades if t.pnl_pct > 0) / len(self.closed_trades)

    # ------------------------------------------------------------------
    # 报告
    # ------------------------------------------------------------------
    def summary(self) -> dict:
        if not self.daily_nav:
            return {'error': '无净值数据', 'data_rejections': getattr(self, '_data_rejections', {})}

        nav_df = pd.DataFrame(self.daily_nav)
        final_nav = nav_df['nav'].iloc[-1]
        total_return = (final_nav - self.initial_cash) / self.initial_cash
        peak = nav_df['nav'].cummax()
        drawdown = (nav_df['nav'] - peak) / peak
        max_dd = drawdown.min()

        days = (nav_df['date'].iloc[-1] - nav_df['date'].iloc[0]).days
        annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0

        nav_df['daily_return'] = nav_df['nav'].pct_change()
        daily_returns = nav_df['daily_return'].dropna()
        if len(daily_returns) > 1 and daily_returns.std() > 0:
            sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
        else:
            sharpe = 0

        trades = self.closed_trades
        wins = [t for t in trades if t.pnl_pct > 0]
        losses = [t for t in trades if t.pnl_pct <= 0]

        by_strategy = {}
        for t in trades:
            s = t.strategy
            if s not in by_strategy:
                by_strategy[s] = {'trades': 0, 'wins': 0, 'total_pnl': 0.0}
            by_strategy[s]['trades'] += 1
            if t.pnl_pct > 0:
                by_strategy[s]['wins'] += 1
            by_strategy[s]['total_pnl'] += t.pnl_pct

        by_exit = {}
        for t in trades:
            r = t.exit_reason
            if r not in by_exit:
                by_exit[r] = {'count': 0, 'avg_pnl': 0.0}
            by_exit[r]['count'] += 1
            by_exit[r]['avg_pnl'] += t.pnl_pct
        for r in by_exit:
            if by_exit[r]['count'] > 0:
                by_exit[r]['avg_pnl'] /= by_exit[r]['count']

        # 分年度收益率
        by_year = {}
        nav_df['year'] = nav_df['date'].apply(lambda d: d.year)
        previous_year_end = None
        for year, group in nav_df.groupby('year'):
            yr_start = previous_year_end if previous_year_end is not None else group['nav'].iloc[0]
            yr_end = group['nav'].iloc[-1]
            by_year[str(year)] = f"{(yr_end - yr_start) / yr_start:.2%}"
            previous_year_end = yr_end

        return {
            'initial_cash': self.initial_cash,
            'final_nav': round(final_nav, 2),
            'total_return': f"{total_return:.2%}",
            'annual_return': f"{annual_return:.2%}",
            'max_drawdown': f"{max_dd:.2%}",
            'sharpe_ratio': round(sharpe, 2),
            'total_trades': len(trades),
            'data_rejections': getattr(self, '_data_rejections', {}),
            'open_positions': len(self.positions),
            'pending_orders': len(self.pending_orders),
            'risk_frozen': self.risk_frozen,
            'frozen_at': self.frozen_at,
            'frozen_days': self.frozen_days,
            'sizing_base': self.sizing_base,
            'sizing_valuation_mark': self.sizing_valuation_mark,
            'fuse_mode': self.fuse_mode,
            'fuse_cooldown_days': self.fuse_cooldown_days,
            'cooldown_count': self.cooldown_count,
            'max_drawdown_limit': self.max_drawdown_limit,
            'daily_loss_limit': self.daily_loss_limit,
            'execution_model': 'close-signal-next-open-v1',
            'stamp_tax_mode': 'date-based' if self.stamp_tax is None else self.stamp_tax,
            'win_rate': f"{len(wins)/len(trades):.1%}" if trades else 'N/A',
            'survivorship': getattr(self, '_survivorship',
                {'loaded': 0, 'at_start': 0, 'at_end': 0, 'attrition_pct': 0}),
            'avg_win': f"{np.mean([t.pnl_pct for t in wins]):.2%}" if wins else 'N/A',
            'avg_loss': f"{np.mean([t.pnl_pct for t in losses]):.2%}" if losses else 'N/A',
            'max_win': f"{max([t.pnl_pct for t in trades]):.2%}" if trades else 'N/A',
            'max_loss': f"{min([t.pnl_pct for t in trades]):.2%}" if trades else 'N/A',
            'profit_factor': (
                f"{abs(sum(t.pnl_amount for t in wins) / sum(t.pnl_amount for t in losses)):.2f}"
                if losses and sum(t.pnl_amount for t in losses) != 0 else 'N/A'
            ),
            'by_strategy': by_strategy,
            'by_exit': by_exit,
            'by_year': by_year,
        }
