#!/usr/bin/env python3
"""
曼城阵容动态回测引擎 (4-2-3-1) + 0AMV活筹择时

阵容框架（Z哥战法第十四章）:
  前锋线 (3): 主线硬科技/AI/资源/航天 — B1/Brick — 12%仓位 — 日线
  中场线 (3): 主题轮动 — B2/Brick — 8%仓位 — 日线/短线
  后卫线 (3): 低波红利防守 — 周线级别 — 5%仓位 — 低频交易
  门将   (1): 最稳压舱石 — 周线级别 — 5%仓位 — 极低频

0AMV活筹择时（Z哥战法第二章）:
  Var1 = AMOUNT/1000000
  Var2 = SMA(Var1, 10, 1)
  0AMV +4% 阳线 → 多头波段, 仓位80-100%
  0AMV -2.3% 跌幅 → 空头波段, 仓位0-50%

动态维护规则:
  - 阵容内股票走坏 → 换掉，从候选池补进同角色新标的
  - 没走坏的保留，持续持有
  - 后卫/门将看周线，日线不触发交易，减少噪音
  - 总仓位上限10只，按角色分配槽位
"""
import sys, os, time, json
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import numpy as np
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.csv_manager import CSVManager
from utils.technical import calculate_macd, calculate_brick_chart, SMA, REF
from strategy.bowl_rebound import BowlReboundStrategy
from strategy.brick_chart import BrickChartStrategy
from strategy.single_needle import SingleNeedleStrategy
from strategy.lowvol_dividend import LowVolDividendStrategy


# ============================================================
# 0AMV 活跃市值择时模块（Z哥战法第二章）
# ============================================================

class MarketTiming:
    """0AMV 活筹指数 — 市场择时，决定仓位水位"""

    def __init__(self):
        self.var2_series = None   # SMA(Var1, 10) — 活筹均线
        self.dates = None         # 对应日期
        self.regime = 'neutral'   # bullish / bearish / neutral

    def calculate(self, all_data: dict) -> dict:
        """
        从全市场日线数据计算0AMV活筹指数

        Var1 = 全市场日成交额(百万)
        Var2 = SMA(Var1, 10)
        返回 {date: {'var2', 'var3', 'chg_pct', 'regime'}}
        """
        print("  计算 0AMV 活筹指数...")
        # 汇总全市场每日成交额
        daily_amount = defaultdict(float)
        for code, df in all_data.items():
            if 'amount' not in df.columns:
                continue
            for _, row in df.iterrows():
                try:
                    d = row['date']
                    if hasattr(d, 'date'):
                        d = d.date()
                    daily_amount[d] += float(row['amount'])
                except Exception:
                    continue

        if not daily_amount:
            print("  ⚠️ 无法计算0AMV: 缺少成交额数据")
            self.regime = 'neutral'
            return {}

        # 按日期排序
        sorted_dates = sorted(daily_amount.keys())
        amounts = [daily_amount[d] / 1_000_000 for d in sorted_dates]  # 转百万

        # Var2 = SMA(Var1, 10)
        var1_series = pd.Series(amounts, index=sorted_dates)
        var2_series = var1_series.rolling(10, min_periods=1).mean()
        # Var3 = REF(Var2, 1)
        var3_series = var2_series.shift(1)

        self.var2_series = var2_series
        self.dates = sorted_dates

        # 构建每日择时信号
        result = {}
        prev_regime = 'neutral'
        for i, d in enumerate(sorted_dates):
            var2 = var2_series.iloc[i]
            var3 = var3_series.iloc[i] if i > 0 else var2
            chg = (var2 - var3) / var3 * 100 if var3 > 0 else 0

            # Z哥战法规则:
            # +4% 阳线 → 多头波段
            # -2.3% 跌幅 → 空头波段
            if chg >= 4.0:
                regime = 'bullish'
            elif chg <= -2.3:
                regime = 'bearish'
            elif var2 > var3:
                regime = 'bullish' if prev_regime == 'bullish' else 'neutral'
            else:
                regime = 'bearish' if prev_regime == 'bearish' else 'neutral'

            prev_regime = regime
            result[d] = {
                'var2': round(var2, 2),
                'var3': round(var3, 2),
                'chg_pct': round(chg, 2),
                'regime': regime,
            }

        self.regime = prev_regime
        print(f"  0AMV: {len(result)} 个交易日, 当前: {self.regime}")
        return result

    def get_position_multiplier(self, date) -> float:
        """指令3: 0AMV周线三档总控 — 多头1.0 / 中性0.7 / 空头0.3"""
        if self.var2_series is None or self.dates is None:
            return 0.7
        d = date.date() if hasattr(date, 'date') else date
        if d not in self.dates:
            return 0.7

        idx = self.dates.index(d)
        # 周线变化：当前 vs 5天前
        var2_now = self.var2_series.iloc[idx]
        lookback_idx = max(0, idx - 5)
        var2_week_ago = self.var2_series.iloc[lookback_idx]
        weekly_chg = (var2_now - var2_week_ago) / var2_week_ago * 100 if var2_week_ago > 0 else 0

        if weekly_chg >= 4.0:
            self.regime = 'bullish'
            return 1.0    # 多头：满仓干
        elif weekly_chg <= -2.3:
            self.regime = 'bearish'
            return 0.3    # 空头：手要紧
        elif weekly_chg > 0:
            self.regime = 'neutral'
            return 0.7    # 中性偏多
        else:
            self.regime = 'neutral'
            return 0.7    # 中性

    def allow_new_entries(self, date) -> bool:
        """空头波段是否允许新建仓位"""
        mult = self.get_position_multiplier(date)
        return mult >= 0.35  # 空头也允许少量开仓，但仓位系数低


# ============================================================
# 行业→角色映射
# ============================================================

FORWARD_KEYWORDS = [
    '半导体', '芯片', 'AI', '人工智能', '算力', '光通信', '光模块', 'PCB',
    '航天', '军工', '卫星', '火箭', '导航', '雷达',
    '资源', '有色', '稀土', '铜', '铝', '黄金', '矿',
    '机器人', 'CPU', 'GPU', '存储', '设备', '材料', '晶圆',
    '软件', '数据', '云', '新能源', '锂电', '光伏',
]

DEFENDER_KEYWORDS = [
    '白酒', '红利', '保险', '银行', '电力', '高速', '港口', '铁路',
    '水务', '燃气', '高速', '公路', '煤炭', '石油', '石化',
    '食品', '饮料', '医药', '中药', '商业', '百货',
]


def classify_role(code, name, strategy_name):
    """按行业+策略分类为 forward / midfielder / defender"""
    if strategy_name == 'LowVolDividendStrategy':
        return 'defender'

    if strategy_name == 'SingleNeedleStrategy':
        return 'midfielder'

    # BowlRebound / BrickChart → 按行业分
    for kw in DEFENDER_KEYWORDS:
        if kw in name:
            return 'defender'

    for kw in FORWARD_KEYWORDS:
        if kw in name:
            return 'forward'

    # 默认：BowlRebound → forward, BrickChart → midfielder
    if 'Bowl' in strategy_name:
        return 'forward'
    return 'midfielder'


# ============================================================
# 曼城阵容持仓
# ============================================================

class CityPosition:
    """曼城阵容中的单笔持仓"""
    def __init__(self, code, name, role, entry_date, entry_price, shares,
                 strategy_name, signal_reasons, weekly_data=None):
        self.code = code
        self.name = name
        self.role = role           # forward / midfielder / defender / goalkeeper
        self.entry_date = entry_date
        self.entry_price = entry_price
        self.shares = shares
        self.orig_shares = shares  # 入场原始股数（用于放飞）
        self.flown = False         # 是否已放飞一半（指令5: 8%放飞）
        self.strategy = strategy_name
        self.signal_reasons = signal_reasons
        self.exit_date = None
        self.exit_price = None
        self.exit_reason = None
        self.pnl_pct = 0.0
        self.pnl_amount = 0.0
        self.weekly_data = weekly_data
        self.highest_close = entry_price
        self.flown_pnl_pct = 0.0   # 放飞部分的盈亏
        self.flown_pnl_amount = 0.0

    def close(self, date, price, reason):
        self.exit_date = date
        self.exit_price = price
        self.pnl_pct = (price - self.entry_price) / self.entry_price
        # 剩余仓位盈亏 + 已放飞盈亏
        self.pnl_amount = (self.pnl_pct * self.entry_price * self.shares
                           + self.flown_pnl_amount)

    def fly_away_half(self, date, price):
        """放飞一半仓位（指令5：8%放飞）。返回现金。若不足1手则全平。"""
        if self.flown:
            return 0
        flown_shares = self.orig_shares // 200 * 100
        if flown_shares < 100:
            flown_shares = self.shares  # 全平
        self.shares -= flown_shares
        self.flown_pnl_pct = (price - self.entry_price) / self.entry_price
        self.flown_pnl_amount = self.flown_pnl_pct * self.entry_price * flown_shares
        self.flown = True
        return flown_shares * price * 0.9987


# ============================================================
# 曼城阵容回测引擎
# ============================================================

class CityLineupBacktest:
    """4-2-3-1 动态阵容回测引擎"""

    def __init__(self, initial_cash=1_000_000):
        self.initial_cash = initial_cash
        self.cash = initial_cash

        # 阵容槽位配置 (4-4-2: 后卫用少妇战法)
        self.role_slots = {
            'forward':    4,   # 前锋：主线趋势
            'midfielder': 4,   # 中场：主题轮动
            'defender':   4,   # 后卫：白酒/煤炭/券商/保险 少妇战法
            'goalkeeper': 0,
        }

        # 角色参数
        self.role_params = {
            'forward':    {'size': 0.12, 'take_profit': 0.15, 'stop_loss': -0.05, 'hold_days': 10, 'fly_away': 0.08},
            'midfielder': {'size': 0.08, 'take_profit': 0.10, 'stop_loss': -0.03, 'hold_days': 5,  'fly_away': 0.08},
            # 后卫：少妇战法 — 无机械止损，BBI出场 + 3/4量阴线
            'defender':   {'size': 0.05, 'take_profit': 0.30, 'stop_loss': None, 'hold_days': 120,
                           'fly_away': 0.06, 'bbi_exit_days': 5,
                           'inst_line': 80, 'retail_line': 20},
        }

        self.positions: list[CityPosition] = []
        self.closed_trades: list[CityPosition] = []
        self.daily_nav: list[dict] = []
        self.data: dict = {}
        self.indicators: dict = {}
        self.trading_days = []

        # 每周检查日（用于后卫/门将周线判断）
        self.last_weekly_check = None

        # 追踪跌破多空线的连续天数（铁律：连续2天跌破→清仓）
        self.below_bullbear_days: dict = {}  # {code: consecutive_days}

        # 0AMV 活筹择时
        self.market_timing = MarketTiming()
        self.timing_data: dict = {}

    # ------------------------------------------------------------------
    # 数据加载 & 预计算
    # ------------------------------------------------------------------
    def load_data(self, csv_manager, stock_codes, start_date, end_date, strategies):
        print(f"  加载股票数据...")
        t0 = time.time()
        for code in stock_codes:
            df = csv_manager.read_stock(code)
            if df is None or df.empty or len(df) < 120:
                continue
            df = df.copy()
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            df = df[(df['date'] >= pd.Timestamp(start_date)) &
                    (df['date'] <= pd.Timestamp(end_date))]
            if len(df) < 60:
                continue
            self.data[code] = df.reset_index(drop=True)
            self.trading_days.extend(df['date'].tolist())

        self.trading_days = sorted(set(self.trading_days))
        self.strategies = strategies
        print(f"  加载 {len(self.data)} 只股票, {len(self.trading_days)} 个交易日 ({time.time()-t0:.0f}s)")

    def precompute_indicators(self):
        # 先算0AMV择时
        self.timing_data = self.market_timing.calculate(self.data)

        print(f"  预计算指标...")
        t0 = time.time()
        total = len(self.data)
        for i, (code, df) in enumerate(self.data.items()):
            df_ind = df.copy()
            for strategy in self.strategies:
                try:
                    ind = strategy.calculate_indicators(df)
                    for col in ind.columns:
                        if col not in df_ind.columns:
                            df_ind[col] = ind[col].values
                except Exception:
                    continue
            # 后卫专用指标：BBI + 机构线 + 散户线
            close_s = df_ind['close']
            low_s = df_ind['low']
            high_s = df_ind['high']
            # BBI
            df_ind['BBI'] = (close_s.rolling(3).mean() + close_s.rolling(6).mean() +
                            close_s.rolling(12).mean() + close_s.rolling(24).mean()) / 4
            # 机构线(60日) & 散户线(5日)
            llv60 = low_s.rolling(60).min(); hhv60 = close_s.rolling(60).max()
            llv5 = low_s.rolling(5).min(); hhv5 = close_s.rolling(5).max()
            df_ind['inst_line'] = (100 * (close_s - llv60) / (hhv60 - llv60 + 1e-9)).values
            df_ind['retail_line'] = (100 * (close_s - llv5) / (hhv5 - llv5 + 1e-9)).values

            self.indicators[code] = df_ind
            if (i + 1) % 500 == 0:
                print(f"    [{i+1}/{total}] ({time.time()-t0:.0f}s)")
        print(f"  预计算完成 ({time.time()-t0:.0f}s)")

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self):
        warmup = 60
        trade_days = self.trading_days[warmup:]
        t0 = time.time()

        for i, today in enumerate(trade_days):
            self._check_exits(today)
            self._generate_entries(i, today)
            self._record_nav(today)

            if (i + 1) % 50 == 0:
                n = len(self.closed_trades)
                wr = sum(1 for t in self.closed_trades if t.pnl_pct > 0) / max(n, 1)
                regime_icon = {'bullish': '🐂', 'bearish': '🐻', 'neutral': '➖'}.get(
                    self.market_timing.regime, '?')
                pm = self.market_timing.get_position_multiplier(today)
                print(f"  [{i+1}/{len(trade_days)}] {today.date()}  {regime_icon}"
                      f"仓位×{pm:.0%} "
                      f"阵容={len(self.positions)} 已平仓={n} 胜率={wr:.1%}  "
                      f"净值={self._total_nav(today)/1e4:.1f}w")

        # 期末强平
        final_day = trade_days[-1] if trade_days else self.trading_days[-1]
        self._force_close_all(final_day)
        self._record_nav(final_day)
        print(f"  回测完成 ({time.time()-t0:.0f}s)")

    # ------------------------------------------------------------------
    # 出场检查（五条主教练指令全部落地）
    # ------------------------------------------------------------------
    def _check_exits(self, today):
        for pos in list(self.positions):
            df = self.data.get(pos.code)
            if df is None:
                continue

            row = df[df['date'] == today]
            if row.empty:
                continue

            price = float(row['close'].iloc[0])
            if price > pos.highest_close:
                pos.highest_close = price

            rp = self.role_params[pos.role]
            hold_days = (today - pos.entry_date).days

            # === 铁律（所有角色）：K线跌破多空线连续2天 → 清仓 ===
            bull_bear_val = float(row.get('bull_bear_line', 0).iloc[0]) if 'bull_bear_line' in row.columns else 0
            if bull_bear_val > 0 and price < bull_bear_val:
                prev_days = self.below_bullbear_days.get(pos.code, 0)
                self.below_bullbear_days[pos.code] = prev_days + 1
                if prev_days + 1 >= 2:
                    self._close_position(pos, today, price, 'below_bullbear_2d')
                    self.below_bullbear_days.pop(pos.code, None)
                    continue
            else:
                self.below_bullbear_days.pop(pos.code, None)

            # === 后卫专属：3/4量阴线 → 止盈 ===
            if pos.role == 'defender':
                vol = float(row.get('volume', 0).iloc[0]) if 'volume' in row.columns else 0
                open_p = float(row['open'].iloc[0])
                if vol > 0 and 'volume' in df.columns:
                    ma_vol = df[df['date'] <= today]['volume'].tail(20).mean()
                    if vol > ma_vol * 1.8 and price < open_p and abs(price - open_p) / open_p >= 0.03:
                        self._close_position(pos, today, price, '3_4_volume_yin')
                        continue

            # === 后卫专属：BBI连续N天跌破 → 清仓 ===
            if pos.role == 'defender':
                bbi = float(row.get('BBI', 0).iloc[0]) if 'BBI' in row.columns else 0
                bbi_days = rp.get('bbi_exit_days', 5)
                if bbi > 0 and price < bbi:
                    prev = self.below_bullbear_days.get(pos.code, 0)
                    self.below_bullbear_days[pos.code] = prev + 1
                    if prev + 1 >= bbi_days:
                        self._close_position(pos, today, price, 'below_bbi')
                        self.below_bullbear_days.pop(pos.code, None)
                        continue
                else:
                    self.below_bullbear_days.pop(pos.code, None)

            # === 止盈 ===
            if price >= pos.entry_price * (1 + rp['take_profit']):
                self._close_position(pos, today, price, 'take_profit')
                continue

            # === 放飞（前锋+中场8%，后卫6%） ===
            if not pos.flown and rp.get('fly_away'):
                floating_pnl = (price - pos.entry_price) / pos.entry_price
                if floating_pnl >= rp['fly_away']:
                    cash_back = pos.fly_away_half(today, price)
                    self.cash += cash_back

            # === 前锋次日未脱离 → 砍半仓 ===
            if pos.role == 'forward' and hold_days >= 1 and not pos.flown:
                floating_pnl = (price - pos.entry_price) / pos.entry_price
                if floating_pnl < 0.03:
                    cash_back = pos.fly_away_half(today, price)
                    self.cash += cash_back

            # === 止损（后卫跳过） ===
            if rp['stop_loss'] is not None:
                if price <= pos.entry_price * (1 + rp['stop_loss']):
                    self._close_position(pos, today, price, 'stop_loss')
                    continue

            # === 持仓到期 ===
            if hold_days >= rp['hold_days']:
                self._close_position(pos, today, price, 'hold_expire')
                continue

            # === 前锋/中场：砖型图翻绿 → 清仓 ===
            if pos.role in ('forward', 'midfielder'):
                if self._brick_turned_green(pos.code, today):
                    self._close_position(pos, today, price, 'brick_green')
                    continue

            # === B2专属：次日不脱离成本 → 清仓 ===
            if 'SingleNeedle' in pos.strategy:
                if hold_days >= 2 and price < pos.entry_price * 1.03:
                    self._close_position(pos, today, price, 'b2_not_detached')
                    continue

    def _is_weekly_check_day(self, today):
        """每周最后一个交易日做周线检查"""
        if self.last_weekly_check is None:
            self.last_weekly_check = today
            return True
        if (today - self.last_weekly_check).days >= 5:
            self.last_weekly_check = today
            return True
        return False

    def _check_weekly_exit(self, code, today):
        """周线级别出场信号"""
        df = self.indicators.get(code)
        if df is None or len(df) < 60:
            return None

        mask = df['date'] <= today
        df_view = df[mask]

        if 'week_J' not in df_view.columns:
            return None

        latest = df_view.iloc[-1]
        week_j = latest.get('week_J', 50)
        week_dif = latest.get('week_DIF', 0)
        week_ma20 = latest.get('week_MA20', 0)
        week_ma60 = latest.get('week_MA60', 0)

        if week_j > 80:
            return 'weekly_overbought'
        if week_dif < 0:
            return 'weekly_dif_below_zero'
        if week_ma20 < week_ma60 and week_ma60 > 0:
            return 'weekly_ma_death_cross'

        return None

    def _brick_turned_green(self, code, today):
        """砖型图是否翻绿"""
        df = self.indicators.get(code)
        if df is None:
            return False
        mask = df['date'] <= today
        df_view = df[mask]
        if len(df_view) < 2:
            return False
        if 'brick' not in df_view.columns:
            return False
        prev = df_view.iloc[-2].get('brick', 0)
        curr = df_view.iloc[-1].get('brick', 0)
        return prev > 0 and curr <= 0

    # ------------------------------------------------------------------
    # 入场信号
    # ------------------------------------------------------------------
    def _generate_entries(self, idx, today):
        """为每个空缺角色槽位生成入场候选（含0AMV择时）"""
        # 0AMV 择时：空头波段不新建仓
        pos_mult = self.market_timing.get_position_multiplier(today)
        if pos_mult < 0.35:
            return  # 极度空头，不建仓

        # 统计各角色当前持仓数
        role_count = defaultdict(int)
        for pos in self.positions:
            role_count[pos.role] += 1

        # 动态槽位上限 = 基础槽位 × 择时系数
        effective_slots = {}
        for role, max_slots in self.role_slots.items():
            effective = max(1, int(max_slots * pos_mult))  # 至少保留1个
            effective_slots[role] = effective

        # 找出空缺
        openings = {}
        for role, max_slots in effective_slots.items():
            avail = max_slots - role_count[role]
            if avail > 0:
                openings[role] = avail

        if not openings:
            return

        # 为每个空缺角色生成候选
        candidates = []
        for strategy in self.strategies:
            signals = self._get_signals(strategy, today)
            for sig in signals:
                code = sig['code']
                if any(p.code == code for p in self.positions):
                    continue
                name = sig.get('name', code)
                sname = sig.get('strategy', '')

                ai_role_map = getattr(self, 'ai_role_map', {})
                if code in ai_role_map:
                    role = ai_role_map[code]
                else:
                    role = classify_role(code, name, sname)

                if role in openings:
                    candidates.append({**sig, 'role': role})

        # === 后卫专属：少妇战法入场（独立于策略信号） ===
        if 'defender' in openings:
            rp = self.role_params['defender']
            for code, df_ind in self.indicators.items():
                if any(p.code == code for p in self.positions):
                    continue
                mask = df_ind['date'] <= today
                if mask.sum() < 120:
                    continue
                latest = df_ind[mask].iloc[-1]
                inst = latest.get('inst_line', 0)
                retail = latest.get('retail_line', 100)
                dif = latest.get('DIF', 0)
                bbi = latest.get('BBI', 0)
                price = latest.get('close', 0)
                st = latest.get('short_term_trend', 0)
                bb = latest.get('bull_bear_line', 0)

                # 少妇战法: 机构>80 + 散户<20 + DIF>0 + 价>BBI + 短期趋势>多空线
                if inst <= rp['inst_line']: continue
                if retail >= rp['retail_line']: continue
                if dif <= 0: continue
                if bbi > 0 and price < bbi: continue
                if not (st > 0 and bb > 0 and st > bb): continue

                # 确认是防守板块（白酒/煤炭/券商/保险）
                ai_role_map = getattr(self, 'ai_role_map', {})
                if code in ai_role_map and ai_role_map[code] == 'defender':
                    candidates.append({
                        'code': code, 'role': 'defender',
                        'name': code, 'strategy': '少妇战法',
                        'reasons': [f'机构={inst:.0f} 散户={retail:.0f}'],
                    })

        # 按角色填充
        for role, avail in openings.items():
            role_candidates = [c for c in candidates if c['role'] == role]
            for sig in role_candidates[:min(avail, 1)]:
                self._open_position(sig, today, pos_mult)

    def _get_signals(self, strategy, today):
        results = []
        sname = getattr(strategy, 'name', 'unknown')
        for code, df_ind in self.indicators.items():
            mask = df_ind['date'] <= today
            if mask.sum() < 60:
                continue
            df_view = df_ind[mask].copy()
            df_view = df_view.iloc[::-1].reset_index(drop=True)

            # === 铁律：知行短期趋势线必须在多空线之上 ===
            latest = df_view.iloc[0]
            short_trend = latest.get('short_term_trend', 0)
            bull_bear = latest.get('bull_bear_line', 0)
            if short_trend <= 0 or bull_bear <= 0:
                continue
            if short_trend <= bull_bear:
                continue  # 短期趋势在多空线之下 → 不产生信号

            try:
                signals = strategy.select_stocks(df_view, code)
                if signals:
                    for s in signals:
                        s['code'] = code
                        s['strategy'] = sname
                    results.extend(signals)
            except Exception:
                continue
        return results

    # ------------------------------------------------------------------
    # 订单执行
    # ------------------------------------------------------------------
    def _open_position(self, sig, today, pos_mult=1.0):
        code = sig['code']
        role = sig['role']
        df = self.data.get(code)
        if df is None:
            return

        next_row = df[df['date'] > today]
        if next_row.empty:
            return
        entry_row = next_row.iloc[0]
        entry_price = float(entry_row['open']) * 1.002  # 滑点

        rp = self.role_params[role]
        # 仓位 × 0AMV择时系数
        effective_size = rp['size'] * pos_mult
        trade_value = self.cash * effective_size
        shares = int(trade_value / entry_price / 100) * 100
        if shares < 100:
            return

        cost = shares * entry_price * 1.0003
        if cost > self.cash:
            return

        self.cash -= cost
        self.positions.append(CityPosition(
            code=code, name=sig.get('name', code), role=role,
            entry_date=entry_row['date'], entry_price=entry_price,
            shares=shares, strategy_name=sig.get('strategy', ''),
            signal_reasons=sig.get('reasons', [])
        ))

    def _close_position(self, pos, date, price, reason):
        proceeds = pos.shares * price * (1 - 0.0013)
        self.cash += proceeds
        pos.close(date, price, reason)
        self.positions.remove(pos)
        self.closed_trades.append(pos)

    def _force_close_all(self, date):
        for pos in list(self.positions):
            df = self.data.get(pos.code)
            if df is None:
                continue
            last = df[df['date'] <= date]
            if last.empty:
                continue
            price = float(last['close'].iloc[-1])
            self._close_position(pos, date, price, 'force_close')

    # ------------------------------------------------------------------
    # 净值 & 报告
    # ------------------------------------------------------------------
    def _total_nav(self, date):
        pv = 0
        for pos in self.positions:
            df = self.data.get(pos.code)
            if df is None:
                continue
            row = df[df['date'] <= date]
            if row.empty:
                continue
            pv += pos.shares * float(row['close'].iloc[-1])
        return self.cash + pv

    def _record_nav(self, date):
        self.daily_nav.append({'date': date, 'nav': self._total_nav(date), 'cash': self.cash})

    def summary(self):
        if not self.daily_nav:
            return {'error': '无数据'}

        nav_df = pd.DataFrame(self.daily_nav)
        final_nav = nav_df['nav'].iloc[-1]
        total_return = (final_nav - self.initial_cash) / self.initial_cash
        peak = nav_df['nav'].cummax()
        drawdown = (nav_df['nav'] - peak) / peak
        max_dd = drawdown.min()
        days = (nav_df['date'].iloc[-1] - nav_df['date'].iloc[0]).days
        annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0

        nav_df['daily_return'] = nav_df['nav'].pct_change()
        dr = nav_df['daily_return'].dropna()
        sharpe = (dr.mean() / dr.std()) * np.sqrt(252) if len(dr) > 1 and dr.std() > 0 else 0

        trades = self.closed_trades
        wins = [t for t in trades if t.pnl_pct > 0]
        losses = [t for t in trades if t.pnl_pct <= 0]

        # 按角色统计
        by_role = defaultdict(lambda: {'trades': 0, 'wins': 0, 'total_pnl': 0.0})
        for t in trades:
            r = t.role
            by_role[r]['trades'] += 1
            if t.pnl_pct > 0:
                by_role[r]['wins'] += 1
            by_role[r]['total_pnl'] += t.pnl_pct

        # 按策略统计
        by_strat = defaultdict(lambda: {'trades': 0, 'wins': 0, 'total_pnl': 0.0})
        for t in trades:
            s = t.strategy
            by_strat[s]['trades'] += 1
            if t.pnl_pct > 0:
                by_strat[s]['wins'] += 1
            by_strat[s]['total_pnl'] += t.pnl_pct

        # 按出场原因统计
        by_exit = defaultdict(lambda: {'count': 0, 'avg_pnl': 0.0})
        for t in trades:
            r = t.exit_reason
            by_exit[r]['count'] += 1
            by_exit[r]['avg_pnl'] += t.pnl_pct
        for r in by_exit:
            if by_exit[r]['count'] > 0:
                by_exit[r]['avg_pnl'] /= by_exit[r]['count']

        return {
            'initial_cash': self.initial_cash,
            'final_nav': round(final_nav, 2),
            'total_return': f"{total_return:.2%}",
            'annual_return': f"{annual_return:.2%}",
            'max_drawdown': f"{max_dd:.2%}",
            'sharpe_ratio': round(sharpe, 2),
            'total_trades': len(trades),
            'win_rate': f"{len(wins)/len(trades):.1%}" if trades else 'N/A',
            'avg_win': f"{np.mean([t.pnl_pct for t in wins]):.2%}" if wins else 'N/A',
            'avg_loss': f"{np.mean([t.pnl_pct for t in losses]):.2%}" if losses else 'N/A',
            'max_win': f"{max([t.pnl_pct for t in trades]):.2%}" if trades else 'N/A',
            'max_loss': f"{min([t.pnl_pct for t in trades]):.2%}" if trades else 'N/A',
            'profit_factor': (
                f"{abs(sum(t.pnl_amount for t in wins) / sum(t.pnl_amount for t in losses)):.2f}"
                if losses and sum(t.pnl_amount for t in losses) != 0 else 'N/A'
            ),
            'by_role': {k: dict(v) for k, v in by_role.items()},
            'by_strategy': {k: dict(v) for k, v in by_strat.items()},
            'by_exit': {k: dict(v) for k, v in by_exit.items()},
        }

    def print_report(self):
        s = self.summary()
        if 'error' in s:
            print(f"Error: {s['error']}")
            return

        print()
        print("=" * 70)
        print("  曼城阵容 (4-2-3-1) 回测报告")
        print("=" * 70)
        print(f"\n  {'初始资金:':<16} {s['initial_cash']:>12,.0f}")
        print(f"  {'最终净值:':<16} {s['final_nav']:>12,.0f}")
        print(f"  {'总收益率:':<16} {s['total_return']:>12}")
        print(f"  {'年化收益率:':<16} {s['annual_return']:>12}")
        print(f"  {'最大回撤:':<16} {s['max_drawdown']:>12}")
        print(f"  {'夏普比率:':<16} {s['sharpe_ratio']:>12}")

        print(f"\n  ---- 阵容统计 ----")
        print(f"  {'总交易次数:':<16} {s['total_trades']:>12}")
        print(f"  {'胜率:':<16} {s['win_rate']:>12}")
        print(f"  {'平均盈利:':<16} {s['avg_win']:>12}")
        print(f"  {'平均亏损:':<16} {s['avg_loss']:>12}")
        print(f"  {'盈亏比:':<16} {s['profit_factor']:>12}")

        by_role = s.get('by_role', {})
        if by_role:
            print(f"\n  ---- 按角色 (4-2-3-1) ----")
            role_names = {'forward': '前锋(主线)', 'midfielder': '中场(主题)',
                          'defender': '后卫(防守)', 'goalkeeper': '门将(压舱)'}
            print(f"  {'角色':<16} {'交易':>5} {'胜率':>7} {'累计盈亏':>10}")
            print(f"  {'-'*42}")
            for role in ['forward', 'midfielder', 'defender', 'goalkeeper']:
                info = by_role.get(role)
                if info:
                    wr = f"{info['wins']/info['trades']:.1%}" if info['trades'] else 'N/A'
                    print(f"  {role_names.get(role, role):<16} {info['trades']:>5} {wr:>7} {info['total_pnl']:>9.1%}")

        by_exit = s.get('by_exit', {})
        if by_exit:
            print(f"\n  ---- 按退出原因 ----")
            for reason, info in sorted(by_exit.items(), key=lambda x: str(x[0] or '')):
                ap = info.get('avg_pnl', 0) or 0
                cnt = info.get('count', 0) or 0
                label = str(reason)[:20] if reason else '(unknown)'
                print(f"  {label:<20} {cnt:>4}次  平均盈亏:{ap:>7.1%}")

        by_strat = s.get('by_strategy', {})
        if by_strat:
            print(f"\n  ---- 按策略 ----")
            for name, info in by_strat.items():
                wr = f"{info['wins']/info['trades']:.1%}" if info['trades'] else 'N/A'
                print(f"  {name:<24} {info['trades']:>4}笔  胜率:{wr}  累计盈亏:{info['total_pnl']:.1%}")

        # 最近交易
        trades = self.closed_trades
        if trades:
            print(f"\n  ---- 最近 10 笔交易 ----")
            role_icons = {'forward': '⚡', 'midfielder': '🔄', 'defender': '🛡️', 'goalkeeper': '🧤'}
            for t in trades[-10:]:
                d = str(t.entry_date.date()) if hasattr(t.entry_date, 'date') else str(t.entry_date)[:10]
                icon = role_icons.get(t.role, '?')
                emoji = '+' if t.pnl_pct > 0 else '-'
                print(f"  {d} {icon} {t.code:<8} {t.name:<8} {emoji} {t.pnl_pct:>7.1%} {t.exit_reason}")

        print("\n" + "=" * 70)
