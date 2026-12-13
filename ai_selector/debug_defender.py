#!/usr/bin/env python3
"""
后卫线独立调试 — 少妇战法 (B2+B3)

Z哥直播总结原文:
  防守板块 = 白酒(15%) + 煤炭(15%) + 券商(10%) + 保险(10%), 合计50%
  少妇战法 = B2+B3: 机构线>80 + 散户线<20 + MACD DIF>0
  出场: BBI线连续2日收盘跌破 → 清仓
        3/4量阴线 → 果断止盈
        两根中大阳线 → 减仓1/4或1/2
  中线思维: 3-6个月睡得着, 每周开仓不超过2次
"""
import sys, os, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.csv_manager import CSVManager
from strategy.bowl_rebound import BowlReboundStrategy

CONFIG = {
    'start_date': '2024-01-01',
    'end_date': '2026-05-10',
    'initial_cash': 1_000_000,

    'defender': {
        'size': 0.05,           # 5% 仓位
        'max_slots': 4,
        'hold_days_max': 120,

        # 少妇战法入场 (SingleNeedle B2)
        'inst_line': 80,        # 机构线(红) > 80
        'retail_line': 20,      # 散户线(白) < 20

        # BBI出场
        'bbi_exit_days': 5,     # 连续N天跌破BBI → 清仓

        # 放飞规则
        'fly_away_pct': 0.06,   # 两根中大阳线(累计涨>6%) → 减半仓
    },

    'test_stocks': 'auto',  # 白酒+煤炭+券商+保险
}


class Defender:
    def __init__(self, cfg):
        self.cfg = cfg; self.cash = cfg['initial_cash']
        self.initial_cash = cfg['initial_cash']
        self.positions = []; self.closed_trades = []; self.daily_nav = []
        self.strategy = BowlReboundStrategy()
        self.below_bbi_days = {}    # 追踪跌破BBI天数
        self.weekly_entry_count = 0
        self.last_week = None

    # ================================================================
    # 指标计算
    # ================================================================
    @staticmethod
    def _calc_inst_retail(df):
        """机构线(60日) & 散户线(5日)"""
        n1, n2 = 5, 60
        llv5 = df['low'].rolling(n1).min()
        hhv5 = df['close'].rolling(n1).max()  # HHV(C,N1)
        retail = 100 * (df['close'] - llv5) / (hhv5 - llv5 + 1e-9)

        llv60 = df['low'].rolling(n2).min()
        hhv60 = df['close'].rolling(n2).max()
        inst = 100 * (df['close'] - llv60) / (hhv60 - llv60 + 1e-9)

        return inst, retail

    @staticmethod
    def _calc_bbi(df):
        """BBI = (MA3+MA6+MA12+MA24)/4"""
        ma3 = df['close'].rolling(3).mean()
        ma6 = df['close'].rolling(6).mean()
        ma12 = df['close'].rolling(12).mean()
        ma24 = df['close'].rolling(24).mean()
        return (ma3 + ma6 + ma12 + ma24) / 4

    @staticmethod
    def _calc_macd(df):
        """MACD DIF"""
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        dif = ema12 - ema26
        return dif

    # ================================================================
    # 数据加载
    # ================================================================
    def load_data(self):
        csv_mgr = CSVManager('data')
        self.data = {}

        test_stocks = self.cfg['test_stocks']
        if test_stocks == 'auto':
            with open(Path(project_root) / 'data' / 'stock_names.json', 'r', encoding='utf-8') as f:
                all_names = json.load(f)
            # 防守四板块: 白酒+煤炭+券商+保险
            KW = ['白酒', '茅台', '五粮', '泸州', '汾酒', '洋河', '古井', '水井',
                  '煤炭', '神华', '陕煤', '中煤', '兖矿', '华阳', '潞安', '盘江',
                  '证券', '保险', '平安', '太保', '人保', '人寿', '新华保险']
            test_stocks = [c for c, n in all_names.items() if any(k in n for k in KW)]
            self.cfg['test_stocks'] = test_stocks
        print(f"  防守池: {len(test_stocks)} 只 (白酒+煤炭+券商+保险)")

        for code in test_stocks:
            df = csv_mgr.read_stock(code)
            if df is None or df.empty or len(df) < 120:
                continue
            df = df.copy()
            df['date'] = pd.to_datetime(df['date']); df = df.sort_values('date')
            df = df[(df['date'] >= pd.Timestamp(self.cfg['start_date'])) &
                    (df['date'] <= pd.Timestamp(self.cfg['end_date']))]
            if len(df) < 120: continue

            # 计算所有指标
            df_ind = self.strategy.calculate_indicators(df)
            inst, retail = self._calc_inst_retail(df)
            df_ind['inst_line'] = inst.values   # 机构线(红)
            df_ind['retail_line'] = retail.values  # 散户线(白)
            df_ind['BBI'] = self._calc_bbi(df).values
            df_ind['DIF'] = self._calc_macd(df).values

            self.data[code] = df_ind

        all_dates = set()
        for v in self.data.values(): all_dates.update(v['date'].tolist())
        self.trading_days = sorted(all_dates)
        print(f"  加载 {len(self.data)} 只, {len(self.trading_days)} 天")

    # ================================================================
    # 主循环
    # ================================================================
    def run(self):
        warmup = 60; days = self.trading_days[warmup:]
        for i, today in enumerate(days):
            # 每周计数器归零
            week = today.isocalendar().week
            if week != self.last_week:
                self.weekly_entry_count = 0
                self.last_week = week

            self._check_exits(today)
            self._try_enter(today)
            self._record_nav(today)

            if (i+1) % 50 == 0:
                n = len(self.closed_trades)
                wr = sum(1 for t in self.closed_trades if t['pnl_pct'] > 0) / max(n, 1)
                print(f"  [{i+1}/{len(days)}] {today.date()} "
                      f"持仓={len(self.positions)} 交易={n} 胜率={wr:.0%} "
                      f"净值={self._total_nav(today)/1e4:.1f}w")

        final = days[-1] if days else self.trading_days[-1]
        self._force_close_all(final); self._record_nav(final)

    # ================================================================
    # 出场: BBI跌破2天 / 3/4量阴线 / 放飞
    # ================================================================
    def _check_exits(self, today):
        for pos in list(self.positions):
            df = self.data.get(pos['code'])
            if df is None: continue
            row = df[df['date'] == today]
            if row.empty: continue

            price = float(row['close'].iloc[0])
            if price > pos['highest']: pos['highest'] = price

            rp = self.cfg['defender']
            hold_days = (today - pos['entry_date']).days

            # ---- 出场1: 3/4量阴线 → 止盈/止损 ----
            vol = float(row.get('volume', 0).iloc[0])
            close = price
            open_p = float(row['open'].iloc[0])
            if vol > 0 and 'volume' in df.columns:
                ma_vol = df[df['date'] <= today]['volume'].tail(20).mean()
                is_heavy_vol = vol > ma_vol * 1.8          # 量>均量1.8倍
                is_yin = close < open_p                     # 阴线
                body_pct = abs(close - open_p) / open_p
                is_big_body = body_pct >= 0.03             # 实体≥3%
                if is_heavy_vol and is_yin and is_big_body:
                    self._close(pos, today, price, '3_4_volume_yin')
                    continue

            # ---- 出场2: BBI连续2日跌破 → 清仓 ----
            bbi = float(row.get('BBI', 0).iloc[0]) if 'BBI' in row.columns else 0
            if bbi > 0 and price < bbi:
                prev = self.below_bbi_days.get(pos['code'], 0)
                self.below_bbi_days[pos['code']] = prev + 1
                if prev + 1 >= rp['bbi_exit_days']:
                    self._close(pos, today, price, 'below_bbi')
                    self.below_bbi_days.pop(pos['code'], None)
                    continue
            else:
                self.below_bbi_days.pop(pos['code'], None)

            # ---- 出场3: 放飞 — 累计涨>6% → 减半仓 ----
            if not pos.get('flown') and hold_days >= 2:
                cum_gain = (price - pos['entry_price']) / pos['entry_price']
                if cum_gain >= rp['fly_away_pct']:
                    self._half_close(pos, today, price, 'fly_away')

            # ---- 出场4: 持仓到期 ----
            if hold_days >= rp['hold_days_max']:
                self._close(pos, today, price, 'hold_expire')
                continue

    # ================================================================
    # 入场: 少妇战法 — 机构线>80 + 散户线<20 + DIF>0
    # ================================================================
    def _try_enter(self, today):
        rp = self.cfg['defender']
        if len(self.positions) >= rp['max_slots']: return
        if self.weekly_entry_count >= 2: return  # 每周最多2次

        for code in self.cfg['test_stocks']:
            if len(self.positions) >= rp['max_slots']: break
            if self.weekly_entry_count >= 2: break

            df = self.data.get(code)
            if df is None: continue
            if any(p['code'] == code for p in self.positions): continue

            mask = df['date'] <= today
            if mask.sum() < 60: continue
            df_view = df[mask]
            latest = df_view.iloc[-1]
            price = float(latest['close'])

            # === 少妇战法入场条件 ===
            inst = latest.get('inst_line', 0)
            retail = latest.get('retail_line', 0)
            dif = latest.get('DIF', 0)
            bbi = latest.get('BBI', 0)

            if inst <= rp['inst_line']: continue     # 机构线>80
            if retail >= rp['retail_line']: continue  # 散户线<20
            if dif <= 0: continue                     # MACD DIF>0
            if bbi > 0 and price < bbi: continue      # 收盘在BBI之上

            # 入场
            nxt = df[df['date'] > today]
            if nxt.empty: continue
            entry_row = nxt.iloc[0]
            entry_price = float(entry_row['open']) * 1.002

            tv = self.cash * rp['size']
            shares = int(tv / entry_price / 100) * 100
            if shares < 100: continue
            cost = shares * entry_price * 1.0003
            if cost > self.cash: continue

            self.cash -= cost
            self.positions.append({
                'code': code, 'entry_date': entry_row['date'],
                'entry_price': entry_price, 'shares': shares,
                'orig_shares': shares, 'highest': entry_price,
                'entry_inst': inst, 'entry_retail': retail, 'entry_dif': dif,
                'flown': False,
            })
            self.weekly_entry_count += 1
            print(f"    [少妇] {code} @ {entry_price:.2f} 机构={inst:.1f} 散户={retail:.1f} DIF={dif:.3f}")

    # ================================================================
    # 交易执行
    # ================================================================
    def _close(self, pos, date, price, reason):
        self.cash += pos['shares'] * price * 0.9987
        pnl_pct = (price - pos['entry_price']) / pos['entry_price']
        # 包含放飞部分
        flown_amt = pos.get('flown_amount', 0)
        pnl_amount = pnl_pct * pos['entry_price'] * pos['shares'] + flown_amt
        self.closed_trades.append({
            'code': pos['code'], 'entry_date': pos['entry_date'],
            'exit_date': date, 'entry_price': pos['entry_price'],
            'exit_price': price, 'pnl_pct': pnl_pct, 'pnl_amount': pnl_amount,
            'exit_reason': reason, 'flown': pos.get('flown', False),
            'entry_inst': pos.get('entry_inst', 0),
            'entry_retail': pos.get('entry_retail', 0),
        })
        self.positions.remove(pos)

    def _half_close(self, pos, date, price, reason):
        half = pos['orig_shares'] // 200 * 100
        if half < 100:
            self._close(pos, date, price, reason)
            return
        pos['shares'] -= half
        flown_pnl = (price - pos['entry_price']) / pos['entry_price']
        flown_amt = flown_pnl * pos['entry_price'] * half
        pos['flown'] = True
        pos['flown_amount'] = pos.get('flown_amount', 0) + flown_amt
        self.cash += half * price * 0.9987
        print(f"    [放飞] {pos['code']} 减半仓 @ {flown_pnl:.1%}")

    def _force_close_all(self, date):
        for pos in list(self.positions):
            df = self.data.get(pos['code'])
            if df is None: continue
            last = df[df['date'] <= date]
            if last.empty: continue
            self._close(pos, date, float(last['close'].iloc[-1]), 'force_close')

    def _total_nav(self, date):
        pv = 0
        for pos in self.positions:
            df = self.data.get(pos['code'])
            if df is None: continue
            sub = df[df['date'] <= date]
            if sub.empty: continue
            pv += pos['shares'] * float(sub['close'].iloc[-1])
        return self.cash + pv

    def _record_nav(self, date):
        self.daily_nav.append({'date': date, 'nav': self._total_nav(date)})

    # ================================================================
    # 报告
    # ================================================================
    def report(self):
        trades = self.closed_trades
        if not trades: print("\n  无交易"); return

        wins = [t for t in trades if t['pnl_pct'] > 0]
        losses = [t for t in trades if t['pnl_pct'] <= 0]
        nav_df = pd.DataFrame(self.daily_nav)
        final_nav = nav_df['nav'].iloc[-1]
        total_ret = (final_nav - self.initial_cash) / self.initial_cash

        print("\n" + "=" * 55)
        print("  少妇战法 后卫 — 回测报告")
        print("=" * 55)
        print(f"  交易={len(trades)} | 胜率={len(wins)/len(trades):.1%}")
        print(f"  累计盈亏={sum(t['pnl_pct'] for t in trades):.1%}")
        print(f"  累计金额={sum(t['pnl_amount'] for t in trades):,.0f}")
        if wins: print(f"  平均盈利={np.mean([t['pnl_pct'] for t in wins]):.2%}")
        if losses: print(f"  平均亏损={np.mean([t['pnl_pct'] for t in losses]):.2%}")
        print(f"  总收益率={total_ret:.2%}")

        by_reason = defaultdict(lambda: {'c': 0, 's': 0.0})
        for t in trades:
            by_reason[t['exit_reason']]['c'] += 1
            by_reason[t['exit_reason']]['s'] += t['pnl_pct']
        print(f"\n  按原因:")
        for r, v in sorted(by_reason.items()):
            print(f"    {r:<20} {v['c']:>3}次  平均:{v['s']/v['c']:>+7.1%}")

        by_code = defaultdict(list)
        for t in trades: by_code[t['code']].append(t)
        print(f"\n  按股票 (盈亏排序):")
        ranked = sorted(by_code.items(), key=lambda x: sum(t['pnl_pct'] for t in x[1]), reverse=True)
        for code, ts in ranked:
            total = sum(t['pnl_pct'] for t in ts)
            wr = sum(1 for t in ts if t['pnl_pct'] > 0) / len(ts)
            inst_r = f"{min(t['entry_inst'] for t in ts):.0f}~{max(t['entry_inst'] for t in ts):.0f}"
            print(f"    {code}: {len(ts)}笔 胜率{wr:.0%} 盈亏{total:+.1%} 机构={inst_r}")

        print(f"\n  全部明细:")
        print(f"  {'代码':<8} {'入场':<10} {'出场':<10} {'机构':>5} {'散户':>5} {'入场价':>7} {'出场价':>7} {'盈亏':>7} {'原因'}")
        print(f"  {'-'*78}")
        for t in trades:
            e = str(t['entry_date'])[:10]; x = str(t['exit_date'])[:10]
            print(f"  {t['code']:<8} {e:<10} {x:<10} {t['entry_inst']:>5.0f} {t['entry_retail']:>5.0f} "
                  f"{t['entry_price']:>7.2f} {t['exit_price']:>7.2f} "
                  f"{t['pnl_pct']:>+6.1%} {t['exit_reason']}")


if __name__ == '__main__':
    print("=" * 55)
    print("  少妇战法 后卫 (白酒+煤炭+券商+保险)")
    print(f"  入场: 机构线>80 + 散户线<20 + DIF>0 + 价>BBI")
    print(f"  出场: BBI跌破2天 / 3/4量阴线 / 累计>6%放飞快")
    print(f"  风控: 每周最多2次开仓")
    print("=" * 55)
    d = Defender(CONFIG)
    d.load_data()
    d.run()
    d.report()
