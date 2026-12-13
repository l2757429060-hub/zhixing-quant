#!/usr/bin/env python
"""0AMV 闸门分层离场规则回测（用户 2026-09-05 规则精化）。

规则：闸门(0AMV峰值拖曳-2.3%)翻 OFF 瞬间——
  · 浮盈 ≥3% 且昨日收盘未跌破多空线的仓位：开盘卖一半（落袋），余下续持
  · 其余仓位：开盘全部清仓（保持"只在闸门ON区间交易"框架）
余下半仓后续离场（分档线）：
  · S1 口径：连续 2 日收盘跌破多空线 → 全卖（铁律同口径）
  · S2 口径：价格在短期趋势线上方时按趋势线判定（连续2日收盘跌破短期趋势线
    →全卖），跌回双线之间则按多空线判定（连续2日跌破→全卖）
回测对照：robust 矩阵 V1_g44（3.80%/17.6%/0.50, 500只/2021-2026）为参考基。
"""
import sys, json, time
sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import robust_amv_gate_bowl as rb
from backtest.engine import BacktestEngine, sell_date_allowed
from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager

OUT = 'reports/compass_amv_extracted_20260905/gate_trim_result.json'


class TrimEngine(rb.RobustEngine):
    """分层离场：闸门翻OFF时赢家(+3%且未破线)减半续持，其余清仓。"""

    def __init__(self, *args, trim_pnl=0.03, tier='bb', **kwargs):
        super().__init__(*args, **kwargs)
        self.trim_pnl = trim_pnl
        self.tier = tier            # 'bb' | 'trend'

    def _partial_exit(self, pos, date, open_price):
        shares = (pos.remaining_shares // 2 // 100) * 100
        if shares <= 0:
            return False
        self._partial_close(pos, date, open_price, shares, 'amv_gate_off_half')
        pos.trim_gate = True
        return True

    def _last_rows(self, code, today, k=2):
        rows = []
        for d in reversed(self.trading_days):
            if pd.Timestamp(d) >= pd.Timestamp(today):
                continue
            row = self._get_row(code, d)
            if row is None:
                continue
            rows.append(row)
            if len(rows) >= k:
                break
        return rows

    def _below_line_2d(self, code, today):
        """连续2日（严格早于today）收盘低于其当日的分档线。"""
        rows = self._last_rows(code, today, 2)
        if len(rows) < 2:
            return False
        for row in rows:
            c = row.get('close', 0)
            bb = row.get('bull_bear_line', 0) or 0
            tr = row.get('short_term_trend', 0) or 0
            if bb <= 0:
                return False
            if self.tier == 'trend' and c > tr:
                line = tr
            else:
                line = bb
            if not (c < line):
                return False
        return True

    def _before_trading(self, today, strategies=None):
        BacktestEngine._before_trading(self, today, strategies)
        now = self._gate_on(today)
        if self._prev_gate is None:
            self._prev_gate = now
        elif self._prev_gate == 1 and now == 0:
            # 闸门翻OFF：分层处置
            for pos in list(self.positions):
                cur = self._get_row(pos.code, today)
                if not cur or not sell_date_allowed(pos.entry_date, today):
                    continue
                open_p = cur.get('open', cur.get('close', 0))
                pnl = open_p / pos.entry_price - 1.0 if pos.entry_price > 0 else -1.0
                prev_rows = self._last_rows(pos.code, today, 1)
                ok_structure = bool(prev_rows) and (
                    prev_rows[0].get('close', 0) > (prev_rows[0].get('bull_bear_line', 0) or 0))
                if pnl >= self.trim_pnl and ok_structure:
                    if not self._partial_exit(pos, today, open_p):
                        self._close_position(pos, today, open_p, 'amv_gate_off')
                else:
                    self._close_position(pos, today, open_p, 'amv_gate_off')
        self._prev_gate = now
        # 续持余仓：分档线 2 日跌破 → 全卖（其余仓位走引擎自带离场）
        for pos in list(self.positions):
            if getattr(pos, 'trim_gate', False) and sell_date_allowed(pos.entry_date, today):
                if self._below_line_2d(pos.code, today):
                    cur = self._get_row(pos.code, today)
                    if cur:
                        self._close_position(pos, today, cur.get('open', cur.get('close', 0)),
                                             'below_tier_2d')


def main():
    t0 = time.time()
    amv_map = rb.load_amv_map()
    adates, acloses = sorted(amv_map), [amv_map[d] for d in sorted(amv_map)]
    gates = {'g44': rb.build_gate_state(adates, acloses, 0.04, 0.023)}

    names = json.load(open('data/stock_names.json', encoding='utf-8'))
    import random
    rng = random.Random(42)
    by_prefix = {}
    for c in sorted(names.keys()):
        by_prefix.setdefault(c[:2], []).append(c)
    samples = []
    for p in ('00', '30', '60', '68'):
        samples.extend(rng.sample(by_prefix[p], min(125, len(by_prefix[p]))))

    mgr = CSVManager('data')
    strategy = BowlReboundStrategy()
    engine = TrimEngine(gate_map=gates['g44'], disable_risk_breaker=True,
                        initial_cash=1_000_000, max_positions=10, position_size=0.10)
    engine.load_data(mgr, samples, '2019-01-02', '2026-09-04', [strategy],
                     evaluation_start='2021-01-01')
    engine.precompute_indicators([strategy])
    print(f'engine ready: {len(engine.data)} stocks ({time.time()-t0:.0f}s)', flush=True)

    def make(tier='bb', commission=0.0003, slippage=0.002):
        e = TrimEngine(gate_map=gates['g44'], disable_risk_breaker=True, tier=tier,
                       initial_cash=1_000_000, max_positions=10, position_size=0.10,
                       commission=commission, slippage=slippage)
        e.data = engine.data
        e.indicators = engine.indicators
        e.trading_days = list(engine.trading_days)
        e.evaluation_start = pd.Timestamp('2021-01-01')
        return e

    def run_one(tag, e):
        t_run = time.time()
        e._prev_gate = None
        e.reset_run_state()
        e.run([strategy])
        nav_dates = [pd.Timestamp(r['date']) for r in e.daily_nav]
        navs = [r['nav'] for r in e.daily_nav]
        perf = rb.perf_from_nav(nav_dates, navs, split_date='2025-01-02')
        reasons = {}
        half_n = 0
        for t in e.closed_trades:
            r = getattr(t, 'exit_reason', None) or 'other'
            reasons[r] = reasons.get(r, 0) + 1
            half_n += len(getattr(t, 'partial_exits', []))
        res = {'trades': len(e.closed_trades), 'half_sells': half_n,
               'perf': perf, 'exit_reasons': reasons}
        print(f'{tag}: {time.time()-t_run:.0f}s trades={res["trades"]} half={half_n} '
              f'CAGR={perf["cagr_pct"]}% MDD={perf["max_drawdown_pct"]}% '
              f'Sharpe={perf["sharpe"]} OOS_S={perf["sub_2025_2026"]["sharpe"]}', flush=True)
        return res

    snap = {'results': {}, 'done': []}
    try:
        prev = json.load(open(OUT, encoding='utf-8'))
        if 'results' in prev:
            snap = {'results': prev['results'], 'done': prev.get('done', [])}
    except Exception:
        pass

    def maybe(tag, e):
        if tag in snap['results']:
            print(f'{tag}: SKIP (已有)', flush=True)
            return snap['results'][tag]
        res = run_one(tag, e)
        snap['results'][tag] = res
        snap['done'].append(tag)
        json.dump(snap, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        return res

    for tier in ('bb', 'trend'):
        maybe(f'S1_trim_{tier}', make(tier=tier))
    maybe('S1_trim_bb_friction2', make(tier='bb', commission=0.0006, slippage=0.004))

    snap.pop('done', None)
    snap.update({'runtime_sec': round(time.time() - t0, 1),
                 'window': ['2021-01-01', '2026-09-04'],
                 'rule': 'gate-off: pnl>=3% & above-bullbear -> sell half, keep rest; '
                         'else full close. Remainder exits: 2d below tier line (bb|trend)',
                 'reference_V1_g44': {'cagr_pct': 3.80, 'max_drawdown_pct': 17.62, 'sharpe': 0.50}})
    json.dump(snap, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(json.dumps(snap, ensure_ascii=False, indent=2)[:2500])


if __name__ == '__main__':
    main()
