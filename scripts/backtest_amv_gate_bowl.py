#!/usr/bin/env python
"""0AMV 闸门 × 碗口(B1) 双层过滤组合回测 + 多空线铁律降回撤检验.

复用项目回测引擎（BacktestEngine），子类注入：
  1) amv gate : 闸门 OFF 时不产生新入场信号；闸门由 ON 翻 OFF 当日开盘强平全部持仓
  2) bullbear : 持仓期连续 2 天收盘跌破多空线 -> 开盘清仓（铁律变体开关）

Variants（同一引擎/数据/指标，仅 flag 不同，规避数据不一致）:
  V0 = 原生 B1（无闸门无铁律）       —— 基线
  V1 = 闸门 + B1碗口（双层过滤入场） —— 闸门OFF空仓不参与
  V2 = V1 + 多空线2日清仓铁律        —— 检验铁律能否再降回撤
数据:腾讯qfq(与盘中一致)，2019-07-01 评估起点(留指标预热)，2026-09-04 止。
0AMV 取自缓存真值; 闸门 = 峰值拖曳-2.3%离场 / 低点反弹+4%入场, 无未来函数.
"""
import sys, json, time
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd

from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine, exit_decision, sell_date_allowed

AMV_CSV = 'reports/compass_amv_extracted_20260905/0AMV_daily.csv'
OUT = 'reports/compass_amv_extracted_20260905/gate_bowl_combo_result.json'


def load_amv_map():
    import csv as _csv
    rows = {}
    with open(AMV_CSV, encoding='utf-8') as fh:
        for r in _csv.DictReader(fh):
            rows[pd.Timestamp(r['date']).date()] = float(r['close'])
    return rows


def build_gate_state(amv_dates, closes, entry_pct=0.04, exit_pct=0.023):
    gate, on, trough = {}, False, closes[0]
    peak = 0.0
    for d, c in zip(amv_dates, closes):
        if not on:
            trough = min(trough, c)
            if c >= trough * (1 + entry_pct):
                on, peak = True, c
        else:
            peak = max(peak, c)
            if c <= peak * (1 - exit_pct):
                on, trough = False, c
        # gate state decided at THIS day's close -> effective exposure from NEXT day
        gate[d] = 1 if on else 0
    return gate


class AmvGateEngine(BacktestEngine):
    """引擎子类: 0AMV 闸门 + 多空线2日铁律（flags 控制）."""

    def __init__(self, *args, gate_map=None, disable_risk_breaker=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate_map = gate_map or {}
        self.gate_dates = sorted(gate_map.keys())
        self.gate_entries = True      # OFF时不开新仓
        self.gate_force_exit = True   # ON->OFF 开盘强平
        self.bullbear_rule = False    # 连续2日跌破多空线清仓
        self._prev_gate = None
        if disable_risk_breaker:
            # 生产熔断语义（回撤>15%/单日>3%后整轮冻结）会污染长窗口策略对比；
            # 对比回测中禁用，只保留规则本身的离场逻辑。
            self.max_drawdown_limit = 1.0
            self.daily_loss_limit = 1.0

    def _gate_on(self, today):
        """暴露日 d 用最近一个已知 AMV 收盘日的闸门状态(前一日收盘已知)."""
        day = pd.Timestamp(today).date()
        gd = [x for x in self.gate_dates if x < day]
        if not gd:
            return 1
        return self.gate_map[gd[-1]]

    def _on_bar(self, idx, today, strategies):
        if self.gate_entries and not self._gate_on(today):
            return
        super()._on_bar(idx, today, strategies)

    def _before_trading(self, today, strategies=None):
        super()._before_trading(today, strategies)
        now = self._gate_on(today)
        if self._prev_gate is None:
            self._prev_gate = now
        elif self.gate_force_exit and self._prev_gate == 1 and now == 0:
            # 闸门翻OFF: 开盘强平剩余持仓（用户: 只在闸门ON区间交易）
            for pos in list(self.positions):
                cur = self._get_row(pos.code, today)
                if cur and sell_date_allowed(pos.entry_date, today):
                    self._close_position(pos, today, cur.get('open', cur.get('close', 0)), 'amv_gate_off')
        self._prev_gate = now
        if not self.bullbear_rule:
            return
        # 多空线铁律: 连续2天收盘跌破多空线 -> 开盘清仓
        for pos in list(self.positions):
            cur = self._get_row(pos.code, today)
            if not cur or not sell_date_allowed(pos.entry_date, today):
                continue
            c1 = cur.get('close', 0)
            bb1 = cur.get('bull_bear_line', 0) or 0
            _, prev = self._rows(pos.code, today)
            if prev is None:
                continue
            c0 = prev.get('close', 0)
            bb0 = prev.get('bull_bear_line', 0) or 0
            if bb1 > 0 and bb0 > 0 and c1 < bb1 and c0 < bb0:
                self._close_position(pos, today, cur.get('open', c1), 'below_bullbear_2d')


def perf_from_nav(nav_dates, navs, split_date=None):
    navs = np.asarray(navs, dtype=float)
    if len(navs) < 2:
        return None
    n = navs / navs[0]
    years = (len(navs) - 1) / 244.0
    rets = np.diff(n) / n[:-1]
    peak = np.maximum.accumulate(n)
    dd = float(np.max(1 - n / peak) * 100)
    cagr = (n[-1] ** (1 / years) - 1) * 100 if n[-1] > 0 else 0.0
    vol = float(np.std(rets, ddof=1) * np.sqrt(244) * 100) if len(rets) > 2 else 0.0
    sharpe = (float(np.mean(rets)) / float(np.std(rets, ddof=1)) * np.sqrt(244)) if np.std(rets, ddof=1) > 0 else 0.0
    out = {'cagr_pct': round(cagr, 2), 'max_drawdown_pct': round(dd, 2),
           'ann_vol_pct': round(vol, 2), 'sharpe': round(sharpe, 2),
           'end_nav': round(float(n[-1]), 3), 'days': len(navs)}
    if split_date:
        idx = next((i for i, d in enumerate(nav_dates) if d >= pd.Timestamp(split_date)), None)
        if idx and idx > 1:
            pre = perf_from_nav(nav_dates[:idx], navs[:idx])
            post = perf_from_nav(nav_dates[idx:], navs[idx:])
            out['sub_2019_2024'] = pre
            out['sub_2025_2026'] = post
    return out


def main():
    t0 = time.time()
    amv_map = load_amv_map()
    adates, acloses = sorted(amv_map), [amv_map[d] for d in sorted(amv_map)]
    gate = build_gate_state(adates, acloses)
    print(f'AMV gate ready: {len(gate)} days', flush=True)

    names = json.load(open('data/stock_names.json', encoding='utf-8'))
    import random
    rng = random.Random(42)
    by_prefix = {}
    for c in sorted(names.keys()):
        by_prefix.setdefault(c[:2], []).append(c)
    samples = []
    for p in ('00', '30', '60', '68'):
        samples.extend(rng.sample(by_prefix[p], min(25, len(by_prefix[p]))))
    print(f'universe: {len(samples)} stocks (seed42, 25/prefix)', flush=True)

    mgr = CSVManager('data')
    strategy = BowlReboundStrategy()
    engine = AmvGateEngine(gate_map=gate, disable_risk_breaker=True,
                           initial_cash=1_000_000,
                           max_positions=10, position_size=0.10)
    engine.load_data(mgr, samples, '2019-01-02', '2026-09-04', [strategy],
                     evaluation_start='2019-07-01')
    engine.precompute_indicators([strategy])
    print(f'engine ready: {len(engine.data)} stocks, {len(engine.trading_days)} trading days '
          f'({time.time()-t0:.0f}s)', flush=True)

    results = {}
    for name, gate_e, gate_f, bb in (('V0_baseline', False, False, False),
                                     ('V1_gate_bowl', True, True, False),
                                     ('V2_gate_bowl_bullbear', True, True, True)):
        engine.gate_entries, engine.gate_force_exit, engine.bullbear_rule = gate_e, gate_f, bb
        engine.reset_run_state()
        engine.run([strategy])
        sm = engine.summary()
        nav_dates = [pd.Timestamp(r['date']) for r in engine.daily_nav]
        navs = [r['nav'] for r in engine.daily_nav]
        perf = perf_from_nav(nav_dates, navs, split_date='2025-01-02')
        reasons = {}
        for t in engine.closed_trades:
            r = getattr(t, 'exit_reason', None) or 'other'
            reasons[r] = reasons.get(r, 0) + 1
        results[name] = {
            'summary': {k: sm.get(k) for k in ('total_return', 'sharpe_ratio',
                                                'max_drawdown', 'total_trades',
                                                'win_rate', 'final_value')},
            'perf': perf,
            'exit_reasons': reasons,
        }
        print(f'{name}: trades={sm.get("total_trades")} sharpe={sm.get("sharpe_ratio")} '
              f'perf={perf} ({time.time()-t0:.0f}s)', flush=True)

    # 铁律收益贡献: V2 与 V1 的比较在 perf 中; 附市场闸门参考
    out = {
        'runtime_sec': round(time.time() - t0, 1),
        'design': 'V0=B1碗口基线; V1=0AMV闸门ON才入场+翻OFF开盘强平; V2=V1+多空线连续2日跌破清仓',
        'gate_params': {'entry_pct': 4.0, 'exit_pct': 2.3, 'mode': 'peak_trailing'},
        'engine': 'hold_days=10 take_profit=0.15 stop_loss=-0.04 max_pos=10 size=10%',
        'results': results,
        'reference_market_gate_2019_2026': {'gate_on_equal_weight_index': {
            'cagr_pct': 19.48, 'max_drawdown_pct': 13.98, 'sharpe': 1.41},
            'buy_hold_index': {'cagr_pct': 14.50, 'max_drawdown_pct': 32.36, 'sharpe': 0.74}},
    }
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
