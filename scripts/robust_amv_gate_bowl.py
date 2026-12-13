#!/usr/bin/env python
"""0AMV 闸门×碗口 组合回测 — 稳健性升级版.

相对 backtest_amv_gate_bowl.py 的升级：
  1) 宇宙 500 只（125/前缀，seed42），评估窗 2021-01-01 → 2026-09-04
  2) 铁律改为无前视：按"截至昨日收盘"连续 N 日跌破多空线 → 今日开盘离场
     （原实现用当日收盘信号当开盘执行，属轻微未来函数，已修正）
  3) 敏感性矩阵：闸门 (4%,2.3%)/(3%,2%)/(5%,3%) × 铁律 2日/3日
  4) 摩擦敏感性：佣金 0.06% + 滑点 0.4%（×2）
口径与主脚本一致（1M、10仓×10%、hold10/-4%/+15%、qfq、收盘信号次日开盘成交）。
"""
import sys, json, time
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd

from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine, sell_date_allowed
from utils.execution_policy import strategy_key
from backtest_amv_gate_bowl import load_amv_map, build_gate_state, perf_from_nav

OUT = 'reports/compass_amv_extracted_20260905/gate_bowl_robust_result.json'


class RobustEngine(BacktestEngine):
    """闸门 + 无前视多空线铁律（bullbear_days 参数化）+ 信号预过滤短路."""

    def __init__(self, *args, gate_map=None, disable_risk_breaker=True,
                 bullbear_days=2, rule_enabled=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate_map = gate_map or {}
        self.gate_dates = sorted(gate_map.keys())
        self.bullbear_days = bullbear_days
        self.rule_enabled = rule_enabled
        self._prev_gate = None
        if disable_risk_breaker:
            self.max_drawdown_limit = 1.0
            self.daily_loss_limit = 1.0

    def _gate_on(self, today):
        day = pd.Timestamp(today).date()
        gd = [x for x in self.gate_dates if x < day]
        return self.gate_map[gd[-1]] if gd else 1

    def _on_bar(self, idx, today, strategies):
        if not self._gate_on(today):
            return
        super()._on_bar(idx, today, strategies)

    def _get_signals(self, strategy, today):
        """预过滤短路：先查当日索引行（O(1)）验证 B1 必要条件（碗口/近线类别 +
        近 M 日放量阳线 abnormal），失败即跳过该股 —— 与全量 select_stocks 输出
        逐笔一致，但把 495 只的每日全帧复制降到 ~2-8%。"""
        results = []
        cap = self.max_positions - len(self.positions) - len(self.pending_orders)
        if cap <= 0:
            return results
        for code, df_ind in self.indicators.items():
            row = self._get_row(code, today)
            if not row:
                continue
            if not (row.get('fall_in_bowl') or row.get('near_short_trend')
                    or row.get('near_duokong')):
                continue
            if not row.get('abnormal'):
                continue
            mask = df_ind['date'] <= today
            if mask.sum() < 60:
                continue
            df_view = df_ind[mask].copy().iloc[::-1].reset_index(drop=True)
            try:
                signals = strategy.select_stocks(df_view, code)
            except Exception:
                continue
            if signals:
                for s in signals:
                    s['code'] = code
                    s['strategy'] = strategy_key(strategy)
                results.extend(signals)
                if len(results) >= cap:
                    break
        return results

    def _below_streak(self, code, today):
        """截至昨日（不含今日）收盘连续收盘跌破多空线的天数；停牌日跳过不计."""
        streak = 0
        for d in reversed(self.trading_days):
            if pd.Timestamp(d) >= pd.Timestamp(today):
                continue
            row = self._get_row(code, d)
            if row is None:
                continue
            bb = row.get('bull_bear_line', 0) or 0
            c = row.get('close', 0)
            if bb > 0 and c < bb:
                streak += 1
            else:
                break
            if streak >= self.bullbear_days:
                break
        return streak

    def _before_trading(self, today, strategies=None):
        super()._before_trading(today, strategies)
        now = self._gate_on(today)
        if self._prev_gate is None:
            self._prev_gate = now
        elif self._prev_gate == 1 and now == 0:
            for pos in list(self.positions):
                cur = self._get_row(pos.code, today)
                if cur and sell_date_allowed(pos.entry_date, today):
                    self._close_position(pos, today, cur.get('open', cur.get('close', 0)),
                                         'amv_gate_off')
        self._prev_gate = now
        if not self.rule_enabled:
            return
        for pos in list(self.positions):
            if sell_date_allowed(pos.entry_date, today) and \
                    self._below_streak(pos.code, today) >= self.bullbear_days:
                cur = self._get_row(pos.code, today)
                if cur:
                    self._close_position(pos, today, cur.get('open', cur.get('close', 0)),
                                         'below_bullbear_2d')


def main():
    t0 = time.time()
    amv_map = load_amv_map()
    adates, acloses = sorted(amv_map), [amv_map[d] for d in sorted(amv_map)]
    gate_cfgs = {'g44': (0.04, 0.023), 'g32': (0.03, 0.02), 'g53': (0.05, 0.03)}
    gates = {k: build_gate_state(adates, acloses, *v) for k, v in gate_cfgs.items()}

    names = json.load(open('data/stock_names.json', encoding='utf-8'))
    import random
    rng = random.Random(42)
    by_prefix = {}
    for c in sorted(names.keys()):
        by_prefix.setdefault(c[:2], []).append(c)
    samples = []
    for p in ('00', '30', '60', '68'):
        samples.extend(rng.sample(by_prefix[p], min(125, len(by_prefix[p]))))
    print(f'universe: {len(samples)} stocks', flush=True)

    mgr = CSVManager('data')
    strategy = BowlReboundStrategy()
    base = dict(gate_map=gates['g44'], disable_risk_breaker=True, initial_cash=1_000_000,
                max_positions=10, position_size=0.10)
    # 首次加载建指标基线；其余引擎复用同一份已算 indicators/data
    engine = RobustEngine(**base)
    engine.load_data(mgr, samples, '2019-01-02', '2026-09-04', [strategy],
                     evaluation_start='2021-01-01')
    engine.precompute_indicators([strategy])
    print(f'engine ready: {len(engine.data)} stocks, {len(engine.trading_days)} days '
          f'({time.time()-t0:.0f}s)', flush=True)
    shared_data = engine.data
    shared_indicators = engine.indicators

    def make_engine(gmap, **over):
        e = RobustEngine(**{**base, 'gate_map': gmap, **over})
        e.data = shared_data
        e.indicators = shared_indicators
        e.trading_days = list(engine.trading_days)
        e.evaluation_start = pd.Timestamp('2021-01-01')
        return e

    def run_one(tag, e, snapshot=None):
        if snapshot is not None and tag in snapshot.get('results', {}):
            print(f'{tag}: SKIP (断点已存在)', flush=True)
            return snapshot['results'][tag]
        t_run = time.time()
        e.reset_run_state()
        e.run([strategy])
        nav_dates = [pd.Timestamp(r['date']) for r in e.daily_nav]
        navs = [r['nav'] for r in e.daily_nav]
        perf = perf_from_nav(nav_dates, navs, split_date='2025-01-02')
        reasons = {}
        for t in e.closed_trades:
            r = getattr(t, 'exit_reason', None) or 'other'
            reasons[r] = reasons.get(r, 0) + 1
        res = {'trades': len(e.closed_trades), 'perf': perf, 'exit_reasons': reasons}
        print(f'{tag}: {time.time()-t_run:.0f}s trades={res["trades"]} '
              f'CAGR={perf["cagr_pct"] if perf else "-"}% MDD={perf["max_drawdown_pct"] if perf else "-"}% '
              f'Sharpe={perf["sharpe"] if perf else "-"} ({time.time()-t0:.0f}s)', flush=True)
        if snapshot is not None:
            snapshot['results'][tag] = res
            snapshot['done_tags'].append(tag)
            json.dump(snapshot, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        return res

    snap = {'results': {}, 'done_tags': []}
    try:
        prev = json.load(open(OUT, encoding='utf-8'))
        if 'results' in prev:
            snap = {'results': prev['results'], 'done_tags': prev.get('done_tags', [])}
            print(f'断点恢复: 已有 {len(snap["results"])} 组', flush=True)
    except Exception:
        pass
    # 1) 基线（无闸门=空map恒ON；无铁律）
    v0 = make_engine({})
    v0.rule_enabled = False
    run_one('V0_baseline', v0, snap)
    # 2) 闸门敏感性 × 铁律开/关（无前视2日）
    for g in ('g32', 'g44', 'g53'):
        ge = make_engine(gates[g])
        ge.rule_enabled = False
        run_one(f'V1_{g}', ge, snap)
        ge2 = make_engine(gates[g])
        ge2.rule_enabled, ge2.bullbear_days = True, 2
        run_one(f'V2_{g}_2d', ge2, snap)
    # 3) 铁律 3 日变体（g44）
    ge3 = make_engine(gates['g44'])
    ge3.rule_enabled, ge3.bullbear_days = True, 3
    run_one('V2_g44_3d', ge3, snap)
    # 4) 摩擦 ×2（佣金0.06%、滑点0.4%）
    for tag, enabled in (('V1', False), ('V2', True)):
        gfx = make_engine(gates['g44'], commission=0.0006, slippage=0.004)
        gfx.rule_enabled, gfx.bullbear_days = enabled, 2
        run_one(f'{tag}_g44_friction2', gfx, snap)

    snap.update({
        'runtime_sec': round(time.time() - t0, 1),
        'universe_n': len(samples),
        'window': ['2021-01-01', '2026-09-04'],
        'lookahead_fix': 'bullbear rule now uses closes strictly before today (no future info)',
    })
    snap.pop('done_tags', None)
    json.dump(snap, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(json.dumps(snap, ensure_ascii=False, indent=2)[:3000])


if __name__ == '__main__':
    main()
