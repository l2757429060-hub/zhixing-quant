#!/usr/bin/env python
"""0AMV 闸门×碗口 稳健性矩阵 — 多进程版（用满 CPU）。

每个 worker 进程独立加载引擎数据一次（归档 ~27s），随后串行执行分到的
变体任务；10 个变体并行于 N 个 worker，避免跨进程序列化大对象
（此前教训：80MB initargs 即 MemoryError；引擎数据数百 MB 不可传参）。

变体任务: tag -> (gate_key|'none', rule_enabled, bullbear_days, commission, slippage)
"""
import sys, json, time, multiprocessing as mp, os
sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import robust_amv_gate_bowl as rb  # RobustEngine, load_amv_map, build_gate_state, perf_from_nav
from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager

OUT = 'reports/compass_amv_extracted_20260905/gate_bowl_robust_result.json'
LOG = 'logs/robust_gate_mp.log'
GATE_CFGS = {'g32': (0.03, 0.02), 'g44': (0.04, 0.023), 'g53': (0.05, 0.03)}

VARIANTS = [
    ('V0_baseline', 'none', False, 2, 0.0003, 0.002),
    ('V1_g32', 'g32', False, 2, 0.0003, 0.002),
    ('V1_g44', 'g44', False, 2, 0.0003, 0.002),
    ('V1_g53', 'g53', False, 2, 0.0003, 0.002),
    ('V2_g32_2d', 'g32', True, 2, 0.0003, 0.002),
    ('V2_g44_2d', 'g44', True, 2, 0.0003, 0.002),
    ('V2_g53_2d', 'g53', True, 2, 0.0003, 0.002),
    ('V2_g44_3d', 'g44', True, 3, 0.0003, 0.002),
    ('V1_g44_friction2', 'g44', False, 2, 0.0006, 0.004),
    ('V2_g44_friction2', 'g44', True, 2, 0.0006, 0.004),
]

_W = {}


def _worker_init(gate_maps, sample_codes):
    _W['t0'] = time.time()
    mgr = CSVManager('data')
    engine = rb.RobustEngine(gate_map={}, disable_risk_breaker=True,
                             initial_cash=1_000_000, max_positions=10, position_size=0.10)
    engine.load_data(mgr, sample_codes, '2019-01-02', '2026-09-04',
                     [BowlReboundStrategy()], evaluation_start='2021-01-01')
    strategy = BowlReboundStrategy()
    engine.precompute_indicators([strategy])
    _W['engine'] = engine
    _W['strategy'] = strategy
    _W['gates'] = gate_maps
    print(f'[worker {os.getpid()}] ready: {len(engine.data)} stocks '
          f'({time.time()-_W["t0"]:.0f}s)', flush=True)


def _run_variant(task):
    tag, gkey, rule_on, days, commission, slippage = task
    engine = _W['engine']
    engine.gate_map = _W['gates'][gkey] if gkey != 'none' else {}
    engine.gate_dates = sorted(engine.gate_map)
    engine.rule_enabled = rule_on
    engine.bullbear_days = days
    engine.commission = commission
    engine.slippage = slippage
    engine._prev_gate = None          # 跨任务残留的闸门状态必须清零
    engine.reset_run_state()
    engine.run([_W['strategy']])
    nav_dates = [pd.Timestamp(r['date']) for r in engine.daily_nav]
    navs = [r['nav'] for r in engine.daily_nav]
    perf = rb.perf_from_nav(nav_dates, navs, split_date='2025-01-02')
    reasons = {}
    for t in engine.closed_trades:
        r = getattr(t, 'exit_reason', None) or 'other'
        reasons[r] = reasons.get(r, 0) + 1
    res = {'trades': len(engine.closed_trades), 'perf': perf, 'exit_reasons': reasons}
    print(f'[worker {os.getpid()}] DONE {tag}: trades={res["trades"]} '
          f'CAGR={perf["cagr_pct"] if perf else "-"}% MDD={perf["max_drawdown_pct"] if perf else "-"}% '
          f'Sharpe={perf["sharpe"] if perf else "-"} ({time.time()-_W["t0"]:.0f}s)', flush=True)
    return tag, res


def main():
    t0 = time.time()
    amv_map = rb.load_amv_map()
    adates, acloses = sorted(amv_map), [amv_map[d] for d in sorted(amv_map)]
    gates = {k: rb.build_gate_state(adates, acloses, *v) for k, v in GATE_CFGS.items()}

    names = json.load(open('data/stock_names.json', encoding='utf-8'))
    import random
    rng = random.Random(42)
    by_prefix = {}
    for c in sorted(names.keys()):
        by_prefix.setdefault(c[:2], []).append(c)
    samples = []
    for p in ('00', '30', '60', '68'):
        samples.extend(rng.sample(by_prefix[p], min(125, len(by_prefix[p]))))
    print(f'universe: {len(samples)}; variants: {len(VARIANTS)}; workers: ', flush=True)

    workers = max(1, min(5, (os.cpu_count() or 4) - 1))
    print(workers, flush=True)
    results = {}
    ctx = mp.get_context('spawn')
    try:
        with ctx.Pool(workers, initializer=_worker_init, initargs=(gates, samples)) as pool:
            for tag, res in pool.imap_unordered(_run_variant, VARIANTS, chunksize=1):
                results[tag] = res
                done = sorted(results.keys())
                json.dump({'done': done, 'results': results},
                          open(OUT + '.partial', 'w', encoding='utf-8'),
                          ensure_ascii=False, indent=2)
    except Exception as exc:
        print(f'pool error: {exc}', flush=True)
        raise

    out = {
        'runtime_sec': round(time.time() - t0, 1),
        'workers': workers,
        'universe_n': len(samples),
        'window': ['2021-01-01', '2026-09-04'],
        'lookahead_fix': 'bullbear rule uses closes strictly before today (no future info)',
        'gate_cfgs': GATE_CFGS,
        'results': {tag: results[tag] for tag, *_ in VARIANTS},
    }
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'ALL DONE in {time.time()-t0:.0f}s -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
