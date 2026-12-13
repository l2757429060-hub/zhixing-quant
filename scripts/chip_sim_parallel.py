"""Multi-core refinement of the aggregate 0AMV model.

Model:  C_t = phi*M_t + lam * C_{t-1} * (1 + alpha + beta * g_t)
Grid over (phi, lambda, beta, alpha) x g_source in {equal-weight, value-weighted}
market return, built from local SH/SZ qfq dailies. Walk-forward refits every
120d on trailing 500d. Also tests the damped per-stock variant. All CPU-parallel.
"""
import csv
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'D:/a-share-quant-selector-main')
AMV_CSV = ROOT / 'reports/compass_amv_extracted_20260905/0AMV_daily.csv'
OUT = ROOT / 'reports/compass_amv_extracted_20260905/parallel_refine_result.json'
STOCK_DIRS = ['00', '30', '60', '68']

_G = {}


def load_amv():
    rows = {}
    with open(AMV_CSV, encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            rows[r['date']] = (float(r['close']), float(r['amount_raw']) / 1e8)
    return rows


# ---------------- worker phase 1: parallel file loading ----------------
_CAL = {}


def _cal_init(calendar):
    _CAL['cal'] = calendar
    _CAL['idx'] = {d: i for i, d in enumerate(calendar)}


def _load_one(path):
    cal = _CAL['cal']
    r_vec = np.zeros(len(cal), dtype=np.float32)
    v_vec = np.zeros(len(cal), dtype=np.float32)
    try:
        df = pd.read_csv(path, usecols=['date', 'close', 'volume'])
    except Exception:
        return path.stem, r_vec, v_vec, 0
    df = df.dropna().drop_duplicates(subset='date').sort_values('date')
    if len(df) < 60:
        return path.stem, r_vec, v_vec, 0
    df = df[df['date'].isin(_CAL['idx'])]
    if len(df) < 2:
        return path.stem, r_vec, v_vec, 0
    idx = df['date'].map(_CAL['idx']).to_numpy()
    close = df['close'].to_numpy(dtype=np.float64)
    vol = df['volume'].to_numpy(dtype=np.float64)
    r = np.diff(close) / close[:-1]
    ok = np.isfinite(r) & np.isfinite(close[1:]) & (close[:-1] > 0)
    v = close[1:] * vol[1:]
    okv = ok & np.isfinite(v) & (vol[1:] > 0)
    r_vec[idx[1:][ok]] = r[ok]
    v_vec[idx[1:][okv]] = v[okv]
    return path.stem, r_vec, v_vec, 1


def parallel_load(calendar):
    files = []
    for d in STOCK_DIRS:
        files.extend((ROOT / 'data' / d).glob('*.csv'))
    n = len(calendar)
    R = np.zeros((n, len(files)), dtype=np.float32)
    V = np.zeros((n, len(files)), dtype=np.float32)
    used = 0
    ctx = mp_context()
    try:
        with ctx.Pool(min(nproc(), 10), initializer=_cal_init, initargs=(calendar,)) as pool:
            for k, (stem, rv, vv, ok) in enumerate(pool.imap_unordered(_load_one, files, chunksize=64)):
                if ok:
                    R[:, k] = rv
                    V[:, k] = vv
                    used += 1
                if k % 1000 == 0:
                    print(f'loaded {k}/{len(files)}', flush=True)
    except Exception as exc:
        print(f'parallel load failed ({exc}); serial fallback', flush=True)
        _cal_init(calendar)
        for k, f in enumerate(files):
            stem, rv, vv, ok = _load_one(f)
            if ok:
                R[:, k] = rv
                V[:, k] = vv
                used += 1
    return R, V, used


# ---------------- worker phase 2: model grids ----------------
_MAT = {}


def _mat_init(Rn, Wn, M, actual, dates):
    _MAT['R'] = Rn
    _MAT['W'] = Wn
    _MAT['M'] = M
    _MAT['act'] = actual
    _MAT['dates'] = dates


def _agg_task(args):
    """Scalar recursion; returns mape (%) on the score slice."""
    phi, lam, beta, alpha, gsrc, s0, s1, sc0, sc1 = args
    g = _MAT['g_' + gsrc]
    M, act = _MAT['M'], _MAT['act']
    c = act[max(0, s0 - 1)]
    errs = []
    for t in range(s0, s1):
        c = phi * M[t] + lam * c * (1.0 + alpha + beta * g[t])
        if sc0 <= t < sc1:
            errs.append(abs(c - act[t]) / act[t])
    if not errs:
        return (*args, float('nan'))
    return (*args, float(np.mean(errs) * 100))


def _stock_task(args):
    """Damped per-stock simulation; returns mape (%) on the score slice."""
    lam, beta_r, s0, s1, sc0, sc1 = args
    R, W, M, act = _MAT['R'], _MAT['W'], _MAT['M'], _MAT['act']
    A = np.zeros(R.shape[1], dtype=np.float64)
    errs = []
    for t in range(s0, s1):
        A = M[t] * W[t] + lam * A * (1.0 + beta_r * R[t])
        if sc0 <= t < sc1:
            errs.append(abs(A.sum() - act[t]) / act[t])
    if not errs:
        return (*args, float('nan'))
    return (*args, float(np.mean(errs) * 100))


def mp_context():
    return __import__('multiprocessing').get_context('spawn')


def nproc():
    return max(1, (os.cpu_count() or 4) - 1)


def run_grid(tasks, fallback_fn):
    if not tasks:
        return []
    try:
        ctx = mp_context()
        with ctx.Pool(nproc(), initializer=_mat_init,
                      initargs=(_MAT['R'], _MAT['W'], _MAT['M'], _MAT['act'], _MAT['dates'])) as pool:
            return list(pool.map(_agg_task, tasks, chunksize=max(1, len(tasks) // (nproc() * 8) or 1)))
    except Exception as exc:
        print(f'parallel grid failed ({exc}); serial fallback', flush=True)
        _mat_init(_MAT['R'], _MAT['W'], _MAT['M'], _MAT['act'], _MAT['dates'])
        return [fallback_fn(t) for t in tasks]


def main():
    t0 = time.time()
    amv = load_amv()
    calendar = sorted(d for d in amv if d >= '2019-01-01')
    M = np.array([amv[d][1] for d in calendar], dtype=np.float64)
    actual = np.array([amv[d][0] for d in calendar], dtype=np.float64)
    print(f'calendar {len(calendar)}d; loading stocks...', flush=True)
    R, V, used = parallel_load(calendar)
    print(f'loaded {used} stocks in {time.time()-t0:.0f}s', flush=True)

    tot_v = V.sum(axis=1)
    g_ew = R.mean(axis=1)
    g_vw = np.divide((R * V).sum(axis=1), tot_v, out=np.zeros(len(calendar)), where=tot_v > 0)
    _MAT['g_ew'] = g_ew
    _MAT['g_vw'] = g_vw
    _MAT['M'] = M
    _MAT['act'] = actual
    _MAT['dates'] = calendar
    _MAT['R'] = R.astype(np.float32)
    _MAT['W'] = np.divide(V, np.maximum(tot_v, 1e-9)[:, None]).astype(np.float32)

    split = calendar.index('2025-01-02')
    warm = 130
    phis = [0.94, 0.97, 1.0, 1.03]
    lams = [round(x, 4) for x in np.arange(0.87, 0.912, 0.0025)]
    betas = [0.7, 0.8, 0.86, 0.9, 0.95, 1.0]
    alphas = [0.0, 0.0008, 0.0015]
    gsrcs = ['ew', 'vw']

    tasks = [(p, l, b, a, g, warm, split, warm, split)
             for g in gsrcs for p in phis for l in lams for b in betas for a in alphas]
    print(f'aggregate grid: {len(tasks)} tasks', flush=True)
    t1 = time.time()
    res = run_grid(tasks, _agg_task)
    best = min(res, key=lambda r: r[-1])
    print(f'grid done in {time.time()-t1:.0f}s; best={best}', flush=True)
    phi_b, lam_b, beta_b, alpha_b, gsrc_b = best[:5]

    # full-path evaluation of best params (serial, cheap)
    g = _MAT['g_' + gsrc_b]
    c, preds = actual[warm - 1], np.full(len(calendar), np.nan)
    for t in range(warm, len(calendar)):
        c = phi_b * M[t] + lam_b * c * (1.0 + alpha_b + beta_b * g[t])
        preds[t] = c
    err = np.abs(preds[split:] - actual[split:]) / actual[split:]
    by_year = {}
    for y in sorted({d[:4] for d in calendar[warm:]}):
        idx = [i for i, d in enumerate(calendar) if d.startswith(y) and math.isfinite(preds[i])]
        by_year[y] = round(float(np.mean(np.abs(preds[idx] - actual[idx]) / actual[idx]) * 100), 3)

    # ---- walk-forward: refit (phi,lam,beta,alpha) on trailing 500d every 120d ----
    wf_tasks = []
    for b0 in range(500, len(calendar) - 120, 120):
        s0, s1 = b0, min(b0 + 120, len(calendar))
        sc0, sc1 = max(warm, b0 - 500), s0
        for p in phis:
            for l in lams:
                for bb in betas:
                    for a in alphas:
                        wf_tasks.append((p, l, bb, a, gsrc_b, s0, s1, sc0, sc1))
    print(f'walk-forward grid: {len(wf_tasks)} tasks', flush=True)
    t2 = time.time()
    wf_res = run_grid(wf_tasks, _agg_task)
    pooled, fold_lams = [], []
    for b0 in range(500, len(calendar) - 120, 120):
        s1 = min(b0 + 120, len(calendar))
        fold = [r for r in wf_res if r[6] == b0 and r[7] == s1]
        bk = min(fold, key=lambda r: r[-1])
        fold_lams.append(bk[1])
        pooled.append(bk[-1])
    walkforward = {'n_folds': len(fold_lams), 'pooled_is_mape_pct': round(float(np.mean(pooled)), 3),
                    'lambda_range': [min(fold_lams), max(fold_lams)]}
    print(f'walk-forward done in {time.time()-t2:.0f}s: {walkforward}', flush=True)

    # ---- damped per-stock variant (parallel) ----
    st_tasks = [(l, br, warm, len(calendar), split, len(calendar))
                for l in [0.86, 0.87, 0.88, 0.89, 0.90, 0.91, 0.92] for br in [0.5, 0.7, 0.85, 1.0]]
    try:
        ctx = mp_context()
        with ctx.Pool(nproc(), initializer=_mat_init,
                      initargs=(_MAT['R'], _MAT['W'], _MAT['M'], _MAT['act'], _MAT['dates'])) as pool:
            st_res = list(pool.map(_stock_task, st_tasks, chunksize=1))
    except Exception as exc:
        print(f'per-stock pool failed ({exc}); serial fallback', flush=True)
        _mat_init(_MAT['R'], _MAT['W'], _MAT['M'], _MAT['act'], _MAT['dates'])
        st_res = [_stock_task(t) for t in st_tasks]
    st_best = min(st_res, key=lambda r: r[-1])

    result = {
        'model': 'C_t = phi*M_t + lam*C_{t-1}*(1+alpha+beta*g_t), g from local SH/SZ stocks',
        'n_cores': nproc(), 'runtime_sec': round(time.time() - t0, 1),
        'best_aggregate': {'phi': phi_b, 'lambda': lam_b, 'beta': beta_b, 'alpha_daily': alpha_b,
                            'g_source': gsrc_b,
                            'train_mape_pct': round(best[-1], 3),
                            'oos_2025_26_mape_pct': round(float(np.mean(err) * 100), 3),
                            'oos_max_err_pct': round(float(np.max(err) * 100), 2),
                            'by_year_mape_pct': by_year},
        'walkforward': walkforward,
        'per_stock_damped': {'lambda': st_best[0], 'beta_r': st_best[1],
                              'train_mape_pct': round(st_best[-1], 3)},
        'baseline_comparison': {
            'old_aggregate': {'single_step': 0.575, 'wf_oos': 0.834, 'holdout_2025_26': 1.556},
            'per_stock_undamped': {'train': 4.343, 'oos_2025_26': 17.77}},
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
