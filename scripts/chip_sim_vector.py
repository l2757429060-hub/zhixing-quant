"""Vectorised one-step-anchored refinement of the aggregate 0AMV model.

Model:  C_hat_t = phi*M_t + lam * C_actual_{t-1} * (1 + alpha + beta * g_t)
Scoring is ONE-STEP-ANCHORED (true previous close), matching the earlier
validated methodology. The whole (phi, lambda, beta, alpha) grid is evaluated
as a single broadcast matrix product — no sequential loop, no process pool.
Multiprocessing is used only for parallel CSV loading.

Also: walk-forward refits every 120d (trailing 500d train), and a damped
per-stock chip variant vectorised across (lambda, beta_r).
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'D:/a-share-quant-selector-main')
AMV_CSV = ROOT / 'reports/compass_amv_extracted_20260905/0AMV_daily.csv'
OUT = ROOT / 'reports/compass_amv_extracted_20260905/vector_refine_result.json'
STOCK_DIRS = ['00', '30', '60', '68']

_CAL = {}


def load_amv():
    rows = {}
    with open(AMV_CSV, encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            rows[r['date']] = (float(r['close']), float(r['amount_raw']) / 1e8)
    return rows


def _cal_init(calendar):
    _CAL['idx'] = {d: i for i, d in enumerate(calendar)}


def _load_one(path):
    idx = _CAL['idx']
    r_vec = np.zeros(len(idx), dtype=np.float32)
    v_vec = np.zeros(len(idx), dtype=np.float32)
    try:
        df = pd.read_csv(path, usecols=['date', 'close', 'volume'])
    except Exception:
        return r_vec, v_vec, 0
    df = df.dropna().drop_duplicates(subset='date').sort_values('date')
    if len(df) < 60:
        return r_vec, v_vec, 0
    df = df[df['date'].isin(idx)]
    if len(df) < 2:
        return r_vec, v_vec, 0
    pos = df['date'].map(idx).to_numpy()
    close = df['close'].to_numpy(dtype=np.float64)
    vol = df['volume'].to_numpy(dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.diff(close) / close[:-1]
    ok = np.isfinite(r) & np.isfinite(close[1:]) & (close[:-1] > 0)
    v = close[1:] * vol[1:]
    okv = ok & np.isfinite(v) & (vol[1:] > 0)
    r_vec[pos[1:][ok]] = r[ok]
    v_vec[pos[1:][okv]] = v[okv]
    return r_vec, v_vec, 1


def parallel_load(calendar):
    import multiprocessing as mp
    import os
    files = []
    for d in STOCK_DIRS:
        files.extend((ROOT / 'data' / d).glob('*.csv'))
    R = np.zeros((len(calendar), len(files)), dtype=np.float32)
    V = np.zeros((len(calendar), len(files)), dtype=np.float32)
    used = 0
    try:
        workers = max(1, min((os.cpu_count() or 4) - 1, 6))
        with mp.get_context('spawn').Pool(workers, initializer=_cal_init, initargs=(calendar,)) as pool:
            for k, (rv, vv, ok) in enumerate(pool.imap_unordered(_load_one, files, chunksize=32)):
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
            rv, vv, ok = _load_one(f)
            if ok:
                R[:, k] = rv
                V[:, k] = vv
                used += 1
    return R, V, used


def param_vectors(phis, lams, betas, alphas):
    phi = np.repeat(np.array(phis, dtype=np.float64), len(lams) * len(betas) * len(alphas))
    lam = np.tile(np.repeat(np.array(lams, dtype=np.float64), len(betas) * len(alphas)), len(phis))
    beta = np.tile(np.repeat(np.array(betas, dtype=np.float64), len(alphas)), len(phis) * len(lams))
    alpha = np.tile(np.array(alphas, dtype=np.float64), len(phis) * len(lams) * len(betas))
    return phi, lam, beta, alpha


def one_step_errors(actual, M, g, phi, lam, beta, alpha, t0, t1):
    """One-step-anchored prediction errors, matrix (days, combos)."""
    cprev = actual[t0 - 1:t1 - 1][:, None]
    mt = M[t0:t1][:, None]
    gt = g[t0:t1][:, None]
    pred = phi[None, :] * mt + lam[None, :] * cprev * (1.0 + alpha[None, :] + beta[None, :] * gt)
    return np.abs(pred - actual[t0:t1][:, None]) / actual[t0:t1][:, None]


def main():
    t0 = time.time()
    amv = load_amv()
    calendar = sorted(d for d in amv if d >= '2019-01-01')
    n = len(calendar)
    M = np.array([amv[d][1] for d in calendar], dtype=np.float64)
    actual = np.array([amv[d][0] for d in calendar], dtype=np.float64)
    print(f'calendar {n}d; parallel loading stocks...', flush=True)
    t1 = time.time()
    R, V, used = parallel_load(calendar)
    print(f'loaded {used} stocks in {time.time()-t1:.0f}s', flush=True)

    tot_v = V.sum(axis=1)
    g_ew = R.mean(axis=1).astype(np.float64)
    g_vw = np.divide((R * V).sum(axis=1), tot_v, out=np.zeros(n), where=tot_v > 0).astype(np.float64)

    split = calendar.index('2025-01-02')
    warm = 130
    phis = [0.72, 0.75, 0.78, 0.82, 0.85, 0.88, 0.91, 0.94, 0.97, 1.0]
    lams = [round(x, 4) for x in np.arange(0.87, 0.9275, 0.0025)]
    betas = [0.5, 0.6, 0.7, 0.8, 0.86, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15]
    alphas = [0.0, 0.0004, 0.0008, 0.0015, 0.002, 0.003]

    best_overall = None
    for gname, g in (('ew', g_ew), ('vw', g_vw)):
        phi, lam, beta, alpha = param_vectors(phis, lams, betas, alphas)
        err = one_step_errors(actual, M, g, phi, lam, beta, alpha, warm, n)
        s = split - warm
        tr = err[:s].mean(axis=0) * 100
        oos = err[s:].mean(axis=0) * 100
        k = int(np.argmin(tr))
        print(f'g={gname}: best train={tr[k]:.3f}% oos={oos[k]:.3f}% '
              f'phi={phi[k]} lam={lam[k]} beta={beta[k]} alpha={alpha[k]}', flush=True)
        if best_overall is None or tr[k] < best_overall[2]:
            best_overall = (gname, k, tr[k], oos[k], (float(phi[k]), float(lam[k]),
                                                       float(beta[k]), float(alpha[k])))
    gname_b, k_b, train_mape, oos_frozen, params_b = best_overall
    phi_b, lam_b, beta_b, alpha_b = params_b
    g_b = g_ew if gname_b == 'ew' else g_vw
    print(f'best: g={gname_b} phi={phi_b} lam={lam_b} beta={beta_b} alpha={alpha_b}', flush=True)

    # closed-loop path with frozen params (supplementary recursive metric + by-year)
    c, preds = actual[warm - 1], np.full(n, np.nan)
    for t in range(warm, n):
        c = phi_b * M[t] + lam_b * c * (1.0 + alpha_b + beta_b * g_b[t])
        preds[t] = c
    rec_err = np.abs(preds[split:] - actual[split:]) / actual[split:]
    by_year = {}
    for y in sorted({d[:4] for d in calendar[warm:]}):
        idx = np.array([i for i, d in enumerate(calendar) if d.startswith(y) and math.isfinite(preds[i])])
        by_year[y] = round(float(np.mean(np.abs(preds[idx] - actual[idx]) / actual[idx]) * 100), 3)

    # ---- walk-forward: refit on trailing 500d every 120d, OOS scored one-step ----
    phi_a, lam_a, beta_a, alpha_a = param_vectors(phis, lams, betas, alphas)
    wf_pooled, fold_lams, fold_rows = [], [], []
    b0 = 500
    while b0 < n - 120:
        s1 = min(b0 + 120, n)
        t0f = max(1, b0 - 500)
        err = one_step_errors(actual, M, g_b, phi_a, lam_a, beta_a, alpha_a, t0f, s1)
        s = b0 - t0f
        tr = err[:s].mean(axis=0) * 100
        k = int(np.argmin(tr))
        oos_fold = err[s:, k].mean() * 100
        wf_pooled.append(oos_fold)
        fold_lams.append(lam_a[k])
        fold_rows.append({'fit_until': calendar[b0 - 1], 'phi': float(phi_a[k]),
                          'lambda': float(lam_a[k]), 'beta': float(beta_a[k]),
                          'alpha': float(alpha_a[k]), 'oos_mape_pct': round(float(oos_fold), 3)})
        b0 += 120
    wf_mape = float(np.mean(wf_pooled))

    # ---- damped per-stock variant (closed-loop, vectorised across combos) ----
    lams_s = [0.86, 0.87, 0.88, 0.89, 0.90, 0.91, 0.92]
    brs = [0.5, 0.7, 0.85, 1.0]
    lam_col = np.array([[l] for l in lams_s for _ in brs], dtype=np.float64)
    br_col = np.array([[b] for _ in lams_s for b in brs], dtype=np.float64)
    Wm = np.divide(V, np.maximum(tot_v, 1e-9)[:, None]).astype(np.float64)
    A = np.zeros((lam_col.shape[0], R.shape[1]), dtype=np.float64)
    oos_sum = np.zeros(lam_col.shape[0])
    oos_n = 0
    for t in range(split - 250, n):
        A = M[t] * Wm[t][None, :] + lam_col * A * (1.0 + br_col * R[t].astype(np.float64))
        if t >= split:
            oos_sum += np.abs(A.sum(axis=1) - actual[t]) / actual[t]
            oos_n += 1
    st_mape = oos_sum / oos_n * 100
    k = int(np.argmin(st_mape))

    result = {
        'engine': 'vectorised one-step-anchored grid (parallel CSV load + broadcast matrix scoring)',
        'runtime_sec': round(time.time() - t0, 1),
        'best_aggregate': {'g_source': gname_b, 'phi': phi_b, 'lambda': lam_b,
                            'beta': beta_b, 'alpha_daily': alpha_b,
                            'train_mape_pct': round(train_mape, 3),
                            'oos_2025_26_one_step_mape_pct': round(oos_frozen, 3),
                            'oos_2025_26_closed_loop_mape_pct': round(float(np.mean(rec_err) * 100), 3),
                            'by_year_closed_loop_mape_pct': by_year},
        'walkforward': {'n_folds': len(fold_lams),
                         'pooled_oos_one_step_mape_pct': round(wf_mape, 3),
                         'lambda_range': [min(fold_lams), max(fold_lams)],
                         'folds': fold_rows},
        'per_stock_damped': {'lambda': lams_s[k // len(brs)], 'beta_r': brs[k % len(brs)],
                              'oos_2025_26_closed_loop_mape_pct': round(float(st_mape[k]), 3)},
        'baseline_comparison': {
            'old_aggregate_index_model': {'single_step': 0.575, 'wf_oos': 0.834,
                                           'holdout_2025_26': 1.556},
            'per_stock_undamped': {'train': 4.343, 'oos_2025_26': 17.77}},
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
