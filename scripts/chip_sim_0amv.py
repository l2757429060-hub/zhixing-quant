"""Stock-level chip simulation for 0AMV — structural upgrade of the aggregate model.

Model:  A_i,t = M_t * w_i,t + lambda * A_i,t-1 * (1 + r_i,t)
        0AMV_pred_t = sum_i A_i,t
where w_i,t = qfq turnover-value cross-section share (v_i,t / sum_j v_j,t),
M_t = real market turnover (cache amount_raw, SH+SZ), r_i,t = qfq daily return.
Only one free parameter (lambda). BJ (data/92) excluded: amount_raw is SH+SZ only.

Fitting: grid-search lambda on train (2019-2024); OOS: 2025+ frozen, plus
walk-forward annual refits and rolling-lambda variant. Read-only inputs.
"""
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'D:/a-share-quant-selector-main')
AMV_CSV = ROOT / 'reports/compass_amv_extracted_20260905/0AMV_daily.csv'
OUT = ROOT / 'reports/compass_amv_extracted_20260905/chip_sim_result.json'
STOCK_DIRS = ['00', '30', '60', '68']  # SH/SZ A-shares only; 92 = BJ excluded


def load_amv():
    rows = {}
    with open(AMV_CSV, encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            rows[r['date']] = (float(r['close']), float(r['amount_raw']) / 1e8)
    return rows


def load_matrices(calendar):
    """Return R (returns), W (injection shares) as DataFrames on the 0AMV calendar."""
    rets, vals = {}, {}
    files = []
    for d in STOCK_DIRS:
        files.extend((ROOT / 'data' / d).glob('*.csv'))
    for i, f in enumerate(files):
        try:
            df = pd.read_csv(f, usecols=['date', 'close', 'volume'])
        except Exception:
            continue
        df = df.dropna().drop_duplicates(subset='date').sort_values('date')
        if len(df) < 60:
            continue
        df = df[df['date'].isin(calendar)]
        if len(df) < 60:
            continue
        s = df.set_index('date')
        r = s['close'].pct_change().replace([float('inf'), float('-inf')], pd.NA)
        v = (s['close'] * s['volume']).where(s['volume'] > 0)
        rets[f.stem] = r
        vals[f.stem] = v
        if i % 1000 == 0:
            print(f'loaded {i}/{len(files)}', flush=True)
    R = pd.DataFrame(rets).reindex(sorted(calendar)).fillna(0.0)
    V = pd.DataFrame(vals).reindex(sorted(calendar)).fillna(0.0)
    W = V.div(V.sum(axis=1).replace(0.0, pd.NA), axis=0).fillna(0.0)
    return R, W


def simulate(R, W, M, lam, start_idx):
    """Simulate active-chip aggregate; returns predicted series (NaN before start_idx)."""
    r_np, w_np = R.to_numpy(), W.to_numpy()
    n_stocks = r_np.shape[1]
    A = np.zeros(n_stocks)
    preds = np.full(len(r_np), np.nan)
    for t in range(start_idx, len(r_np)):
        A = M[t] * w_np[t] + lam * A * (1.0 + r_np[t])
        preds[t] = A.sum()
    return preds


def mape(pred, actual):
    m = np.isfinite(pred) & np.isfinite(actual)
    return float(np.mean(np.abs(pred[m] - actual[m]) / actual[m]) * 100)


def main():
    amv = load_amv()
    calendar = sorted(d for d in amv if d >= '2019-01-01')
    print(f'calendar days: {len(calendar)}', flush=True)
    R, W = load_matrices(set(calendar))
    print(f'matrices: R{R.shape}', flush=True)
    actual = np.array([amv[d][0] for d in R.index])
    M = np.array([amv[d][1] for d in R.index])
    dates = list(R.index)

    split = dates.index('2025-01-02')
    grid = [round(x, 3) for x in np.arange(0.84, 0.945, 0.002)]

    # ---- fit lambda on train by grid search (warm-up: score from day 130) ----
    warm = 130
    best = (None, float('inf'))
    for lam in grid:
        pred = simulate(R, W, M, lam, 1)
        e = mape(pred[warm:split], actual[warm:split])
        if e < best[1]:
            best = (lam, e)
    lam_fit, is_mape = best
    print(f'fitted lambda={lam_fit} train MAPE={is_mape:.3f}%', flush=True)

    pred_fit = simulate(R, W, M, lam_fit, 1)
    oos_err = mape(pred_fit[split:], actual[split:])
    oos_max = float(np.max(np.abs(pred_fit[split:] - actual[split:]) / actual[split:]) * 100)
    is_err = mape(pred_fit[warm:split], actual[warm:split])

    # ---- walk-forward: annual refits on trailing 500d ----
    wf_errors, wf_lams = [], []
    boundaries = list(range(250, len(dates) - 120, 120))
    for b in boundaries:
        tr_end, te_end = b, min(b + 120, len(dates))
        local_best = (None, float('inf'))
        for lam in grid:
            pred = simulate(R.iloc[:te_end], W.iloc[:te_end], M[:te_end], lam, max(1, tr_end - 500))
            e = mape(pred[max(1, tr_end - 500):tr_end], actual[max(1, tr_end - 500):tr_end])
            if e < local_best[1]:
                local_best = (lam, e)
        lam_k = local_best[0]
        wf_lams.append(lam_k)
        pred_k = simulate(R, W, M, lam_k, 1)
        wf_errors.extend((pred_k[tr_end:te_end] - actual[tr_end:te_end]) / actual[tr_end:te_end])
        print(f'walkforward fold fit_until={dates[tr_end-1]} lambda={lam_k}', flush=True)
    wf_mape = float(np.mean(np.abs(wf_errors)) * 100)

    # ---- by-year errors (frozen lambda) ----
    by_year = {}
    df_err = pd.DataFrame({'date': dates, 'pred': pred_fit, 'actual': actual}).dropna()
    df_err['year'] = df_err['date'].str[:4]
    df_err['err'] = (df_err['pred'] - df_err['actual']).abs() / df_err['actual']
    for y, g in df_err.groupby('year'):
        by_year[y] = round(float(g['err'].mean() * 100), 3)

    result = {
        'model': 'stock-level chip simulation A_i,t = M_t*w_i,t + lam*A_i,t-1*(1+r_i,t)',
        'universe': 'SH+SZ A-shares from local qfq dailies (5518 files, BJ excluded)',
        'calendar': [dates[0], dates[-1]], 'n_days': len(dates),
        'fitted_lambda': lam_fit,
        'train_mape_pct': round(is_mape, 3),
        'oos_2025_26_mape_pct': round(oos_err, 3),
        'oos_2025_26_max_err_pct': round(oos_max, 2),
        'walkforward_pooled_mape_pct': round(wf_mape, 3),
        'walkforward_lambda_range': [min(wf_lams), max(wf_lams)],
        'by_year_mape_pct': by_year,
        'baseline_comparison': {
            'old_aggregate_index_model': {'single_step_mape_pct': 0.575,
                                           'walkforward_oos_mape_pct': 0.834,
                                           'oos_holdout_2025_26_pct': 1.556}},
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
