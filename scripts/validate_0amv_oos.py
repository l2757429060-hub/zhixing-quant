"""Out-of-sample (anti-overfitting) validation for the reverse-engineered 0AMV formula.

Model:  C_t = M_t + lambda * C_{t-1} * (1 + alpha + beta * r_mkt_t)
Validation battery (all read-only):
  A. Per-year implied-lambda stability (1993-2026, index-free).
  B. Time-based holdout: fit 2019-2024, test 2025-2026.09 (~20 months OOS).
  C. Walk-forward: expanding train, 120-day OOS chunks, pooled errors.
  D. Permutation falsification: shuffled market returns / shuffled M_t / lagged g.
Local equal-weight market index is built from data/{00,30,60,68,92} qfq dailies.
"""
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(r'D:/a-share-quant-selector-main')
AMV_CSV = ROOT / 'reports/compass_amv_extracted_20260905/0AMV_daily.csv'
OUT = ROOT / 'reports/compass_amv_extracted_20260905/oos_validation.json'
MARKET_DIRS = ['00', '30', '60', '68', '92']


def load_amv():
    rows = {}
    with open(AMV_CSV, encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            rows[r['date']] = (float(r['close']), float(r['amount_raw']) / 1e8)
    return rows


def build_equal_weight_index():
    """Equal-weight mean of per-stock daily qfq returns, 2019+."""
    sum_ret, cnt = pd.Series(dtype=float), pd.Series(dtype=int)
    files = []
    for d in MARKET_DIRS:
        files.extend((ROOT / 'data' / d).glob('*.csv'))
    for i, f in enumerate(files):
        try:
            df = pd.read_csv(f, usecols=['date', 'close'])
        except Exception:
            continue
        df = df.dropna().drop_duplicates(subset='date').sort_values('date')
        if len(df) < 60:
            continue
        r = df['close'].pct_change()
        r.index = df['date'].values
        r = r.iloc[1:].replace([float('inf'), float('-inf')], pd.NA).dropna()
        if r.empty:
            continue
        sum_ret = sum_ret.add(r, fill_value=0.0)
        cnt = cnt.add(r.notna().astype(int), fill_value=0)
        if i % 1000 == 0:
            print(f'index build {i}/{len(files)}', flush=True)
    valid = cnt[cnt > 500].index
    return (sum_ret[valid] / cnt[valid]).to_dict()


def lambda_series(amv):
    out = []
    dates = sorted(amv)
    for a, b in zip(dates, dates[1:]):
        C, Cp = amv[b][0], amv[a][0]
        M = amv[b][1]
        if Cp > 0:
            out.append((b, (C - M) / Cp))
    return out


def fit(rows):
    """rows: list of (date, C_t, C_prev, M_t, r_t). Returns (lam, alpha, beta)."""
    lam0 = statistics.mean((C - M) / Cp for _, C, Cp, M, _ in rows)
    pairs = [(r, ((C - M) / Cp) / lam0 - 1) for _, C, Cp, M, r in rows
             if math.isfinite(r) and math.isfinite((C - M) / Cp)]
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    beta = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom > 1e-12 else 0.0
    alpha = my - beta * mx
    return lam0, alpha, beta


def one_step_errors(rows, lam, alpha, beta):
    errs = []
    for _, C, Cp, M, r in rows:
        pred = M + lam * Cp * (1 + alpha + beta * r)
        errs.append((pred - C) / C)
    return errs


def mape(errs):
    return statistics.mean(abs(e) for e in errs) * 100


def recursive_errors(rows, lam, alpha, beta, seed_C):
    errs, c = [], seed_C
    for _, C, Cp, M, r in rows:
        pred = M + lam * c * (1 + alpha + beta * r)
        errs.append((pred - C) / C)
        c = pred
    return errs


def main():
    random.seed(42)
    amv = load_amv()
    print('building equal-weight index...', flush=True)
    ew = build_equal_weight_index()
    print(f'index days: {len(ew)}', flush=True)

    # ---- A. per-year lambda stability (index-free) ----
    lam_all = lambda_series(amv)
    by_year = defaultdict(list)
    for d, l in lam_all:
        by_year[d[:4]].append(l)
    yearly = {y: {'mean': round(statistics.mean(v), 4),
                  'std': round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
                  'n': len(v)} for y, v in sorted(by_year.items())}
    full = [l for _, l in lam_all]
    print('A done', flush=True)

    # ---- assemble model rows where local index exists (true 0AMV-adjacent pairs) ----
    amv_dates = sorted(amv)
    dates_set = set(amv_dates)
    rows = []
    for a, b in zip(amv_dates, amv_dates[1:]):
        if a in ew and b in ew and b[:4] >= '2019':
            vals = (amv[b][0], amv[a][0], amv[b][1], ew[b])
            if all(math.isfinite(v) and v == v for v in vals):
                rows.append((b, *vals))
    print(f'model rows: {len(rows)} ({rows[0][0]} -> {rows[-1][0]})', flush=True)

    # ---- B. holdout: train 2019-2024, test 2025+ ----
    train = [r for r in rows if r[0] < '2025-01-01']
    test = [r for r in rows if r[0] >= '2025-01-01']
    lam, alpha, beta = fit(train)
    is_err = one_step_errors(train, lam, alpha, beta)
    oos_err = one_step_errors(test, lam, alpha, beta)
    oos_rec = recursive_errors(test, lam, alpha, beta, train[-1][1])
    holdout = {
        'train_window': [train[0][0], train[-1][0]], 'test_window': [test[0][0], test[-1][0]],
        'params': {'lambda': round(lam, 4), 'alpha_daily': round(alpha, 5), 'beta_ew_index': round(beta, 3)},
        'is_one_step_mape_pct': round(mape(is_err), 3),
        'oos_one_step_mape_pct': round(mape(oos_err), 3),
        'oos_one_step_max_err_pct': round(max(abs(e) for e in oos_err) * 100, 2),
        'oos_recursive_mape_pct': round(mape(oos_rec), 3),
        'degradation_ratio_oos_over_is': round(mape(oos_err) / mape(is_err), 2),
    }
    print('B done', holdout, flush=True)

    # ---- C. walk-forward: expanding train, 120-day OOS chunks from 2020 ----
    pooled, folds = [], []
    step = 120
    i0 = next(i for i, r in enumerate(rows) if r[0] >= '2020-01-01')
    start = i0
    while start + step < len(rows):
        tr = rows[:start]
        te = rows[start:start + step]
        l, a, b = fit(tr)
        e = one_step_errors(te, l, a, b)
        pooled.extend(e)
        folds.append({'fit_until': tr[-1][0], 'lambda': round(l, 4), 'beta': round(b, 3),
                      'oos_mape_pct': round(mape(e), 3)})
        start += step
    walkforward = {'n_folds': len(folds), 'pooled_oos_mape_pct': round(mape(pooled), 3),
                   'lambda_range': [min(f['lambda'] for f in folds), max(f['lambda'] for f in folds)],
                   'folds': folds}
    print('C done', flush=True)

    # ---- D. permutation falsification on holdout test window ----
    actual = mape(oos_err)
    null_shuffle_r, null_shuffle_m, null_lag = [], [], []
    rs = [r[4] for r in test]
    ms = [r[3] for r in test]
    for _ in range(200):
        rs_perm = rs[:]
        random.shuffle(rs_perm)
        rows_perm = [(t[0], t[1], t[2], t[3], rp) for t, rp in zip(test, rs_perm)]
        null_shuffle_r.append(mape(one_step_errors(rows_perm, lam, alpha, beta)))
        ms_perm = ms[:]
        random.shuffle(ms_perm)
        rows_perm = [(t[0], t[1], t[2], mp, t[4]) for t, mp in zip(test, ms_perm)]
        null_shuffle_m.append(mape(one_step_errors(rows_perm, lam, alpha, beta)))
    # lagged price factor
    rows_lag = [(t[0], t[1], t[2], t[3], prev_r) for t, prev_r in zip(test, [test[0][4]] + [x[4] for x in test[:-1]])]
    lag_mape = mape(one_step_errors(rows_lag, lam, alpha, beta))
    permutation = {
        'actual_oos_mape_pct': round(actual, 3),
        'shuffle_price_factor': {'null_mean_pct': round(statistics.mean(null_shuffle_r), 3),
                                  'p_value': round(sum(1 for x in null_shuffle_r if x <= actual) / len(null_shuffle_r), 4)},
        'shuffle_turnover_injection': {'null_mean_pct': round(statistics.mean(null_shuffle_m), 3),
                                        'p_value': round(sum(1 for x in null_shuffle_m if x <= actual) / len(null_shuffle_m), 4)},
        'lagged_price_factor_mape_pct': round(lag_mape, 3),
    }
    print('D done', flush=True)

    result = {
        'yearly_lambda': yearly,
        'full_history_lambda': {'mean': round(statistics.mean(full), 4),
                                 'std': round(statistics.stdev(full), 4), 'n': len(full)},
        'holdout_2025_2026': holdout,
        'walkforward_2020_2026': walkforward,
        'permutation': permutation,
        'notes': ['Equal-weight qfq index built from 5518 local stock files; '
                  'beta is against this index, not the Compass internal index.',
                  'All errors are one-step (true previous close) unless labeled recursive.'],
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'yearly_lambda'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    sys.exit(main())
