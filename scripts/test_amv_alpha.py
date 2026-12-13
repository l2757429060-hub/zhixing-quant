"""Market-timing alpha test for the 0AMV (active market value) series.

Question: does the active-MV series predict future equal-weight market returns?
Features (all from the 0AMV cache series + its turnover input):
  amv_ret_1/5/10/20 : N-day change of active MV
  div_20            : 20d active-MV change minus 20d market return (divergence)
  act_ratio         : M_t / C_t (turnover-to-active-MV ratio)
  ma250_dev         : C_t / MA250(C_t) - 1
Target: forward 1/5/10/20d equal-weight market return (local index, 2019+).
Tests: time-series RankIC (IS 2019-2024, OOS 2025-2026.09), non-overlapping
t-stats, IS-quintile buckets applied to OOS. Read-only.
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
OUT = ROOT / 'reports/compass_amv_extracted_20260905/alpha_test_result.json'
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


def spearman(x, y):
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if len(rx) < 3 or np.std(rx) == 0 or np.std(ry) == 0:
        return float('nan')
    return float(np.corrcoef(rx, ry)[0, 1])


def rank_ic_series(x, y, window):
    """Rolling non-overlapping Spearman IC using `window` consecutive pairs."""
    ics = []
    for s in range(0, len(x) - window + 1, window):
        ics.append(spearman(x[s:s + window], y[s:s + window]))
    return [i for i in ics if math.isfinite(i)]


def main():
    t0 = time.time()
    amv = load_amv()
    calendar = sorted(d for d in amv if d >= '2019-01-01')
    n = len(calendar)
    C = np.array([amv[d][0] for d in calendar], dtype=np.float64)
    M = np.array([amv[d][1] for d in calendar], dtype=np.float64)
    print(f'calendar {n}d; loading stocks for market index...', flush=True)
    R, V, used = parallel_load(calendar)
    print(f'loaded {used} stocks in {time.time()-t0:.0f}s', flush=True)
    mkt = np.ones(n, dtype=np.float64)
    for t in range(1, n):
        mkt[t] = mkt[t - 1] * (1.0 + float(R[t].mean()))

    # ---- features ----
    feats = {}
    for lb in (1, 5, 10, 20):
        f = np.full(n, np.nan)
        f[lb:] = C[lb:] / C[:-lb] - 1.0
        feats[f'amv_ret_{lb}'] = f
    mkt_ret = np.full(n, np.nan)
    mkt_ret[20:] = mkt[20:] / mkt[:-20] - 1.0
    feats['div_20'] = feats['amv_ret_20'] - mkt_ret
    feats['act_ratio'] = M / C
    ma250 = pd.Series(C).rolling(250).mean().to_numpy()
    f = np.full(n, np.nan)
    f[249:] = C[249:] / ma250[249:] - 1.0
    feats['ma250_dev'] = f

    horizons = (1, 5, 10, 20)
    split = calendar.index('2025-01-02')
    warm = 260
    results = {}
    for fname, f in feats.items():
        for h in horizons:
            fwd = np.full(n, np.nan)
            fwd[:n - h] = mkt[h:] / mkt[:n - h] - 1.0
            valid = np.array([math.isfinite(f[i]) and math.isfinite(fwd[i]) for i in range(n)])
            is_idx = [i for i in range(warm, split) if valid[i]]
            oos_idx = [i for i in range(split, n - h) if valid[i]]
            is_ic = spearman([f[i] for i in is_idx], [fwd[i] for i in is_idx])
            oos_ic = spearman([f[i] for i in oos_idx], [fwd[i] for i in oos_idx])
            # non-overlapping sampling for honest t-stat
            step = max(h, 5)
            is_no = list(range(is_idx[0], is_idx[-1] - step + 1, step))
            oos_no = list(range(oos_idx[0], oos_idx[-1] - step + 1, step))
            ic_no_is = rank_ic_series([f[i] for i in is_no], [fwd[i] for i in is_no], 20)
            ic_no_oos = rank_ic_series([f[i] for i in oos_no], [fwd[i] for i in oos_no], 12)

            def tstat(vals):
                if len(vals) < 3 or statistics_stdev(vals) == 0:
                    return float('nan')
                return statistics_mean(vals) / (statistics_stdev(vals) / math.sqrt(len(vals)))

            def statistics_mean(v):
                return float(np.mean(v))

            def statistics_stdev(v):
                return float(np.std(v, ddof=1))

            # IS quintile buckets -> OOS mean forward return per bucket
            is_f = np.array([f[i] for i in is_idx])
            edges = np.quantile(is_f, [0.2, 0.4, 0.6, 0.8])
            q_oos = []
            for q in range(5):
                lo = -np.inf if q == 0 else edges[q - 1]
                hi = np.inf if q == 4 else edges[q]
                sel = [fwd[i] for i in oos_idx if lo <= f[i] < hi]
                q_oos.append(round(float(np.mean(sel)) * 100, 3) if sel else None)
            results[f'{fname}|h{h}'] = {
                'is_rank_ic': round(is_ic, 4),
                'oos_rank_ic': round(oos_ic, 4),
                'is_ic_t_nonoverlap': round(tstat(ic_no_is), 2),
                'oos_ic_t_nonoverlap': round(tstat(ic_no_oos), 2),
                'oos_quintile_fwd_pct_q1_to_q5': q_oos,
            }

    summary = {
        'runtime_sec': round(time.time() - t0, 1),
        'window': {'is': [calendar[warm], calendar[split - 1]],
                    'oos': [calendar[split], calendar[-1]]},
        'note': 'Target = future equal-weight market return (timing). '
                 'Non-overlap t-stats sample every max(h,5)d to curb overlap autocorrelation.',
        'tests': results,
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
