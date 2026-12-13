"""Read-only model audit. No fitting on the final holdout, no trading writes.

Corrected EW uses adjacent-calendar valid closes only; missing/ambiguous dates
are excluded, never replaced with zero. This is NOT a historical PIT universe.
Run from the repository root with the repository Python environment.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARAMS = (.75, .9225, 1.05, .002)


def available_returns(frame, calendar):
    frame = frame[['date', 'close']].copy()
    duplicate = frame['date'].duplicated(keep=False)
    ambiguous = set(frame.loc[duplicate, 'date'])
    frame = frame.loc[~duplicate].set_index('date')
    close = pd.to_numeric(frame['close'], errors='coerce').reindex(calendar).to_numpy(dtype=float, copy=True)
    close[~np.isfinite(close) | (close <= 0)] = np.nan
    with np.errstate(invalid='ignore', divide='ignore'):
        returns = np.r_[np.nan, close[1:] / close[:-1] - 1]
    return returns, len(ambiguous)


def predict(actual, amount, g, params, start, end, recursive):
    phi, lam, beta, alpha = params
    result = np.full(len(actual), np.nan)
    previous = actual[start - 1]
    for t in range(start, end):
        result[t] = phi * amount[t] + lam * previous * (1 + alpha + beta * g[t])
        previous = result[t] if recursive else actual[t]
    return result


def gate(returns):
    active = False
    states = []
    for value in returns:
        if np.isfinite(value):
            if value >= .04:
                active = True
            elif value < -.023:
                active = False
        states.append(active)
    return np.array(states)


def metrics(actual, predicted, start, end, recursive, seed):
    previous = np.r_[np.nan, actual[:-1]]
    predicted_previous = np.r_[np.nan, predicted[:-1]] if recursive else previous
    if recursive:
        predicted_previous[seed] = actual[seed - 1]
    truth = actual / previous - 1
    estimate = predicted / predicted_previous - 1
    sl = slice(start, end)
    out = {'days': end-start,
           'mape_pct': float(np.mean(abs(predicted[sl]/actual[sl]-1))*100),
           'return_mae_pct': float(np.mean(abs(estimate[sl]-truth[sl]))*100)}
    for name, condition in [('entry', lambda x: x >= .04), ('exit', lambda x: x < -.023)]:
        y, p = condition(truth[sl]), condition(estimate[sl])
        out[name] = dict(actual=int(y.sum()), predicted=int(p.sum()),
                         correct=int((y&p).sum()), missed=int((y&~p).sum()),
                         false=int((~y&p).sum()))
    out['gate_mismatch_days'] = int(np.sum(
        gate(truth[seed:end])[start-seed:] != gate(estimate[seed:end])[start-seed:]))
    return out


def fold_bounds(n):
    for start in range(500, n, 120):
        yield max(1, start-500), start, min(start+120, n)


def main():
    import chip_sim_vector as original
    data = original.load_amv()
    dates = sorted(d for d in data if d >= '2019-01-01')
    n = len(dates)
    actual = np.array([data[d][0] for d in dates])
    amount = np.array([data[d][1] for d in dates])
    files = sorted(p for d in original.STOCK_DIRS for p in (ROOT/'data'/d).glob('*.csv'))
    original._cal_init(dates)
    legacy = np.zeros((n, len(files)), dtype=np.float32)
    total = np.zeros(n)
    counts = np.zeros(n, dtype=int)
    duplicates = failed = changed_files = 0
    for k, path in enumerate(files):
        before = path.stat()
        legacy[:, k] = original._load_one(path)[0]
        try:
            r, dup = available_returns(pd.read_csv(path, usecols=['date', 'close']), dates)
            ok = np.isfinite(r)
            total[ok] += r[ok]
            counts[ok] += 1
            duplicates += dup
        except (ValueError, OSError, pd.errors.ParserError):
            failed += 1
        after = path.stat()
        changed_files += (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
        if k % 1500 == 0:
            print(f'Loading {k}/{len(files)}', flush=True)
    if changed_files or failed or np.any(counts[1:] == 0):
        raise RuntimeError(f'Invalid audit inputs: changed={changed_files}, failed={failed}, zero coverage={np.sum(counts[1:]==0)}')
    corrected = np.divide(total, counts, out=np.full(n, np.nan), where=counts > 0)
    split, warm = dates.index('2025-01-02'), 130
    result = {'limitations': ['Current surviving stock universe, not PIT.',
                             'Amount input still comes from original Compass cache.',
                             'Holdout has already been inspected; no new blind test.',
                             'Signals known after close; not an execution or profit backtest.'],
              'files': len(files), 'duplicate_stock_dates_excluded': duplicates,
              'coverage': {dates[i]: int(counts[i]) for i in [1, warm, split, n-1]},
              'fixed_parameters': PARAMS, 'sources': {}}
    phi, lam, beta, alpha = original.param_vectors(
        [.72,.75,.78,.82,.85,.88,.91,.94,.97,1],
        [round(x,4) for x in np.arange(.87,.9275,.0025)],
        [.5,.6,.7,.8,.86,.9,.95,1,1.05,1.1,1.15],
        [0,.0004,.0008,.0015,.002,.003])
    for name, g in [('legacy_zero_filled', legacy.mean(axis=1).astype(float)),
                    ('available_adjacent', corrected)]:
        source = {}
        for recursive in [False, True]:
            pred = predict(actual, amount, g, PARAMS, warm, n, recursive)
            source['fixed_recursive' if recursive else 'fixed_anchored'] = metrics(actual,pred,split,n,recursive,warm)
        # New audit starts a separate recursive path at each fold using only
        # its last training truth. No truth resets inside that test fold.
        folds = []
        for train, start, end in fold_bounds(n):
            err = original.one_step_errors(actual,amount,g,phi,lam,beta,alpha,train,start)
            k = int(np.argmin(err.mean(axis=0)))
            params = tuple(float(v[k]) for v in (phi,lam,beta,alpha))
            row = dict(start=dates[start], end=dates[end-1], params=params)
            for recursive in [False,True]:
                pred = predict(actual,amount,g,params,start,end,recursive)
                row['recursive' if recursive else 'anchored'] = metrics(actual,pred,start,end,recursive,start)
            folds.append(row)
        source['folds'] = folds
        source['walkforward'] = {mode: float(sum(f[mode]['mape_pct']*f[mode]['days'] for f in folds)/sum(f[mode]['days'] for f in folds)) for mode in ['anchored','recursive']}
        source['fold_gate_note'] = 'Each fold starts closed for both series; fixed-path gate mismatch is continuous.'
        result['sources'][name] = source
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
