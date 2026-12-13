"""Backtest the user's 0AMV market-timing gate on the true cache series.

Rule (as stated by the user):
  ENTRY : active MV rises >= 4%   (from its post-exit trailing low)
  EXIT  : active MV falls  > 2.3% (variants: from entry anchor / from running peak)
  Trade only while the gate is ON.

No look-ahead: signal computed on close of day t, exposure starts with day t+1
return. State machine runs from 1993 so the 2019 entry state is realistic;
PnL is computed on 2019-2026.09 using the local equal-weight market index.
Includes a 5x5 sensitivity grid around the user's (4%, 2.3%).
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
OUT = ROOT / 'reports/compass_amv_extracted_20260905/gate_backtest_result.json'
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


def gate_state(amv_dates, amv_close, entry_pct, exit_pct, exit_mode):
    """Run the gate state machine over the FULL 1993-2026 series.

    Returns gate array aligned to amv_dates (1=ON after close of that day,
    i.e. exposure applies from next day's return).
    entry : close >= trough_since_exit * (1 + entry_pct)
    exit  : close <= anchor * (1 - exit_pct)
            anchor = entry close (mode='entry') or running peak since entry (mode='peak')
    """
    gate = np.zeros(len(amv_dates), dtype=np.int8)
    state_on = False
    trough = amv_close[0]
    anchor = 0.0
    for i, c in enumerate(amv_close):
        if not state_on:
            trough = min(trough, c)
            if c >= trough * (1.0 + entry_pct):
                state_on = True
                anchor = c if exit_mode == 'entry' else c
        else:
            if exit_mode == 'peak':
                anchor = max(anchor, c)
            if c <= anchor * (1.0 - exit_pct):
                state_on = False
                trough = c
        gate[i] = 1 if state_on else 0
    return gate


def perf(daily_ret):
    eq = np.cumprod(1.0 + daily_ret)
    n_years = len(daily_ret) / 244.0
    total = eq[-1]
    cagr = total ** (1.0 / n_years) - 1.0 if n_years > 0 and total > 0 else float('nan')
    peak = np.maximum.accumulate(eq)
    mdd = float(np.max(1.0 - eq / peak))
    vol = float(np.std(daily_ret, ddof=1) * math.sqrt(244))
    sharpe = float(np.mean(daily_ret) / np.std(daily_ret, ddof=1) * math.sqrt(244)) if np.std(daily_ret, ddof=1) > 0 else float('nan')
    return {'total_return_pct': round((total - 1) * 100, 1), 'cagr_pct': round(cagr * 100, 2),
            'max_drawdown_pct': round(mdd * 100, 2), 'ann_vol_pct': round(vol * 100, 2),
            'sharpe': round(sharpe, 2)}


def evaluate(gate_full, gate_idx_map, mkt_ret, eval_idx, dates_eval):
    """Gate aligned to evaluation calendar: exposure on day t uses gate[t-1] (no look-ahead)."""
    gate_eval = np.array([gate_full[gate_idx_map[d]] for d in dates_eval])
    exposure = np.zeros(len(dates_eval), dtype=np.float64)
    exposure[1:] = gate_eval[:-1]          # signal at close t -> exposure during t+1
    gated = mkt_ret * exposure
    on_mask = exposure > 0
    entries = 0
    prev = 0
    for gv in gate_eval:
        if gv == 1 and prev == 0:
            entries += 1
        prev = gv
    res = {'gated': perf(gated), 'buy_hold': perf(mkt_ret),
           'time_in_market_pct': round(float(on_mask.mean()) * 100, 1),
           'n_switches': entries}
    # entry quality: forward 5/20d market return on entry days
    for h in (5, 20):
        fw = []
        for t in range(len(dates_eval) - 1):
            if gate_eval[t] == 1 and (t == 0 or gate_eval[t - 1] == 0) and t + h < len(mkt_ret):
                fw.append(mkt_ret[t + 1:t + 1 + h].sum())
        all_fw = [mkt_ret[t + 1:t + 1 + h].sum() for t in range(len(mkt_ret) - h)]
        res[f'entry_fwd{h}d_mean_pct'] = round(float(np.mean(fw)) * 100, 3) if fw else None
        res[f'uncond_fwd{h}d_mean_pct'] = round(float(np.mean(all_fw)) * 100, 3)
    return res, gate_eval, gated


def main():
    t0 = time.time()
    amv = load_amv()
    amv_dates = sorted(amv)
    amv_close = np.array([amv[d][0] for d in amv_dates], dtype=np.float64)
    print(f'AMV series: {len(amv_dates)} rows, {amv_dates[0]} -> {amv_dates[-1]}', flush=True)

    # evaluation calendar (local market index)
    eval_cal = sorted(d for d in amv if d >= '2019-01-01')
    gate_idx_map = {d: amv_dates.index(d) for d in eval_cal}
    M = None
    R, V, used = parallel_load(eval_cal)
    n = len(eval_cal)
    mkt_ret = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        mkt_ret[t] = float(R[t].mean())
    print(f'market index ready: {used} stocks, {n} days', flush=True)

    split = eval_cal.index('2025-01-02')
    out = {'runtime_sec': round(time.time() - t0, 1),
           'user_params': {'entry_pct': 4.0, 'exit_pct': 2.3}}

    for mode in ('entry', 'peak'):
        gate = gate_state(amv_dates, amv_close, 0.04, 0.023, mode)
        res, gate_eval, gated = evaluate(gate, gate_idx_map, mkt_ret, eval_cal, eval_cal)
        # sub-periods
        res['is_2019_2024'] = perf(gated[:split])
        res['is_2019_2024_bh'] = perf(mkt_ret[:split])
        res['oos_2025_26'] = perf(gated[split:])
        res['oos_2025_26_bh'] = perf(mkt_ret[split:])
        out[f'mode_{mode}'] = res
        print(f'mode={mode}: gated CAGR={res["gated"]["cagr_pct"]}% MDD={res["gated"]["max_drawdown_pct"]}% '
              f'| BH CAGR={res["buy_hold"]["cagr_pct"]}% MDD={res["buy_hold"]["max_drawdown_pct"]}% '
              f'| in-market={res["time_in_market_pct"]}%', flush=True)

    # ---- sensitivity grid (mode=peak; CAGR/MDD per combo, full 2019+ window) ----
    sens = []
    for ep in (0.02, 0.03, 0.04, 0.05, 0.06):
        row = []
        for xp in (0.015, 0.02, 0.023, 0.03, 0.035):
            gate = gate_state(amv_dates, amv_close, ep, xp, 'peak')
            gate_eval = np.array([gate[gate_idx_map[d]] for d in eval_cal])
            exposure = np.zeros(n)
            exposure[1:] = gate_eval[:-1]
            p = perf(mkt_ret * exposure)
            row.append({'entry': ep * 100, 'exit': xp * 100,
                         'cagr_pct': p['cagr_pct'], 'mdd_pct': p['max_drawdown_pct'],
                         'time_in_pct': round(float((exposure > 0).mean()) * 100, 1)})
        sens.append(row)
    out['sensitivity_peak_mode'] = sens

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
