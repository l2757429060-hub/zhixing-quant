"""Reverse-engineer 0AMV: fit the chip-decay recurrence against real index data.

Model hypothesis:  C_t = M_t + lambda * C_{t-1} * (1 + g_t)
  C = 0AMV close (yi yuan), M = market turnover (amount_raw / 1e8),
  g_t = price-marking factor approximated by a linear mix of SSE/SZSE index returns.
Read-only; writes a JSON result for the report.
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(r'D:/a-share-quant-selector-main/reports/compass_amv_extracted_20260905')


def load_index(name):
    out = {}
    with open(ROOT / name, encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            d = row['date']
            iso = f'{d[:4]}-{d[4:6]}-{d[6:8]}' if '-' not in d else d
            out[iso] = float(row['close'])
    return out


def main():
    lam_rows = json.load(open(ROOT / 'lambda_series.json', encoding='utf-8'))
    lam_by_date = {r['date']: r['lam'] for r in lam_rows}
    sh = load_index('index_sh_000001.csv')
    sz = load_index('index_sz_399106.csv')
    csi = load_index('index_csi_000985.csv')
    dates = sorted(d for d in lam_by_date if d in sh and d in sz and d in csi)
    prev = {d: max(x for x in sh if x < d) for d in dates}

    def ret(series, d):
        return series[d] / series[prev[d]] - 1

    rows = []
    for d in dates:
        rows.append({'date': d, 'lam': lam_by_date[d],
                     'r_sh': ret(sh, d), 'r_sz': ret(sz, d), 'r_csi': ret(csi, d)})
    base = statistics.mean(r['lam'] for r in rows)
    for r in rows:
        r['chip_ret'] = r['lam'] / base - 1

    def ols(xs, ys):
        n = len(ys)
        if len(xs[0]) == 1:
            mx = statistics.mean(x[0] for x in xs)
            my = statistics.mean(ys)
            b = sum((x[0]-mx)*(y-my) for x, y in zip(xs, ys)) / sum((x[0]-mx)**2 for x in xs)
            a = my - b*mx
            pred = [a + b*x[0] for x in xs]
        else:
            means = [statistics.mean(x[i] for x in xs) for i in (0, 1)]
            s11 = sum((x[0]-means[0])**2 for x in xs)
            s22 = sum((x[1]-means[1])**2 for x in xs)
            s12 = sum((x[0]-means[0])*(x[1]-means[1]) for x in xs)
            t1 = sum((x[0]-means[0])*(y-statistics.mean(ys)) for x, y in zip(xs, ys))
            t2 = sum((x[1]-means[1])*(y-statistics.mean(ys)) for x, y in zip(xs, ys))
            det = s11*s22 - s12*s12
            b1 = (s22*t1 - s12*t2)/det
            b2 = (s11*t2 - s12*t1)/det
            a = statistics.mean(ys) - b1*means[0] - b2*means[1]
            pred = [a + b1*x[0] + b2*x[1] for x in xs]
            b = [b1, b2]
        my = statistics.mean(ys)
        ss_res = sum((y-p)**2 for y, p in zip(ys, pred))
        ss_tot = sum((y-my)**2 for y in ys)
        return a, b, 1 - ss_res/ss_tot

    ys = [r['chip_ret'] for r in rows]
    _, b_sh, r2_sh = ols([[r['r_sh']] for r in rows], ys)
    _, b_sz, r2_sz = ols([[r['r_sz']] for r in rows], ys)
    _, b_csi, r2_csi = ols([[r['r_csi']] for r in rows], ys)
    a2, b2v, r2_both = ols([[r['r_sh'], r['r_sz']] for r in rows], ys)
    g_mix = [0.5687*r['r_sh'] + 0.4313*r['r_sz'] for r in rows]  # turnover-weighted
    _, b_mix, r2_mix = ols([[g] for g in g_mix], ys)

    # final model: CSI A-share free-float index as the price factor
    a_csi, b_csi2, _ = ols([[r['r_csi']] for r in rows], ys)
    lam_adj_csi = [r['lam'] / (1 + a_csi + b_csi2*r['r_csi']) for r in rows]
    lam_fit_csi = statistics.mean(lam_adj_csi)

    csv_rows = list(csv.DictReader(open(ROOT / '0AMV_daily.csv', encoding='utf-8')))
    closes = {r['date']: float(r['close']) for r in csv_rows}
    amounts = {r['date']: float(r['amount_raw'])/1e8 for r in csv_rows}
    seed_date = prev[dates[0]]

    one_step, recursive_err = [], []
    c_pred = closes[seed_date]
    for r in rows:
        g = a_csi + b_csi2*r['r_csi']
        c_hat = amounts[r['date']] + lam_fit_csi * closes[prev[r['date']]] * (1 + g)
        one_step.append((c_hat - closes[r['date']]) / closes[r['date']])
        c_pred = amounts[r['date']] + lam_fit_csi * c_pred * (1 + g)
        recursive_err.append((c_pred - closes[r['date']]) / closes[r['date']])
    mape1 = statistics.mean(abs(e) for e in one_step)
    mapeR = statistics.mean(abs(e) for e in recursive_err)

    result = {
        'window': [dates[0], dates[-1]], 'n_days': len(rows),
        'lam_base_unadjusted': round(base, 4),
        'single_factor_r2': {'sse': round(r2_sh, 3), 'szse': round(r2_sz, 3),
                              'csi_all_share': round(r2_csi, 3)},
        'csi_model': {'alpha_daily': round(a_csi, 5), 'beta': round(b_csi2, 3),
                       'lambda': round(lam_fit_csi, 4),
                       'lambda_std_after_adjust': round(statistics.stdev(lam_adj_csi), 4),
                       'raw_lambda_std': round(statistics.stdev([r['lam'] for r in rows]), 4),
                       'half_life_days': round(__import__('math').log(0.5)/__import__('math').log(lam_fit_csi), 1)},
        'two_factor': {'alpha': round(a2, 5), 'beta_sse': round(b2v[0], 3),
                        'beta_szse': round(b2v[1], 3), 'r2': round(r2_both, 3)},
        'turnover_weighted_mix': {'beta': round(b_mix, 3), 'r2': round(r2_mix, 3)},
        'precision': {'one_step_mape_pct': round(mape1*100, 3),
                       'one_step_max_err_pct': round(max(abs(e) for e in one_step)*100, 2),
                       'recursive_mape_pct_87d': round(mapeR*100, 3),
                       'recursive_max_err_pct': round(max(abs(e) for e in recursive_err)*100, 2),
                       'seed_date': seed_date},
    }
    (ROOT / 'formula_fit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
