import numpy as np
import pandas as pd
import pytest
from strategy import alpha_search as search


def test_rank_and_expression_do_not_see_future():
    values = np.array([2., 1., 3., 5., 4.])
    np.testing.assert_allclose(search._safe_rank(values)[:3],
                               search._safe_rank(values[:3]), equal_nan=True)
    assert list(search.AlphaNode('1', 0).eval(pd.DataFrame(index=range(3)))) == [1., 1., 1.]
    assert np.isnan(search.AlphaNode('amount', 0).eval(pd.DataFrame(index=range(3)))).all()


def test_ic_is_cross_sectional_and_missing_labels_are_not_zero(monkeypatch):
    dates = pd.date_range('2026-07-01', periods=40, freq='B')
    frames = {}
    for i in range(6):
        # 各股票因子在时间上为常数，但横截面预测收益严格正相关。
        frames[str(i)] = pd.DataFrame({
            'date': dates, 'volume': float(i + 1),
            'close': 10 * (1 + .001 * (i + 1)) ** np.arange(len(dates)),
        })
    monkeypatch.setattr(search.CSVManager, 'read_stock', lambda self, code: frames[code])
    result = search.evaluate_ic(search.AlphaNode('volume', 0), list(frames),
        str(dates[0].date()), str(dates[-1].date()), forward_days=5)
    assert result['mean_ic'] == pytest.approx(1)
    assert result['n'] == 35
    assert result['observations'] == 35 * 6
    assert result['missing_labels'] == 5 * 6
    assert result['status'] == 'ok'


def test_test_labels_cannot_change_selected_order_or_direction(monkeypatch):
    candidates = [search.AlphaNode('open', 0), search.AlphaNode('close', 0)]
    counter = iter(candidates)
    monkeypatch.setattr(search, 'random_alpha_dim', lambda *a, **k: next(counter))
    test_sign = [1]
    events = []
    def evaluate(alpha, codes, start, end, **kwargs):
        events.append(start)
        if start == '2024-01-01':
            ic = .2
        elif start == '2025-01-01':
            ic = .15 if alpha.op == 'open' else .10
        else:
            ic = test_sign[0] * (10 if alpha.op == 'close' else -10)
        return dict(mean_ic=ic, ir=1, status='ok')
    monkeypatch.setattr(search, 'evaluate_ic', evaluate)
    kwargs = dict(codes=[], train=('2024-01-01','2024-12-31'),
                  val=('2025-01-01','2025-12-31'), test=('2026-01-01','2026-08-01'),
                  pop=2, gen=1, elite=2, verbose=False)
    first = search.genetic_search(**kwargs)
    assert events.index('2026-01-01') > max(i for i, x in enumerate(events) if x == '2025-01-01')
    counter = iter(candidates)
    test_sign[0] = -1
    second = search.genetic_search(**kwargs)
    assert [r['formula'] for r in first] == [r['formula'] for r in second] == ['open', 'close']
    assert [r['direction'] for r in first] == [r['direction'] for r in second]
    assert first[0]['test_ic'] != second[0]['test_ic']


def test_overlapping_search_windows_rejected():
    with pytest.raises(ValueError, match='不重叠'):
        search.genetic_search([], ('2024-01-01','2025-01-01'),
            ('2025-01-01','2025-12-31'), ('2026-01-01','2026-08-01'))


def test_ic_cannot_observe_prices_after_evaluation_end(monkeypatch):
    dates = pd.bdate_range('2026-07-01', periods=50)
    frames = {str(i): pd.DataFrame({'date': dates, 'volume': i + 1.,
        'close': 10 * (1 + .001 * (i + 1)) ** np.arange(50)}) for i in range(6)}
    monkeypatch.setattr(search.CSVManager, 'read_stock', lambda self, code: frames[code])
    args = (search.AlphaNode('volume', 0), list(frames), str(dates[0].date()), str(dates[39].date()))
    before = search.evaluate_ic(*args, forward_days=5)
    for frame in frames.values():
        frame.loc[40:, 'close'] = 100000.
    assert search.evaluate_ic(*args, forward_days=5) == before
