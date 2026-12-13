import numpy as np
import pandas as pd

from scripts.audit_amv_recurrence import available_returns, fold_bounds, gate, metrics, predict


def test_missing_is_not_zero_and_no_bridging():
    r, _ = available_returns(pd.DataFrame({'date':['a','c','d'], 'close':[100,121,121]}), ['a','b','c','d'])
    assert np.isnan(r[:3]).all()
    assert r[3] == 0


def test_duplicate_date_excluded_with_next_return():
    r, count = available_returns(pd.DataFrame({'date':['a','b','b','c'], 'close':[100,110,120,130]}), ['a','b','c'])
    assert count == 1
    assert np.isnan(r).all()


def test_gate_boundaries_persist():
    assert gate([.039,.04,0,-.023,-.023001,0]).tolist() == [False,True,True,True,False,False]


def test_all_folds_cover_tail_without_overlap():
    folds = list(fold_bounds(1863))
    assert folds[-1] == (1320,1820,1863)
    assert [i for _,s,e in folds for i in range(s,e)] == list(range(500,1863))


def test_recursive_does_not_read_test_truth():
    actual = np.array([10.,20.,30.,40.])
    changed = np.array([10.,200.,300.,400.])
    args = (np.ones(4),np.zeros(4),(1,.9,1,0),1,4,True)
    np.testing.assert_allclose(predict(actual,*args),predict(changed,*args))


def test_nonpositive_or_infinite_closes_excluded():
    r, _ = available_returns(pd.DataFrame({'date':list('abcde'), 'close':[100,0,-1,np.inf,100]}), list('abcde'))
    assert np.isnan(r).all()


def test_exact_parameter_nonidentifiability():
    actual = np.array([100.,110.,120.])
    amount, g = np.array([10.,11.,12.]), np.array([0.,.01,-.02])
    phi, lam, beta, alpha = (.75,.9225,1.05,.002)
    scale = 1.01
    transformed = (phi,lam*scale,beta/scale,(1+alpha)/scale-1)
    np.testing.assert_allclose(
        predict(actual,amount,g,(phi,lam,beta,alpha),1,3,True),
        predict(actual,amount,g,transformed,1,3,True))


def test_perfect_prediction_signal_metrics():
    actual = np.array([100.,105.,100.,100.])
    predicted = np.array([np.nan,105.,100.,100.])
    result = metrics(actual,predicted,1,4,True,1)
    assert result['mape_pct'] == 0
    assert result['gate_mismatch_days'] == 0
    assert result['entry']['correct'] == 1
    assert result['exit']['correct'] == 1
