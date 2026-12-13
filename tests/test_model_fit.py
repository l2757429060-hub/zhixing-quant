# -*- coding: utf-8 -*-
"""岭回归闭式解测试。"""
import numpy as np

from model import fit, config


def test_ridge_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    n, p = 300, 3
    X = rng.normal(size=(n, p))
    true_beta = np.array([2.0, -1.0, 0.5])
    y = X @ true_beta + 0.3 + rng.normal(scale=1e-6, size=n)

    beta = fit.ridge_fit(X, y, lam=config.LAMBDA)
    # 截距 + 三个系数
    assert len(beta) == p + 1
    assert abs(beta[0] - 0.3) < 1e-2
    np.testing.assert_allclose(beta[1:], true_beta, atol=1e-2)


def test_predict_shape_and_values():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    beta = np.array([0.5, 1.0, -1.0])
    pred = fit.predict(beta, X)
    assert pred.shape == (2,)
    np.testing.assert_allclose(pred, np.array([0.5 + 1 - 2, 0.5 + 3 - 4]))


def test_ridge_rejects_too_few_samples():
    X = np.zeros((2, 4))
    y = np.zeros(2)
    try:
        fit.ridge_fit(X, y)
        assert False, "应当因样本不足抛错"
    except ValueError:
        pass
