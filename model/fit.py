# -*- coding: utf-8 -*-
"""岭回归闭式解（numpy 手写，不依赖 sklearn）。

X 已做横截面 rank-z；截距不参与正则，λ 只作用于特征系数。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def ridge_fit(X: np.ndarray | pd.DataFrame, y: np.ndarray | pd.Series,
              lam: float = config.LAMBDA) -> np.ndarray:
    """闭式解 β = (X'X + λI)^-1 X'y。

    返回数组顺序：[intercept, beta_1, ..., beta_p]。
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    if n < p + 1:
        raise ValueError(f"样本量 {n} 少于特征数 {p}+1，无法拟合")

    Xd = np.column_stack([np.ones(n), X])
    XtX = Xd.T @ Xd
    # 截距（第 0 列）不罚
    XtX[1:, 1:] += lam * np.eye(p)
    Xty = Xd.T @ y
    try:
        beta = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(XtX, Xty, rcond=None)
    return beta


def predict(beta: np.ndarray, X: np.ndarray | pd.DataFrame) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    Xd = np.column_stack([np.ones(len(X)), X])
    return Xd @ beta
