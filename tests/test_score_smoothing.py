"""research/score_smoothing.py 的单测：EMA 平滑的恒等/因果/间隔衰减与首尾端点。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import score_smoothing as ssm
from strategy_lab.e01_score_ema.ema_score import ema_smooth_panel as lab_ema


def _panel(values_by_code: dict[str, list[float]], dates: list[pd.Timestamp] | None = None,
           close: float = 10.0) -> pd.DataFrame:
    dates = dates or list(pd.bdate_range("2026-01-05", periods=len(next(iter(values_by_code.values())))))
    rows = []
    for code, vals in values_by_code.items():
        for d, v in zip(dates, vals):
            rows.append({"code": code, "date": d, "factor": v, "close": close})
    return pd.DataFrame(rows)


# 1) 恒等：不平滑（None/0/-1）必须逐位返回原面板
@pytest.mark.parametrize("hl", [None, 0, -1])
def test_identity_when_not_smoothing(hl):
    panel = _panel({"A": [0.2, 0.5, 0.1], "B": [0.9, 0.3, 0.7]})
    out = ssm.ema_smooth_panel(panel, hl)
    assert out.equals(panel)


# 2) 半衰期必须为正；非法值直接拒
def test_decay_guard():
    assert ssm.decay_of(1.0) == pytest.approx(0.5)
    assert ssm.decay_of(3.0) == pytest.approx(0.5 ** (1 / 3))
    with pytest.raises(ValueError):
        ssm.decay_of(0)
    with pytest.raises(ValueError):
        ssm.decay_of(-2)


# 3) 常数不动点：分数全相等时 EMA 逐位等于输入
def test_constant_is_fixed_point():
    panel = _panel({"A": [0.4] * 5, "B": [0.4] * 5})
    out = ssm.ema_smooth_panel(panel, 3.0)
    assert np.allclose(out["factor"].to_numpy(), panel["factor"].to_numpy(), atol=1e-15)


# 4) 因果：截断到第 5 天的平滑结果，必须与全量在第 5 天逐位相同
def test_causality_truncation_matches_full():
    rng = np.random.default_rng(7)
    vals = list(rng.normal(size=12))
    panel = _panel({"A": vals, "B": list(rng.normal(size=12))})
    cut_date = panel["date"].unique()[4]
    head = ssm.ema_smooth_panel(panel[panel["date"] <= cut_date], 3.0)
    full = ssm.ema_smooth_panel(panel, 3.0)
    merged = head.merge(full, on=["code", "date"], suffixes=("_cut", "_full"))
    assert len(merged) == len(head)
    assert np.allclose(merged["factor_cut"], merged["factor_full"], atol=1e-15)


# 5) 间隔衰减：t0=0、t2=1（间隔 2 个交易日），hl=1 → α=0.5，EMA=1+(0-1)*0.5**2=0.75
def test_gap_decay_uses_trading_day_distance():
    dates = list(pd.bdate_range("2026-01-05", periods=3))
    rows = [
        {"code": "X", "date": dates[0], "factor": 0.0, "close": 1.0},
        {"code": "X", "date": dates[2], "factor": 1.0, "close": 1.0},
    ] + [{"code": "Y", "date": d, "factor": 0.5, "close": 1.0} for d in dates]
    panel = pd.DataFrame(rows)
    out = ssm.ema_smooth_panel(panel, 1.0)
    # 按 code/date 对齐后取 X 的两次观测（注意面板行序被 Y 插入，用键取）
    x_rows = out[out["code"] == "X"].sort_values("date")
    assert x_rows["factor"].iloc[0] == pytest.approx(0.0)
    assert x_rows["factor"].iloc[1] == pytest.approx(0.75)


# 6) 首尾端点：首个观测=原值；末个观测仍落在原日期；行数不变（不前移、不后移、不补行）
def test_endpoint_alignment_no_shift():
    vals = [0.1, 0.9, 0.3, 0.6, 0.2]
    panel = _panel({"A": vals})
    out = ssm.ema_smooth_panel(panel, 2.0)
    assert len(out) == len(panel)
    assert out["date"].min() == panel["date"].min()
    assert out["date"].max() == panel["date"].max()
    a = out.sort_values("date")["factor"].to_numpy()
    assert a[0] == pytest.approx(vals[0])            # 首端：种子=当日原值
    decay = ssm.decay_of(2.0)
    manual = vals[0]
    for v in vals[1:]:
        manual = v + (manual - v) * decay
    assert a[-1] == pytest.approx(manual)            # 末端：递推到最后一日，无平移
    assert a[-2] != pytest.approx(vals[-2])          # 中间确实被平滑过（不是原样拷贝）


# 7) 与 e01 的平滑实现同值：同一份面板上两条实现不许漂移
def test_matches_lab_e01_implementation():
    rng = np.random.default_rng(11)
    panel = _panel({"A": list(rng.normal(size=15)), "B": list(rng.normal(size=15))})
    mine = ssm.ema_smooth_panel(panel, 3.0)
    lab = lab_ema(panel, 3.0)
    assert np.allclose(mine["factor"].to_numpy(), lab["factor"].to_numpy(), atol=1e-15)
    assert mine.equals(lab)


# 8) 缺行不补：某票某日缺分数时不产生新行，恢复后按间隔续上
def test_missing_row_not_filled_and_gap_resumes():
    dates = list(pd.bdate_range("2026-01-05", periods=4))
    rows = [
        {"code": "X", "date": dates[0], "factor": 0.0, "close": 1.0},
        {"code": "X", "date": dates[1], "factor": 1.0, "close": 1.0},
        {"code": "X", "date": dates[3], "factor": 1.0, "close": 1.0},
    ] + [{"code": "Y", "date": d, "factor": 0.5, "close": 1.0} for d in dates]
    panel = pd.DataFrame(rows)
    out = ssm.ema_smooth_panel(panel, 1.0)
    assert len(out) == len(panel)                     # 缺的那一行没有被补出来
    x_rows = out[out["code"] == "X"].sort_values("date")
    # t1: 0.5（hl=1、间隔 1）；t3 与 t1 间隔 2 个交易日：1 + (0.5-1)*0.5**2 = 0.875
    assert x_rows["factor"].iloc[1] == pytest.approx(0.5)
    assert x_rows["factor"].iloc[2] == pytest.approx(0.875)
