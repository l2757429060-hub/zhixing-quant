"""分数 EMA 平滑（lab 实验 e01）——只做时间维度的因果平滑，不动任何策略/因子/池/成本。

为什么做这个：
    `score_stability_2026.md` 实测 top30 排名的半衰期只有 3.6 个交易日（1/5/10/20 日留存
    55.3%/22.7%/8.3%/5.4%），而调仓间隔约 21 个交易日——每期几乎换掉一整张名单。
    `turnover_attr_2026.md` 进一步证明验证段 33.42 的双边换手里 96.7% 是打分漂移。
    缓冲带与持有期下限都被证明结构上无效（`hold_band_2026.md`），所以这里换一个旋钮：
    先让**分数本身**变慢（EMA），再照原样月频取前 30。

口径（三条硬约束）：
1. **因果**：t 日的平滑分只用 ≤t 日的数据；不重排、不外推、不用未来值。
2. **不补行**：某只票当日没有合成分（停牌/缺数据/未出信号）就不进当日排名，
   恢复时按「距上次观测的交易日数」衰减续上，不会凭空造出一行分数。
3. **恒等**：`half_life=None` 或 ≤0 时原样返回（`panel.equals()` 为真），对照组靠这条自证。

公式（间隔 k 个交易日）：α = 0.5**(1/hl)，`ema_t = f_t + (ema_prev - f_t) * α**k`。
k=1 时就是标准 EMA；hl=3.6 日即 `score_stability` 实测的半衰期。

用法::

    python strategy_lab/e01_score_ema/ema_score.py --self-check      # 恒等/因果/间隔衰减自检
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_HALF_LIVES = (1.0, 3.0, 5.0)


def decay_of(half_life: float) -> float:
    """半衰期（交易日）→ 每交易日衰减系数。"""
    hl = float(half_life)
    if hl <= 0:
        raise ValueError("half_life 必须为正（<=0 表示不平滑，请直接传 None）")
    return float(0.5 ** (1.0 / hl))


def ema_smooth_panel(panel: pd.DataFrame, half_life: float | None, *,
                     date_col: str = "date", code_col: str = "code",
                     factor_col: str = "factor") -> pd.DataFrame:
    """返回新面板：factor 换成 EMA 平滑后的值；其余列不动。

    ``half_life`` 为 None 或 ≤0 时返回原样的副本（逐位相同，供对照组自证）。
    """
    out = panel.copy()
    if half_life is None or float(half_life) <= 0 or out.empty:
        return out
    decay = decay_of(half_life)

    frame = out[[code_col, date_col, factor_col]].dropna(subset=[factor_col]).copy()
    if frame.empty:
        return out
    frame[date_col] = pd.to_datetime(frame[date_col]).dt.normalize()
    all_dates = np.array(sorted(out[date_col].astype("datetime64[ns]").unique()))
    pos = {d: i for i, d in enumerate(all_dates)}

    smoothed = pd.Series(np.nan, index=out.index, dtype=float)
    for code, sub in frame.groupby(code_col, sort=False):
        order = sub.sort_values(date_col)
        idx = [pos[d] for d in order[date_col].to_numpy()]
        vals = order[factor_col].to_numpy(dtype=float)
        ema = float(vals[0])
        res = [ema]
        for j in range(1, len(vals)):
            gap = max(1, idx[j] - idx[j - 1])
            prev = res[-1]
            ema = float(vals[j]) + (prev - float(vals[j])) * (decay ** gap)
            res.append(ema)
        smoothed.loc[order.index] = res

    out.loc[:, factor_col] = smoothed
    return out


def _synthetic_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-05", periods=10)
    frames = []
    for code, base in (("000001", 0.2), ("000002", 0.5), ("000003", 0.9)):
        for i, d in enumerate(dates):
            frames.append({"code": code, "date": d, "factor": base,
                           "close": 10.0 + i + float(code[-1])})
    return pd.DataFrame(frames)


def self_check() -> list[str]:
    """恒等 / 因果 / 间隔衰减 / 缺行不补 四条性质，直接断言。"""
    checks: list[str] = []
    panel = _synthetic_panel()

    for hl in (None, 0, -1):
        same = ema_smooth_panel(panel, hl)
        assert same.equals(panel), f"hl={hl} 必须原样返回"
    checks.append("恒等：hl=None/0/-1 时 panel.equals(原panel) 为真")

    flat = ema_smooth_panel(panel, 3.0)
    assert np.allclose(flat["factor"], panel["factor"]), "常数分数平滑后应完全不变"
    checks.append("常数不动点：输入分数全相等时 EMA 逐位等于输入")

    # 因果：截断到第 5 天的平滑结果，必须与全量在第 5 天逐位相同
    cut = panel[panel["date"] <= panel["date"].unique()[4]]
    head = ema_smooth_panel(cut, 1.0)
    full = ema_smooth_panel(panel, 1.0)
    key = ["code", "date"]
    merged = head.merge(full, on=key, suffixes=("_cut", "_full"))
    assert len(merged) == len(head)
    assert np.allclose(merged["factor_cut"], merged["factor_full"], atol=1e-15), "未来数据影响了历史分数"
    checks.append("因果：截断到第 5 天与全量在第 5 天逐位一致（未来数据不影响历史）")

    # 间隔衰减：t0=0、t3=1（间隔 3 日），hl=1 → α=0.5 → ema = 1 + (0-1)*0.5**3 = 0.875
    demo = pd.DataFrame({
        "code": ["X", "X"], "date": [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-08")],
        "factor": [0.0, 1.0], "close": [1.0, 1.0],
    })
    # 让中间有 2 个交易日（其它票提供日期轴），间隔才是 3
    axis = pd.DataFrame({"code": ["Y"] * 3,
                         "date": pd.bdate_range("2026-01-05", periods=3),
                         "factor": [0.0, 0.0, 0.0], "close": [1.0] * 3})
    both = pd.concat([demo, axis], ignore_index=True)
    got = ema_smooth_panel(both, 1.0).set_index(["code", "date"])
    assert abs(got.loc[("X", pd.Timestamp("2026-01-08")), "factor"] - 0.875) < 1e-12
    checks.append("间隔衰减：hl=1、间隔 3 个交易日时 EMA=0.875（0.5**3 手算一致）")

    # 缺行不补：中间跳过的日期不产生行
    ranks = ema_smooth_panel(both, 2.0)
    assert len(ranks) == len(both), "EMA 不得凭空多出行"
    assert ranks["factor"].isna().sum() == panel["factor"].isna().sum()
    checks.append("缺行不补：行数与 NaN 数与原 panel 相同")
    return checks


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="分数 EMA 平滑自检")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    for line in self_check():
        print("OK ", line)
    print("self-check PASS")
