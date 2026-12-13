# -*- coding: utf-8 -*-
"""组合回测、交易成本、择时与绩效指标。

两套择时：
- A：全程满仓；
- B：仅当 0AMV close > 其 60 日均线时持仓，否则空仓（区间收益记 0）。

成本口径：佣金万三/边；滑点每边 1 个 tick（0.01/close）。成本前、成本后两条净值都给出。

NaN 防护（硬规矩，不许静默通过）：
- 单票当日收益缺失（停牌/无有效价）按不可交易处理：当期从等权篮子中剔除并计数记录；
- 组合净值每步断言 finite，不 finite 直接抛错并指出日期与持仓，不允许流入 cumprod；
- 胜率只在有限值上统计，NaN 不得被 `>0` 当作 False；
- 调仓日缺失价的持仓：滑点无法按 tick 计算，仅计佣金，并记入 issues。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config


def _one_way_unit(close_price: float) -> float:
    return config.COMMISSION + config.SLIPPAGE_TICK / close_price


def _finite(x: float) -> bool:
    return x is not None and np.isfinite(x)


def run_portfolio(scores: pd.DataFrame, close: pd.DataFrame, gate: pd.Series,
                  scheme: str) -> dict:
    """按月末换仓、持有 20 个交易日跑组合。

    参数
    ----
    scores : date × code 预测分（仅可预测月份有值）
    close  : date × code 收盘价宽表
    gate   : date -> bool，True 表示允许持仓（方案 B 使用）
    scheme : "A" 满仓 / "B" 择时

    返回
    ----
    dict: eq_gross/eq_net 净值曲线, records 每期调仓记录, issues 不可交易事件清单
    """
    if scheme not in ("A", "B"):
        raise ValueError("scheme 必须是 A 或 B")

    ret1 = close.pct_change()
    calendar = list(close.index)
    cal_pos = {d: i for i, d in enumerate(calendar)}
    rebal_dates = list(scores.index)

    prev_w: dict[str, float] = {}
    eq_gross = 1.0
    eq_net = 1.0
    curve_gross: list[tuple[pd.Timestamp, float]] = []
    curve_net: list[tuple[pd.Timestamp, float]] = []
    records: list[dict] = []
    issues: list[dict] = []

    for i, t in enumerate(rebal_dates):
        allow = True if scheme == "A" else bool(gate.loc[t]) if t in gate.index else False
        new_w: dict[str, float] = {}
        if allow:
            s = scores.loc[t].dropna().sort_values(ascending=False)
            picks = s.head(config.TOP_N).index.tolist()
            new_w = {c: 1.0 / len(picks) for c in picks}

        # 换手与成本（逐名计算，滑点按当日收盘价）
        cost = 0.0
        sell = 0.0
        buy = 0.0
        for c in set(prev_w) | set(new_w):
            old = prev_w.get(c, 0.0)
            new = new_w.get(c, 0.0)
            price = close.loc[t, c]
            if not _finite(price):
                # 调仓日缺失价：不可交易，仅计佣金，记录事件
                issues.append({"date": t, "code": c, "reason": "missing_close_at_rebalance"})
                unit = config.COMMISSION
            else:
                unit = _one_way_unit(float(price))
            if old > new:
                d = old - new
                sell += d
                cost += d * unit
            elif new > old:
                d = new - old
                buy += d
                cost += d * unit
        turnover = sell + buy

        eq_gross_start = eq_gross
        eq_net_start = eq_net
        n_invalid_day = 0

        j0 = cal_pos[t]
        j1 = cal_pos[rebal_dates[i + 1]] if i + 1 < len(rebal_dates) else len(calendar)
        holdings = list(new_w.keys())
        for j in range(j0 + 1, j1):
            d = calendar[j]
            if holdings:
                day_ret = ret1.loc[d, holdings]
                invalid = day_ret[day_ret.isna()].index.tolist()
                if invalid:
                    n_invalid_day += len(invalid)
                    for c in invalid:
                        issues.append({"date": d, "code": c, "reason": "missing_daily_return"})
                valid = day_ret.dropna()
                r = float(valid.mean()) if len(valid) else 0.0
            else:
                r = 0.0

            eq_gross *= 1.0 + r
            eq_net *= 1.0 + r

            # 净值每步必须 finite，否则直接爆炸，不允许污染后续 cumprod
            if not (_finite(eq_gross) and _finite(eq_net)):
                raise ValueError(
                    f"净值出现非有限值: date={d.date()} scheme={scheme} "
                    f"eq_gross={eq_gross} eq_net={eq_net} holdings={holdings}"
                )
            curve_gross.append((d, eq_gross))
            curve_net.append((d, eq_net))

        eq_net *= 1.0 - cost
        if not (_finite(eq_gross) and _finite(eq_net)):
            raise ValueError(
                f"扣费后净值出现非有限值: date={t.date()} scheme={scheme} "
                f"eq_gross={eq_gross} eq_net={eq_net} cost={cost}"
            )

        period_gross = eq_gross / eq_gross_start - 1.0
        period_net = eq_net / eq_net_start - 1.0
        if not (_finite(period_gross) and _finite(period_net)):
            raise ValueError(
                f"期收益非有限: date={t.date()} scheme={scheme} "
                f"gross={period_gross} net={period_net}"
            )
        records.append({
            "date": t, "allow": allow, "n_hold": len(new_w),
            "turnover": turnover, "cost": cost,
            "period_gross": period_gross, "period_net": period_net,
            "n_invalid": n_invalid_day,
        })
        prev_w = new_w

    eq_gross_s = pd.Series(dict(curve_gross), name="gross")
    eq_net_s = pd.Series(dict(curve_net), name="net")
    return {
        "scheme": scheme,
        "eq_gross": eq_gross_s,
        "eq_net": eq_net_s,
        "records": pd.DataFrame(records).set_index("date"),
        "issues": issues,
    }


def monthly_ic(scores: pd.DataFrame, excess: pd.DataFrame,
               eligible: pd.DataFrame | None = None) -> pd.DataFrame:
    """逐月预测分与未来 20 日超额收益的 Spearman 秩相关。"""
    rows: list[dict] = []
    for t in scores.index:
        if t not in excess.index:
            continue
        sc = scores.loc[t]
        ex = excess.loc[t]
        codes = sc.dropna().index.intersection(ex.dropna().index)
        if eligible is not None and t in eligible.index:
            codes = codes[eligible.loc[t, codes].fillna(False).astype(bool)]
        if len(codes) < 10:
            continue
        rho, _ = spearmanr(sc.loc[codes].to_numpy(), ex.loc[codes].to_numpy())
        rows.append({"date": t, "ic": rho, "n": len(codes)})
    return pd.DataFrame(rows).set_index("date")


def _perf(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    out = {"total_return": np.nan, "ann_return": np.nan, "vol": np.nan,
           "sharpe": np.nan, "max_dd": np.nan}
    if len(r) == 0:
        return out
    out["total_return"] = eq.iloc[-1] / eq.iloc[0] - 1.0
    n = len(r)
    out["ann_return"] = (eq.iloc[-1] / eq.iloc[0]) ** (252.0 / n) - 1.0
    out["vol"] = r.std() * np.sqrt(252.0)
    out["sharpe"] = r.mean() / r.std() * np.sqrt(252.0) if r.std() > 0 else np.nan
    out["max_dd"] = (eq / eq.cummax() - 1.0).min()
    for k, v in out.items():
        if not _finite(v):
            raise ValueError(f"绩效指标 {k} 非有限值: {v}")
    return out


def _finite_win_rate(period_net: pd.Series) -> float:
    """只在有限期收益上统计胜率。"""
    v = period_net.dropna().to_numpy()
    v = v[np.isfinite(v)]
    return float((v > 0).mean()) if len(v) else np.nan


def yearly_breakdown(eq_gross: pd.Series, eq_net: pd.Series,
                    records: pd.DataFrame) -> pd.DataFrame:
    """逐年绩效表（成本前/后都给；净口径列示风险指标）。"""
    years = [2022, 2023, 2024, 2025, 2026]
    rows: list[dict] = []
    for y in years:
        idx = eq_net.index[eq_net.index.year == y]
        rec_y = records[records.index.year == y]
        if len(idx) == 0:
            rows.append({"year": y, "note": "训练窗不足，无样本",
                         "gross_ret": None, "net_ret": None,
                         "ann_return_net": None, "max_dd_net": None,
                         "sharpe_net": None, "win_rate": None,
                         "turnover_avg": None, "turnover_sum": None,
                         "cost_sum": None, "n_periods": 0})
            continue
        g_slice = eq_gross.loc[idx]
        n_slice = eq_net.loc[idx]
        gross_ret = g_slice.iloc[-1] / g_slice.iloc[0] - 1.0
        net_ret = n_slice.iloc[-1] / n_slice.iloc[0] - 1.0
        perf = _perf(n_slice)
        rows.append({
            "year": y,
            "note": "",
            "gross_ret": float(gross_ret),
            "net_ret": float(net_ret),
            "ann_return_net": perf["ann_return"],
            "max_dd_net": perf["max_dd"],
            "sharpe_net": perf["sharpe"],
            "win_rate": _finite_win_rate(rec_y["period_net"]),
            "turnover_avg": float(rec_y["turnover"].mean()) if len(rec_y) else None,
            "turnover_sum": float(rec_y["turnover"].sum()) if len(rec_y) else None,
            "cost_sum": float(rec_y["cost"].sum()) if len(rec_y) else None,
            "n_periods": int(len(rec_y)),
        })
    return pd.DataFrame(rows).set_index("year")


def overall_perf(eq_gross: pd.Series, eq_net: pd.Series,
                 records: pd.DataFrame) -> dict:
    g = _perf(eq_gross)
    n = _perf(eq_net)
    return {
        "gross": g,
        "net": n,
        "win_rate": _finite_win_rate(records["period_net"]),
        "turnover_avg": float(records["turnover"].mean()) if len(records) else np.nan,
        "cost_avg": float(records["cost"].mean()) if len(records) else np.nan,
    }
