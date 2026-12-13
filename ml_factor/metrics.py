"""横截面 Rank IC 与分组收益指标。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rank_ic(frame: pd.DataFrame, score_col: str = "score", label_col: str = "label") -> dict:
    """逐日横截面 Spearman IC；frame 的 label 已 rank 化时等价于 Pearson。"""
    daily: list[float] = []
    for _, day in frame.groupby("date"):
        if len(day) < 5 or day[score_col].nunique() < 2 or day[label_col].nunique() < 2:
            continue
        ic = day[score_col].rank().corr(day[label_col].rank())
        if np.isfinite(ic):
            daily.append(float(ic))
    if not daily:
        return {"mean_ic": 0.0, "std_ic": 0.0, "ir": 0.0, "n": 0, "pos_pct": 0.0}
    mean = float(np.mean(daily))
    std = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
    return {
        "mean_ic": round(mean, 5),
        "std_ic": round(std, 5),
        "ir": round(mean / std, 3) if std else 0.0,
        "n": len(daily),
        "pos_pct": round(float(np.mean([x > 0 for x in daily])), 3),
    }


def quantile_returns(frame: pd.DataFrame, score_col: str = "score",
                     label_col: str = "forward_ret", quantiles: int = 5) -> dict:
    """按分数分组看未来收益，检查单调性；label 用原始 forward_ret。"""
    out: list[dict] = []
    for _, day in frame.groupby("date"):
        if len(day) < quantiles * 2:
            continue
        day = day.copy()
        day["bucket"] = pd.qcut(day[score_col].rank(method="first"), quantiles,
                                labels=False, duplicates="drop")
        means = day.groupby("bucket")[label_col].mean()
        if len(means) < quantiles:
            continue
        out.append({"date": day["date"].iloc[0], **{f"q{i+1}": float(v) for i, v in enumerate(means)}})
    if not out:
        return {}
    table = pd.DataFrame(out)
    summary = {col: round(float(table[col].mean()), 5) for col in table.columns if col.startswith("q")}
    summary["top_minus_bottom"] = round(summary.get(f"q{quantiles}", 0) - summary.get("q1", 0), 5)
    summary["n"] = len(table)
    return summary


__all__ = ["quantile_returns", "rank_ic"]
