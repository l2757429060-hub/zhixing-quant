"""回测结果打分与概率统计。

一条回测只给一个“赚了多少”太薄：交易笔数少的时候，60% 胜率可能纯属运气。
这里用 Wilson 下界折掉样本不足的运气成分，再和年化、回撤、夏普一起算综合分。
"""
from __future__ import annotations

import math
from typing import Any, Iterable

# 合格/晋升阈值：宁严勿松，侧链只放真正稳的东西进 overlay
MIN_TRADES = 12
VALIDATE_SCORE = 0.55
PROMOTE_SCORE = 0.70
PROMOTE_MARGIN = 0.03   # 还必须比本批中位数高，避免整批水涨船高地一起晋升
MIN_PROMOTE_TRADES = 20
MAX_DD = -0.45


def wilson_lower(wins: int, n: int, z: float = 1.96) -> float:
    """胜率的 95% 置信下界；样本越少压得越狠。"""
    if n <= 0:
        return 0.0
    p = max(0.0, min(1.0, wins / n))
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / denom)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def score_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """综合分 0~1：收益 35% + 夏普 25% + 回撤 20% + 胜率下界 20%。"""
    annual = float(metrics.get("annual_return") or 0)
    sharpe = float(metrics.get("sharpe") or 0)
    dd = float(metrics.get("max_drawdown") or 0)
    win = float(metrics.get("win_rate") or 0)
    trades = int(metrics.get("trades") or 0)

    ret_part = _clamp01(annual / 0.50) * 0.35
    sharpe_part = _clamp01(sharpe / 2.0) * 0.25
    dd_part = _clamp01(1 - abs(dd) / 0.40) * 0.20
    win_low = wilson_lower(int(round(win * trades)), trades) if trades else 0.0
    win_part = _clamp01((win_low - 0.30) / 0.25) * 0.20

    return {
        "score": round(ret_part + sharpe_part + dd_part + win_part, 4),
        "win_rate_lower": round(win_low, 4),
        "parts": {
            "return": round(ret_part, 4),
            "sharpe": round(sharpe_part, 4),
            "drawdown": round(dd_part, 4),
            "win_rate": round(win_part, 4),
        },
    }


def judge(record: dict[str, Any]) -> dict[str, Any]:
    """给一条回测下判定：validated / rejected，附带原因，便于复盘。"""
    metrics = record.get("metrics") or {}
    if not record.get("ok"):
        return {"verdict": "rejected", "score": 0.0, "reasons": [record.get("error", "回测失败")]}

    scored = score_metrics(metrics)
    score = scored["score"]
    reasons: list[str] = []
    ok = True

    trades = int(metrics.get("trades") or 0)
    annual = float(metrics.get("annual_return") or 0)
    dd = float(metrics.get("max_drawdown") or 0)

    if trades < MIN_TRADES:
        ok = False
        reasons.append(f"交易样本不足（{trades} < {MIN_TRADES}）")
    if annual <= 0.02:
        ok = False
        reasons.append(f"年化过低（{annual * 100:.1f}%）")
    if dd < MAX_DD:
        ok = False
        reasons.append(f"回撤过大（{dd * 100:.1f}%）")
    if score < VALIDATE_SCORE:
        ok = False
        reasons.append(f"综合分未达标（{score:.2f} < {VALIDATE_SCORE}）")

    return {
        "verdict": "validated" if ok else "rejected",
        "score": score,
        "reasons": reasons or ["各项达标"],
        **scored,
    }


def batch_stats(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """一批回测的概率画像：正收益占比、胜率分布、合格率。"""
    rows = [r for r in records if r.get("ok")]
    n = len(rows)
    if not n:
        return {"n": 0}
    annuals = [float((r.get("metrics") or {}).get("annual_return") or 0) for r in rows]
    wins = [float((r.get("metrics") or {}).get("win_rate") or 0) for r in rows]
    positives = sum(1 for a in annuals if a > 0)
    beat_bench = sum(1 for a in annuals if a > 0.05)
    return {
        "n": n,
        "positive_rate": round(positives / n, 4),
        "beat_5pct_rate": round(beat_bench / n, 4),
        "avg_annual": round(sum(annuals) / n, 4),
        "median_annual": round(sorted(annuals)[n // 2], 4),
        "avg_win_rate": round(sum(wins) / n, 4),
        "max_annual": round(max(annuals), 4),
        "min_annual": round(min(annuals), 4),
    }


__all__ = ["wilson_lower", "score_metrics", "judge", "batch_stats",
           "MIN_TRADES", "VALIDATE_SCORE", "PROMOTE_SCORE", "MAX_DD"]
