"""因子评估：复用 strategy.alpha_search 的逐日横截面 Rank IC。

训练段定方向，验证段确认同号，测试段只报告、不参与筛选；
多重比较用 Bonferroni 修正阈值，避免“试很多个总有一个显著”。
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable, Sequence

import pandas as pd

from factor_discovery.expression import FactorExpression
from factor_discovery.schema import FactorProposal
from strategy.alpha_search import evaluate_ic

DEFAULT_TRAIN = ("2021-01-01", "2023-12-31")
DEFAULT_VAL = ("2024-01-01", "2024-12-31")
DEFAULT_TEST = ("2025-01-01", "2025-12-31")
DEFAULT_STOCKS = 120
DEFAULT_FORWARD_DAYS = 20
DEFAULT_MIN_IC = 0.02
DEFAULT_MIN_DAYS = 10


def load_universe(n: int = DEFAULT_STOCKS, data_dir: str = "data") -> list[str]:
    """按 00/30/60/68 四个板块均衡抽样，保证小样本也覆盖各板。"""
    names_path = Path(data_dir) / "stock_names.json"
    if names_path.exists():
        import json

        codes = sorted(json.loads(names_path.read_text(encoding="utf-8")).keys())
    else:
        from utils.csv_manager import CSVManager

        codes = CSVManager(data_dir).list_all_stocks()

    groups: dict[str, list[str]] = {}
    for code in codes:
        groups.setdefault(code[:2], []).append(code)

    rng = random.Random(42)
    boards = [b for b in ("00", "30", "60", "68") if groups.get(b)]
    per_board = max(1, n // max(1, len(boards)))
    selected: list[str] = []
    leftovers: list[str] = []
    for board in boards:
        pool = groups[board][:]
        rng.shuffle(pool)
        selected.extend(pool[:per_board])
        leftovers.extend(pool[per_board:])
    if len(selected) < n:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: n - len(selected)])
    return sorted(set(selected))[:n]


def _segment_stats(segment: dict[str, Any]) -> dict[str, Any]:
    n = int(segment.get("n") or 0)
    ir = float(segment.get("ir") or 0.0)
    t_stat = ir * math.sqrt(n) if n > 0 else 0.0
    p_value = math.erfc(abs(t_stat) / math.sqrt(2)) if n > 0 else 1.0
    return {
        "mean_ic": segment.get("mean_ic", 0.0),
        "std_ic": segment.get("std_ic", 0.0),
        "ir": segment.get("ir", 0.0),
        "pos_pct": segment.get("pos_pct", 0.0),
        "n": n,
        "observations": segment.get("observations", 0),
        "status": segment.get("status", "insufficient_data"),
        "t_stat": round(t_stat, 3),
        "p_value": round(p_value, 5),
    }


def _z_threshold(n_trials: int) -> float:
    """family-wise alpha=0.05 的 Bonferroni 双侧阈值。"""
    per_test_alpha = 0.05 / max(1, n_trials)
    return NormalDist().inv_cdf(1 - per_test_alpha / 2)


def evaluate_proposals(
    proposals: Sequence[FactorProposal],
    *,
    codes: Iterable[str] | None = None,
    train: tuple[str, str] = DEFAULT_TRAIN,
    val: tuple[str, str] = DEFAULT_VAL,
    test: tuple[str, str] = DEFAULT_TEST,
    n_stocks: int = DEFAULT_STOCKS,
    forward_days: int = DEFAULT_FORWARD_DAYS,
    data_dir: str = "data",
    min_ic: float = DEFAULT_MIN_IC,
    min_days: int = DEFAULT_MIN_DAYS,
) -> dict[str, Any]:
    """评估一批提案，返回带门禁结论的批次报告。"""
    if not proposals:
        return {"n_trials": 0, "z_threshold": 0.0, "results": []}
    if not (
        pd.Timestamp(train[0]) <= pd.Timestamp(train[1]) < pd.Timestamp(val[0])
        <= pd.Timestamp(val[1]) < pd.Timestamp(test[0]) <= pd.Timestamp(test[1])
    ):
        raise ValueError("train/val/test 必须按时间顺序严格不重叠")

    universe = sorted(set(codes)) if codes else load_universe(n_stocks, data_dir)
    if not universe:
        raise ValueError("股票池为空")

    n_trials = len(proposals)
    z_threshold = _z_threshold(n_trials)
    results: list[dict[str, Any]] = []

    for proposal in proposals:
        expression = FactorExpression(proposal.expression)
        segments = {}
        for label, span in (("train", train), ("val", val), ("test", test)):
            segments[label] = _segment_stats(
                evaluate_ic(
                    expression,
                    universe,
                    *span,
                    forward_days=forward_days,
                    n_stocks=len(universe),
                    data_dir=data_dir,
                )
            )

        train_ic = float(segments["train"]["mean_ic"])
        direction = 1 if train_ic >= 0 else -1
        if segments["train"]["status"] != "ok":
            direction = proposal.direction or 1

        for label in ("train", "val", "test"):
            segments[label]["ic_adj"] = round(direction * segments[label]["mean_ic"], 5)
            # 报告里的 t 值统一按“方向修正后”的 IC 展示，避免和 PASS 状态冲突
            segments[label]["t_stat"] = round(direction * segments[label]["t_stat"], 3)

        reasons: list[str] = []
        if segments["train"]["status"] != "ok":
            reasons.append("训练段样本不足")
        if abs(train_ic) < min_ic:
            reasons.append(f"|训练IC|={abs(train_ic):.3f} < {min_ic}")
        if segments["train"]["n"] < min_days:
            reasons.append(f"训练段有效天数={segments['train']['n']} < {min_days}")
        if abs(segments["train"]["t_stat"]) < z_threshold:
            reasons.append(
                f"训练t={segments['train']['t_stat']:.2f} < 阈值{z_threshold:.2f}"
            )
        if segments["val"]["status"] != "ok":
            reasons.append("验证段样本不足")
        elif segments["val"]["ic_adj"] <= 0:
            reasons.append("验证段方向不一致")

        results.append(
            {
                "name": proposal.name,
                "hypothesis": proposal.hypothesis,
                "expression": proposal.formula,
                "direction_pred": proposal.direction,
                "direction": direction,
                "train": segments["train"],
                "val": segments["val"],
                "test": segments["test"],
                "eligible": not reasons,
                "reason": "；".join(reasons) if reasons else "通过训练/验证门禁",
                "selection_basis": "train_direction + val_confirmation; test is report-only",
            }
        )

    return {
        "n_trials": n_trials,
        "z_threshold": round(z_threshold, 3),
        "train": list(train),
        "val": list(val),
        "test": list(test),
        "universe_size": len(universe),
        "forward_days": forward_days,
        "results": results,
    }


__all__ = [
    "DEFAULT_TEST",
    "DEFAULT_TRAIN",
    "DEFAULT_VAL",
    "evaluate_proposals",
    "load_universe",
]
