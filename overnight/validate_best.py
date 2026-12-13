"""对通宵筛出的最优因子做样本外与 TopN 敏感性验证。

默认验证 `-ts_std(turnover,60)`：2026 样本外 IC、2024-2025 与 2026 的
TopN=5/10/20 组合回测。只做研究验证，不改策略参数。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from factor_discovery.expression import FactorExpression
from factor_discovery.factor_backtest import run_factor_backtest
from factor_discovery.evaluator import load_universe
from strategy.alpha_search import evaluate_ic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "reports" / "overnight" / "validation_best_20261205.json"


def segment(expression: str, start: str, end: str, stocks: int) -> dict[str, Any]:
    universe = load_universe(stocks, "data")
    result = evaluate_ic(
        FactorExpression(expression), universe, start, end,
        forward_days=20, n_stocks=len(universe), data_dir="data",
    )
    return {
        "start": start,
        "end": end,
        "mean_ic": round(float(result.get("mean_ic", 0)), 5),
        "t_stat": round(float(result.get("t_stat", 0)), 3),
        "n": int(result.get("n", 0)),
        "status": result.get("status"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expression", default="-ts_std(turnover, 60)")
    parser.add_argument("--name", default="volatility_60_turnover")
    parser.add_argument("--stocks", type=int, default=120)
    args = parser.parse_args()

    result: dict[str, Any] = {
        "name": args.name,
        "expression": args.expression,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ic": {
            "train_2021_2023": segment(args.expression, "2021-01-01", "2023-12-31", args.stocks),
            "val_2024": segment(args.expression, "2024-01-01", "2024-12-31", args.stocks),
            "test_2025": segment(args.expression, "2025-01-01", "2025-12-31", args.stocks),
            "oos_2026": segment(args.expression, "2026-01-01", "2026-12-04", args.stocks),
        },
        "backtests": {},
    }

    for label, start, end in (
        ("2024_2025", "2024-01-01", "2025-12-31"),
        ("oos_2026", "2026-01-01", "2026-12-04"),
    ):
        for top_n in (5, 10, 20):
            try:
                bt = run_factor_backtest(
                    name=f"{args.name}_top{top_n}_{label}",
                    expression=args.expression,
                    direction=1,
                    top_n=top_n,
                    stocks=args.stocks,
                    rebalance="monthly",
                    start=start,
                    end=end,
                    data_dir="data",
                )
                summary = bt.get("summary") or {}
                result["backtests"][f"{label}_top{top_n}"] = {
                    "total_return": summary.get("total_return"),
                    "annual_return": summary.get("annual_return"),
                    "max_drawdown": summary.get("max_drawdown"),
                    "sharpe": summary.get("sharpe_ratio"),
                    "trades": summary.get("total_trades"),
                    "win_rate": summary.get("win_rate"),
                }
            except Exception as exc:  # noqa: BLE001
                result["backtests"][f"{label}_top{top_n}"] = {"error": str(exc)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# 最优因子验证：{args.name}",
        "",
        f"表达式：`{args.expression}`",
        "",
        "## 分段 IC",
        "",
        "| 区间 | Mean IC | t | 天数 | 状态 |",
        "|---|---:|---:|---:|---|",
    ]
    for label, item in result["ic"].items():
        lines.append(f"| {label} | {item['mean_ic']} | {item['t_stat']} | {item['n']} | {item['status']} |")
    lines += ["", "## TopN 敏感性", "",
              "| 区间 | TopN | Sharpe | 总收益 | 最大回撤 | 交易 | 胜率 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key, item in result["backtests"].items():
        if "error" in item:
            lines.append(f"| {key} | - | - | - | - | - | {item['error']} |")
            continue
        label, top = key.rsplit("_top", 1)
        lines.append(
            f"| {label} | {top} | {item.get('sharpe')} | {item.get('total_return')} | "
            f"{item.get('max_drawdown')} | {item.get('trades')} | {item.get('win_rate')} |"
        )
    lines += ["", "## 结论", "",
              "- 只有 2026 样本外 IC 方向与 2024-2025 一致、且 TopN 之间不出现断崖，才值得进入候选池。",
              "- 2026 只有约 11 个月数据，统计功效有限；仍需更长样本和行业中性。",
              "- 本验证不修改任何策略参数，也不接实盘。"]
    OUT.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT)
    print(OUT.with_suffix(".md"))


if __name__ == "__main__":
    main()
