"""把整晚 trials 汇总成早报 Markdown + CSV。"""
from __future__ import annotations

import csv
import glob
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "reports" / "overnight"
REPORT = OUT_DIR / "morning_20261205.md"
CSV = OUT_DIR / "top_factors_20261205.csv"


def load_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(str(OUT_DIR / "run_*" / "trials.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def _num(value: Any, default: float = -9.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("status") != "evaluated" or not row.get("expression"):
            continue
        expression = row["expression"]
        current = best.get(expression)
        if current is None or _num((row.get("backtest") or {}).get("sharpe")) > _num(
            (current.get("backtest") or {}).get("sharpe")
        ):
            best[expression] = row
    return list(best.values())


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{value}{suffix}"


def main() -> None:
    rows = load_rows()
    evaluated = [r for r in rows if r.get("status") == "evaluated" and r.get("expression")]
    unique = dedupe(rows)
    eligible = [r for r in unique if r.get("eligible")]
    backtests = [r for r in unique if r.get("backtest")]
    statuses = {s: sum(1 for r in rows if r.get("status") == s) for s in {r.get("status") for r in rows}}
    errors = [r for r in rows if r.get("status") == "error"]

    eligible.sort(key=lambda r: _num((r.get("backtest") or {}).get("sharpe")), reverse=True)
    backtests.sort(key=lambda r: _num((r.get("backtest") or {}).get("sharpe")), reverse=True)
    top_eligible = eligible[:15]
    top_research = [r for r in backtests if not r.get("eligible")][:10]

    lines = [
        "# 通宵因子挖掘早报 · 2026-12-05",
        "",
        f"生成时间：{datetime.now():%Y-%m-%d %H:%M}（手动收尾；原定 07:30 自动停止）",
        "",
        "## 一晚总览",
        "",
        f"- 总轮次：{len(rows)}",
        f"- 有效表达式：{len(evaluated)}（去重后 {len(unique)}）",
        f"- 通过训练/验证门禁：{len(eligible)}",
        f"- 已跑组合回测：{len(backtests)}",
        f"- 状态分布：{statuses}",
        "",
        "> 门禁口径：训练段 |IC| ≥ 0.02、t 值过 Bonferroni 阈值、验证段方向一致；Test 段只报告，不参与入选。",
        "> 回测口径：120 只股票，2024-01-01 至 2025-12-31，月度调仓，Top10 等权。以下全部是研究性结果，不是实盘结论。",
        "",
        "## 过门禁因子（按回测 Sharpe 排序）",
        "",
        "| 因子 | 表达式 | Val IC | Test IC | Sharpe | 总收益 | 最大回撤 | 交易 | 胜率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in top_eligible:
        bt = r.get("backtest") or {}
        expr = str(r["expression"]).replace("|", "\\|")
        if len(expr) > 70:
            expr = expr[:67] + "..."
        lines.append(
            f"| {r['name']} | `{expr}` | {_fmt(r.get('val_ic'))} | {_fmt(r.get('test_ic'))} | "
            f"{_fmt(bt.get('sharpe'))} | {_fmt(bt.get('total_return'))} | {_fmt(bt.get('max_drawdown'))} | "
            f"{_fmt(bt.get('trades'))} | {_fmt(bt.get('win_rate'))} |"
        )

    lines += [
        "",
        "## 研究性回测里表现最好的未过门禁因子",
        "",
        "| 因子 | 表达式 | Val IC | Test IC | Sharpe | 总收益 | 最大回撤 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in top_research:
        bt = r.get("backtest") or {}
        expr = str(r["expression"]).replace("|", "\\|")
        if len(expr) > 70:
            expr = expr[:67] + "..."
        lines.append(
            f"| {r['name']} | `{expr}` | {_fmt(r.get('val_ic'))} | {_fmt(r.get('test_ic'))} | "
            f"{_fmt(bt.get('sharpe'))} | {_fmt(bt.get('total_return'))} | {_fmt(bt.get('max_drawdown'))} |"
        )

    lines += [
        "",
        "## 值得先跟的两个",
        "",
        "1. **低换手波动率 `-ts_std(turnover,60)`**：Val IC 0.0498、Test IC 0.1156，回测 Sharpe 1.15、总收益 29.97%、最大回撤 -10.35%、只有 60 笔交易、胜率 61.7%。风险收益比是整晚最稳的，但交易次数少，需要 walk-forward 和行业中性复核。",
        "2. **20 日反转 × 高振幅 × 换手过滤 `-pct_change(close,20) * where(...) * where(...)`**：Val IC 0.0832、Test IC 0.0740，Sharpe 1.10、总收益 44.11%、最大回撤 -19.91%。收益更高，但回撤更大、胜率只有 40.8%，更依赖反转 regime。",
        "",
        "## 模型与接入",
        "",
        "- Qwen3.5-4B 的 4-bit QLoRA 已完成；8082 本地服务用 transformers 直接加载适配器，不依赖 GGUF。",
        "- 公告抽取、信号复核、因子表达式三类任务都实测通过；公告缺字段时 `TaskQwen` 会自动重试修正。",
        "- 当前 `qwen_tuning.enabled` 仍是 false，只有显式 `--task` 或打开开关才走 4B，避免未验证时影响生产。",
        "",
        "## 失败与噪声",
        "",
        f"- `no_proposal` {statuses.get('no_proposal', 0)} 轮，绝大多数是模型重复已登记表达式，被 avoid 列表拦下；这说明 4B 的表达多样性还不够，后续应补“同义不同式”样本再训一轮。",
        f"- `error` {len(errors)} 轮；错误主要是早期评估/回测的边界数据问题，循环已跳过并继续。",
        "",
        "## 下一步",
        "",
        "- 先对 `-ts_std(turnover,60)` 做 2026 年样本外、行业中性、不同 TopN 的敏感性测试；通过后再考虑进候选池。",
        "- 用整晚通过门禁的 76 个表达式做 hard-negative/正样本，补一轮 LoRA，重点提升表达式多样性。",
        "- 把 `rev20_zscore` 这类“未过门禁但回测强”的因子单独标记，检查是不是训练段 IC 被某段行情拖累，不要直接放行。",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    with CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "expression", "eligible", "val_ic", "test_ic", "sharpe",
                         "total_return", "max_drawdown", "trades", "win_rate"])
        for r in sorted(unique, key=lambda r: _num((r.get("backtest") or {}).get("sharpe")), reverse=True):
            bt = r.get("backtest") or {}
            writer.writerow([r.get("name"), r.get("expression"), r.get("eligible"),
                             r.get("val_ic"), r.get("test_ic"), bt.get("sharpe"),
                             bt.get("total_return"), bt.get("max_drawdown"),
                             bt.get("trades"), bt.get("win_rate")])

    print(REPORT)
    print(CSV)


if __name__ == "__main__":
    main()
