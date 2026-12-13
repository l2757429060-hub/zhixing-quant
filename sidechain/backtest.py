"""侧链回测：把候选因子丢进现有回测引擎，结果原样存档。

只调用 factor_discovery.factor_backtest.run_factor_backtest，不改回测引擎本身。
每次回测落一份独立 JSON，便于对比与复盘：
    data/reports/sidechain/backtests/<item_id>.json
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any

from sidechain.registry import BACKTEST_DIR, SC_ROOT, now

DEFAULT_PERIOD = ("2024-01-01", "2025-12-31")
QUICK_PERIOD = ("2024-07-01", "2025-06-30")


def _num(text: Any) -> float | None:
    """把 '12.34%' / 0.1234 / '-5.1%' 统一成浮点百分比。"""
    if isinstance(text, (int, float)):
        return float(text)
    if not isinstance(text, str):
        return None
    s = text.strip().replace(",", "")
    pct = s.endswith("%")
    if pct:
        s = s[:-1]
    try:
        value = float(s)
    except ValueError:
        return None
    return value / 100.0 if pct else value


def _parse_summary(summary: dict[str, Any]) -> dict[str, Any]:
    trades = summary.get("total_trades") or summary.get("trades") or 0
    if isinstance(trades, dict):
        trades = trades.get("count", 0)
    return {
        "total_return": _num(summary.get("total_return")),
        "annual_return": _num(summary.get("annual_return")),
        "max_drawdown": _num(summary.get("max_drawdown")),
        "sharpe": _num(summary.get("sharpe_ratio") or summary.get("sharpe")),
        "win_rate": _num(summary.get("win_rate")),
        "trades": int(trades or 0),
        "final_nav": _num(summary.get("final_nav")),
        "initial_cash": _num(summary.get("initial_cash")),
    }


def run_one(
    *,
    item_id: str,
    name: str,
    expression: str,
    direction: int = 1,
    stocks: int = 60,
    start: str | None = None,
    end: str | None = None,
    top_n: int = 15,
    rebalance: str = "monthly",
    quick: bool = True,
    data_dir: str = "data",
) -> dict[str, Any]:
    """跑一个因子的组合回测，返回（并落盘）结果。"""
    from factor_discovery.factor_backtest import run_factor_backtest

    if quick:
        start = start or QUICK_PERIOD[0]
        end = end or QUICK_PERIOD[1]
    else:
        start = start or DEFAULT_PERIOD[0]
        end = end or DEFAULT_PERIOD[1]

    started = time.monotonic()
    record: dict[str, Any] = {
        "id": item_id,
        "name": name,
        "expression": expression,
        "direction": direction,
        "params": {
            "stocks": stocks, "top_n": top_n, "rebalance": rebalance,
            "start": start, "end": end, "quick": quick,
        },
        "started_at": now(),
    }
    try:
        result = run_factor_backtest(
            name=name,
            expression=expression,
            direction=direction,
            start=start,
            end=end,
            top_n=top_n,
            stocks=stocks,
            rebalance=rebalance,
            data_dir=data_dir,
            with_trades=True,
        )
        summary = result.get("summary") or {}
        record["summary"] = summary
        record["metrics"] = _parse_summary(summary)
        record["plan"] = result.get("plan") or {}
        record["trades"] = result.get("trades") or []
        record["ok"] = True
    except Exception as exc:  # noqa: BLE001 - 单个因子失败不能中断整轮
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-1200:]
    record["elapsed_s"] = round(time.monotonic() - started, 1)
    if record.get("ok"):
        from sidechain.tradelog import ensure_trades

        ensure_trades(item_id, record, name=name)

    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    out = BACKTEST_DIR / f"{item_id}.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def load_backtest(item_id: str) -> dict[str, Any] | None:
    path = BACKTEST_DIR / f"{item_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def archive_round(round_no: int, payload: dict[str, Any]) -> Path:
    """每轮回测报告存档：archive/round_XX/round.json + 人类可读的 report.md。"""
    folder = SC_ROOT / "archive" / f"round_{round_no:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "round.json"
    if target.exists():
        # 同一轮重复归档（先存一次、调优后再补一次）允许更新；不同轮绝不覆盖
        try:
            old = json.loads(target.read_text(encoding="utf-8"))
            if int(old.get("round") or 0) != int(round_no):
                raise RuntimeError(f"轮次冲突：{folder} 已被第 {old.get('round')} 轮占用")
        except json.JSONDecodeError:
            raise
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [f"# 侧链回测报告 · 第 {round_no} 轮", "", f"时间：{payload.get('finished_at')}", ""]
    stats = payload.get("stats") or {}
    lines += [
        f"- 本轮回测 {stats.get('tested', 0)} 个，失败 {stats.get('failed', 0)} 个",
        f"- 合格 {stats.get('validated', 0)} 个，晋升 {stats.get('promoted', 0)} 个",
        f"- 耗时 {payload.get('elapsed_s', 0)} 秒",
        "",
        "| 因子 | 类型 | 年化 | 最大回撤 | 胜率 | 交易数 | 得分 | 状态 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in payload.get("results", []):
        m = row.get("metrics") or {}
        def pct(v):
            return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "—"
        lines.append(
            f"| {row.get('name')} | {row.get('kind')} | {pct(m.get('annual_return'))} | "
            f"{pct(m.get('max_drawdown'))} | {pct(m.get('win_rate'))} | {m.get('trades', 0)} | "
            f"{row.get('score', '—')} | {row.get('status', '—')} |"
        )
    screen = payload.get("screen") or {}
    if screen.get("rows"):
        lines += [
            "",
            f"## 向量粗筛（{screen.get('elapsed_s', 0)} 秒，{screen.get('planned', 0)} 个候选）",
            "",
            "| 排名 | 因子 | 粗筛分 | 去留 |",
            "|---|---|---|---|",
        ]
        for row in screen["rows"]:
            score = row.get("score")
            text = f"{score:.3f}" if isinstance(score, (int, float)) else "—"
            lines.append(
                f"| {row.get('rank', '—')} | {row.get('name')} | {text} | "
                f"{'进引擎复核' if row.get('kept') else '粗筛淘汰'} |"
            )
    lines += ["", "## 逐笔明细（可核对）", ""]
    for row in payload.get("results", []):
        ts = row.get("trade_stats") or {}
        if not ts.get("trades"):
            lines.append(f"- {row.get('name')}：无逐笔记录（旧回测或回测失败）")
            continue
        lines.append(
            f"- {row.get('name')}：{ts.get('trades')} 笔，胜率 {pct(ts.get('win_rate'))}，"
            f"盈亏比 {ts.get('payoff') or '—'}，期望 {pct(ts.get('expectancy'))}，"
            f"平均持有 {ts.get('avg_holding_days') or '—'} 天；CSV：{row.get('trade_csv') or '—'}"
        )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


__all__ = ["run_one", "load_backtest", "archive_round", "DEFAULT_PERIOD", "QUICK_PERIOD"]
