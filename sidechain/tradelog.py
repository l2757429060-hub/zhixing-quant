"""逐笔交易账本：读回测 JSON 里的 trades，做统计、导 CSV、命令行核对。

回测引擎每笔成交都记了 code/买入日期价格/卖出日期价格/股数/盈亏/离场原因，
这里只做读取与聚合，不改任何回测逻辑。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from sidechain.registry import BACKTEST_DIR, SC_ROOT

TRADE_FIELDS = [
    "code", "name", "entry_date", "entry_price", "shares",
    "exit_date", "exit_price", "exit_reason", "holding_days",
    "pnl_pct", "pnl_amount", "entry_cost", "strategy",
]


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize(trades: list[dict[str, Any]]) -> dict[str, Any]:
    """胜率、盈亏比、期望值、按离场原因分布——全部从逐笔记录算出来。"""
    rows = [t for t in trades if t.get("exit_date")]
    pnls = [float(t.get("pnl_pct") or 0.0) for t in rows]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    n = len(rows)
    if not n:
        return {"trades": 0}
    gross_win = sum(p for p in wins)
    gross_loss = abs(sum(p for p in losses))
    holds = [t["holding_days"] for t in rows if t.get("holding_days") is not None]
    by_reason: dict[str, int] = {}
    by_year: dict[str, dict[str, float]] = {}
    for t in rows:
        reason = str(t.get("exit_reason") or "unknown")
        by_reason[reason] = by_reason.get(reason, 0) + 1
        year = str(t.get("entry_date") or "")[:4] or "unknown"
        slot = by_year.setdefault(year, {"n": 0, "pnl": 0.0})
        slot["n"] += 1
        slot["pnl"] += float(t.get("pnl_pct") or 0.0)
    return {
        "trades": n,
        "win_rate": round(len(wins) / n, 4),
        "avg_win": round(sum(wins) / len(wins), 4) if wins else 0.0,
        "avg_loss": round(sum(losses) / len(losses), 4) if losses else 0.0,
        "payoff": round((sum(wins) / len(wins)) / abs(sum(losses) / len(losses)), 2)
        if wins and losses and sum(losses) else None,
        "expectancy": round(sum(pnls) / n, 4),
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss else None,
        "best": round(max(pnls), 4),
        "worst": round(min(pnls), 4),
        "avg_holding_days": round(sum(holds) / len(holds), 1) if holds else None,
        "by_exit_reason": by_reason,
        "by_year": {k: {"n": v["n"], "avg_pnl": round(v["pnl"] / v["n"], 4)} for k, v in sorted(by_year.items())},
    }


def write_csv(trades: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRADE_FIELDS + ["partial_exits"], extrasaction="ignore")
        writer.writeheader()
        for t in trades:
            row = dict(t)
            row["partial_exits"] = json.dumps(t.get("partial_exits") or [], ensure_ascii=False)
            writer.writerow(row)
    return path


def load_trades(item_id: str) -> list[dict[str, Any]]:
    path = BACKTEST_DIR / f"{item_id}.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    return data.get("trades") or []


def round_trades(round_no: int) -> list[dict[str, Any]]:
    """把某一轮归档里所有因子的逐笔记录合并出来。"""
    folder = SC_ROOT / "archive" / f"round_{round_no:03d}"
    payload_path = folder / "round.json"
    if not payload_path.exists():
        return []
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    out = []
    for row in payload.get("results") or []:
        for t in load_trades(str(row.get("id") or "")):
            t["item_id"] = row.get("id")
            t["item_name"] = row.get("name")
            out.append(t)
    return out


def ensure_trades(item_id: str, record: dict[str, Any], *, name: str | None = None,
                  csv_dir: Path | None = None) -> dict[str, Any]:
    """回测记录补逐笔 + 统计 + CSV；旧记录没有 trades 时返回带说明的空统计。"""
    trades = record.get("trades") or []
    stats = summarize(trades)
    record["trade_stats"] = stats
    if trades:
        target = (csv_dir or (SC_ROOT / "trades")) / f"{item_id}.csv"
        write_csv(trades, target)
        record["trade_csv"] = str(target)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="查看侧链回测的逐笔成交")
    parser.add_argument("--item", default=None, help="因子 id（backtests/<id>.json）")
    parser.add_argument("--round", type=int, default=None, help="按轮次汇总")
    parser.add_argument("--limit", type=int, default=10, help="打印前多少笔")
    parser.add_argument("--csv", default=None, help="导出 CSV 路径")
    args = parser.parse_args(argv)

    if args.round:
        trades = round_trades(args.round)
        title = f"round {args.round}"
    elif args.item:
        trades = load_trades(args.item)
        title = args.item
    else:
        parser.error("--item 或 --round 至少给一个")
        return 2

    stats = summarize(trades)
    print(json.dumps({"scope": title, "stats": stats}, ensure_ascii=False, indent=2))
    for t in trades[: max(0, args.limit)]:
        print(f"{t.get('entry_date')} -> {t.get('exit_date')}  {t.get('code')} {t.get('name')}  "
              f"{t.get('shares')}股  {float(t.get('pnl_pct') or 0) * 100:+.1f}%  {t.get('exit_reason')}")
    if args.csv and trades:
        path = Path(args.csv)
        write_csv(trades, path)
        print(f"csv -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["summarize", "write_csv", "load_trades", "round_trades", "ensure_trades", "TRADE_FIELDS"]
