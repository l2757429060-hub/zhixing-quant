"""研究层向量化回测 PoC。

目的：验证“把逐日事件循环换成矩阵化计算”能否在保持逐笔口径的前提下，
把单因子回测从约 100 秒压到秒级。只新增研究工具，不改 strategy/ 与
backtest/engine.py；事件引擎仍是唯一审计口径。

口径对齐：
- 信号：直接复用 factor_discovery.factor_backtest.load_factor_panel /
  build_rotation_plan，保证选股与再平衡日完全一致；
- 成交：复用 utils.execution_policy 的 can_fill / slippage_rate /
  commission / stamp_tax_rate，复制引擎“收盘信号、次日开盘成交”的路径；
- 现金：逐笔顺序买入，position_size = 0.95 / top_n，按当前现金计算；
- 期末：不强制平仓，未平仓持仓按最后收盘价计入净值。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_discovery.evaluator import load_universe
from factor_discovery.factor_backtest import build_rotation_plan
from utils.execution_policy import (
    can_fill,
    commission,
    sell_date_allowed,
    slippage_rate,
    stamp_tax_rate,
)
from utils.technical import get_lot_size
from utils.csv_manager import CSVManager

DEFAULT_ITEMS = (
    "advc007_02",
    "adv008_01_quiet_breakout_volume_dr",
    "adv008_02_quiet_breakout_bowl_posi",
    "advc008_01",
)
BACKTEST_DIR = ROOT / "data" / "reports" / "sidechain" / "backtests"
OUT_DIR = ROOT / "data" / "reports" / "sidechain" / "poc"


@dataclass
class Bars:
    dates: pd.DatetimeIndex
    codes: list[str]
    open: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    turnover: np.ndarray
    prev_close: np.ndarray
    prev_turnover: np.ndarray
    close_ffill: np.ndarray
    bar_count: np.ndarray
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    index: dict[str, int] = field(default_factory=dict)

    def row(self, code: str, i: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        j = self.index[code]
        if i < 0 or not np.isfinite(self.open[i, j]):
            return None, None
        current = {
            "open": float(self.open[i, j]),
            "close": float(self.close[i, j]),
            "volume": float(self.volume[i, j]),
        }
        previous = {
            "close": float(self.prev_close[i, j]) if np.isfinite(self.prev_close[i, j]) else None,
            "turnover": float(self.prev_turnover[i, j]) if np.isfinite(self.prev_turnover[i, j]) else None,
        }
        if previous["close"] is None:
            return current, None
        return current, previous


def load_bars(codes: list[str], start: str, end: str, data_dir: str = "data") -> Bars:
    """读 CSV，构建 日期×代码 的成交/估值矩阵，并保留全历史供因子计算。"""
    load_start = (pd.Timestamp(start) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    manager = CSVManager(data_dir)
    frames: dict[str, pd.DataFrame] = {}
    windows: dict[str, pd.DataFrame] = {}
    all_dates: set[pd.Timestamp] = set()
    for code in codes:
        df = manager.read_stock(code)
        if df is None or df.empty or len(df) < 60:
            continue
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.sort_values("date").reset_index(drop=True)
        frames[code] = df
        win = df[(df["date"] >= pd.Timestamp(load_start)) & (df["date"] <= pd.Timestamp(end))].copy()
        if win.empty:
            continue
        win["prev_close"] = win["close"].shift(1)
        win["prev_turnover"] = win["turnover"].shift(1)
        windows[code] = win
        all_dates.update(win["date"].tolist())

    if not windows:
        raise ValueError("没有可用行情")

    dates = pd.DatetimeIndex(sorted(all_dates))
    used = list(windows)
    shape = (len(dates), len(used))
    open_m = np.full(shape, np.nan)
    close_m = np.full(shape, np.nan)
    volume_m = np.full(shape, np.nan)
    turnover_m = np.full(shape, np.nan)
    prev_close_m = np.full(shape, np.nan)
    prev_turnover_m = np.full(shape, np.nan)
    for j, code in enumerate(used):
        df = windows[code].set_index("date").reindex(dates)
        open_m[:, j] = df["open"].to_numpy(dtype=float)
        close_m[:, j] = df["close"].to_numpy(dtype=float)
        volume_m[:, j] = df["volume"].to_numpy(dtype=float)
        turnover_m[:, j] = df["turnover"].to_numpy(dtype=float)
        prev_close_m[:, j] = df["prev_close"].to_numpy(dtype=float)
        prev_turnover_m[:, j] = df["prev_turnover"].to_numpy(dtype=float)
    close_ffill = pd.DataFrame(close_m).ffill().to_numpy(dtype=float)
    bar_count = np.cumsum(np.isfinite(open_m), axis=0)
    return Bars(
        dates=dates, codes=used, open=open_m, close=close_m, volume=volume_m,
        turnover=turnover_m, prev_close=prev_close_m, prev_turnover=prev_turnover_m,
        close_ffill=close_ffill, bar_count=bar_count, frames=frames,
        index={c: j for j, c in enumerate(used)},
    )


def panel_from_bars(expression: str, bars: Bars, start: str, end: str, data_dir: str = "data") -> pd.DataFrame:
    """与 factor_discovery.load_factor_panel 同口径，但复用已读行情，避免二次 IO。"""
    from factor_discovery.expression import FactorExpression

    expr = FactorExpression(expression)
    names = _name_map(data_dir)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    parts: list[pd.DataFrame] = []
    for code in bars.codes:
        df = bars.frames[code].copy()
        df["factor"] = expr.eval(df)
        df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
        if df.empty:
            continue
        df["code"] = code
        df["name"] = names.get(code, "")
        parts.append(df[["date", "code", "name", "close", "volume", "factor"]])
    if not parts:
        raise ValueError("没有可用因子值")
    return pd.concat(parts, ignore_index=True)


@dataclass
class Order:
    code: str
    name: str
    signal_date: pd.Timestamp


@dataclass
class Pos:
    code: str
    name: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    entry_cost: float
    pending: bool = False


def _name_map(data_dir: str) -> dict[str, str]:
    path = Path(data_dir) / "stock_names.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def simulate(
    bars: Bars,
    plan,
    *,
    start: str,
    end: str,
    top_n: int = 30,
    initial_cash: float = 1_000_000,
    data_dir: str = "data",
) -> dict[str, Any]:
    names = _name_map(data_dir)
    position_size = 0.95 / top_n
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    eval_idx = [i for i, day in enumerate(bars.dates) if start_ts <= day <= end_ts]
    if not eval_idx:
        raise ValueError("评估区间没有交易日")
    baseline_idx = eval_idx[0] - 1
    if baseline_idx < 0:
        raise ValueError("缺少评估日前一交易日，无法记录基准净值")

    targets = {k: set(v) for k, v in plan.targets.items()}
    cash = float(initial_cash)
    positions: dict[str, Pos] = {}
    pending: list[Order] = []
    closed: list[dict[str, Any]] = []
    nav_rows: list[dict[str, Any]] = [
        {"date": bars.dates[baseline_idx], "nav": cash, "cash": cash}
    ]

    for i in eval_idx:
        day = bars.dates[i]
        key = day.strftime("%Y-%m-%d")
        target = targets.get(key)

        # 1) 盘前：再平衡日卖出非目标；此前卖失败的 pending_exit 每日重试。
        for code in list(positions):
            pos = positions[code]
            if not (pos.pending or (target is not None and code not in target)):
                continue
            current, previous = bars.row(code, i)
            if current is None or previous is None:
                continue
            if not sell_date_allowed(pos.entry_date, day):
                continue
            if not can_fill(code, current, previous, "sell", pos.entry_date, day):
                pos.pending = True
                continue
            price = current["open"] * (1 - slippage_rate(previous, 0.002))
            gross = pos.shares * price
            proceeds = gross - commission(gross, 0.0003) - gross * stamp_tax_rate(day)
            cash += proceeds
            pnl_amount = proceeds - pos.entry_cost
            closed.append({
                "code": code,
                "name": names.get(code, ""),
                "entry_date": pos.entry_date.strftime("%Y-%m-%d"),
                "entry_price": pos.entry_price,
                "shares": pos.shares,
                "exit_date": day.strftime("%Y-%m-%d"),
                "exit_price": price,
                "exit_reason": "factor_rebalance",
                "pnl_pct": pnl_amount / pos.entry_cost if pos.entry_cost else 0.0,
                "pnl_amount": pnl_amount,
                "entry_cost": pos.entry_cost,
            })
            del positions[code]

        # 2) 开盘：执行昨日收盘生成的买单，只尝试一次，失败即撤单。
        remaining: list[Order] = []
        for order in pending:
            if order.signal_date >= day:
                remaining.append(order)
                continue
            current, previous = bars.row(order.code, i)
            if current is None or previous is None:
                continue
            if not can_fill(order.code, current, previous, "buy"):
                continue
            if len(positions) >= top_n or order.code in positions:
                continue
            price = current["open"] * (1 + slippage_rate(previous, 0.002))
            trade_value = cash * position_size
            lot = get_lot_size(order.code)
            shares = int(trade_value / price / lot) * lot
            if shares < lot:
                continue
            cost = shares * price + commission(shares * price, 0.0003)
            while cost > cash and shares >= lot:
                shares -= lot
                cost = shares * price + commission(shares * price, 0.0003)
            if shares < lot:
                continue
            cash -= cost
            positions[order.code] = Pos(
                code=order.code, name=order.name, entry_date=day,
                entry_price=price, shares=shares, entry_cost=cost,
            )
        pending = remaining

        # 3) 收盘：再平衡日生成买单，次日开盘执行。
        if target is not None:
            reserved = set(positions) | {o.code for o in pending}
            for code in bars.codes:
                if len(reserved) >= top_n:
                    break
                if code not in target or code in reserved:
                    continue
                # 与引擎 _get_signals 的 60 根K线门槛一致；否则新上市股票会
                # 被因子面板选中、却在事件引擎里被静默跳过。
                if bars.bar_count[i, bars.index[code]] < 60:
                    continue
                pending.append(Order(code=code, name=names.get(code, ""), signal_date=day))
                reserved.add(code)

        # 4) 收盘估值：停牌按最后可用收盘价。
        value = 0.0
        for code, pos in positions.items():
            j = bars.index[code]
            price = bars.close_ffill[i, j]
            value += pos.shares * (float(price) if np.isfinite(price) else pos.entry_price)
        nav = cash + value
        nav_rows.append({"date": day, "nav": nav, "cash": cash})

    nav_df = pd.DataFrame(nav_rows)
    final_nav = float(nav_df["nav"].iloc[-1])
    total_return = final_nav / initial_cash - 1
    peak = nav_df["nav"].cummax()
    max_dd = float(((nav_df["nav"] - peak) / peak).min())
    days = (nav_df["date"].iloc[-1] - nav_df["date"].iloc[0]).days
    annual = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0.0
    daily = nav_df["nav"].pct_change().dropna()
    sharpe = float((daily.mean() / daily.std()) * math.sqrt(252)) if len(daily) > 1 and daily.std() > 0 else 0.0
    wins = [t for t in closed if t["pnl_pct"] > 0]
    losses = [t for t in closed if t["pnl_pct"] <= 0]
    win_rate = len(wins) / len(closed) if closed else 0.0
    avg_win = float(np.mean([t["pnl_pct"] for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t["pnl_pct"] for t in losses])) if losses else 0.0
    pf = (
        abs(sum(t["pnl_amount"] for t in wins) / sum(t["pnl_amount"] for t in losses))
        if losses and sum(t["pnl_amount"] for t in losses) != 0 else float("inf")
    )
    return {
        "summary": {
            "initial_cash": initial_cash,
            "final_nav": round(final_nav, 2),
            "total_return": total_return,
            "annual_return": annual,
            "max_drawdown": max_dd,
            "sharpe": round(sharpe, 2),
            "trades": len(closed),
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": round(pf, 3) if math.isfinite(pf) else None,
            "open_positions": len(positions),
            "nav_days": len(nav_df),
        },
        "trades": closed,
        "nav": [{"date": d.strftime("%Y-%m-%d"), "nav": round(float(v), 2)} for d, v in zip(nav_df["date"], nav_df["nav"])],
    }


def compare(item_id: str, vec: dict[str, Any], archived: dict[str, Any]) -> dict[str, Any]:
    old = archived.get("trades") or []
    new = vec.get("trades") or []
    old_key = {(t["code"], t["entry_date"]): t for t in old}
    new_key = {(t["code"], t["entry_date"]): t for t in new}
    matched = sorted(set(old_key) & set(new_key))
    only_old = sorted(set(old_key) - set(new_key))
    only_new = sorted(set(new_key) - set(old_key))

    def diff(field_name: str) -> dict[str, float]:
        vals = [abs(float(old_key[k][field_name]) - float(new_key[k][field_name])) for k in matched
                if old_key[k].get(field_name) is not None and new_key[k].get(field_name) is not None]
        if not vals:
            return {"n": 0, "mean": 0.0, "max": 0.0}
        return {"n": len(vals), "mean": float(np.mean(vals)), "max": float(np.max(vals))}

    entry_diff = diff("entry_price")
    exit_diff = diff("exit_price")
    pnl_diff = diff("pnl_pct")
    shares_equal = sum(
        1 for k in matched if int(old_key[k].get("shares") or 0) == int(new_key[k].get("shares") or 0)
    )
    old_m = archived.get("metrics") or {}
    new_m = vec.get("summary") or {}
    return {
        "id": item_id,
        "n_archived": len(old),
        "n_vector": len(new),
        "n_matched": len(matched),
        "only_archived": len(only_old),
        "only_vector": len(only_new),
        "shares_exact": f"{shares_equal}/{len(matched)}",
        "entry_price_abs": entry_diff,
        "exit_price_abs": exit_diff,
        "pnl_abs": pnl_diff,
        "summary_archived": old_m,
        "summary_vector": new_m,
        "annual_diff_pp": round((new_m.get("annual_return", 0) - (old_m.get("annual_return") or 0)) * 100, 4),
        "max_dd_diff_pp": round((new_m.get("max_drawdown", 0) - (old_m.get("max_drawdown") or 0)) * 100, 4),
        "win_rate_diff_pp": round((new_m.get("win_rate", 0) - (old_m.get("win_rate") or 0)) * 100, 4),
        "only_old_samples": [
            {"code": c, "entry_date": d, "pnl_pct": old_key[(c, d)].get("pnl_pct")} for c, d in only_old[:10]
        ],
        "only_new_samples": [
            {"code": c, "entry_date": d, "pnl_pct": new_key[(c, d)].get("pnl_pct")} for c, d in only_new[:10]
        ],
    }


def screen_one(
    expression: str,
    bars: Bars,
    *,
    start: str,
    end: str,
    top_n: int = 30,
    direction: int = 1,
    data_dir: str = "data",
) -> dict[str, Any]:
    """单因子快速筛选，返回与 sidechain 回测 metrics 同构的汇总。

    只做粗排：没有逐笔 CSV、不进归档；进 validated / promoted 前仍必须
    由事件引擎复跑。
    """
    panel = panel_from_bars(expression, bars, start, end, data_dir)
    plan = build_rotation_plan(
        panel, top_n=top_n, direction=direction, rebalance="monthly",
        min_cross_section=20, start=start, end=end,
    )
    vec = simulate(bars, plan, start=start, end=end, top_n=top_n, data_dir=data_dir)
    return {"summary": vec["summary"], "plan": plan.stats, "trades": len(vec["trades"])}


def run_item(item_id: str, *, stocks: int, top_n: int, start: str, end: str, data_dir: str,
             bars: Bars | None = None, universe: list[str] | None = None) -> dict[str, Any]:
    archived = json.loads((BACKTEST_DIR / f"{item_id}.json").read_text(encoding="utf-8"))
    expression = archived["expression"]
    universe = universe or load_universe(stocks, data_dir)
    t0 = time.monotonic()
    if bars is None:
        bars = load_bars(universe, start, end, data_dir)
    t_bars = time.monotonic()
    panel = panel_from_bars(expression, bars, start, end, data_dir)
    t_panel = time.monotonic()
    plan = build_rotation_plan(panel, top_n=top_n, direction=1, rebalance="monthly",
                               min_cross_section=20, start=start, end=end)
    vec = simulate(bars, plan, start=start, end=end, top_n=top_n, data_dir=data_dir)
    t_sim = time.monotonic()
    report = compare(item_id, vec, archived)
    report["timing_s"] = {
        "bars": round(t_bars - t0, 2),
        "panel": round(t_panel - t_bars, 2),
        "simulate": round(t_sim - t_panel, 2),
        "total": round(t_sim - t0, 2),
        "item_total": round(t_sim - t_bars, 2),
        "engine_archived": archived.get("elapsed_s"),
    }
    report["expression"] = expression
    report["plan"] = plan.stats
    report["nav_head"] = vec["nav"][:3]
    report["nav_tail"] = vec["nav"][-3:]
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", default=",".join(DEFAULT_ITEMS))
    parser.add_argument("--stocks", type=int, default=300)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--start", default="2024-07-01")
    parser.add_argument("--end", default="2025-06-30")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    universe = load_universe(args.stocks, args.data_dir)
    t0 = time.monotonic()
    bars = load_bars(universe, args.start, args.end, args.data_dir)
    shared_bars_s = round(time.monotonic() - t0, 2)
    reports = []
    for item_id in [x.strip() for x in args.items.split(",") if x.strip()]:
        print(f"[poc] {item_id} ...", flush=True)
        report = run_item(item_id, stocks=args.stocks, top_n=args.top_n,
                          start=args.start, end=args.end, data_dir=args.data_dir,
                          bars=bars, universe=universe)
        reports.append(report)
        print(
            f"  trades {report['n_archived']}->{report['n_vector']} matched {report['n_matched']} "
            f"| annual {report['summary_archived'].get('annual_return')} -> {report['summary_vector'].get('annual_return')} "
            f"| {report['timing_s']['item_total']}s (engine {report['timing_s']['engine_archived']}s)",
            flush=True,
        )
    total_vector = shared_bars_s + sum(r["timing_s"]["item_total"] for r in reports)
    total_engine = sum(r["timing_s"]["engine_archived"] or 0 for r in reports)
    payload = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "params": {"stocks": args.stocks, "top_n": args.top_n,
                   "start": args.start, "end": args.end, "data_dir": args.data_dir},
        "batch": {
            "shared_bars_s": shared_bars_s,
            "vector_total_s": round(total_vector, 2),
            "engine_total_s": total_engine,
            "speedup": round(total_engine / total_vector, 2) if total_vector > 0 else None,
        },
        "items": reports,
    }
    (out_dir / "vector_poc.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[poc] batch {total_vector:.2f}s vs engine {total_engine:.1f}s = {payload['batch']['speedup']}x")
    print(f"[poc] wrote {out_dir / 'vector_poc.json'}")


if __name__ == "__main__":
    main()
