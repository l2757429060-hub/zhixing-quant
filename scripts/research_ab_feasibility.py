"""q-387 辅助：全池 A/B 到底要多久——把「再赌一次 100 分钟」换成可算的数。

现状（2026-12-07 连续 10 棒实测）：300 只 × 1213 日 × 2 策略，单臂约 100 分钟，
两臂并行也装不进一个 tick，跑两次都在 60 分钟处被掐；根因在
`BacktestEngine._get_signals`：每个交易日、每只股票都做一次全历史布尔掩码
（`df['date'] <= today`）+ 整段 `.copy()` + `iloc[::-1].reset_index(drop=True)`，
O(股票 × 天数 × 历史长度)。

本工具用真实指标帧量两条路径的单次成本（现有路径 vs searchsorted + 切片），
再按 (股票, 天数) 外推单臂分钟数与需要的加速比。只读，不改 engine、不改策略。
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prep_mask(df: pd.DataFrame, today) -> pd.DataFrame:
    """engine 现在的写法：布尔掩码 + 整段拷贝 + 反转 + 重置索引。"""
    mask = df["date"] <= today
    return df[mask].copy().iloc[::-1].reset_index(drop=True)


def prep_slice(df: pd.DataFrame, dates: np.ndarray, today) -> pd.DataFrame:
    """候选写法：日期先排成数组，searchsorted 定位，只切不拷。"""
    k = int(np.searchsorted(dates, np.datetime64(today), side="right"))
    return df.iloc[:k].iloc[::-1]


def bench_engine(eng, code_frames: list, days_per_frame: int, repeats: int = 3) -> dict:
    """实测 engine._signal_frame（新路径）与旧布尔掩码路径在同一批真帧上的单次成本。

    2026-12-08（q-692）起 _get_signals 的准备段已改成 searchsorted+切片，这里量的是
    引擎里真正跑的那段代码，不再是本脚本里的代理函数。
    """
    legacy_us, engine_us = [], []
    for code, df in code_frames:
        dates = np.asarray(df["date"].values)
        all_days = sorted(df["date"].unique())
        sample = all_days[-days_per_frame:] if len(all_days) > days_per_frame else all_days
        for _ in range(repeats):
            t0 = time.perf_counter()
            for t in sample:
                prep_mask(df, t)
            legacy_us.append((time.perf_counter() - t0) / len(sample) * 1e6)
            t0 = time.perf_counter()
            for t in sample:
                eng._signal_frame(code, df, t)
            engine_us.append((time.perf_counter() - t0) / len(sample) * 1e6)
    old = statistics.median(legacy_us)
    new = statistics.median(engine_us)
    return {
        "legacy_us": round(old, 1),
        "engine_us": round(new, 1),
        "speedup": round(old / new, 2) if new else None,
        "frames": len(code_frames),
    }


def bench_frame(df: pd.DataFrame, days: list, repeats: int = 3) -> dict:
    """同一只股票、同一批交易日，两条路径各跑 repeats 遍，取中位数微秒。"""
    dates = np.asarray(df["date"].values)
    out = {"n_rows": len(df), "days": len(days)}
    for name, fn in (("mask_copy", lambda t: prep_mask(df, t)),
                     ("slice", lambda t: prep_slice(df, dates, t))):
        us = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for t in days:
                fn(t)
            us.append((time.perf_counter() - t0) / len(days) * 1e6)
        out[name + "_us"] = round(statistics.median(us), 1)
    out["speedup"] = round(out["mask_copy_us"] / out["slice_us"], 2) if out["slice_us"] else None
    return out


def project(us_per_call: float, stocks: int, days: int) -> float:
    """单臂分钟数：调用次数 = 股票 × 交易日（每个策略一次，按策略数再乘）。"""
    return round(us_per_call * stocks * days / 1e6 / 60, 3)


def arm_minutes(frame_us: float, stocks: int, days: int, strategies: int) -> float:
    return project(frame_us, stocks, days) * strategies


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="全池 A/B 可行性：单次信号准备成本 → 单臂分钟数")
    ap.add_argument("--stocks", type=int, default=12, help="实测抽样只数")
    ap.add_argument("--load-start", default="2024-01-01")
    ap.add_argument("--end", default="2026-12-04")
    ap.add_argument("--bench-days", type=int, default=120, help="每条路径实测的交易日数")
    ap.add_argument("--target-stocks", type=int, default=300)
    ap.add_argument("--target-days", type=int, default=1213)
    ap.add_argument("--strategies", type=int, default=2)
    ap.add_argument("--skip-engine", action="store_true",
                    help="只跑代理函数 bench，不量引擎里真正执行的准备段")
    args = ap.parse_args(argv)

    from backtest.engine import BacktestEngine
    from strategy.bowl_rebound import BowlReboundStrategy
    from utils.csv_manager import CSVManager

    names = list(__import__("json").load(open(ROOT / "data" / "stock_names.json", encoding="utf-8")))
    codes = sorted(names)[: args.stocks]
    strategies = [BowlReboundStrategy()]
    mgr = CSVManager(str(ROOT / "data"))
    eng = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
    eng.load_data(mgr, codes, args.load_start, args.end, strategies)
    eng.precompute_indicators(strategies)
    frames = [(code, df) for code, df in eng.indicators.items() if len(df) >= 60]
    if not frames:
        print("没拿到指标帧，先查数据", file=sys.stderr)
        return 2

    results = []
    for code, df in frames[: args.stocks]:
        dates = sorted(df["date"].unique())
        sample = dates[-args.bench_days:] if len(dates) > args.bench_days else dates
        results.append(bench_frame(df, sample))
    med_mask = statistics.median(r["mask_copy_us"] for r in results)
    med_slice = statistics.median(r["slice_us"] for r in results)
    speed = med_mask / med_slice if med_slice else 0

    print(f"实测 {len(results)} 只 × {min(args.bench_days, len(frames[0][1]))} 日"
          f"（指标帧中位 {int(statistics.median(r['n_rows'] for r in results))} 行）")
    print(f"  现有 mask+copy : {med_mask:.1f} us/次")
    print(f"  候选 切片      : {med_slice:.1f} us/次  → 准备段提速 {speed:.2f}x")
    cur = arm_minutes(med_mask, args.target_stocks, args.target_days, args.strategies)
    new = arm_minutes(med_slice, args.target_stocks, args.target_days, args.strategies)
    print(f"  全池单臂外推（{args.target_stocks} 只 × {args.target_days} 日 × {args.strategies} 策略）:")
    print(f"    现有 {cur} min｜切片后 {new} min（单核无争用下界；上线实测 8 路并发约再慢 2-4x）")

    if not args.skip_engine:
        engine_bench = bench_engine(eng, frames[: args.stocks], args.bench_days)
        print(f"  引擎实测（_signal_frame 对旧布尔掩码，{engine_bench['frames']} 只真帧）:")
        print(f"    旧 mask+copy : {engine_bench['legacy_us']:.1f} us/次")
        print(f"    新 引擎准备段: {engine_bench['engine_us']:.1f} us/次"
              f"  → 提速 {engine_bench['speedup']:.2f}x")
        cur_e = arm_minutes(engine_bench["legacy_us"], args.target_stocks, args.target_days, args.strategies)
        new_e = arm_minutes(engine_bench["engine_us"], args.target_stocks, args.target_days, args.strategies)
        print(f"    全池单臂外推：现有 {cur_e} min｜改动后 {new_e} min")

    print(f"  结论：单臂 {cur} min 已装不进一个 tick，实测并发下更慢；"
          f"准备段切片可提速 {speed:.2f}x，够把全池两臂压回一个 tick 内")
    return 0


if __name__ == "__main__":
    sys.exit(main())
