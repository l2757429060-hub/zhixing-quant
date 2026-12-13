"""q-692：全池两臂单 tick 实跑计时（准备段改成 searchsorted+切片之后）。

`scripts/research_ab_feasibility.py` 给的是外推；本脚本量的是真跑：
全池（默认 300 只）从 BacktestEngine.run 完整跑两条策略，分别计时，
最后给出「两臂合计」的墙钟时间，用来判断装不装得进一个 tick（40 分钟）。

只读回测，不写策略、不改参数；输出一份 JSON 供报告引用。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _legacy_signal_frame(self, code, df_ind, today, date_arrays=None):
    """q-692 之前的准备段：全历史布尔掩码 + 整段 copy + 反转 + reset_index。"""
    mask = df_ind['date'] <= today
    if int(mask.sum()) < 60:
        return None
    return df_ind[mask].copy().iloc[::-1].reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="全池两臂单 tick 实跑计时")
    ap.add_argument("--stocks", type=int, default=300)
    ap.add_argument("--start", default="2021-12-01")
    ap.add_argument("--end", default="2026-12-04")
    ap.add_argument("--legacy-prep", action="store_true",
                    help="把 _signal_frame 换回旧布尔掩码实现，量改动前的同口径耗时")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args(argv)

    from backtest.engine import BacktestEngine
    from factor_discovery.evaluator import load_universe
    from strategy.brick_chart import BrickChartStrategy
    from strategy.single_needle import SingleNeedleStrategy
    from utils.csv_manager import CSVManager

    codes = load_universe(args.stocks, str(ROOT / "data"))
    codes = codes[: args.stocks]
    strategies = [BrickChartStrategy(), SingleNeedleStrategy()]

    t0 = time.time()
    eng = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10,
                         fuse_mode="research")  # 研究口径不熔断，否则 2022 起就不再有信号
    eng.load_data(CSVManager(str(ROOT / "data")), codes, args.start, args.end, strategies)
    load_s = time.time() - t0
    t1 = time.time()
    eng.precompute_indicators(strategies)
    pre_s = time.time() - t1

    prep_path = "new"
    if args.legacy_prep:
        BacktestEngine._signal_frame = _legacy_signal_frame
        prep_path = "legacy"

    arms = []
    for strategy in strategies:
        eng.reset_run_state()
        t2 = time.time()
        result = eng.run([strategy])
        arm_s = time.time() - t2
        arms.append({
            "strategy": strategy.name,
            "seconds": round(arm_s, 1),
            "result": result,
            "trades": len(eng.closed_trades),
            "nav_rows": len(eng.daily_nav),
        })
        print(f"  {strategy.name}: {arm_s:.1f}s（{result}，平仓 {len(eng.closed_trades)} 笔）", flush=True)

    total_arm = sum(a["seconds"] for a in arms)
    summary = {
        "prep_path": prep_path,
        "universe_requested": args.stocks,
        "universe_loaded": len(eng.data),
        "indicator_frames": len(eng.indicators),
        "trading_days": len(eng.trading_days),
        "window": [args.start, args.end],
        "load_s": round(load_s, 1),
        "precompute_s": round(pre_s, 1),
        "arms": arms,
        "two_arms_s": round(total_arm, 1),
        "two_arms_min": round(total_arm / 60, 2),
        "fits_one_tick_40min": total_arm < 40 * 60,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"已写 {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
