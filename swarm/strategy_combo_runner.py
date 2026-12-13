#!/usr/bin/env python
"""
策略组合回测引擎 — 多策略并行运行，测试共振/确认/轮动效果。

测试三个组合机制:
  1. resonance — B2/砖型图持仓被B1确认后，转为B1动态离场规则
  2. co_signal  — 多策略同日对同一股票出信号，加仓或超配
  3. rotation  — 根据市场状态切换主策略 (TODO)
"""
import sys, json, time, random, argparse
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding='utf-8')

from strategy.bowl_rebound import BowlReboundStrategy
from strategy.brick_chart import BrickChartStrategy
from strategy.single_needle import SingleNeedleStrategy
from strategy.lowvol_dividend import LowVolDividendStrategy
from utils.csv_manager import CSVManager
from backtest.engine_factory import create_engine, create_strategy


# Available strategies for combo testing
STRATEGIES = {
    "BowlReboundStrategy": BowlReboundStrategy,
    "BrickChartStrategy": BrickChartStrategy,
    "SingleNeedleStrategy": SingleNeedleStrategy,
    "LowVolDividendStrategy": LowVolDividendStrategy,
}


def load_combo_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sample_stocks(data_dir: str, prefixes: list[str], per_prefix: int, seed: int) -> list[str]:
    names = json.load(open(f"{data_dir}/stock_names.json", "r", encoding="utf-8"))
    codes = sorted(names.keys())
    rng = random.Random(seed)
    by_prefix = defaultdict(list)
    for c in codes:
        by_prefix[c[:2]].append(c)
    samples = []
    for p in prefixes:
        if p in by_prefix:
            samples.extend(rng.sample(by_prefix[p], min(per_prefix, len(by_prefix[p]))))
    return samples


def load_yaml_baseline(strategy_name: str) -> dict:
    """Load baseline params from strategy_params.yaml."""
    import yaml
    yaml_path = Path(__file__).resolve().parent.parent / "config" / "strategy_params.yaml"
    if yaml_path.exists():
        with open(yaml_path, "r", encoding="utf-8") as f:
            all_params = yaml.safe_load(f)
        return dict(all_params.get(strategy_name, {}))
    return {}


def run_combo_backtest(config: dict) -> dict:
    """Run a multi-strategy combo backtest."""
    project_root = Path(__file__).resolve().parent.parent
    data_dir = str(project_root / "data")
    sc = config["sample_config"]
    ep = config["engine_params"]
    dr = config["date_range"]
    combo_params = config.get("combo_params", {})

    # Sample stocks
    codes = sample_stocks(data_dir, sc["prefixes"], sc["per_prefix"], sc["seed"])

    # Create strategies from combo _strategies (full names) via factory
    strategy_names = combo_params.get("_strategies", config.get("strategies", ["BowlReboundStrategy"]))
    strategies = []
    for sname in strategy_names:
        s = create_strategy(sname)
        if s:
            strategies.append(s)

    if not strategies:
        return {"error": "no valid strategies"}

    # ── 仓位倾斜 (tilt) ──
    tilt = combo_params.get("tilt", "neutral")
    strategy_tilt = {}
    if tilt == "bull":
        strategy_tilt = {"BowlReboundStrategy": 1.5, "LowVolDividendStrategy": 0.5}
    elif tilt == "bear":
        strategy_tilt = {"BowlReboundStrategy": 0.5, "LowVolDividendStrategy": 1.5}

    # Unified engine via factory
    mgr = CSVManager(data_dir)
    engine = create_engine(overrides=ep, strategy_tilt=strategy_tilt)

    # Load data & precompute for all strategies
    engine.load_data(mgr, codes, dr["start"], dr["end"], strategies)
    engine.precompute_indicators(strategies)

    # ── Run backtest with all strategies ──
    t0 = time.time()
    engine.run(strategies)
    elapsed = time.time() - t0

    summary = engine.summary()
    trades = engine.closed_trades

    # ── Analyze cross-strategy effects ──
    resonance_trades = []    # B2/BrickChart → B1 converted
    co_signal_trades = []    # Multi-strategy same-day signals
    by_strategy = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0.0})

    for t in trades:
        s = t.strategy
        by_strategy[s]["trades"] += 1
        if t.pnl_pct > 0:
            by_strategy[s]["wins"] += 1
        by_strategy[s]["pnl"] += t.pnl_pct

        # Detect resonance exits
        if t.exit_reason in ("b2_next_day", "brick_exit"):
            # Check if B1 confirmed (exit was prevented)
            pass  # Resonance is tracked at entry, not exit

        if hasattr(t, 'resonance_source') and t.resonance_source:
            resonance_trades.append(t)

    # ── Build per-strategy results ──
    strategy_results = {}
    for sname, stats in by_strategy.items():
        wr = stats["wins"] / stats["trades"] if stats["trades"] > 0 else 0
        strategy_results[sname] = {
            "trades": stats["trades"],
            "win_rate": round(wr * 100, 1),
            "total_pnl_pct": round(stats["pnl"] * 100, 1),
        }

    return {
        "sharpe": round(summary.get("sharpe_ratio", 0), 4),
        "return_pct": float(str(summary.get("total_return", "0%")).rstrip("%")),
        "trades": summary.get("total_trades", 0),
        "max_drawdown": str(summary.get("max_drawdown", "0%")),
        "by_strategy": strategy_results,
        "resonance_count": len(resonance_trades),
        "co_signal_count": len(co_signal_trades),
        "elapsed_sec": round(elapsed, 1),
        "combo_params": combo_params,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_combo_config(args.config)
    print(f"=== Combo Backtest: {config.get('combo_name', '?')} ===")
    print(f"  Strategies: {config.get('strategies', [])}")
    print(f"  Combos: {config.get('combo_count', 0)}")

    results = []
    for idx, combo in enumerate(config.get("combos", []), 1):
        config["combo_params"] = combo
        r = run_combo_backtest(config)
        r["combo_idx"] = idx
        r["combo_label"] = combo.get("_label", f"#{idx}")
        results.append(r)
        print(f"  [{idx}/{config['combo_count']}] {r['combo_label']} "
              f"sharpe={r['sharpe']:+.2f} ret={r['return_pct']:+.1f}% "
              f"trades={r['trades']}")

    # Sort by Sharpe
    results.sort(key=lambda r: r["sharpe"], reverse=True)

    out_dir = Path(__file__).resolve().parent.parent / "swarm" / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"combo_{config.get('batch_id', 0):02d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "batch_id": config.get("batch_id", 0),
            "combo_name": config.get("combo_name", "?"),
            "results": results,
        }, f, ensure_ascii=False, indent=2)

    if results:
        best = results[0]
        print(f"\nBest: Sharpe {best['sharpe']:+.2f} | {best['combo_label']}")


if __name__ == "__main__":
    main()
