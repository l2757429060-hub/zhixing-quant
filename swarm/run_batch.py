#!/usr/bin/env python
"""Worker: load one batch config, run all assigned combos, write results JSON.

Usage:
  python swarm/run_batch.py --config swarm/batch_configs/batch_00.json
  python swarm/run_batch.py --config swarm/batch_configs/batch_00.json --retry 1
"""
import sys, json, time, random, argparse, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding='utf-8')

from strategy.walkforward import STRATEGY_FEATURES
from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine


def load_batch_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def sample_stocks(data_dir: str, prefixes: list[str], per_prefix: int, seed: int) -> list[str]:
    names = json.load(open(f"{data_dir}/stock_names.json", "r", encoding="utf-8"))
    codes = sorted(names.keys())
    rng = random.Random(seed)
    by_prefix = {}
    for c in codes:
        p = c[:2]
        by_prefix.setdefault(p, []).append(c)
    samples = []
    for p in prefixes:
        if p in by_prefix:
            samples.extend(rng.sample(by_prefix[p], min(per_prefix, len(by_prefix[p]))))
    return samples


def setup_engine(data_dir: str, stock_codes: list[str], date_range: dict,
                 engine_params: dict, strategy):
    """Create and prepare a BacktestEngine with precomputed indicators."""
    mgr = CSVManager(data_dir)
    engine = BacktestEngine(
        initial_cash=engine_params.get("initial_cash", 1_000_000),
        max_positions=engine_params.get("max_positions", 10),
        position_size=engine_params.get("position_size", 0.10),
        hold_days=engine_params.get("hold_days", 10),
        take_profit=engine_params.get("take_profit", 0.15),
        stop_loss=engine_params.get("stop_loss", -0.05),
    )
    engine.load_data(mgr, stock_codes,
                     date_range["start"], date_range["end"],
                     [strategy])
    engine.precompute_indicators([strategy])
    return engine


def run_batch(config: dict) -> dict:
    """Run all combos in a batch config, return results dict."""
    project_root = Path(__file__).resolve().parent.parent
    data_dir = str(project_root / "data")
    sc = config["sample_config"]
    ep = config["engine_params"]
    dr = config["date_range"]

    # Sample and setup (once)
    codes = sample_stocks(data_dir, sc["prefixes"], sc["per_prefix"], sc["seed"])
    template = BowlReboundStrategy()
    engine = setup_engine(data_dir, codes, dr, ep, template)

    # Save base indicators for reset between combos
    base_indicators = {code: df.copy() for code, df in engine.indicators.items()}

    feature_names = config["feature_names"]
    combo_results = []
    errors = []
    t0 = time.time()

    for idx, mask in enumerate(config["combos"], 1):
        s = BowlReboundStrategy()
        s.params["features"] = mask
        if not mask.get("macd_filter", True):
            s.params.setdefault("macd", {})["enabled"] = False

        try:
            # Restore indicators from base copy and recalculate for this mask
            for code in list(engine.data.keys()):
                if code in base_indicators:
                    engine.indicators[code] = s.calculate_indicators(
                        base_indicators[code].copy()
                    )

            # Reset engine state
            engine.cash = engine.initial_cash
            engine.positions = []
            engine.closed_trades = []
            engine.daily_nav = []

            engine.run([s])
            sm = engine.summary()

            sharpe = sm.get("sharpe_ratio", 0) or 0
            ret = float(str(sm.get("total_return", "0%")).rstrip("%")) / 100
            trades = sm.get("total_trades", 0)
            max_dd = sm.get("max_drawdown", 0) or 0

        except Exception as e:
            sharpe = -999
            ret = 0
            trades = 0
            max_dd = 0
            err_msg = f"combo[{idx}] {e}"
            errors.append(err_msg)
            print(f"  ERROR {err_msg}", flush=True)

        active = [f for f, v in mask.items() if v]
        combo_results.append({
            "sharpe": round(sharpe, 4),
            "return_pct": round(ret * 100, 2),
            "trades": trades,
            "max_drawdown": round(max_dd * 100, 2) if isinstance(max_dd, (int, float)) else max_dd,
            "active_features": active,
            "mask": mask,
        })

        elapsed_m = (time.time() - t0) / 60
        remaining = len(config["combos"]) - idx
        eta = (elapsed_m / idx * remaining) if idx else 0
        print(f"  [{idx}/{len(config['combos'])}] active={len(active)} "
              f"sharpe={sharpe:+.2f} ret={ret:+.1%} trades={trades} "
              f"| {elapsed_m:.0f}m ETA{eta:.0f}m", flush=True)

    elapsed_m = (time.time() - t0) / 60
    return {
        "batch_id": config["batch_id"],
        "strategy": config["strategy"],
        "combo_count": len(combo_results),
        "elapsed_minutes": round(elapsed_m, 1),
        "errors": errors,
        "results": combo_results,
        "engine_params": ep,
        "date_range": dr,
        "stock_count": len(codes),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to batch config JSON")
    parser.add_argument("--retry", type=int, default=0, help="Retry attempt number (0=first)")
    parser.add_argument("--output-dir", default=None, help="Override results output dir")
    args = parser.parse_args()

    config = load_batch_config(args.config)

    print(f"=== Worker batch_{config['batch_id']:02d} ===")
    print(f"  Strategy: {config['strategy']}")
    print(f"  Combos: {config['combo_count']}/{config['total_combos']}")
    print(f"  Date: {config['date_range']['start']} → {config['date_range']['end']}")
    if args.retry > 0:
        print(f"  Retry attempt: {args.retry}/2")
        # On retry, use a different random seed to vary stock sample slightly
        config["sample_config"]["seed"] += args.retry * 100

    try:
        result = run_batch(config)
    except Exception as e:
        # Retry logic: up to 2 retries
        if args.retry < 2:
            print(f"\n!!! Batch failed: {e}")
            traceback.print_exc()
            print(f"!!! Retrying ({args.retry + 1}/2)...")
            # Re-invoke self with incremented retry count
            import subprocess
            retry_args = [
                sys.executable, __file__,
                "--config", args.config,
                "--retry", str(args.retry + 1),
            ]
            if args.output_dir:
                retry_args += ["--output-dir", args.output_dir]
            subprocess.run(retry_args, check=True)
            return
        else:
            # Max retries exceeded — write error result
            print(f"\n!!! Batch failed after 2 retries: {e}")
            result = {
                "batch_id": config["batch_id"],
                "strategy": config["strategy"],
                "combo_count": 0,
                "elapsed_minutes": 0,
                "errors": [f"Max retries exceeded: {e}\n{traceback.format_exc()}"],
                "results": [],
                "engine_params": config["engine_params"],
                "date_range": config["date_range"],
                "stock_count": 0,
            }

    # Write results
    project_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.output_dir) if args.output_dir else project_root / "swarm" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"batch_{config['batch_id']:02d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    n_ok = len([r for r in result["results"] if r["sharpe"] > -900])
    n_err = len(result["errors"])
    print(f"\n=== batch_{config['batch_id']:02d} DONE ===")
    print(f"  Results: {n_ok} ok, {n_err} errors")
    print(f"  Elapsed: {result['elapsed_minutes']}m")
    print(f"  Output: {out_path}")


if __name__ == "__main__":
    main()
