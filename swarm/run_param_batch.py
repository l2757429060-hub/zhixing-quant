#!/usr/bin/env python
"""Worker: load one param batch config, run all combos, write results.

Usage:
  python swarm/run_param_batch.py --config swarm/batch_configs/param_batch_00.json
"""
import sys, json, time, random, argparse, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding='utf-8')

from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine_factory import create_engine, create_strategy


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


def load_yaml_baseline(strategy_name: str) -> dict:
    """Load baseline params from strategy_params.yaml."""
    import yaml
    yaml_path = Path(__file__).resolve().parent.parent / "config" / "strategy_params.yaml"
    if yaml_path.exists():
        with open(yaml_path, "r", encoding="utf-8") as f:
            all_params = yaml.safe_load(f)
        return dict(all_params.get(strategy_name, {}))
    return {}


def make_strategy_params(combo: dict, param_names: list[str], features: dict,
                         baseline: dict = None) -> dict:
    """Build strategy init params: YAML baseline → combo override → features."""
    params = dict(baseline) if baseline else {}
    params.pop("features", None)  # 用传入的 features 替换
    macd_overrides = {}
    for name in param_names:
        if name != name:
            continue
        val = combo[name]
        # MACD子参数 → 注入 params["macd"]
        if name.startswith("macd_"):
            macd_overrides[name[5:]] = val
        else:
            params[name] = val
    if macd_overrides:
        params.setdefault("macd", {}).update(macd_overrides)
    params["features"] = features
    return params


def make_engine_params(base_ep: dict, combo: dict, param_names: list[str]) -> dict:
    """Override engine params from combo."""
    ep = dict(base_ep)
    engine_names = {"hold_days", "take_profit", "stop_loss", "dynamic_exit",
                    "max_positions", "position_size", "max_industry_pct"}
    for name in param_names:
        if name in engine_names:
            ep[name] = combo[name]
    return ep


def run_batch(config: dict) -> dict:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = str(project_root / "data")
    sc = config["sample_config"]
    base_ep = config["engine_params"]
    dr = config["date_range"]
    features = config.get("features", {})
    param_names = config["param_names"]

    # Sample stocks (once for all combos)
    codes = sample_stocks(data_dir, sc["prefixes"], sc["per_prefix"], sc["seed"])

    # Unified engine via factory
    mgr = CSVManager(data_dir)
    engine = create_engine(overrides=base_ep)
    engine.load_data(mgr, codes, dr["start"], dr["end"], [BowlReboundStrategy()])

    # 样本外验证: 如果有 oos_start, 每个combo测两遍
    oos_start = dr.get("oos_start", None)

    # 加载 YAML 基线参数
    yaml_baseline = load_yaml_baseline(config["strategy"])

    combo_results = []
    errors = []
    t0 = time.time()

    for idx, combo in enumerate(config["combos"], 1):
        strat_params = make_strategy_params(combo, param_names, features, yaml_baseline)
        ep = make_engine_params(base_ep, combo, param_names)

        try:
            # Create strategy with combo params
            s = BowlReboundStrategy(params=strat_params)
            # MACD feat override
            if not features.get("macd_filter", True):
                s.params.setdefault("macd", {})["enabled"] = False

            # Recalculate indicators for this combo's params
            engine.precompute_indicators([s])

            # Reset engine state with combo overrides
            from backtest.engine_factory import DEFAULTS
            engine.cash = engine.initial_cash
            engine.hold_days = ep.get("hold_days", DEFAULTS["hold_days"])
            engine.take_profit = ep.get("take_profit", DEFAULTS["take_profit"])
            engine.stop_loss = ep.get("stop_loss", DEFAULTS["stop_loss"])
            engine.max_positions = int(ep.get("max_positions", DEFAULTS["max_positions"]))
            engine.position_size = float(ep.get("position_size", DEFAULTS["position_size"]))
            engine.max_industry_pct = float(ep.get("max_industry_pct", DEFAULTS["max_industry_pct"]))
            engine.dynamic_exit_enabled = bool(ep.get("dynamic_exit", DEFAULTS["dynamic_exit_enabled"]))
            engine.strategy_tilt = {}
            engine.positions = []
            engine.closed_trades = []
            engine.daily_nav = []

            engine.run([s])
            sm = engine.summary()

            sharpe = sm.get("sharpe_ratio", 0) or 0
            ret = float(str(sm.get("total_return", "0%")).rstrip("%")) / 100
            trades = sm.get("total_trades", 0)
            max_dd = sm.get("max_drawdown", 0) or 0

            # ── 样本外验证 ──
            oos_sharpe = None
            oos_ret = None
            if oos_start:
                try:
                    import pandas as pd
                    oos_cutoff = pd.Timestamp(oos_start)
                    full_td = list(engine.trading_days)
                    oos_td = [d for d in full_td if d >= oos_cutoff]
                    if len(oos_td) >= 60:
                        orig_td = engine.trading_days
                        orig_idx = engine.daily_idx
                        engine.trading_days = sorted(oos_td)
                        engine.daily_idx = {}  # force rebuild for OOS period
                        engine.cash = engine.initial_cash
                        engine.positions = []
                        engine.closed_trades = []
                        engine.daily_nav = []
                        engine.run([s])
                        osm = engine.summary()
                        oos_sharpe = osm.get("sharpe_ratio", 0) or 0
                        oos_ret = float(str(osm.get("total_return", "0%")).rstrip("%")) / 100
                        engine.trading_days = orig_td
                        engine.daily_idx = orig_idx
                except Exception:
                    pass

        except Exception as e:
            sharpe = -999
            ret = 0
            trades = 0
            max_dd = 0
            err_msg = f"combo[{idx}] {e}"
            errors.append(err_msg)
            print(f"  ERROR {err_msg}", flush=True)

        # Build result entry — keep param values for ranking
        param_vals = {n: combo[n] for n in param_names if n in combo}
        combo_results.append({
            "sharpe": round(sharpe, 4),
            "return_pct": round(ret * 100, 2),
            "trades": trades,
            "max_drawdown": round(max_dd * 100, 2) if isinstance(max_dd, (int, float)) else max_dd,
            "oos_sharpe": round(oos_sharpe, 4) if oos_sharpe is not None else None,
            "oos_return_pct": round(oos_ret * 100, 2) if oos_ret is not None else None,
            "params": param_vals,
            "hold_days": ep["hold_days"],
            "take_profit": ep["take_profit"],
            "stop_loss": ep["stop_loss"],
        })

        elapsed_m = (time.time() - t0) / 60
        remaining = len(config["combos"]) - idx
        eta = (elapsed_m / idx * remaining) if idx else 0
        label = combo.get("_label", f"combo#{idx}")
        print(f"  [{idx}/{len(config['combos'])}] {label} "
              f"sharpe={sharpe:+.2f} ret={ret:+.1%} trades={trades} "
              f"| {elapsed_m:.0f}m ETA{eta:.0f}m", flush=True)

    elapsed_m = (time.time() - t0) / 60
    return {
        "batch_id": config["batch_id"],
        "strategy": config["strategy"],
        "scan_group": config.get("scan_group", "entry"),
        "combo_count": len(combo_results),
        "elapsed_minutes": round(elapsed_m, 1),
        "errors": errors,
        "results": combo_results,
        "engine_params": base_ep,
        "date_range": dr,
        "stock_count": len(codes),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_batch_config(args.config)

    print(f"=== ParamWorker batch_{config['batch_id']:02d} ===")
    print(f"  Strategy: {config['strategy']}")
    print(f"  Scan group: {config.get('scan_group', 'entry')}")
    print(f"  Params: {config['param_names']}")
    print(f"  Combos: {config['combo_count']}/{config['total_combos']}")
    print(f"  Date: {config['date_range']['start']} -> {config['date_range']['end']}")

    result = run_batch(config)

    project_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.output_dir) if args.output_dir else project_root / "swarm" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"param_batch_{config['batch_id']:02d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    n_ok = len([r for r in result["results"] if r["sharpe"] > -900])
    n_err = len(result["errors"])
    print(f"\n=== param_batch_{config['batch_id']:02d} DONE ===")
    print(f"  Results: {n_ok} ok, {n_err} errors")
    print(f"  Elapsed: {result['elapsed_minutes']}m")
    print(f"  Output: {out_path}")


if __name__ == "__main__":
    main()
