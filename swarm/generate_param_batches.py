#!/usr/bin/env python
"""Generate parameter combo batches from param_grids.yaml.

Usage:
  python swarm/generate_param_batches.py [M] [strategy] [group] [date_range]

  group: entry | exit | all  (default: entry)
"""
import sys, json, itertools, os
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRID_PATH = PROJECT_ROOT / "swarm" / "param_grids.yaml"


def load_grid(strategy_name: str) -> dict:
    with open(GRID_PATH, "r", encoding="utf-8") as f:
        grids = yaml.safe_load(f)
    if strategy_name not in grids:
        print(f"Unknown strategy: {strategy_name}")
        print(f"Available: {list(grids.keys())}")
        sys.exit(1)
    return grids[strategy_name]


def generate_param_combos(param_defs: dict) -> list[dict]:
    """Generate all combinations of parameter values."""
    if not param_defs:
        return [{}]
    names = list(param_defs.keys())
    value_lists = [param_defs[n]["values"] for n in names]
    combos = []
    for values in itertools.product(*value_lists):
        combo = {name: val for name, val in zip(names, values)}
        combo["_label"] = ",".join(f"{n}={v}" for n, v in combo.items())
        combos.append(combo)
    return combos


def partition(items: list, M: int) -> list[list]:
    batch_size = len(items) // M
    remainder = len(items) % M
    batches = []
    start = 0
    for i in range(M):
        size = batch_size + (1 if i < remainder else 0)
        batches.append(items[start:start + size])
        start += size
    return batches


def main():
    args = sys.argv[1:]
    M = 8; strategy_name = "BowlReboundStrategy"; group = "entry"
    date_range = "2024-01-01,2025-05-14"; per_prefix = 13
    i = 0
    while i < len(args):
        if args[i] == "--per-prefix":
            per_prefix = int(args[i+1]); i += 2
        elif i == 0: M = int(args[i]); i += 1
        elif i == 1: strategy_name = args[i]; i += 1
        elif i == 2: group = args[i]; i += 1
        elif i == 3: date_range = args[i]; i += 1
        else: i += 1

    grid = load_grid(strategy_name)

    # Collect param defs based on group
    param_defs = {}
    # 通用组查找: 先匹配同名键，否则 entry+exit 合并 (all)
    if group == "all":
        param_defs.update(grid.get("entry", {}))
        param_defs.update(grid.get("exit", {}))
    elif group in grid:
        param_defs.update(grid[group])
    else:
        if group in ("entry", ""):
            param_defs.update(grid.get("entry", {}))
        if group in ("exit",):
            param_defs.update(grid.get("exit", {}))

    if not param_defs:
        print(f"No params defined for group={group}")
        sys.exit(1)

    combos = generate_param_combos(param_defs)
    batches = partition(combos, M)

    config_dir = PROJECT_ROOT / "swarm" / "batch_configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    # Clear old param configs
    for f in config_dir.glob("param_batch_*.json"):
        f.unlink()

    start_date, end_date = date_range.split(",")
    features = grid.get("features", {})
    param_names = list(param_defs.keys())

    for i, batch in enumerate(batches):
        config = {
            "batch_id": i,
            "total_batches": M,
            "strategy": strategy_name,
            "scan_group": group,
            "param_names": param_names,
            "param_descriptions": {n: param_defs[n]["description"] for n in param_names},
            "features": features,
            "combos": batch,
            "combo_count": len(batch),
            "total_combos": len(combos),
            "date_range": {"start": start_date, "end": end_date},
            "engine_params": {
                "initial_cash": 1_000_000,
                "max_positions": 10,
                "position_size": 0.10,
                "hold_days": 20,
                "take_profit": 0.15,
                "stop_loss": -0.05,
            },
            "sample_config": {
                "prefixes": ["00", "30", "60", "68"],
                "per_prefix": per_prefix,  # dynamic via auto-tune
                "seed": 42,
            },
            "generated_at": datetime.now().isoformat(),
        }
        path = config_dir / f"param_batch_{i:02d}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"Strategy: {strategy_name}")
    print(f"Scan group: {group}")
    print(f"Params: {param_names}")
    print(f"Total combos: {len(combos)} → {M} batches")
    print(f"Date range: {start_date} → {end_date}")
    for i, batch in enumerate(batches):
        first = batch[0]["_label"] if batch else "?"
        print(f"  param_batch_{i:02d}.json: {len(batch)} combos, e.g. {first}")


if __name__ == "__main__":
    main()
