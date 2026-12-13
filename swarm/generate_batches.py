#!/usr/bin/env python
"""Partition strategy combos into M batch config files."""
import sys, json, itertools, os
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from strategy.walkforward import STRATEGY_FEATURES


def generate_masks(feature_names: list[str]) -> list[dict]:
    """Generate all 2^n-1 non-empty feature masks."""
    masks = []
    for n in range(1, len(feature_names) + 1):
        for combo in itertools.combinations(feature_names, n):
            masks.append({f: (f in combo) for f in feature_names})
    return masks


def partition(items: list, M: int) -> list[list]:
    """Split items into M roughly equal batches."""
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
    M = 4; strategy_name = "BowlReboundStrategy"
    date_range = "2024-01-01,2025-05-14"; per_prefix = 25
    i = 0
    while i < len(args):
        if args[i] == "--per-prefix":
            per_prefix = int(args[i+1]); i += 2
        elif i == 0: M = int(args[i]); i += 1
        elif i == 1: strategy_name = args[i]; i += 1
        elif i == 2: date_range = args[i]; i += 1
        else: i += 1

    if strategy_name not in STRATEGY_FEATURES:
        print(f"Unknown strategy: {strategy_name}")
        print(f"Available: {list(STRATEGY_FEATURES.keys())}")
        sys.exit(1)

    features = STRATEGY_FEATURES[strategy_name]
    fnames = list(features.keys())
    masks = generate_masks(fnames)
    batches = partition(masks, M)

    project_root = Path(__file__).resolve().parent.parent
    config_dir = project_root / "swarm" / "batch_configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    # Clear old configs
    for f in config_dir.glob("batch_*.json"):
        f.unlink()

    start_date, end_date = date_range.split(",")

    for i, batch in enumerate(batches):
        config = {
            "batch_id": i,
            "total_batches": M,
            "strategy": strategy_name,
            "feature_names": fnames,
            "feature_descriptions": features,
            "combos": batch,
            "combo_count": len(batch),
            "total_combos": len(masks),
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
        path = config_dir / f"batch_{i:02d}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"Strategy: {strategy_name}")
    print(f"Total combos: {len(masks)} → {M} batches")
    print(f"Date range: {start_date} → {end_date}")
    for i, batch in enumerate(batches):
        print(f"  batch_{i:02d}.json: {len(batch)} combos, "
              f"features {batch[0].get(list(batch[0].keys())[0]) if batch else '?'}...")


if __name__ == "__main__":
    main()
