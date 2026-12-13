#!/usr/bin/env python
"""
AutoExplorer — 自适应因子网格搜索与策略组合模块

三阶段:
  Phase1: 粗网格 → 识别有影响力的参数
  Phase2: 细网格 → 在 TopN 最优值附近精确定位
  Phase3: 策略组合 → 跨策略共振/轮动测试

用法:
  .venv/Scripts/python swarm/auto_explorer.py BowlReboundStrategy
  .venv/Scripts/python swarm/auto_explorer.py --all
  .venv/Scripts/python swarm/auto_explorer.py BowlReboundStrategy --quick
  .venv/Scripts/python swarm/auto_explorer.py BowlReboundStrategy --phase 2
"""
import sys, os, json, subprocess, argparse
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_PATH = PROJECT_ROOT / "swarm" / "explorer_config.yaml"
GRID_PATH = PROJECT_ROOT / "swarm" / "param_grids.yaml"
COMBOS_PATH = PROJECT_ROOT / "swarm" / "strategy_combos.yaml"
STRATEGY_PARAMS_PATH = PROJECT_ROOT / "config" / "strategy_params.yaml"
CHANGELOG_PATH = PROJECT_ROOT / "reports" / "CHANGELOG.md"
REPORTS_BASE = PROJECT_ROOT / "data" / "reports" / "swarm"


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_swarm(strategy: str, group: str, phase_label: str,
              date_range: str, per_prefix: int,
              M: str = "auto", extra_args: list = None) -> dict:
    """Launch a swarm scan and wait for completion. Returns merged results."""
    ts = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    log_file = PROJECT_ROOT / "logs" / f"explorer_{phase_label}_{ts}.log"
    log_file.parent.mkdir(exist_ok=True)

    cmd = [
        "bash", str(PROJECT_ROOT / "swarm" / "supervisor.sh"),
        str(M), strategy, date_range,
    ]
    env = os.environ.copy()
    env["PARAM_MODE"] = "1"
    env["PARAM_GROUP"] = group

    if extra_args:
        cmd.extend(extra_args)

    print(f"  [{phase_label}] 启动 swarm (group={group}, M={M}, per_prefix={per_prefix})...")
    print(f"  [{phase_label}] 日志: {log_file}")

    result = subprocess.run(cmd, env=env, cwd=str(PROJECT_ROOT),
                           capture_output=True, text=True)

    with open(log_file, "w", encoding="utf-8") as f:
        f.write(result.stdout)
        if result.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(result.stderr)

    # Find latest report
    reports = sorted(REPORTS_BASE.glob(f"{strategy}_{group}_scan_*"),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    if reports:
        report_dir = reports[0]
        json_path = report_dir / "final_report.json"
        if json_path.exists():
            return json.loads(json_path.read_text(encoding="utf-8"))
    return {}


def coarse_grid(grid_entry: dict, coarse_factor: int) -> dict:
    """Reduce a param grid to coarse values (every Nth value)."""
    coarse = {}
    for name, defn in grid_entry.items():
        vals = defn.get("values", [])
        if len(vals) <= 3:
            coarse[name] = defn  # already minimal
        else:
            step = max(1, len(vals) // (len(vals) // coarse_factor + 1))
            sampled = [vals[i] for i in range(0, len(vals), step)]
            if vals[-1] not in sampled:
                sampled.append(vals[-1])
            coarse[name] = dict(defn, values=sampled)
    return coarse


def param_impact(merged_results: list[dict], param_names: list[str]) -> dict:
    """Calculate impact of each parameter: max(mean_by_value) - min(mean_by_value)."""
    impact = {}
    for pn in param_names:
        by_val = defaultdict(list)
        for r in merged_results:
            if r.get("sharpe", -999) <= -900:
                continue
            params = r.get("params", {})
            val = params.get(pn, "?")
            by_val[val].append(r["sharpe"])
        if len(by_val) >= 2:
            means = [sum(v)/len(v) for v in by_val.values()]
            impact[pn] = round(max(means) - min(means), 3)
        else:
            impact[pn] = 0
    return impact


def build_fine_grid(grid_entry: dict, top_results: list[dict],
                    refine_radius_pct: float, refine_steps: int) -> dict:
    """Build refined grid around best params from coarse scan."""
    fine = {}
    for name, defn in grid_entry.items():
        vals = sorted(defn.get("values", []))
        if len(vals) <= 2:
            fine[name] = defn
            continue

        # Find best value from top results
        best_vals = defaultdict(list)
        for r in top_results:
            v = r.get("params", {}).get(name)
            if v is not None:
                best_vals[v].append(r.get("sharpe", -999))
        if not best_vals:
            fine[name] = defn
            continue

        best_val = max(best_vals, key=lambda v: sum(best_vals[v])/len(best_vals[v]))
        best_val = float(best_val)

        # Build refined range: best_val ± radius%
        lo = best_val * (1 - refine_radius_pct)
        hi = best_val * (1 + refine_radius_pct)
        step = (hi - lo) / (refine_steps - 1) if refine_steps > 1 else 1
        refined = [round(lo + step * i, 4) for i in range(refine_steps)]
        # Clamp to original grid bounds
        refined = [max(vals[0], min(vals[-1], v)) for v in refined]
        refined = sorted(set(round(v, 4) for v in refined))
        fine[name] = dict(defn, values=refined)

    return fine


def update_strategy_config(strategy: str, best_params: dict, neutral_params: list):
    """Update strategy_params.yaml with validated findings."""
    if not STRATEGY_PARAMS_PATH.exists():
        return
    config = load_yaml(STRATEGY_PARAMS_PATH)
    if strategy not in config:
        return

    section = config[strategy]
    for k, v in best_params.items():
        if k in section:
            section[k] = v

    # Add neutral annotations
    for pn in neutral_params:
        if pn in section:
            # Don't change value, just note in comments
            pass

    with open(STRATEGY_PARAMS_PATH, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    print(f"  [OK] strategy_params.yaml 已更新: {list(best_params.keys())}")


def append_changelog(phase_results: dict, strategy: str):
    """Append exploration results to reports/CHANGELOG.md."""
    now = datetime.now().strftime('%Y-%m-%d %H:%M')
    lines = [
        f"",
        f"### AutoExplorer — {strategy} 参数探索",
        f"**时间**: {now}",
        f"",
    ]
    for phase_name, result in phase_results.items():
        if not result:
            continue
        top = result.get("top10", [{}])[0] if result.get("top10") else {}
        lines += [
            f"- **{phase_name}**: Best Sharpe {top.get('sharpe', '?'):+.2f}",
            f"  - 最优参数: {top.get('params', {})}",
            f"  - 中性参数: {result.get('neutral_params', [])}",
        ]

    if CHANGELOG_PATH.exists():
        content = CHANGELOG_PATH.read_text(encoding="utf-8")
        # Insert after first version header
        marker = "## v"
        idx = content.find(marker)
        if idx > 0:
            # Find end of that version block (next ## or ---)
            next_marker = content.find("\n## ", idx + 1)
            if next_marker < 0:
                next_marker = content.find("\n---", idx + 1)
            if next_marker > 0:
                insert_pos = next_marker
            else:
                insert_pos = len(content)
            new_content = content[:insert_pos] + "\n".join(lines) + "\n" + content[insert_pos:]
            CHANGELOG_PATH.write_text(new_content, encoding="utf-8")
            print(f"  [OK] CHANGELOG.md 已追加")


def explore_strategy(strategy: str, phases: list[str], quick: bool = False) -> dict:
    """Run adaptive exploration for a single strategy."""
    config = load_yaml(CONFIG_PATH)
    grid = load_yaml(GRID_PATH)

    if strategy not in grid:
        print(f"  [SKIP] {strategy}: 无参数网格定义")
        return {}

    strategy_grid = grid[strategy]
    date_range = config["global"]["date_range"]
    all_results = {}
    phase_results = {}

    # ── Phase 1: Coarse Grid ──
    if "1" in phases and config["phase1"]["enabled"]:
        print(f"\n{'='*60}")
        print(f"  Phase 1/3: 粗网格扫描 — {strategy}")
        print(f"{'='*60}")

        p1 = config["phase1"]
        entry_coarse = coarse_grid(strategy_grid.get("entry", {}), p1["coarse_factor"])
        exit_coarse = coarse_grid(strategy_grid.get("exit", {}), p1["coarse_factor"])

        # Scan entry params
        if entry_coarse:
            tmp_grid = {strategy: dict(strategy_grid, entry=entry_coarse)}
            with open(GRID_PATH, "w", encoding="utf-8") as f:
                yaml.dump(tmp_grid, f, allow_unicode=True)

            result = run_swarm(strategy, "entry", "p1_entry", date_range,
                             p1.get("per_prefix", 20), config["global"]["swarm_mode"])
            if result:
                all_results["entry"] = result
                merged = result.get("top10", [])
                impact = param_impact(result.get("top10", []),
                                     list(entry_coarse.keys()))

        # Scan exit params
        if exit_coarse:
            tmp_grid = {strategy: dict(strategy_grid, exit=exit_coarse)}
            with open(GRID_PATH, "w", encoding="utf-8") as f:
                yaml.dump(tmp_grid, f, allow_unicode=True)

            result = run_swarm(strategy, "exit", "p1_exit", date_range,
                             p1.get("per_prefix", 20), config["global"]["swarm_mode"])
            if result:
                all_results["exit"] = result
                exit_impact = param_impact(result.get("top10", []),
                                          list(exit_coarse.keys()))
                impact = {**impact, **exit_impact} if 'impact' in dir() else exit_impact

        # Identify influential vs neutral params
        threshold = config["global"]["min_impact_threshold"]
        influential = {k: v for k, v in impact.items() if v >= threshold}
        neutral = [k for k, v in impact.items() if v < threshold]

        phase_results["phase1"] = {
            "influential": influential,
            "neutral_params": neutral,
            "top10": all_results.get("entry", {}).get("top10", [])[:3],
        }
        print(f"  有影响力: {list(influential.keys())}  |  中性: {neutral}")

        # Restore original grid
        with open(GRID_PATH, "w", encoding="utf-8") as f:
            yaml.dump(load_yaml(GRID_PATH), f, allow_unicode=True)

    # ── Phase 2: Fine Grid ──
    if "2" in phases and config["phase2"]["enabled"] and not quick:
        print(f"\n{'='*60}")
        print(f"  Phase 2/3: 细网格扫描 — {strategy}")
        print(f"{'='*60}")

        p2 = config["phase2"]
        top_n = config["global"]["top_n_refine"]
        entry_results = all_results.get("entry", {}).get("top10", [])[:top_n]
        exit_results = all_results.get("exit", {}).get("top10", [])[:top_n]

        # Fine grid for entry
        if entry_results and strategy_grid.get("entry"):
            entry_fine = build_fine_grid(strategy_grid["entry"], entry_results,
                                        p2["refine_radius_pct"], p2["refine_steps"])
            tmp_grid = {strategy: dict(strategy_grid, entry=entry_fine)}
            with open(GRID_PATH, "w", encoding="utf-8") as f:
                yaml.dump(tmp_grid, f, allow_unicode=True)

            result = run_swarm(strategy, "entry", "p2_entry", date_range,
                             p2.get("per_prefix", 40), config["global"]["swarm_mode"])
            if result:
                phase_results["phase2_entry"] = result

        # Fine grid for exit
        if exit_results and strategy_grid.get("exit"):
            exit_fine = build_fine_grid(strategy_grid["exit"], exit_results,
                                       p2["refine_radius_pct"], p2["refine_steps"])
            tmp_grid = {strategy: dict(strategy_grid, exit=exit_fine)}
            with open(GRID_PATH, "w", encoding="utf-8") as f:
                yaml.dump(tmp_grid, f, allow_unicode=True)

            result = run_swarm(strategy, "exit", "p2_exit", date_range,
                             p2.get("per_prefix", 40), config["global"]["swarm_mode"])
            if result:
                phase_results["phase2_exit"] = result

        # Restore grid
        with open(GRID_PATH, "w", encoding="utf-8") as f:
            yaml.dump(load_yaml(GRID_PATH), f, allow_unicode=True)

    # ── Phase 3: Strategy Combos ──
    if "3" in phases and config["phase3"]["enabled"] and not quick:
        print(f"\n{'='*60}")
        print(f"  Phase 3/3: 策略组合测试")
        print(f"{'='*60}")

        combos = load_yaml(COMBOS_PATH)
        p3 = config["phase3"]

        for combo_name, combo_def in combos.items():
            print(f"  [{combo_name}] {combo_def.get('description', '')}")
            # Phase 3 uses a different mechanism — not a param grid scan,
            # but a strategy interaction test. Deferred to a dedicated module.
            print(f"  [{combo_name}] (策略组合测试需专用回测引擎，TODO)")

        phase_results["phase3"] = {"status": "deferred", "combos": list(combos.keys())}

    # ── Auto-update configs ──
    if config["global"].get("auto_update_configs") and phase_results:
        # Collect best params across phases
        best_params = {}
        neutral_params = []
        for key, result in phase_results.items():
            if isinstance(result, dict):
                neutral_params.extend(result.get("neutral_params", []))
                top = result.get("top10", [{}])[0] if result.get("top10") else {}
                best_params.update(top.get("params", {}))

        if best_params:
            update_strategy_config(strategy, best_params, list(set(neutral_params)))

    if config["global"].get("auto_generate_changelog") and phase_results:
        append_changelog(phase_results, strategy)

    return phase_results


def main():
    parser = argparse.ArgumentParser(description="AutoExplorer — 自适应因子网格搜索")
    parser.add_argument("strategy", nargs="?", default=None,
                       help="策略名 (如 BowlReboundStrategy) 或 --all")
    parser.add_argument("--all", action="store_true", help="探索所有已定义策略")
    parser.add_argument("--quick", action="store_true", help="仅 Phase1 粗网格")
    parser.add_argument("--phase", type=str, default="1,2,3",
                       help="指定阶段 (如 1,2)")
    parser.add_argument("--no-update", action="store_true", help="不自动更新配置文件")
    args = parser.parse_args()

    grid = load_yaml(GRID_PATH)
    strategies = list(grid.keys()) if args.all else [args.strategy] if args.strategy else []
    if not strategies:
        print("请指定策略名或 --all")
        print(f"可用策略: {list(grid.keys())}")
        sys.exit(1)

    phases = args.phase.split(",")

    if args.no_update:
        config = load_yaml(CONFIG_PATH)
        config["global"]["auto_update_configs"] = False
        config["global"]["auto_generate_changelog"] = False
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            yaml.dump(config, f, allow_unicode=True)

    print("╔══════════════════════════════════════════╗")
    print("║  AutoExplorer — 因子自适应探索           ║")
    print("╠══════════════════════════════════════════╣")
    print(f"║  策略: {', '.join(strategies)}")
    print(f"║  阶段: Phase {', '.join(phases)}")
    print(f"║  模式: {'快速' if args.quick else '完整'}")
    print("╚══════════════════════════════════════════╝")

    all_phase_results = {}
    for s in strategies:
        result = explore_strategy(s, phases, args.quick)
        all_phase_results[s] = result

    # Summary
    print(f"\n{'='*60}")
    print(f"  Exploration Complete")
    print(f"{'='*60}")
    for s, results in all_phase_results.items():
        for phase, data in results.items():
            if isinstance(data, dict) and data.get("top10"):
                top = data["top10"][0]
                print(f"  {s} / {phase}: Sharpe {top.get('sharpe', '?'):+.2f}")


if __name__ == "__main__":
    main()
