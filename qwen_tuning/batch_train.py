"""两周一次的批量特调执行器（`ops/queue.py` 的 ``modeltrain`` 职责）。

路线见 ``docs/特调模型路线.md``：三切分 + 回放集 + 一次性 QLoRA（1 epoch）+
训前训后三项指标对比；任何一项跌破达标线或跌幅超 0.05 即判不通过。
**本模块不自动覆盖线上 adapter**——只产出报告，提升与否走发布门禁。

默认 dry-run：重建切分（写到本次 run 目录，不动线上 split）、记录数据快照
sha256、把将要执行的命令落成 ``plan.json``；加 ``--execute`` 才真跑探针与训练。

用法::

    python -m qwen_tuning.batch_train            # 只出计划
    python -m qwen_tuning.batch_train --execute  # 基线→训练→复测→门禁
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from qwen_tuning import dataset_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT = PROJECT_ROOT / "data" / "qwen_tuning" / "split"
DEFAULT_REPORT_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "batch_train"
DEFAULT_ADAPTER = PROJECT_ROOT / "data" / "models" / "qwen_tuning" / "qwen35_4b_batch"
DEFAULT_BASE = r"D:\Models\Qwen3.5-4B"
#: 主 .venv 没有 torch/peft/bitsandbytes，探针与训练必须用 Qwen 环境
QWEN_PYTHON = PROJECT_ROOT / ".venv-qwen" / "Scripts" / "python.exe"


def resolve_python(explicit: str | None = None) -> str:
    """选解释器：显式参数 > .venv-qwen > 当前解释器。"""
    if explicit:
        return explicit
    if QWEN_PYTHON.exists():
        return str(QWEN_PYTHON)
    return sys.executable

#: docs/特调模型路线.md §2 的达标线
METRIC_FLOORS: tuple[tuple[str, str, float], ...] = (
    ("json", "json_valid_rate", 0.99),
    ("tool", "ok_rate", 0.95),
    ("extract", "f1", 0.90),
)
#: 训后相对训前允许的最大跌幅（AUTONOMY.md §1.1 的 0.05 阈值）
MAX_DROP = 0.05

#: 实测单样本训练耗时（2026-12-06 两次 8 样本 smoke：206.3s 与 200.1s，取 25.0s/条）。
#: Qwen3.5 的 causal_conv1d / flash-linear-attention 内核未装时 PyTorch 回退实现会慢很多，
#: 换机器/换依赖后要复测（tests/test_batch_train.py 的阈值与这里解耦）。
MEASURED_PER_SAMPLE_S = 25.0
#: 单次 --execute 的训练时长上限（秒）：夜间窗口 2h，留出探针与收尾余量
DEFAULT_MAX_TRAIN_SECONDS = 7200


def estimate_train_seconds(samples: int, per_sample_s: float = MEASURED_PER_SAMPLE_S) -> float:
    """按实测吞吐估算一个 epoch 的训练时长。"""
    return round(max(int(samples), 0) * float(per_sample_s), 1)


def check_train_budget(samples: int, *, per_sample_s: float = MEASURED_PER_SAMPLE_S,
                       max_seconds: float = DEFAULT_MAX_TRAIN_SECONDS) -> dict[str, Any]:
    """训练时长闸门：估算超预算就不许起跑（否则 02:00 窗口跑到第二天上午）。"""
    seconds = estimate_train_seconds(samples, per_sample_s)
    return {
        "samples": int(samples), "per_sample_s": float(per_sample_s),
        "estimate_s": seconds, "max_s": float(max_seconds),
        "hours": round(seconds / 3600, 2), "ok": seconds <= float(max_seconds),
    }


def plan_train_slices(samples: int, *, per_sample_s: float = MEASURED_PER_SAMPLE_S,
                      max_seconds: float = DEFAULT_MAX_TRAIN_SECONDS,
                      samples_per_step: int = 8) -> dict[str, Any]:
    """按夜间窗口把训练集切成若干晚，晚与晚首尾相接、不重叠、不遗漏。

    切点对齐整步（``samples_per_step = batch_size × grad_accum``），所以每晚上
    实际消费的样本数正好是 ``steps × samples_per_step``；最后一晚允许不足一步。
    """
    samples = max(int(samples), 0)
    per_step = max(int(samples_per_step), 1)
    step_seconds = max(float(per_sample_s) * per_step, 1e-9)
    steps_per_night = max(1, int(float(max_seconds) // step_seconds))
    per_night_samples = steps_per_night * per_step
    slices: list[dict[str, Any]] = []
    skip = 0
    while skip < samples:
        take = min(per_night_samples, samples - skip)
        steps = (take + per_step - 1) // per_step
        estimate_s = round(steps * per_step * float(per_sample_s), 1)
        slices.append({
            "night": len(slices) + 1, "skip": skip, "samples": take, "steps": steps,
            "estimate_s": estimate_s, "estimate_h": round(estimate_s / 3600, 2),
            "within_budget": estimate_s <= float(max_seconds),
        })
        skip += take
    return {
        "samples": samples, "samples_per_step": per_step,
        "steps_per_night": steps_per_night, "per_night_samples": per_night_samples,
        "max_s": float(max_seconds), "nights": len(slices),
        "slices": slices,
        "one_night_enough": len(slices) <= 1,
    }


def measure_runtime_error(estimate_s: float, actual_s: float) -> dict[str, Any]:
    """验收用：单晚实际耗时与估算误差，>20% 记不达标（不阻断，但报告标红）。"""
    estimate_s = float(estimate_s or 0.0)
    actual_s = float(actual_s or 0.0)
    if estimate_s <= 0:
        return {"estimate_s": estimate_s, "actual_s": actual_s,
                "error_pct": 0.0, "within_20pct": False}
    error_pct = round(abs(actual_s - estimate_s) / estimate_s * 100.0, 1)
    return {"estimate_s": round(estimate_s, 1), "actual_s": round(actual_s, 1),
            "error_pct": error_pct, "within_20pct": error_pct <= 20.0}


def resume_skip(run_dir: Path, night: int, planned_skip: int) -> int:
    """第 N 晚的真实起点：前面每晚实际 consumed 之和（deadline 截断时 < 计划 skip）。

    只有前 N-1 晚的 night_K.json 全在才采用累计值；缺记录时退回计划切点并打印告警。
    """
    if night <= 1:
        return int(planned_skip)
    total = 0
    for i in range(1, night):
        path = Path(run_dir) / f"night_{i}.json"
        if not path.exists():
            print(f"[warn] 缺 night_{i}.json，按计划切点 skip={planned_skip} 续训", flush=True)
            return int(planned_skip)
        data = json.loads(path.read_text(encoding="utf-8"))
        consumed = data.get("consumed_samples")
        total += int(consumed if consumed is not None else data.get("slice", {}).get("samples", 0))
    return total



def snapshot(split_dir: Path, *, seed: int = dataset_split.RANDOM_SEED) -> dict[str, Any]:
    """重建三切分并给整份数据打快照哈希（同配置可复现的锚点）。"""
    manifest = dataset_split.build_split(Path(split_dir), seed=seed)
    digest = hashlib.sha256()
    for name in ("train", "val", "sealed", "replay"):
        digest.update(f"{name}:{manifest['files'][name]['sha256']}\n".encode("utf-8"))
    manifest["snapshot_sha256"] = digest.hexdigest()
    return manifest


def build_commands(*, split_dir: Path, base: str, adapter_out: Path,
                   probe_before: Path, probe_after: Path,
                   epochs: float, lr: float, grad_accum: int,
                   max_length: int, python: str | None = None,
                   skip_samples: int = 0, max_steps: int = -1,
                   init_adapter: str = "", max_train_seconds: float = 0.0) -> list[dict[str, Any]]:
    """三步命令：基线探针 → QLoRA 训练 → 训后探针。全部走模块 CLI。

    ``skip_samples``/``max_steps`` 用于切窗续训；``init_adapter`` 让第 2 晚起
    从上一晚的 adapter 继续（否则会从头再训一遍）。
    """
    py = python or resolve_python()
    train = str(Path(split_dir) / "train.jsonl")
    val = str(Path(split_dir) / "val.jsonl")
    probe = [py, "-m", "qwen_tuning.model_probe", "--base", base,
             "--val", val, "--train", train]
    train_cmd = [
        py, "-m", "qwen_tuning.train_lora", "--model", base,
        "--train", train, "--val", val, "--output", str(adapter_out),
        "--epochs", str(epochs), "--lr", str(lr),
        "--grad-accum", str(grad_accum), "--max-length", str(max_length)]
    if skip_samples:
        train_cmd += ["--skip-samples", str(int(skip_samples))]
    if max_steps is not None and int(max_steps) >= 0:
        train_cmd += ["--max-steps", str(int(max_steps))]
    if init_adapter:
        train_cmd += ["--init-adapter", str(init_adapter)]
    if float(max_train_seconds or 0) > 0:
        train_cmd += ["--max-train-seconds", str(float(max_train_seconds))]
    return [
        {"step": "probe_before", "cmd": probe + ["--adapter", "", "--out", str(probe_before)]},
        {"step": "train", "cmd": train_cmd},
        {"step": "probe_after", "cmd": probe + ["--adapter", str(adapter_out),
                                                "--out", str(probe_after)]},
    ]


def _metric(report: dict[str, Any], section: str, key: str) -> float:
    block = report.get(section)
    if not isinstance(block, dict):
        return 0.0
    try:
        return float(block.get(key) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def evaluate_gate(before: dict[str, Any], after: dict[str, Any],
                  *, max_drop: float = MAX_DROP,
                  floors: tuple[tuple[str, str, float], ...] = METRIC_FLOORS) -> dict[str, Any]:
    """三项指标门禁：既要过达标线，也不许比训前掉超过 ``max_drop``。

    缺字段按 0 处理（宁可判不通过，也不把「没测到」当成「通过」）。
    """
    checks: list[dict[str, Any]] = []
    for section, key, floor in floors:
        block = before.get(section)
        baseline_ok = bool(isinstance(block, dict) and key in block)
        b = _metric(before, section, key)
        a = _metric(after, section, key)
        drop = round(b - a, 4)
        checks.append({
            "section": section, "metric": key,
            "before": round(b, 4), "after": round(a, 4),
            "floor": floor, "drop": drop, "baseline": baseline_ok,
            # 训前没测到就没有「不掉」可证，按不通过处理
            "pass": bool(baseline_ok and a >= floor and drop <= max_drop),
        })
    return {"pass": all(c["pass"] for c in checks), "checks": checks,
            "max_drop": max_drop}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="批量特调：三切分 + QLoRA + 三项指标门禁")
    parser.add_argument("--execute", action="store_true", help="真跑探针与训练（默认只出计划）")
    parser.add_argument("--split-dir", default="",
                        help="--execute 时的切分输出目录；默认线上 split（逐晚训练时默认 run 目录内 frozen）")
    parser.add_argument("--run-dir", default="", help="复用某个 run 目录（切窗续训必须前后一致）")
    parser.add_argument("--report-root", default=str(DEFAULT_REPORT_ROOT))
    parser.add_argument("--adapter-out", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--python", default="",
                        help="探针/训练用的解释器；默认 .venv-qwen（主 .venv 无 torch）")
    parser.add_argument("--per-sample-seconds", type=float, default=MEASURED_PER_SAMPLE_S,
                        help="单样本训练耗时基准（默认用 2026-12-06 smoke 实测 25.8s）")
    parser.add_argument("--max-train-seconds", type=float, default=DEFAULT_MAX_TRAIN_SECONDS,
                        help="单晚训练时长上限（秒），默认 7200=2h 夜间窗口")
    parser.add_argument("--night-index", type=int, default=0,
                        help="只跑第 N 晚的切片（1 起）；0=不切窗")
    parser.add_argument("--force-long", action="store_true",
                        help="明知超预算仍要一次跑完（只在人工确认过窗口足够时用）")
    args = parser.parse_args(argv)
    night = max(int(args.night_index or 0), 0)
    samples_per_step = max(int(args.grad_accum), 1)  # train_lora 的 batch-size 默认 1

    run_dir = Path(args.run_dir) if args.run_dir else (
        Path(args.report_root) / f"run_{datetime.now().strftime('%Y%m%d_%H%M')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.split_dir:
        split_dir = Path(args.split_dir)
    elif args.execute and night:
        split_dir = run_dir / "split_frozen"
    elif args.execute:
        split_dir = DEFAULT_SPLIT
    else:
        split_dir = run_dir / "split_preview"

    # 第 2 晚起复用同一份切分（语料每晚 04:10 会长，重建会让切片错位）
    manifest = None
    plan_file = run_dir / "plan.json"
    if args.execute and night > 1 and plan_file.exists():
        old = json.loads(plan_file.read_text(encoding="utf-8"))
        if old.get("split_dir") == str(split_dir) and isinstance(old.get("manifest"), dict):
            manifest = old["manifest"]
            print(f"[split] 复用 {plan_file} 的切分快照（{manifest['snapshot_sha256'][:16]}…）")
    if manifest is None:
        manifest = snapshot(split_dir)
    budget = check_train_budget(manifest["counts"]["train"],
                                per_sample_s=args.per_sample_seconds,
                                max_seconds=args.max_train_seconds)
    schedule = plan_train_slices(manifest["counts"]["train"],
                                 per_sample_s=args.per_sample_seconds,
                                 max_seconds=args.max_train_seconds,
                                 samples_per_step=samples_per_step)

    adapter_out = Path(args.adapter_out)
    probe_before = run_dir / "probe_before.json"
    probe_after = run_dir / "probe_after.json"
    slice_info: dict[str, Any] | None = None
    night_deadline_s = 0.0
    if night:
        if not 1 <= night <= schedule["nights"]:
            print(f"[night] --night-index={night} 超出排期（共 {schedule['nights']} 晚）",
                  file=sys.stderr)
            return 2
        planned = schedule["slices"][night - 1]
        actual_skip = resume_skip(run_dir, night, planned["skip"]) if night > 1 else planned["skip"]
        remaining = max(int(manifest["counts"]["train"]) - actual_skip, 0)
        if remaining <= 0:
            print(f"[night] 第 {night} 晚起点 {actual_skip} 已到数据末尾，无样本可训",
                  file=sys.stderr)
            return 2
        steps = min(planned["steps"], max(1, (remaining + samples_per_step - 1) // samples_per_step))
        slice_info = {**planned, "skip": actual_skip, "steps": steps,
                      "samples": min(planned["samples"], remaining)}
        # 训练 deadline 预留 10 分钟给探针/保存，避免和 04:10 蒸馏窗口撞车
        night_deadline_s = max(60.0, float(args.max_train_seconds) - 600.0)
    commands = build_commands(
        split_dir=split_dir, base=args.base, adapter_out=adapter_out,
        probe_before=probe_before, probe_after=probe_after,
        epochs=args.epochs, lr=args.lr,
        grad_accum=args.grad_accum, max_length=args.max_length,
        python=args.python or None,
        skip_samples=slice_info["skip"] if slice_info else 0,
        max_steps=slice_info["steps"] if slice_info else -1,
        init_adapter=str(adapter_out) if (slice_info and night > 1) else "",
        max_train_seconds=night_deadline_s if slice_info else 0.0,
    )
    if slice_info:
        if night != 1:
            commands = [c for c in commands if c["step"] != "probe_before"]
        if night != schedule["nights"]:
            commands = [c for c in commands if c["step"] != "probe_after"]

    plan = {
        "mode": "execute" if args.execute else "dry-run",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "split_dir": str(split_dir),
        "snapshot_sha256": manifest["snapshot_sha256"],
        "manifest": manifest,
        "counts": manifest["counts"],
        "replay_ratio": manifest["replay_ratio"],
        "by_task": manifest["by_task"],
        "adapter_out": str(adapter_out),
        "night_index": night or None,
        "night_deadline_s": night_deadline_s,
        "train_schedule": schedule,
        "commands": commands,
        "gate_floors": {f"{s}.{k}": v for s, k, v in METRIC_FLOORS},
        "max_drop": MAX_DROP,
        "train_budget": budget,
        "note": "adapter 不自动覆盖线上；切窗续训要用同一个 --run-dir",
    }
    plan_file.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    c = manifest["counts"]
    print(f"[plan] split={split_dir} total={c['total']} train={c['train']} "
          f"val={c['val']} sealed={c['sealed']} replay={c['replay']} "
          f"dropped={c['dropped']} dup={c['duplicates']} "
          f"replay_ratio={manifest['replay_ratio']:.3f}")
    print(f"[plan] snapshot={manifest['snapshot_sha256'][:16]}… -> {plan_file}")
    print(f"[budget] train={budget['samples']} × {budget['per_sample_s']:.1f}s/条 "
          f"≈ {budget['hours']:.2f}h（上限 {budget['max_s'] / 3600:.1f}h）"
          f"{' OK' if budget['ok'] else ' 超预算'}")
    print(f"[schedule] 共 {schedule['nights']} 晚，每晚 ≤{schedule['per_night_samples']} 条"
          f"（{schedule['steps_per_night']} 步 × {schedule['samples_per_step']}）")
    for item in schedule["slices"][:6]:
        print(f"[schedule] 晚{item['night']}: skip={item['skip']} 条数={item['samples']} "
              f"steps={item['steps']} 约 {item['estimate_h']:.2f}h")
    if schedule["nights"] > 6:
        print(f"[schedule] … 共 {schedule['nights']} 晚（详见 plan.json）")
    if not args.execute:
        print("[plan] dry-run：未加载模型、未训练；加 --execute 才真跑")
        return 0
    if not budget["ok"] and not args.force_long and not night:
        print(f"[budget] 拒绝一次跑完：估算 {budget['hours']:.2f}h > 上限 "
              f"{budget['max_s'] / 3600:.1f}h，预计需 {schedule['nights']} 晚；"
              f"用 --night-index 1..{schedule['nights']} 逐晚续训，或人工确认后加 --force-long",
              flush=True)
        return 2
    if slice_info and not slice_info["within_budget"] and not args.force_long:
        print(f"[budget] 第 {night} 晚估算 {slice_info['estimate_h']:.2f}h 超上限，拒绝起跑",
              flush=True)
        return 2

    for step in commands:
        print(f"[run] {step['step']}: {' '.join(step['cmd'])}", flush=True)
        subprocess.run(step["cmd"], check=True, cwd=str(PROJECT_ROOT))

    if slice_info and (adapter_out / "training_meta.json").exists():
        meta = json.loads((adapter_out / "training_meta.json").read_text(encoding="utf-8"))
        check = measure_runtime_error(slice_info["estimate_s"], meta.get("train_runtime_s", 0))
        nightly = {"night": night, "of": schedule["nights"], "slice": slice_info,
                   "samples_reported": meta.get("train"), "runtime": check,
                   "consumed_samples": meta.get("consumed_samples"),
                   "slice_completed": meta.get("slice_completed"),
                   "deadline_hit": meta.get("deadline_hit"),
                   "global_step": meta.get("global_step"),
                   "adapter": str(adapter_out)}
        (run_dir / f"night_{night}.json").write_text(
            json.dumps(nightly, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[throughput] 晚{night} 估算 {check['estimate_s']:.0f}s / 实际 "
              f"{check['actual_s']:.0f}s，误差 {check['error_pct']:.1f}% "
              f"{'OK' if check['within_20pct'] else '超 20% 需重估'}")
        if nightly["slice_completed"] is False:
            done = int(nightly["consumed_samples"] or 0)
            print(f"[deadline] 晚{night} 被墙钟截断：已训 {done}/{slice_info['samples']} 条，"
                  f"下一晚将从 skip={slice_info['skip'] + done} 续", flush=True)

    if not (probe_before.exists() and probe_after.exists()):
        if slice_info:
            print(f"[night] 第 {night}/{schedule['nights']} 晚完成 -> adapter={adapter_out}")
        return 0

    before = json.loads(probe_before.read_text(encoding="utf-8"))
    after = json.loads(probe_after.read_text(encoding="utf-8"))
    gate = evaluate_gate(before, after)
    report = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "snapshot_sha256": manifest["snapshot_sha256"],
              "counts": manifest["counts"], "gate": gate,
              "night_index": night or None, "train_schedule": schedule,
              "before": {s: before.get(s) for s, _, _ in METRIC_FLOORS},
              "after": {s: after.get(s) for s, _, _ in METRIC_FLOORS}}
    (run_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for chk in gate["checks"]:
        print(f"[gate] {chk['section']}.{chk['metric']}: {chk['before']:.4f} -> "
              f"{chk['after']:.4f} (floor {chk['floor']}, drop {chk['drop']:+.4f}) "
              f"{'PASS' if chk['pass'] else 'FAIL'}")
    print(f"[gate] 总判定 {'通过' if gate['pass'] else '不通过'} -> {run_dir / 'report.json'}")
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
