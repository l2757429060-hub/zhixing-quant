"""历史 run 的晋升判据账本回放（q-754，只读工具，不训练、不改账本）。

新轮直接在 `qwen_tuning/self_train_loop.py` 的 promote() 落 `promotion` 账本；
老 run（如 `run_20261205_0848`）没有这些字段，本脚本按 rounds.jsonl + `eval_round_*.json`
还原每轮判据并统计，用于核对 q-748 的计数（turn5 33、golden_cross_vol 3、阈值 35/35）。

用法：
    python scripts/promotion_ledger_replay.py --run-dir data/reports/qwen_tuning/self_train/run_20261205_0848 --json
退出码：0 计数与期望一致 / 1 不一致 / 2 输入缺失。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen_tuning.self_train_loop import (  # noqa: E402 - 需先补 PROJECT_ROOT
    GATE_ITEMS,
    _norm_text,
    _threshold_ledger,
    promotion_view,
)


def gate_failed_from_report(report: dict[str, Any] | None) -> list[str]:
    """从 evaluate 报告的 failures 还原门禁失败样本名（仅历史回放用，新轮直接读账本）。

    与 gate_verdicts 同一口径：先按 expected（= user prompt，报告截 300 字）前缀匹配，
    匹配不上再按 output JSON 的 name 兜底；两条都不失败 = 门禁通过。
    """
    failures = [f for f in (report or {}).get("failures") or [] if isinstance(f, dict)]
    failed: list[str] = []
    for spec in GATE_ITEMS:
        prompt = _norm_text(spec["prompt"])
        for fail in failures:
            if fail.get("task") not in (None, "factor_expr"):
                continue
            expected = _norm_text(fail.get("expected"))
            if expected and expected.startswith(prompt):
                failed.append(spec["name"])
                break
            try:
                name = str(json.loads(str(fail.get("output") or "")).get("name") or "")
            except (json.JSONDecodeError, TypeError, AttributeError):
                name = ""
            if name == spec["name"]:
                failed.append(spec["name"])
                break
    return failed


def load_promotion_ledger(run_dir: Path | str) -> list[dict[str, Any]]:
    """读一个 run 的 rounds.jsonl 并逐行取判据账本；坏行跳过，永不抛。"""
    out: list[dict[str, Any]] = []
    path = Path(run_dir) / "rounds.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            out.append(promotion_view(record))
    return out


def _expect_gate_counts(spec: str) -> dict[str, int]:
    """解析 `turn5=33,golden_cross_vol=3` 形式的门禁期望计数（回放核对用）。"""
    want: dict[str, int] = {}
    for part in str(spec or "").split(","):
        if not part.strip() or "=" not in part:
            continue
        name, _, num = part.partition("=")
        try:
            want[name.strip()] = int(num)
        except ValueError:
            continue
    return want


def ledger_replay(run_dir: Path | str, expect_gate: dict[str, int] | None = None,
                  min_gain: float | None = None) -> dict[str, Any]:
    """历史 run 回放：每轮判据从 rounds.jsonl + eval_round_*.json 还原，并与期望计数对照。

    只读，不跑模型、不改账本。旧行没记 control 时用传入的 min_gain（默认与命令行一致）
    补算阈值，并在行上标 `min_gain_source=replay`。
    """
    run = Path(run_dir)
    if not (run / "rounds.jsonl").exists():
        return {"run_dir": str(run), "error": "rounds.jsonl 缺失", "rc": 2}
    views = load_promotion_ledger(run)
    gate_counts = {spec["name"]: 0 for spec in GATE_ITEMS}
    threshold_hit = 0
    rows: list[dict[str, Any]] = []
    for view in views:
        if view.get("promoted"):
            continue
        report = None
        if view.get("legacy") and view.get("gate", {}).get("missing"):
            report_path = run / f"eval_round_{int(view.get('round') or 0):02d}.json"
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                report = None
        failed = [i["name"] for i in (view.get("gate") or {}).get("failed") or []]
        if not failed and report is not None:
            failed = gate_failed_from_report(report)
        for name in failed:
            if name in gate_counts:
                gate_counts[name] += 1
        threshold = view.get("threshold") or {}
        if not threshold.get("checked") and min_gain is not None:
            threshold = _threshold_ledger({"score": threshold.get("score")},
                                          {"score": threshold.get("baseline_score")},
                                          float(min_gain), "replay")
        if threshold.get("passed") is False:
            threshold_hit += 1
        rows.append({"round": view.get("round"), "legacy": view.get("legacy"),
                     "gate_failed": failed, "threshold_passed": threshold.get("passed")})
    out: dict[str, Any] = {
        "run_dir": str(run),
        "rounds": len(views),
        "stalled": sum(1 for v in views if not v.get("promoted")),
        "gate_counts": gate_counts,
        "threshold_hit": threshold_hit,
        "min_gain": min_gain,
        "rows": rows,
    }
    if expect_gate:
        mismatched = {k: {"want": v, "got": gate_counts.get(k, 0)}
                      for k, v in expect_gate.items() if gate_counts.get(k, 0) != v}
        out["expect_gate"] = expect_gate
        out["mismatched"] = mismatched
        out["rc"] = 1 if mismatched else 0
    else:
        out["rc"] = 0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="历史 run 晋升判据账本回放（只读）")
    parser.add_argument("--run-dir", required=True, help="run 目录（含 rounds.jsonl）")
    parser.add_argument("--expect-gate", default="turn5=33,golden_cross_vol=3",
                        help="门禁期望计数（默认 q-748 口径）")
    parser.add_argument("--min-gain", type=float, default=0.02, help="旧行缺 control 时的阈值兜底")
    parser.add_argument("--json", action="store_true", help="打印完整 JSON（含逐轮行）")
    args = parser.parse_args()
    res = ledger_replay(args.run_dir, _expect_gate_counts(args.expect_gate), float(args.min_gain))
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    else:
        print(json.dumps({k: res.get(k) for k in
                          ("rounds", "stalled", "gate_counts", "threshold_hit", "min_gain",
                           "mismatched", "rc")}, ensure_ascii=False))
    raise SystemExit(int(res.get("rc", 0)))


if __name__ == "__main__":
    main()
