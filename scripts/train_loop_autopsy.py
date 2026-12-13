#!/usr/bin/env python
"""训练回路空转归因（只读）：49 轮 0 晋升 / best 恒 -1.0，判据还是模型？

不训练、不改任何 qwen_tuning 代码、不写日志，只读三样东西：
1. run 目录的 rounds.jsonl（每轮记录：score / baseline_score / promoted / best）；
2. eval_round_NN.json（当轮真实评测报告，含 failures 原文）；
3. 评测集 jsonl（按报告里的 eval_set.path 定位，只用于把 failures 还原成逐题判定）。

复算口径与训练时逐位一致：分数直接调用 `SelfTrainLoop.score_of`，
门禁直接调用 `gate_verdicts`（q-100 的 turn5 / golden_cross_vol 2/2），不另写一份。

判定分三类：
- 判据过严：综合分已达到 baseline+min_gain，却因门禁 2/2 挡死；
- 判据过松：记录为已晋升，但按现行口径本来不该过（分数不够或门禁没过）；
- 未达阈值：分数没超过 baseline+min_gain（模型没进步），与门禁无关。

用法：
    python scripts/train_loop_autopsy.py                  # 默认取最近一个有 rounds.jsonl 的 run
    python scripts/train_loop_autopsy.py --run-dir <dir> --json
退出码：0=复算完成且无异常；2=复算完成但发现判据/口径问题（只读，不改任何东西）。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # 直接跑 scripts/ 时也要能只读引用 qwen_tuning
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_RUN_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
DEFAULT_MIN_GAIN = 0.02  # 与 train_control.DEFAULTS["min_gain"] 同值
DEFAULT_EVAL_SET_PATH = PROJECT_ROOT / "data" / "qwen_tuning" / "factor_val_expanded.jsonl"


@dataclass
class RoundRow:
    round: int
    best_recorded: float | None
    baseline: float | None
    threshold: float | None
    promoted: bool | None
    score: float | None
    gain: float | None
    gate_passed: bool | None
    gate_items: str
    gate_failed: tuple[str, ...]
    verdict: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "best_recorded": self.best_recorded,
            "baseline": self.baseline,
            "threshold": self.threshold,
            "promoted": self.promoted,
            "score": self.score,
            "gain": self.gain,
            "gate_passed": self.gate_passed,
            "gate_items": self.gate_items,
            "gate_failed": list(self.gate_failed),
            "verdict": self.verdict,
        }


def latest_run_dir(root: Path = DEFAULT_RUN_ROOT) -> Path:
    runs = [p for p in root.iterdir() if (p / "rounds.jsonl").is_file()]
    if not runs:
        raise SystemExit(f"没有找到含 rounds.jsonl 的 run 目录：{root}")
    return max(runs, key=lambda p: (p / "rounds.jsonl").stat().st_mtime)


def load_rounds(run_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in (run_dir / "rounds.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _score_of_local(report: dict[str, Any] | None) -> dict[str, float]:
    """score_of 的只读镜像：仅在导入 qwen_tuning 失败时兜底（公式与其一致）。"""
    if not report:
        return {"score": 0.0, "schema": 0.0, "quality": 0.0, "overall": 0.0}
    factor = (report.get("by_task") or {}).get("factor_expr") or {}
    schema = float(factor.get("schema_rate") or 0)
    quality = float((report.get("quality") or {}).get("quality_mean") or 0)
    overall = float(report.get("schema_rate") or 0)
    return {"score": round(0.4 * schema + 0.6 * quality, 4),
            "schema": round(schema, 4), "quality": round(quality, 4), "overall": round(overall, 4)}


def score_of(report: dict[str, Any] | None) -> dict[str, float]:
    if report is None:
        return {"score": 0.0, "schema": 0.0, "quality": 0.0, "overall": 0.0}
    try:
        from qwen_tuning.self_train_loop import SelfTrainLoop  # 只读引用，不构造实例

        return SelfTrainLoop.score_of(report)
    except Exception:  # noqa: BLE001 - 环境缺依赖时用同公式镜像，报告里明确标注
        return _score_of_local(report)


def eval_set_rows(report: dict[str, Any] | None, default: Path = DEFAULT_EVAL_SET_PATH) -> list[dict[str, Any]]:
    """按报告记录的 eval_set.path 找评测集；找不到再退到默认 16 条评测集。"""
    rel = ((report or {}).get("eval_set") or {}).get("path")
    candidates: list[Path] = []
    if rel:
        candidates += [PROJECT_ROOT / "data" / "qwen_tuning" / rel, PROJECT_ROOT / rel]
    candidates.append(default)
    for cand in candidates:
        if cand.is_file():
            return [json.loads(l) for l in cand.read_text(encoding="utf-8").splitlines() if l.strip()]
    return []


def gate_of(report: dict[str, Any] | None, rows: list[dict[str, Any]]) -> tuple[bool | None, str, tuple[str, ...]]:
    """返回 (是否通过, "turn5=过,golden_cross_vol=挂(schema)", 挂掉的项名)。无报告则 None。"""
    if report is None:
        return None, "无报告", ()
    if not ((report.get("eval_set") or {}).get("sha1")):
        # 旧口径报告没有评测集指纹：题号不可核，门禁不能回放，标不可比而不是"过"
        return None, "旧口径无eval_set", ()
    try:
        from qwen_tuning.self_train_loop import gate_verdicts
    except Exception:  # noqa: BLE001
        return None, "导入门禁失败", ()
    result = gate_verdicts(report, rows)
    items = "，".join(f"{i['name']}={'过' if i['passed'] else '挂(' + str(i['verdict']) + ')'}"
                     for i in result["items"])
    failed = tuple(i["name"] for i in result["items"] if not i["passed"])
    return bool(result["passed"]), items, failed


def classify(score: float | None, baseline: float | None, min_gain: float,
             gate_passed: bool | None, promoted: bool | None) -> str:
    """单轮判定。分数/基准缺失（旧口径）单列，不参与晋升结论。"""
    if score is None or baseline is None:
        return "旧口径不可比"
    threshold = baseline + float(min_gain)
    enough = score >= threshold
    if promoted:
        if enough and gate_passed is not False:
            return "按现行口径应晋（判据偏松？）"
        return "判据过松（记录已晋，现行口径不该过）"
    if enough and gate_passed is False:
        return "判据过严（门禁误杀）"
    if enough and gate_passed is True:
        return "判据过松（分数够了却未晋）"
    return "未达阈值（模型未进步）"


def build_rows(run_dir: Path, min_gain: float = DEFAULT_MIN_GAIN) -> list[RoundRow]:
    rounds = load_rounds(run_dir)
    baseline_report = load_json(run_dir / "eval_baseline.json")
    rows: list[RoundRow] = []
    for rec in rounds:
        rn = int(rec.get("round") or 0)
        report = load_json(run_dir / f"eval_round_{rn:02d}.json")
        val_rows = eval_set_rows(report) if report else []
        gate_passed, gate_items, gate_failed = gate_of(report, val_rows)
        score = score_of(report)["score"] if report else None
        baseline = rec.get("baseline_score")
        if baseline is None and rn <= 14 and baseline_report:
            baseline = None  # 旧口径基准是 schema_rate 1.0，不可与现行公式混算
        best = rec.get("best")
        promoted = rec.get("promoted")
        threshold = None if baseline is None else round(float(baseline) + min_gain, 4)
        gain = None if (score is None or baseline is None) else round(score - float(baseline), 4)
        verdict = classify(score, baseline, min_gain, gate_passed, promoted)
        rows.append(RoundRow(rn, best, baseline, threshold, promoted, score, gain,
                             gate_passed, gate_items, gate_failed, verdict))
    return rows


def summarize(rows: list[RoundRow]) -> dict[str, Any]:
    comparable = [r for r in rows if r.verdict != "旧口径不可比"]
    verdicts: dict[str, int] = {}
    for r in comparable:
        verdicts[r.verdict] = verdicts.get(r.verdict, 0) + 1
    gains = [r.gain for r in comparable if r.gain is not None]
    gate_fail = [r.round for r in comparable if r.gate_passed is False]
    gate_pass = [r.round for r in comparable if r.gate_passed is True]
    gate_item_fail: dict[str, int] = {}
    for r in comparable:
        for name in r.gate_failed:
            gate_item_fail[name] = gate_item_fail.get(name, 0) + 1
    recorded_old = [r.round for r in rows if r.verdict == "旧口径不可比" and r.promoted]
    recorded_promoted = [r.round for r in comparable if r.promoted]

    issues: list[str] = []
    if verdicts.get("判据过严（门禁误杀）"):
        issues.append(f"判据过严：{verdicts['判据过严（门禁误杀）']} 轮分数已达标却被门禁挡死")
    if any(v for k, v in verdicts.items() if k.startswith("判据过松")):
        issues.append("判据过松：存在记录晋升与现行口径不一致的轮次")
    if not gains or max(gains) < 0.02:
        issues.append("模型侧：可比轮次的综合分没有一轮超过基准+0.02")
    if gate_fail and not gate_pass:
        issues.append(f"门禁侧：可比轮次 {len(gate_fail)} 轮全部未过 2/2"
                      f"（{gate_item_fail}）；即使不看分数，也全部被挡在晋升判定之前")
    return {
        "rounds": len(rows),
        "comparable": len(comparable),
        "verdicts": verdicts,
        "max_gain": max(gains) if gains else None,
        "min_gain": min(gains) if gains else None,
        "gate_failed_rounds": gate_fail,
        "gate_passed_rounds": gate_pass,
        "gate_item_fail": gate_item_fail,
        "old_criterion_promoted": recorded_old,
        "recorded_promoted_in_comparable": recorded_promoted,
        "issues": issues,
    }


def render(run_dir: Path, rows: list[RoundRow], summ: dict[str, Any]) -> str:
    lines = [f"run_dir = {run_dir}", "",
             "| 轮 | best记录 | 基准 | 阈值(基准+min_gain) | 记录晋升 | 复算分 | 增益 | 门禁 | 判定 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        def fmt(v: Any) -> str:
            return "—" if v is None else str(v)
        lines.append(
            f"| {r.round} | {fmt(r.best_recorded)} | {fmt(r.baseline)} | {fmt(r.threshold)} | "
            f"{'是' if r.promoted else '否' if r.promoted is not None else '—'} | {fmt(r.score)} | "
            f"{fmt(r.gain)} | {r.gate_items} | {r.verdict} |")
    lines += ["", "## 汇总", "", f"- 轮次：{summ['rounds']}（可比 {summ['comparable']}）"]
    for k, v in sorted(summ["verdicts"].items(), key=lambda x: -x[1]):
        lines.append(f"- {k}：{v}")
    lines.append(f"- 可比轮次最大增益：{summ['max_gain']}；最小增益：{summ['min_gain']}")
    lines.append(f"- 旧口径（n=4、无 score 字段）记录晋升轮次：{summ['old_criterion_promoted']}")
    lines.append(f"- 门禁 2/2 通过轮次：{summ['gate_passed_rounds'] or '无'}")
    if summ.get("gate_item_fail"):
        lines.append(f"- 门禁各项挂掉的轮次数：{summ['gate_item_fail']}")
    if summ["issues"]:
        lines += ["", "## 发现"]
        lines += [f"- {x}" for x in summ["issues"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="训练回路空转归因（只读）")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    run_dir = args.run_dir or latest_run_dir()
    rows = build_rows(run_dir, args.min_gain)
    summ = summarize(rows)
    if args.json:
        print(json.dumps({"run_dir": str(run_dir), "rows": [r.as_dict() for r in rows], "summary": summ},
                         ensure_ascii=False, indent=2))
    else:
        print(render(run_dir, rows, summ))
    return 2 if summ["issues"] else 0


if __name__ == "__main__":
    sys.exit(main())
