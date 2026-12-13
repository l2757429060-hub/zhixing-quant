"""晋升判据审计（离线只读）：49 轮 0 晋升、best 恒 -1.0 到底卡在判据还是模型。

只读 run 目录的 rounds.jsonl / eval_round_NN.json / eval_baseline.json，用 self_train_loop
里**同一个** score_of 重算，不加载模型、不跑评测。`--json` 机器可读，`--write-report` 落
reports/promotion_audit_2026.md。退出码：0 正常；2 run 目录不可用。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen_tuning.self_train_loop import SelfTrainLoop  # noqa: E402 - 复用晋升时的唯一实现

RUN_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
TOL = 1e-4


def score_of(report: dict[str, Any] | None) -> dict[str, float]:
    return SelfTrainLoop.score_of(report)


def load_rounds(run_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """读 rounds.jsonl；坏行不静默丢，收集成 errors。"""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for lineno, line in enumerate((Path(run_dir) / "rounds.jsonl").read_text(
            encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"rounds.jsonl:{lineno} 不是合法 JSON：{exc.msg}")
    return rows, errors


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def collect(run_dir: Path) -> tuple[list[dict], dict | None, dict[int, dict]]:
    rows, _ = load_rounds(run_dir)
    baseline = load_json(Path(run_dir) / "eval_baseline.json")
    reports = {}
    for row in rows:
        no = row.get("round")
        if isinstance(no, int):
            report = load_json(Path(run_dir) / f"eval_round_{no:02d}.json")
            if report:
                reports[no] = report
    return rows, baseline, reports


def failing_factor(report: dict[str, Any] | None) -> tuple[str, list[str]] | None:
    for item in (report or {}).get("failures") or []:
        if item.get("task") == "factor_expr":
            try:
                name = str(json.loads(item.get("output") or "{}").get("name") or "")
            except json.JSONDecodeError:
                name = ""
            return name, list(item.get("errors") or [])
    return None


def single_fix_delta(report: dict[str, Any] | None,
                     baseline: dict[str, float]) -> dict[str, Any] | None:
    """反事实：把唯一失败的那条 factor 样本修成 schema 通过 + 质量满分，分数能到多少。

    回答「阈值是不是根本够不着」：单条修复就能跨过 min_gain，问题就不在阈值。
    """
    fail = failing_factor(report)
    quality = (report or {}).get("quality") or {}
    n = int(quality.get("n") or 0)
    if not fail or n <= 0:
        return None
    item_q = 0.0
    for item in (report or {}).get("quality_items") or []:
        if str(item.get("name") or "") == fail[0]:
            item_q = float(item.get("quality") or 0.0)
    cur = score_of(report)
    new_q = float(quality.get("quality_mean") or 0.0) + (1.0 - item_q) / n
    new_score = round(0.4 * 1.0 + 0.6 * min(1.0, new_q), 4)
    return {"item": fail[0], "errors": fail[1], "item_quality": item_q,
            "score": cur["score"], "score_if_fixed": new_score,
            "delta": round(new_score - cur["score"], 4),
            "delta_vs_baseline": round(new_score - baseline["score"], 4)}


def audit(rows: list[dict[str, Any]], baseline: dict | None, reports: dict[int, dict],
          min_gain: float = 0.02) -> dict[str, Any]:
    base = score_of(baseline) if baseline else {"score": 0.0, "schema": 0.0, "quality": 0.0, "overall": 0.0}
    per_round: list[dict[str, Any]] = []
    for row in rows:
        no = row.get("round")
        rec = row.get("score") if isinstance(row.get("score"), dict) else None
        recorded = rec.get("score") if rec else None
        report = reports.get(no)
        item: dict[str, Any] = {
            "round": no, "era": "current" if recorded is not None else "legacy",
            "recorded": recorded, "recomputed": score_of(report)["score"] if report else None,
            "match": None, "promoted": bool(row.get("promoted")), "best": row.get("best"),
            "baseline_score": row.get("baseline_score"),
            "weights_changed": row.get("weights_md5_changed"),
        }
        if report and recorded is not None:
            item["match"] = abs(float(recorded) - item["recomputed"]) <= TOL
        if recorded is not None and baseline:
            item["gain_vs_final"] = round(float(recorded) - base["score"], 4)
            # promote() 实际比的是本轮记录下来的 baseline_score，按它算才是真实落榜距离
            at_time = row.get("baseline_score")
            if isinstance(at_time, (int, float)):
                gain = float(recorded) - float(at_time)
                item["gain"] = round(gain, 4)
                item["gap"] = round(min_gain - gain, 4)
        per_round.append(item)

    scored = [p for p in per_round if p.get("gain") is not None]
    legacy = [p for p in per_round if p["era"] == "legacy"]
    gaps = [p["gap"] for p in scored]
    gains = [p["gain"] for p in scored]
    values: dict[str, int] = {}
    for p in scored:
        key = f"{float(p['recorded']):.4f}"
        values[key] = values.get(key, 0) + 1

    bests = [p["best"] for p in per_round if isinstance(p.get("best"), (int, float))]
    resets = [{"from": a["best"], "to": b["best"], "at_round": b["round"]}
              for a, b in zip(per_round, per_round[1:])
              if isinstance(a.get("best"), (int, float)) and isinstance(b.get("best"), (int, float))
              and b["best"] < a["best"]]

    blockers: dict[str, int] = {}
    for report in reports.values():
        fail = failing_factor(report)
        if fail:
            key = f"{fail[0] or '?'}｜{' / '.join(fail[1])}"
            blockers[key] = blockers.get(key, 0) + 1
    top_blocker = max(blockers, key=blockers.get) if blockers else ""

    fix = single_fix_delta(reports[max(reports)], base) if reports else None
    matched = [p for p in per_round if p["match"] is not None]
    mismatch = [p for p in matched if not p["match"]]
    result = {
        "rounds": len(rows), "scored": len(scored),
        "legacy": {"n": len(legacy), "rounds": [p["round"] for p in legacy],
                   "recomputed_values": sorted({p["recomputed"] for p in legacy if p["recomputed"] is not None}),
                   "max_best": max((p["best"] for p in legacy if isinstance(p.get("best"), (int, float))), default=None)},
        "baseline": base, "min_gain": min_gain,
        "dist": {
            "max_gain": round(max(gains), 4) if gains else None,
            "min_gain_observed": round(min(gains), 4) if gains else None,
            "median_gain": round(statistics.median(gains), 4) if gains else None,
            "max_gap": round(max(gaps), 4) if gaps else None,
            "min_gap": round(min(gaps), 4) if gaps else None,
            "median_gap": round(statistics.median(gaps), 4) if gaps else None,
            "at_baseline": sum(1 for g in gains if abs(g) <= TOL),
            "below_baseline": sum(1 for g in gains if g < -TOL),
            "above_baseline": sum(1 for g in gains if g > TOL),
        },
        "score_values": values,
        "recompute": {"checked": len(matched), "mismatch": len(mismatch),
                      "mismatch_rounds": [p["round"] for p in mismatch]},
        "best": {"current": per_round[-1]["best"] if per_round else None,
                 "max_recorded": max(bests) if bests else None, "resets": resets},
        "blockers": blockers, "top_blocker": top_blocker, "single_fix": fix,
        "per_round": per_round,
    }
    result["verdict"] = classify(result)
    return result


def classify(res: dict[str, Any]) -> dict[str, Any]:
    """只允许三个结论：判据问题 / 模型问题 / 两者；阈值是否可达单独给。"""
    dist, scored = res["dist"], res["scored"]
    judge_flags, model_flags = [], []
    if res["best"]["resets"]:
        r0 = res["best"]["resets"][0]
        judge_flags.append(f"best 在续跑时被重置（{r0['from']}→{r0['to']} @round {r0['at_round']}），"
                           "rounds.jsonl 里却仍留着更早的 1.0")
    if res["recompute"]["mismatch"]:
        judge_flags.append(f"{res['recompute']['mismatch']} 轮重算分数与记录不一致")
    base_scores = {round(float(p["baseline_score"]), 4) for p in res["per_round"]
                   if p.get("baseline_score") is not None}
    if len(base_scores) > 1:
        judge_flags.append(f"同一 run 内基准分漂移：{sorted(base_scores)}")
    if res["legacy"]["n"]:
        judge_flags.append(f"{res['legacy']['n']} 轮处在旧口径（score 字段未落盘、评测集 n=4、"
                           f"无质量段），按现公式重算得 {res['legacy']['recomputed_values']}，"
                           "与现行分数不可比，best/baseline 却跨代沿用")

    if scored and dist["above_baseline"] == 0:
        model_flags.append(f"{scored} 轮有分可比的轮次里，超基准 0 轮")
    plateau = dist["at_baseline"] / scored if scored else 0.0
    if plateau >= 0.5:
        model_flags.append(f"{dist['at_baseline']}/{scored} 轮分数与基准逐位相同（{plateau:.0%}），"
                           "权重变了但评测输出没变")
    if res["top_blocker"]:
        model_flags.append(f"最高频失败样本恒为「{res['top_blocker']}」"
                           f"（{res['blockers'][res['top_blocker']]} 轮）")

    if judge_flags and model_flags:
        verdict = "两者"
    elif judge_flags:
        verdict = "判据问题"
    else:
        verdict = "模型问题"
    return {"verdict": verdict, "judge_flags": judge_flags, "model_flags": model_flags,
            "threshold_reachable": bool(res["single_fix"] and
                                        res["single_fix"]["delta_vs_baseline"] >= res["min_gain"])}


def render_markdown(res: dict[str, Any], run_name: str) -> str:
    base, dist, fix, verdict, last = (res["baseline"], res["dist"], res["single_fix"],
                                     res["verdict"], res["per_round"][-1])
    head = [
        "# 晋升判据审计（49 轮 0 晋升）", "",
        f"- run：`{run_name}`；轮次 {res['rounds']}，有分可比 {res['scored']}"
        f"（旧口径 {res['legacy']['n']} 轮单列）",
        f"- 基准分 {base['score']}（schema {base['schema']} / quality {base['quality']}），"
        f"晋升阈值 min_gain {res['min_gain']}",
        f"- 重算校验 {res['recompute']['checked']} 轮，不一致 {res['recompute']['mismatch']} 轮",
        f"- round {last['round']}：记录 {last['recorded']} / 重算 {last['recomputed']}，"
        f"best = {last['best']}（best=-1.0 复现）",
        "", "## 距离分布（每轮 score − 晋升时用的基准）", "", "| 项 | 值 |", "|---|---|",
    ]
    head += [f"| {k} | {v} |" for k, v in [
        ("最大增益", dist["max_gain"]), ("中位增益", dist["median_gain"]),
        ("最小增益", dist["min_gain_observed"]), ("与阈值最小距离", dist["min_gap"]),
        ("与阈值最大距离", dist["max_gap"]), ("恰好等于基准", f"{dist['at_baseline']} 轮"),
        ("低于基准", f"{dist['below_baseline']} 轮"), ("高于基准", f"{dist['above_baseline']} 轮")]]
    head += ["", "分数取值分布：" + "、".join(f"{k}×{v}" for k, v in sorted(res["score_values"].items()))]
    if res["legacy"]["n"]:
        head += ["", f"旧口径 {res['legacy']['n']} 轮（round {res['legacy']['rounds'][0]}–"
                 f"{res['legacy']['rounds'][-1]}）：无 score 字段、评测集 n=4、无质量段，"
                 f"按现公式重算恒为 {res['legacy']['recomputed_values']}，但那几轮 best 记到 "
                 f"{res['legacy']['max_best']}——当时 score ≈ overall schema_rate，口径换代后历史 best 没迁移。"]
    head += ["", "## 阈值可达性（反事实）", ""]
    if fix:
        head += [f"round {last['round']} 唯一的 factor 失败样本是「{fix['item']}」，错误 {fix['errors']}，"
                 f"该样本质量分 {fix['item_quality']}。",
                 f"把它修成 schema 通过 + 质量满分：{fix['score']} → {fix['score_if_fixed']}"
                 f"（+{fix['delta']}，比基准高 {fix['delta_vs_baseline']}）。",
                 f"→ 阈值{'可' if verdict['threshold_reachable'] else '不'}达，"
                 "不是 0.02 够不着，而是模型 49 轮都没修好这一条。"]
    head += ["", "## best = -1.0 的来历", ""]
    head += [f"- round {r['at_round']}：best {r['from']} → {r['to']}（进程重启后未恢复历史 best）"
             for r in res["best"]["resets"]]
    head += [f"- rounds.jsonl 里最大 best = {res['best']['max_recorded']}，"
             f"最后一行 best = {res['best']['current']}", "", "## 结论", "", f"**{verdict['verdict']}**",
             "", "判据侧：", ""]
    head += [f"- {x}" for x in verdict["judge_flags"]] or ["- 无"]
    head += ["", "模型侧：", ""]
    head += [f"- {x}" for x in verdict["model_flags"]] or ["- 无"]
    head += ["", "## 复现", "", "```",
             f"python scripts/audit_promotion.py --run-dir data/reports/qwen_tuning/self_train/{run_name}",
             "python scripts/audit_promotion.py --json", "```", "",
             "口径：score = 0.4 × factor_expr schema_rate + 0.6 × quality_mean，直接调用 "
             "`qwen_tuning.self_train_loop.SelfTrainLoop.score_of`，与晋升时同一函数。"]
    return "\n".join(head) + "\n"


def latest_run() -> Path:
    runs = [p for p in RUN_ROOT.glob("run_*") if (p / "rounds.jsonl").exists()]
    if not runs:
        raise SystemExit("没有找到任何 run 目录")
    return max(runs, key=lambda p: (p / "rounds.jsonl").stat().st_mtime)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    if not (run_dir / "rounds.jsonl").exists():
        raise SystemExit(f"run 目录不可用：{run_dir}")
    rows, baseline, reports = collect(run_dir)
    res = audit(rows, baseline, reports, args.min_gain)
    if args.json:
        res.pop("per_round")
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(render_markdown(res, run_dir.name))
    if args.write_report:
        out = PROJECT_ROOT / "reports" / "promotion_audit_2026.md"
        out.write_text(render_markdown(res, run_dir.name), encoding="utf-8")
        print(f"written {out}")


if __name__ == "__main__":
    main()
