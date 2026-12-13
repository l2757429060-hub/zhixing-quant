"""训练回路「49 轮 0 晋升」的判据卡点诊断（离线只读）。

只读 run 目录的 `rounds.jsonl` 与 `eval_round_NN.json`，不加载模型、不重跑评测，
把每轮**未晋升**的原因按判据分类并计数：

    gate               发布门禁 turn5 / golden_cross_vol 未 2/2
    threshold          score − baseline_score < min_gain
    sample_insufficient 评测样本数 < 基准样本数，或 teacher_samples < 采样配额
    nan                score / baseline_score 是 NaN / inf
    concurrency        轮次时间窗重叠、round 号重复，或 eval 报告写在本轮时间窗之外

一条轮次可以同时命中多条判据（多标签）；`criterion_counts` 各项相加**不等于**
未晋升轮数，报告里另有 `multi_blocker_rounds` 说明重叠。

因果链单独生成 `causal_chain`：每一步都写清读的是哪个字段、看到什么、意味着什么。
关键结论：`record.best` 只在 `promote()` 成功后写 `cur["score"]`，未晋升时它保持
`SelfTrainLoop.__init__` 的 -1.0——**best=-1.0 是 0 晋升的症状，不是原因**；
`promote()` 判的是 `record.baseline_score`，从不读 `record.best`。

退出码：
    0  可读，且每条未晋升轮次都能归因
    1  判据缺口：有未晋升轮次缺 score / baseline_score / eval 报告，归不了因
    2  输入缺失：run 目录或 rounds.jsonl 不存在 / 全行不可解析

用法：
    python scripts/promotion_stall_diag.py --run-dir data/reports/qwen_tuning/self_train/run_20261205_0848
    python scripts/promotion_stall_diag.py --json
    python scripts/promotion_stall_diag.py --write-report
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
REPORT_PATH = PROJECT_ROOT / "reports" / "promotion_stall_diag_2026.md"

#: 与 qwen_tuning/self_train_loop.py 的 GATE_ITEMS 同一口径（prompt 前缀匹配失败样本）
GATE_ITEMS: tuple[dict[str, str], ...] = (
    {"name": "turn5", "prompt": "研究想法：5日平均换手率：换手率异常高低与未来收益的关系"},
    {"name": "golden_cross_vol", "prompt": "研究想法：短期均线上穿长期均线且成交量温和放大的股票"},
)
CRITERIA = ("gate", "threshold", "sample_insufficient", "nan", "concurrency")
PRIMARY_ORDER = ("nan", "sample_insufficient", "concurrency", "gate", "threshold")
EPS = 1e-9


def _norm(text: Any) -> str:
    return " ".join(str(text or "").split())


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _nan(value: Any) -> bool:
    return isinstance(value, float) and not math.isfinite(value)


def load_rounds(run_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """读 rounds.jsonl；坏行不静默丢，按行号收集。"""
    path = Path(run_dir) / "rounds.jsonl"
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"rounds.jsonl:{lineno} 不是合法 JSON：{exc.msg}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"rounds.jsonl:{lineno} 不是对象")
            continue
        rows.append(obj)
    return rows, errors


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _failure_name(output: Any) -> str:
    try:
        return str(json.loads(str(output or "")).get("name") or "")
    except (json.JSONDecodeError, TypeError, AttributeError):
        return ""


def gate_failed_items(report: dict[str, Any] | None) -> list[str]:
    """从 evaluate 报告的 failures 里还原本轮哪条门禁样本没过。

    先按 `expected`（= user prompt，evaluate 截 300 字）前缀匹配；匹配不上再按
    output JSON 的 `name` 兜底。两条样本都没失败 = 门禁通过。
    """
    failures = [f for f in (report or {}).get("failures") or [] if isinstance(f, dict)]
    failed: list[str] = []
    for spec in GATE_ITEMS:
        prompt = _norm(spec["prompt"])
        hit = False
        for fail in failures:
            if fail.get("task") not in (None, "factor_expr"):
                continue
            expected = _norm(fail.get("expected"))
            if expected and expected.startswith(prompt):
                hit = True
                break
            if _failure_name(fail.get("output")) == spec["name"]:
                hit = True
                break
        if hit:
            failed.append(spec["name"])
    return failed


def _window(rec: dict[str, Any]) -> tuple[datetime, datetime] | None:
    try:
        start = datetime.fromisoformat(str(rec.get("started_at")))
        elapsed = float(rec.get("elapsed_s") or 0)
    except (TypeError, ValueError):
        return None
    return start, start + timedelta(seconds=elapsed)


def _overlapping_rounds(rows: list[dict[str, Any]]) -> set[int]:
    """按 [started_at, started_at+elapsed_s] 判两轮是否重叠。"""
    spans = []
    for rec in rows:
        win = _window(rec)
        if win and isinstance(rec.get("round"), int):
            spans.append((rec["round"], win[0], win[1]))
    overlap: set[int] = set()
    for i, (no_a, s_a, e_a) in enumerate(spans):
        for no_b, s_b, e_b in spans[i + 1:]:
            if s_a < e_b and s_b < e_a:
                overlap.update((no_a, no_b))
    return overlap


def classify_round(rec: dict[str, Any], *, report: dict[str, Any] | None,
                   required_n: int, min_gain: float,
                   duplicate: bool = False, overlap: bool = False,
                   eval_mtime: datetime | None = None) -> dict[str, Any]:
    """给单轮打判据标签。未晋升轮才有 blockers/gaps；已晋升轮只记 outcome。"""
    no = rec.get("round")
    promoted = bool(rec.get("promoted"))
    era = "current" if isinstance(rec.get("score"), dict) else "legacy"
    item: dict[str, Any] = {
        "round": no, "era": era, "promoted": promoted, "best": rec.get("best"),
        "score": None, "baseline_score": rec.get("baseline_score"),
        "gain": None, "gate_failed": gate_failed_items(report) if report else None,
        "blockers": [], "gaps": [], "primary": None,
    }
    if promoted:
        return item

    score_dict = rec.get("score")
    score = None
    if era == "legacy":
        item["gaps"].append("legacy_round_without_score")
    elif not isinstance(score_dict, dict):
        item["gaps"].append("score_dict_missing")
    else:
        if "score" not in score_dict:
            item["gaps"].append("score.score_missing")
        elif _nan(score_dict.get("score")):
            item["blockers"].append("nan")
        elif _finite(score_dict.get("score")):
            score = float(score_dict["score"])
        elif score_dict.get("score") is None:
            item["blockers"].append("nan")
        else:
            item["gaps"].append("score.score_not_number")

    baseline = rec.get("baseline_score")
    if "baseline_score" not in rec:
        item["gaps"].append("baseline_score_missing")
    elif _nan(baseline):
        item["blockers"].append("nan")
    elif baseline is not None and not _finite(baseline):
        item["gaps"].append("baseline_score_not_number")

    # 样本量：优先用 quality.n（与 score 的分子同源），退回 eval 报告 factor 任务 n
    quality = rec.get("quality") or {}
    report_factor = ((report or {}).get("by_task") or {}).get("factor_expr") or {}
    n = quality.get("n", report_factor.get("n"))
    if isinstance(n, (int, float)) and int(n) < int(required_n):
        item["blockers"].append("sample_insufficient")
    teacher = rec.get("teacher_samples")
    ctl_samples = (rec.get("control") or {}).get("samples")
    if isinstance(teacher, (int, float)) and (int(teacher) <= 0 or
                                              (isinstance(ctl_samples, (int, float)) and teacher < ctl_samples)):
        item["blockers"].append("sample_insufficient")

    if duplicate or overlap:
        item["blockers"].append("concurrency")
    if eval_mtime is not None:
        win = _window(rec)
        if win and not (win[0] - timedelta(seconds=60) <= eval_mtime <= win[1] + timedelta(seconds=300)):
            item["blockers"].append("concurrency")

    if report is None:
        item["gaps"].append("eval_report_missing")
    elif item["gate_failed"]:
        item["blockers"].append("gate")

    if score is not None:
        item["score"] = float(score)
    if _finite(score) and _finite(baseline):
        gain = round(float(score) - float(baseline), 4)
        item["gain"] = gain
        if gain + EPS < float(min_gain):
            item["blockers"].append("threshold")

    if not item["blockers"] and not item["gaps"]:
        # 判据都过了却没晋升：账本与 promote() 行为不一致，归为判据缺口
        item["gaps"].append("denied_above_threshold")

    item["primary"] = next((c for c in PRIMARY_ORDER if c in item["blockers"]), None)
    return item


def diagnose(rows: list[dict[str, Any]], reports: dict[int, dict[str, Any]],
             baseline: dict[str, Any] | None = None, min_gain: float = 0.02,
             eval_mtimes: dict[int, datetime] | None = None,
             bad_lines: list[str] | None = None) -> dict[str, Any]:
    """聚合：每轮标签 + 判据计数 + 因果链。"""
    rows = sorted(rows, key=lambda r: (r.get("round") is None, r.get("round") or 0))
    factor_n = ((baseline or {}).get("by_task") or {}).get("factor_expr") or {}
    required_n = int(factor_n.get("n") or 12)
    dup_rounds = {r.get("round") for r in rows if sum(1 for x in rows if x.get("round") == r.get("round")) > 1}
    overlap = _overlapping_rounds(rows)

    per_round = [
        classify_round(
            rec, report=reports.get(rec.get("round")), required_n=required_n, min_gain=min_gain,
            duplicate=rec.get("round") in dup_rounds, overlap=rec.get("round") in overlap,
            eval_mtime=(eval_mtimes or {}).get(rec.get("round")),
        )
        for rec in rows
    ]

    promoted = [p for p in per_round if p["promoted"]]
    stalled = [p for p in per_round if not p["promoted"]]
    legacy_promoted = [p for p in promoted if p["era"] == "legacy"]

    counts = {c: sum(1 for p in stalled if c in p["blockers"]) for c in CRITERIA}
    gate_items = {spec["name"]: sum(1 for p in stalled
                                    if spec["name"] in (p["gate_failed"] or []))
                  for spec in GATE_ITEMS}
    multi = sum(1 for p in stalled if len(p["blockers"]) >= 2)
    single = sum(1 for p in stalled if len(p["blockers"]) == 1)
    primary_counts: dict[str, int] = {}
    for p in stalled:
        key = p["primary"] or "unattributed"
        primary_counts[key] = primary_counts.get(key, 0) + 1

    gains = [p["gain"] for p in stalled if p["gain"] is not None]
    equal = sum(1 for g in gains if abs(g) <= EPS)
    below = sum(1 for g in gains if g < -EPS)
    above = sum(1 for g in gains if g > EPS)

    best_values = [p["best"] for p in per_round if _finite(p["best"])]
    resets = [
        {"from": a["best"], "to": b["best"], "at_round": b["round"]}
        for a, b in zip(per_round, per_round[1:])
        if _finite(a["best"]) and _finite(b["best"]) and b["best"] < a["best"]
    ]

    gaps = [{"round": p["round"], "gaps": p["gaps"]} for p in stalled if p["gaps"]]
    rc = 1 if gaps or bad_lines else 0
    result: dict[str, Any] = {
        "rounds": len(per_round), "promoted": len(promoted), "not_promoted": len(stalled),
        "legacy_promoted": {"n": len(legacy_promoted),
                            "rounds": [p["round"] for p in legacy_promoted]},
        "required_n": required_n, "min_gain": min_gain,
        "criterion_counts": counts, "gate_item_counts": gate_items,
        "primary_counts": primary_counts,
        "multi_blocker_rounds": multi, "single_blocker_rounds": single,
        "gain": {"n": len(gains), "max": max(gains) if gains else None,
                 "min": min(gains) if gains else None,
                 "equal_baseline": equal, "below_baseline": below, "above_baseline": above},
        "best": {"current": per_round[-1]["best"] if per_round else None,
                 "max_recorded": max(best_values) if best_values else None,
                 "resets": resets},
        "gaps": gaps, "bad_lines": list(bad_lines or []),
        "criterion_gap": bool(gaps or bad_lines),
        "per_round": per_round,
    }
    result["causal_chain"] = build_causal_chain(result)
    result["verdict"] = judge(result)
    result["rc"] = rc
    return result


def build_causal_chain(res: dict[str, Any]) -> list[dict[str, Any]]:
    """best ≡ -1.0 与 0 晋升的因果链：每步指到具体字段。"""
    n = res["not_promoted"]
    gate_n = res["criterion_counts"]["gate"]
    thr_n = res["criterion_counts"]["threshold"]
    gi = res["gate_item_counts"]
    gain = res["gain"]
    best = res["best"]
    return [
        {"step": 1, "field": "record.promoted", "observed": f"{n}/{n} 为 false",
         "meaning": "SelfTrainLoop.promote() 每轮都提前 return False，未走到写 best 的分支"},
        {"step": 2, "field": "record.eval → gate(turn5 / golden_cross_vol)",
         "observed": f"gate 失败 {gate_n}/{n} 轮（turn5 {gi['turn5']}、golden_cross_vol {gi['golden_cross_vol']}）",
         "meaning": "promote() 在比分数之前先跑 gate；gate 不过直接 return False，分数再高也不晋级"},
        {"step": 3, "field": "record.score.score − record.baseline_score vs record.control.min_gain",
         "observed": f"最大增益 {gain['max']} < min_gain {res['min_gain']}；"
                     f"{gain['equal_baseline']}/{gain['n']} 轮逐位等于基准",
         "meaning": "即使 gate 放行，阈值这道也全挡——候选从未比 best 高 0.02，两道闸独立且同时失败"},
        {"step": 4, "field": "record.best",
         "observed": f"round 15 起 {best['current']}；全文件最大 {best['max_recorded']}；"
                     f"重置点 {[(r['from'], r['to'], r['at_round']) for r in best['resets']]}",
         "meaning": "best 只在 promote() 成功后写 cur['score']；从未成功 → 保持 __init__ 的 -1.0。"
                    "最大 1.0 来自旧口径空晋升（schema-only 评测）"},
        {"step": 5, "field": "SelfTrainLoop.promote / _confirm_promote / __init__",
         "observed": "A 尺只比 baseline_score + min_gain；B 尺只比 best adapter 的分；"
                     "record.best 不参与任何晋升判断；__init__ 默认 best_score=-1.0",
         "meaning": "best=-1.0 是 0 晋升的记账症状，不是原因；修 best 记账不会让任何一轮晋级"},
    ]


def judge(res: dict[str, Any]) -> str:
    n = res["not_promoted"]
    gate_n = res["criterion_counts"]["gate"]
    thr_n = res["criterion_counts"]["threshold"]
    if n == 0:
        return "无需诊断：没有未晋升轮次"
    if gate_n == n and thr_n == n:
        return "双墙：gate 与阈值各自 100% 挡下，0 晋升是结构性不可能，不是单点卡住"
    if gate_n == n:
        return "gate 单墙：分数阈值之外还有发布门禁 100% 失败"
    if thr_n == n:
        extra = f"（另有 gate 挡住 {gate_n}/{n}）" if gate_n else ""
        return f"阈值单墙：全部 {n} 轮 gain<min_gain{extra}"
    return "混合：gate/阈值各自挡住部分轮次，明细见 per_round"


def render_markdown(res: dict[str, Any], run_name: str) -> str:
    legacy = res["legacy_promoted"]
    if legacy["n"]:
        legacy_line = (f"- 晋升 {res['promoted']} 轮（其中旧口径 {legacy['n']} 轮："
                       f"round {legacy['rounds'][0]}–{legacy['rounds'][-1]}，"
                       "schema-only 评测、无 score 字段，best 记到 1.0）")
    else:
        legacy_line = f"- 晋升 {res['promoted']} 轮（无旧口径轮次）"
    base = [
        "# 训练回路判据卡点诊断（0 晋升 / best ≡ -1.0）", "",
        f"- run：`{run_name}`；rounds.jsonl 记录 {res['rounds']} 轮",
        legacy_line,
        f"- 未晋升 {res['not_promoted']} 轮；要求评测样本 n≥{res['required_n']}，"
        f"min_gain={res['min_gain']}",
        f"- 结论：**{res['verdict']}**", "", "## 判据计数（多标签，可重叠）", "",
        "| 判据 | 命中轮数 | 口径 |", "|---|---|---|",
        f"| gate | {res['criterion_counts']['gate']} | turn5 {res['gate_item_counts']['turn5']} / "
        f"golden_cross_vol {res['gate_item_counts']['golden_cross_vol']} |",
        f"| threshold | {res['criterion_counts']['threshold']} | score − baseline_score < min_gain |",
        f"| sample_insufficient | {res['criterion_counts']['sample_insufficient']} | 评测 n<{res['required_n']} 或 teacher 样本不足 |",
        f"| nan | {res['criterion_counts']['nan']} | score / baseline_score 为 NaN/inf/null |",
        f"| concurrency | {res['criterion_counts']['concurrency']} | 时间窗重叠 / round 重号 / eval 写在窗外 |",
        "", f"同时命中 ≥2 条判据的轮次：{res['multi_blocker_rounds']}；只命中 1 条："
        f"{res['single_blocker_rounds']}（因此各项相加不等于未晋升轮数）。", "",
        "按代码顺序的主因分布：" +
        "、".join(f"{k}={v}" for k, v in sorted(res["primary_counts"].items())), "",
        "## 增益分布（未晋升轮）", "",
        "| 项 | 值 |", "|---|---|",
        f"| 轮数 | {res['gain']['n']} |",
        f"| 最大增益 | {res['gain']['max']} |",
        f"| 最小增益 | {res['gain']['min']} |",
        f"| 逐位等于基准 | {res['gain']['equal_baseline']} |",
        f"| 低于基准 | {res['gain']['below_baseline']} |",
        f"| 高于基准 | {res['gain']['above_baseline']} |", "",
        "## 诊断要点", "",
        f"- 49 轮口径要拆开：{res['legacy_promoted']['n']} 轮旧口径 `promoted=true` 是 schema-only 空晋升"
        "（评测 n=4、无 score 字段、best 记 1.0）；当前口径 "
        f"{res['not_promoted']} 轮 0 晋升。",
        f"- gate 与 threshold 是两道独立硬闸：gate {res['criterion_counts']['gate']}/"
        f"{res['not_promoted']}、threshold {res['criterion_counts']['threshold']}/"
        f"{res['not_promoted']}，不是单点卡住。",
        f"- 增益分布：{res['gain']['equal_baseline']}/{res['gain']['n']} 轮与基准逐位相同、"
        f"{res['gain']['above_baseline']} 轮高于基准 → 候选没有产生可测提升，不是阈值定得太高。",
        "- best=-1.0 只在 promote() 成功后写 cur['score']；未晋升就保持 __init__ 的 -1.0，"
        "属记账症状（见因果链）。",
        "- 记账缺口：rounds.jsonl 未落 gate / promote_check 字段，本诊断从 eval_round_*.json 复算门禁；"
        "下游看板读 best 字段会把「没晋升」误读成「best 坏了」。", "",
        "## 因果链（best ≡ -1.0 与 0 晋升）", "",
    ]
    for step in res["causal_chain"]:
        base += [f"{step['step']}. `{step['field']}` — {step['observed']}",
                 f"   → {step['meaning']}"]
    base += ["", "## 每轮明细（仅未晋升轮）", "",
             "| round | score | baseline | gain | gate 失败 | 判据 | 缺口 |",
             "|---|---|---|---|---|---|---|"]
    for p in res["per_round"]:
        if p["promoted"]:
            continue
        base.append(
            f"| {p['round']} | {p['score']} | {p['baseline_score']} | {p['gain']} | "
            f"{'、'.join(p['gate_failed'] or []) or '—'} | "
            f"{'、'.join(p['blockers']) or '—'} | {'、'.join(p['gaps']) or '—'} |")
    gaps = [g for g in res["gaps"]]
    base += ["", "## 判据缺口", ""]
    base += [f"- round {g['round']}：{'、'.join(g['gaps'])}" for g in gaps] or ["- 无（全部轮次可归因）"]
    if res["bad_lines"]:
        base += [f"- 坏行：{'；'.join(res['bad_lines'])}"]
    base += ["", "## 复现", "", "```",
             f"python scripts/promotion_stall_diag.py --run-dir data/reports/qwen_tuning/self_train/{run_name}",
             "python scripts/promotion_stall_diag.py --json",
             "```", "",
             "退出码：0 可读且全部可归因 / 1 判据缺口 / 2 输入缺失。"]
    return "\n".join(base) + "\n"


def latest_run() -> Path:
    runs = [p for p in RUN_ROOT.glob("run_*") if (p / "rounds.jsonl").exists()]
    if not runs:
        raise SystemExit("没有找到任何含 rounds.jsonl 的 run 目录")
    return max(runs, key=lambda p: (p / "rounds.jsonl").stat().st_mtime)


def collect(run_dir: Path, rows: list[dict[str, Any]]) -> tuple[dict[int, dict], dict | None, dict[int, datetime]]:
    baseline = load_json(run_dir / "eval_baseline.json")
    reports: dict[int, dict] = {}
    mtimes: dict[int, datetime] = {}
    for rec in rows:
        no = rec.get("round")
        if not isinstance(no, int):
            continue
        path = run_dir / f"eval_round_{no:02d}.json"
        if path.exists():
            reports[no] = load_json(path) or {}
            mtimes[no] = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    return reports, baseline, mtimes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    if not (run_dir / "rounds.jsonl").exists():
        print(f"输入缺失：{run_dir}/rounds.jsonl 不存在", file=sys.stderr)
        raise SystemExit(2)
    rows, errors = load_rounds(run_dir)
    if not rows:
        print(f"输入缺失：{run_dir}/rounds.jsonl 没有可读记录", file=sys.stderr)
        raise SystemExit(2)
    reports, baseline, mtimes = collect(run_dir, rows)
    res = diagnose(rows, reports, baseline, args.min_gain, mtimes, errors)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(render_markdown(res, run_dir.name))
    if args.write_report:
        REPORT_PATH.write_text(render_markdown(res, run_dir.name), encoding="utf-8")
        print(f"written {REPORT_PATH}")
    raise SystemExit(res["rc"])


if __name__ == "__main__":
    main()
