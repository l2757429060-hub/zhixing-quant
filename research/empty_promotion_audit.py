"""research/empty_promotion_audit.py — 空晋升清单：无 score 却 promoted=True 的轮次单列（q-349，只读）

背景：run_20261205_0848 的 rounds.jsonl 里有 14 行 `promoted=true`，但这 14 行连
`score` 字段都没有——只有 eval 里的 3 个格式率。它们不能计入晋升数：拿不出“分数超过
基准”的证据。本脚本把这批轮次按行列出，并用**现行** score 公式重算一遍，给“就算按今天
的判据重判也不会晋升”的数字。

只读 rounds.jsonl 与 eval_round_NN.json，不重跑模型、不改晋升判据、不写 run 目录。

用法：
    python research/empty_promotion_audit.py                    # 最新 run，人读
    python research/empty_promotion_audit.py --json             # 机器读
    python research/empty_promotion_audit.py --run-dir <dir> --write-report
退出码：0 无空晋升｜1 存在空晋升（清单见输出/报告）｜2 输入不可用
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    # Windows 控制台默认 GBK，中文报告直接 print 会炸；与 research/training_deadlock_diag.py 同口径
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_tuning.self_train_loop import SelfTrainLoop  # noqa: E402 - 与晋升判定同一个 score_of

RUN_ROOT = ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
MIN_GAIN = 0.02
TOL = 1e-4
#: 空晋升那批轮次缺的记账字段（用于证明“不是同一代口径”，不是要补写）
GAP_FIELDS = ("quality", "score", "baseline_score", "control",
              "gate", "weights_md5_changed", "research_mode")


def score_value(row: dict[str, Any]) -> float | None:
    """本轮落盘的 score；新口径是 dict，旧口径可能是纯数字，没有就 None。"""
    raw = row.get("score")
    if isinstance(raw, dict):
        raw = raw.get("score")
    if isinstance(raw, bool):
        return None
    return float(raw) if isinstance(raw, (int, float)) else None


def load_rounds(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """读 rounds.jsonl；坏行不静默丢，收集成 errors。"""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"rounds.jsonl:{lineno} 不是合法 JSON：{exc.msg}")
    return rows, errors


def load_eval(run_dir: Path | None, round_no: Any) -> dict[str, Any] | None:
    """eval_round_NN.json；旧轮次只有 392B 的 schema-only 报告。"""
    if not run_dir or not isinstance(round_no, int):
        return None
    path = Path(run_dir) / f"eval_round_{round_no:02d}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def eval_keys(row: dict[str, Any]) -> list[str]:
    ev = row.get("eval")
    return sorted(ev.keys()) if isinstance(ev, dict) else []


def audit(rows: list[dict[str, Any]], run_dir: Path | None = None,
          errors: list[str] | None = None, min_gain: float = MIN_GAIN) -> dict[str, Any]:
    errors = list(errors or [])
    per_round: list[dict[str, Any]] = []
    for row in rows:
        no = row.get("round")
        report = load_eval(run_dir, no)
        recorded = score_value(row)
        recomputed = SelfTrainLoop.score_of(report)["score"] if report else None
        promoted = bool(row.get("promoted"))
        item: dict[str, Any] = {
            "round": no,
            "started_at": row.get("started_at"),
            "promoted": promoted,
            "score": recorded,
            "best": row.get("best"),
            "eval_keys": eval_keys(row),
            "eval_n": (report or {}).get("n"),
            "recomputed": recomputed,
            "empty_eval": not (isinstance(row.get("eval"), dict) and row.get("eval")),
            "empty_promotion": promoted and recorded is None,
            "missing_fields": [f for f in GAP_FIELDS if f not in row],
        }
        if recorded is not None and recomputed is not None:
            item["recompute_match"] = abs(recorded - float(recomputed)) <= TOL
        per_round.append(item)

    empties = [p for p in per_round if p["empty_promotion"]]
    promoteds = [p for p in per_round if p["promoted"]]
    valid = [p for p in promoteds if p["score"] is not None]
    scored = [p for p in per_round if p["score"] is not None]
    bases = [float(r.get("baseline_score")) for r in rows
             if isinstance(r.get("baseline_score"), (int, float))]
    # 最宽松的基准：旧轮次没有 baseline_score，就用本 run 里最低的那个，避免“拿最严基准吓人”
    floor = min(bases) if bases else 0.0

    field_gap: dict[str, int] = {}
    for p in empties:
        for f in p["missing_fields"]:
            field_gap[f] = field_gap.get(f, 0) + 1

    would_promote = 0
    gap: float | None = None
    if empties:
        threshold = floor + float(min_gain)
        would_promote = sum(1 for p in empties
                            if p["recomputed"] is not None and p["recomputed"] >= threshold)
        recomputed_values = [p["recomputed"] for p in empties if p["recomputed"] is not None]
        if recomputed_values:
            gap = round(threshold - min(recomputed_values), 4)

    checked = [p for p in per_round if "recompute_match" in p]
    mismatch = [p["round"] for p in checked if not p["recompute_match"]]

    return {
        "run": Path(run_dir).name if run_dir else "",
        "rounds": len(rows),
        "errors": errors,
        "promoted_total": len(promoteds),
        "empty_promotions": [p["round"] for p in empties],
        "empty_promotion_count": len(empties),
        "valid_promotions": [p["round"] for p in valid],
        "scored_rounds": len(scored),
        "unscored_rounds": len(per_round) - len(scored),
        "literal_empty_eval": sum(1 for p in per_round if p["empty_eval"]),
        "best_values": {str(k): v for k, v in Counter(p["best"] for p in empties).items()},
        "eval_n_values": sorted({p["eval_n"] for p in empties if p["eval_n"] is not None}),
        "field_gaps": field_gap,
        "recompute": {"checked": len(checked), "mismatch": len(mismatch),
                      "mismatch_rounds": mismatch},
        "baseline_floor": floor,
        "min_gain": float(min_gain),
        "would_promote_today": would_promote,
        "gap_vs_floor": gap,
        "rc": 1 if empties else 0,
        "per_round": per_round,
        "empty_list": [{k: p[k] for k in ("round", "started_at", "best", "eval_keys",
                                          "eval_n", "recomputed", "missing_fields")}
                       for p in empties],
    }


def render_markdown(res: dict[str, Any], run_name: str = "") -> str:
    run = res.get("run") or run_name or "?"
    head = [
        "# 空晋升清单：无 score 却 promoted=True 的轮次（2026）", "",
        f"- run：`{run}`；轮次 {res['rounds']}（坏行 {len(res['errors'])}）",
        f"- `promoted=True` **{res['promoted_total']}** 轮，其中有 score 的 **{len(res['valid_promotions'])}** 轮"
        f"（{res['valid_promotions'] or '无'}）→ **有效晋升 {len(res['valid_promotions'])} 轮**",
        f"- 空晋升 **{res['empty_promotion_count']}** 轮：{res['empty_promotions']}",
        f"- 判决：**{'FAIL' if res['rc'] else 'OK'}**"
        + ("（这些轮次不能计入晋升数）" if res["rc"] else "（没有空晋升）"),
        "",
        "## 清单", "",
    ]
    if res["empty_promotion_count"]:
        gaps = "、".join(f"{k}" for k in sorted(res["field_gaps"])) or "无"
        head += [f"共同缺字段（{res['empty_promotion_count']}/{res['empty_promotion_count']} 轮）：{gaps}", ""]
    head += [
        "| 轮次 | 开始时间 | promoted | score | best | eval 键 | 评测样本 n | 按现行公式重算 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in res["empty_list"]:
        keys = "、".join(row["eval_keys"]) or "—"
        head.append(
            f"| {row['round']} | {row['started_at'] or '—'} | True | 无 | {row['best']} | "
            f"{keys} | {row['eval_n'] if row['eval_n'] is not None else '—'} | "
            f"{row['recomputed'] if row['recomputed'] is not None else '—'} |")

    head += ["", "## 为什么这 %d 轮不能算晋升" % res["empty_promotion_count"], ""]
    if res["empty_promotion_count"]:
        gaps = "、".join(f"{k}×{v}" for k, v in sorted(res["field_gaps"].items())) or "无"
        head += [
            f"1. **判据字段没有落盘**：这 {res['empty_promotion_count']} 轮的 `score` 全为空，"
            f"`eval` 里只有 3 个格式率（{ '、'.join(res['empty_list'][0]['eval_keys']) }），"
            f"缺字段：{gaps}。没有分数，就没有“超过基准”这个结论。",
            f"2. **best=1.0 是记账旧口径，不是评测结果**：空晋升的 best 取值 " +
            "、".join(f"{k}×{v}" for k, v in sorted(res["best_values"].items())) + "；"
            "`self_train_loop.py` 的 `_load_best_state` 注释写明 best 只用于记账与看板、"
            "晋升判定走 `baseline_score`，而这几轮连 `baseline_score` 都没有。",
            f"3. **按现行公式重判仍不晋升**：用 `SelfTrainLoop.score_of` 重算这 {res['empty_promotion_count']} 轮，"
            f"score 恒为 {res['empty_list'][0]['recomputed']}（quality 段缺失 → 0.4 × schema 1.0）；"
            f"取本 run 最宽松的基准 {res['baseline_floor']} + min_gain {res['min_gain']}，"
            f"重判晋升 **{res['would_promote_today']}/{res['empty_promotion_count']}**"
            + (f"，差 {res['gap_vs_floor']} 分" if res["gap_vs_floor"] is not None else "")
            + "。",
            f"4. **评测代际不同**：这批轮次的评测样本 n={'/'.join(str(n) for n in res['eval_n_values'])}，"
            "有分轮次 n=16 且带 quality 段——两代分数不可比，历史 `promoted` 不能跨代沿用。",
        ]
    else:
        head.append("没有空晋升。")

    head += ["", "## 口径说明（验收文案 vs 实际字段）", "",
             f"- 任务验收写的是「promoted=True 且 eval 为空」；实测本 run 字面 `eval` 为空的轮次 "
             f"**{res['literal_empty_eval']}** 轮——那 {res['empty_promotion_count']} 轮的 eval 并不空，"
             "空的是 `score` 块。所以清单按「score 缺失」判定，两种计数都在结果里（`literal_empty_eval` 与 "
             "`empty_promotions`），不混成一个数。",
             f"- 重算校验：有分轮次 {res['recompute']['checked']} 轮复核，记录与重算不一致 "
             f"{res['recompute']['mismatch']} 轮（{res['recompute']['mismatch_rounds'] or '无'}）。",
             "",
             "## 与既有报告的关系", "",
             "- `scripts/audit_promotion.py` 把这批轮次归为 legacy（旧口径），按现公式重算恒 0.4；"
             "本清单把它单独列成一张表，并把「不能计入晋升数」写成判决。",
             "- `research/training_deadlock_diag.py` 的 `promoted_without_score` 只列前 5 个轮号；"
             "本清单是全量。",
             "- GOAL「49 轮 0 晋升」在**可比口径**下成立；台账字面另有 "
             f"{res['promoted_total']} 个 promoted=true，读台账时要按本清单剔除。",
             "",
             "## 边界", "",
             "- 只读 `rounds.jsonl` 与 `eval_round_NN.json`：不写 run 目录、不重跑模型、"
             "不改 `promote()` 判据、不碰 `strategy/`。",
             "- 不改历史 `promoted` 字段：那是当时的记账，改它等于篡改台账；只在下游统计里剔除。",
             "",
             "## 复现", "", "```",
             f"python research/empty_promotion_audit.py --run-dir data/reports/qwen_tuning/self_train/{run}",
             "python research/empty_promotion_audit.py --json",
             "```"]
    if res["errors"]:
        head += ["", "## 坏行", ""] + [f"- {e}" for e in res["errors"]]
    return "\n".join(head) + "\n"


def latest_run() -> Path:
    runs = [p for p in RUN_ROOT.glob("run_*") if (p / "rounds.jsonl").exists()]
    if not runs:
        raise SystemExit("没有找到任何 run 目录")
    return max(runs, key=lambda p: (p / "rounds.jsonl").stat().st_mtime)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="空晋升清单：无 score 却 promoted=True（只读）")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--rounds", default=None, help="直接指定 rounds.jsonl（优先于 --run-dir）")
    parser.add_argument("--min-gain", type=float, default=MIN_GAIN)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--write-report", action="store_true", help="写 reports/empty_promotion_2026.md")
    parser.add_argument("--report", default=None, help="指定报告路径（隐含写报告）")
    args = parser.parse_args(argv)

    if args.rounds:
        rounds_path, run_dir = Path(args.rounds), Path(args.rounds).parent
    elif args.run_dir:
        rounds_path, run_dir = Path(args.run_dir) / "rounds.jsonl", Path(args.run_dir)
    else:
        run_dir = latest_run()
        rounds_path = run_dir / "rounds.jsonl"

    if not rounds_path.exists():
        print(f"ERROR 轮次台账不可用：{rounds_path}")
        return 2

    rows, errors = load_rounds(rounds_path)
    if not rows:
        print(f"ERROR 台账里没有有效轮次：{rounds_path}")
        return 2
    res = audit(rows, run_dir, errors, args.min_gain)
    text = render_markdown(res, run_dir.name)

    if args.json:
        payload = {k: v for k, v in res.items() if k != "per_round"}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(text)

    if args.report or args.write_report:
        out = Path(args.report) if args.report else ROOT / "reports" / "empty_promotion_2026.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        if not args.json:
            print(f"written {out}")
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
