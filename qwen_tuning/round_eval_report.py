"""窗口测的判账工具：只读 eval 文件，不加载模型、不再起轮。

为什么单独成工具（q-099 / b-053）：

`rounds.jsonl` 每行同时有 `score` 与 `best`，但两者混在一起读会得出错误结论——
第 15 轮起 `best` 被重置成 -1.0，之后每行都是 -1.0，看起来像「记账断了」；
实际上 `SelfTrainLoop._load_best_state` 取历史最大值，续跑时必然 ≥0。所以判据必须拆成两行：

1. **bookkeeping**：`best` 是否从历史恢复（只证明记账没丢，不证明模型变好）；
2. **improvement**：有没有哪一轮 `score ≥ baseline + min_gain`（这才是在进步）。

零晋升时还要回答「是步数不够，还是语料比例把能力冲掉了」。本工具给出两份可复现证据：

- **双雷互换**：`turn5`（direction=0）与 `golden_cross_vol`（`&&` 语法）在 baseline/各轮的
  通过-失败矩阵。49 轮审计里这两条从不同时通过（0/2）：如果一个总是拆掉另一个，
  说明是两处能力此消彼长，不是「整体分数差一点」。
- **语料覆盖**：失败样本的 prompt 是否真的进过当轮训练集。没进过 → 语料比例问题；
  每轮都进了却一直错 → 步数/学习率问题。

用法：
    python -m qwen_tuning.round_eval_report --run-dir <run_dir> [--rounds 3]
    python -m qwen_tuning.round_eval_report --run-dir <run_dir> --out reports/qwen_rounds_20261207.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "run_20261205_0848"

#: 发布门禁的两条样本（与 self_train_loop.GATE_ITEMS 同名；测试守一致性）
GATE_SAMPLES: tuple[str, ...] = ("turn5", "golden_cross_vol")


def score_of(report: dict[str, Any] | None) -> dict[str, float]:
    """综合分：结构通过率 40% + 内容质量 60%。与 SelfTrainLoop.score_of 同口径（测试对照）。"""
    if not report:
        return {"score": 0.0, "schema": 0.0, "quality": 0.0, "overall": 0.0}
    factor = (report.get("by_task") or {}).get("factor_expr") or {}
    schema = float(factor.get("schema_rate") or 0)
    quality = float((report.get("quality") or {}).get("quality_mean") or 0)
    overall = float(report.get("schema_rate") or 0)
    return {
        "score": round(0.4 * schema + 0.6 * quality, 4),
        "schema": round(schema, 4),
        "quality": round(quality, 4),
        "overall": round(overall, 4),
    }


def _output_name(item: dict[str, Any]) -> str:
    """从失败样本的原始输出里取 `name`；输出不是 JSON 时退回空串。"""
    raw = item.get("output")
    if not isinstance(raw, str) or not raw.strip():
        return ""
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return ""
    name = obj.get("name") if isinstance(obj, dict) else ""
    return str(name or "").strip()


def failing_samples(report: dict[str, Any] | None) -> list[dict[str, Any]]:
    """失败样本清单（`failures` 上限 20，16 条评测集不会被截断）。"""
    rows: list[dict[str, Any]] = []
    for item in (report or {}).get("failures") or []:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("expected") or "").strip()
        first_line = prompt.splitlines()[0][:60] if prompt else ""
        rows.append({
            "name": _output_name(item),
            "task": str(item.get("task") or ""),
            "type": str(item.get("type") or ""),
            "errors": [str(e) for e in (item.get("errors") or [])],
            "prompt": first_line,
        })
    return rows


def failing_names(report: dict[str, Any] | None) -> set[str]:
    return {r["name"] for r in failing_samples(report) if r["name"]}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def prompt_fed_rounds(run_dir: Path, prompt: str) -> list[int]:
    """该 prompt 在哪些轮的训练集里出现过（`train_round_*.jsonl` 的 user 消息）。

    只认 user 内容里包含 prompt 首行（归一化空白后）的行：老师采样的 prompt 与
    评测 prompt 可能一模一样，也可能只是同一想法换了模板，因此这个结果是「至少喂过」，
    不是「学到了」。语料覆盖为 0 时才有判别力。
    """
    needle = _norm(prompt)
    if not needle:
        return []
    hits: list[int] = []
    for path in sorted(run_dir.glob("train_round_*.jsonl")):
        m = re.search(r"round_(\d+)", path.name)
        if not m:
            continue
        found = False
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for msg in row.get("messages") or []:
                if msg.get("role") != "user":
                    continue
                if needle and needle in _norm(msg.get("content")):
                    found = True
                    break
            if found:
                break
        if found:
            hits.append(int(m.group(1)))
    return hits


def gate_matrix(baseline: dict[str, Any] | None,
                rounds: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    """turn5 / golden_cross_vol 的通过-失败矩阵与互换判定。"""
    columns: list[tuple[str, set[str]]] = [("baseline", failing_names(baseline))]
    columns += [(f"round_{no}", failing_names(rep)) for no, rep in rounds]
    rows: list[dict[str, Any]] = []
    for label, fails in columns:
        rows.append({
            "eval": label,
            "turn5_failed": GATE_SAMPLES[0] in fails,
            "golden_failed": GATE_SAMPLES[1] in fails,
            "both_pass": not any(s in fails for s in GATE_SAMPLES),
        })
    both_pass = sum(1 for r in rows if r["both_pass"])
    exactly_one = [r for r in rows if (r["turn5_failed"] != r["golden_failed"])]
    flipped = [
        r["eval"] for r in rows[1:]
        if (r["turn5_failed"], r["golden_failed"])
        != (rows[0]["turn5_failed"], rows[0]["golden_failed"])
    ]
    if both_pass:
        verdict = f"有两雷同时通过的评测（{both_pass} 个）——门禁可过，不再是 0/2"
    elif len(exactly_one) == len(rows):
        verdict = "每次只拆掉一个雷（0/2 互斥）：两处能力此消彼长，说明是两组样本在抢容量"
    else:
        verdict = "存在两雷同时失败的评测：整体能力回退，先查灾难性遗忘"
    return {
        "rows": rows,
        "both_pass": both_pass,
        "flipped": flipped,
        "verdict": verdict,
    }


def load_rounds_log(run_dir: Path) -> dict[int, dict[str, Any]]:
    log = run_dir / "rounds.jsonl"
    out: dict[int, dict[str, Any]] = {}
    if not log.exists():
        return out
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            out[int(rec.get("round") or 0)] = rec
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return out


def history_best(run_dir: Path) -> tuple[float, int]:
    """与 `_load_best_state` 同一口径：历史最大 best 及其轮号。"""
    best, best_round = -1.0, -1
    for no, rec in load_rounds_log(run_dir).items():
        try:
            score = float(rec.get("best"))
        except (TypeError, ValueError):
            continue
        if score > best or (score == best >= 0 and no > best_round):
            best, best_round = score, no
    return best, best_round


def _eval_files_after(run_dir: Path, baseline_path: Path) -> list[tuple[int, Path]]:
    """baseline 之后产出（mtime 更新）的 eval_round_*.json，按轮号升序。"""
    base_mtime = baseline_path.stat().st_mtime if baseline_path.exists() else 0.0
    rows: list[tuple[int, Path]] = []
    for path in run_dir.glob("eval_round_*.json"):
        m = re.search(r"round_(\d+)", path.name)
        if not m:
            continue
        if path.stat().st_mtime + 1e-6 < base_mtime:
            continue
        rows.append((int(m.group(1)), path))
    return sorted(rows)


def judge(run_dir: Path, baseline_path: Path, max_rounds: int = 3,
          min_gain: float = 0.02) -> dict[str, Any]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    pairs = _eval_files_after(run_dir, baseline_path)[:max_rounds]
    rounds: list[tuple[int, dict[str, Any]]] = [
        (no, json.loads(path.read_text(encoding="utf-8"))) for no, path in pairs
    ]
    base = score_of(baseline)
    log = load_rounds_log(run_dir)
    hist_best, hist_round = history_best(run_dir)

    rows: list[dict[str, Any]] = []
    for no, rep in rounds:
        s = score_of(rep)
        rec = log.get(no) or {}
        rows.append({
            "round": no,
            "score": s["score"],
            "schema": s["schema"],
            "quality": s["quality"],
            "delta": round(s["score"] - base["score"], 4),
            "promoted": bool(rec.get("promoted")),
            "best": rec.get("best"),
            "failing": failing_samples(rep),
        })

    target = round(base["score"] + min_gain, 4)
    best_row = max(rows, key=lambda r: r["score"]) if rows else None
    improvement_pass = bool(best_row and best_row["score"] >= target)
    bookkeeping_pass = hist_best >= 0
    matrix = gate_matrix(baseline, rounds)

    corpus: list[dict[str, Any]] = []
    for r in rows:
        for f in r["failing"]:
            fed = prompt_fed_rounds(run_dir, f["prompt"])
            corpus.append({
                "round": r["round"],
                "name": f["name"],
                "prompt": f["prompt"],
                "fed_rounds": fed,
                "fed_this_round": r["round"] in fed,
            })

    return {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "baseline": {
            "path": str(baseline_path),
            "prompt_sha": baseline.get("prompt_sha"),
            "seen_n": (baseline.get("seen") or {}).get("n"),
            **base,
            "failing": failing_samples(baseline),
        },
        "rounds": rows,
        "bookkeeping": {
            "passed": bookkeeping_pass,
            "history_best": hist_best,
            "history_best_round": hist_round,
            "line": ("best 从历史恢复 = {:.4f}（第 {} 轮）——只证明记账，不证明模型变好"
                     .format(hist_best, hist_round) if bookkeeping_pass
                     else "best 历史最大仍为 -1.0——记账未恢复，先查 rounds.jsonl"),
        },
        "improvement": {
            "passed": improvement_pass,
            "target": target,
            "best_round": best_row["round"] if best_row else None,
            "best_score": best_row["score"] if best_row else None,
            "best_delta": best_row["delta"] if best_row else None,
            "line": ("最高 score={:.4f}（第 {} 轮）≥ baseline+{:.2f}={:.4f} → 有晋升，improvement 成立"
                     .format(best_row["score"], best_row["round"], min_gain, target)
                     if improvement_pass else
                     "最高 score={:.4f} < baseline+{:.2f}={:.4f} → {} 轮 0 晋升"
                     .format(best_row["score"] if best_row else 0.0, min_gain, target, len(rows))),
        },
        "gate": matrix,
        "corpus": corpus,
    }


def render_markdown(result: dict[str, Any]) -> str:
    b = result["baseline"]
    lines = [
        "# 窗口测判账：baseline 与 {} 轮".format(len(result["rounds"])),
        "",
        "run_dir: `{}`".format(result["run_dir"]),
        "baseline: score={score:.4f}（schema {schema:.4f} / quality {quality:.4f}），"
        "prompt_sha `{sha}`，seen n={seen}".format(
            sha=b.get("prompt_sha"), seen=b.get("seen_n"), **b),
        "",
        "**bookkeeping**：{}".format(result["bookkeeping"]["line"]),
        "",
        "**improvement**：{}".format(result["improvement"]["line"]),
        "",
        "## 逐轮",
        "",
        "| 轮 | score | schema | quality | Δ baseline | promoted | best | 失败样本 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rounds"]:
        names = "、".join(f["name"] or f["type"] for f in r["failing"]) or "—"
        lines.append("| {round} | {score:.4f} | {schema:.4f} | {quality:.4f} | {delta:+.4f} | "
                     "{p} | {best} | {names} |".format(
                         p="是" if r["promoted"] else "否", names=names, **r))
    if not result["rounds"]:
        lines.append("| — | — | — | — | — | — | — | 窗口内没有新的 eval_round_*.json |")

    lines += ["", "## 双雷（turn5 / golden_cross_vol）", ""]
    lines += ["| 评测 | turn5 | golden_cross_vol |", "|---|---|---|"]
    for row in result["gate"]["rows"]:
        lines.append("| {eval} | {a} | {b} |".format(
            a="挂" if row["turn5_failed"] else "过",
            b="挂" if row["golden_failed"] else "过", **{"eval": row["eval"]}))
    lines += ["", result["gate"]["verdict"]]
    if result["gate"]["flipped"]:
        lines.append("相对 baseline 互换的评测：" + "、".join(result["gate"]["flipped"]))

    lines += ["", "## 失败样本是否进过训练（语料比例 vs 步数不足）", ""]
    if result["corpus"]:
        lines += ["| 轮 | 样本 | 该轮训练集是否含此 prompt | 含此 prompt 的轮 |", "|---|---|---|---|"]
        for c in result["corpus"]:
            lines.append("| {round} | {name} | {fed} | {rounds} |".format(
                fed="是" if c["fed_this_round"] else "**否**",
                rounds=("、".join(str(x) for x in c["fed_rounds"]) or "从未"),
                **{"round": c["round"], "name": c["name"] or "—"}))
        unfed = [c for c in result["corpus"] if not c["fed_rounds"]]
        if unfed:
            lines.append("")
            lines.append("有 {} 条失败样本**从未进过训练集**：优先判语料比例，不是步数不足。".format(len(unfed)))
        else:
            lines.append("")
            lines.append("失败样本都进过训练集：分数不动更可能是步数/学习率不足，而不是语料比例。")
    else:
        lines.append("没有失败样本（或无新轮）。")

    lines += ["", "> 判据两行口径见 `qwen_tuning/round_eval_report.py`；"
                  "本文件由 `python -m qwen_tuning.round_eval_report` 生成，不含主观判断。" ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="窗口测判账（只读 eval，不加载模型）")
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    ap.add_argument("--baseline", default=None, help="默认 run_dir/eval_baseline_20261207.json，其次 eval_baseline.json")
    ap.add_argument("--rounds", type=int, default=3, help="取 baseline 之后最近的 N 轮")
    ap.add_argument("--min-gain", type=float, default=0.02)
    ap.add_argument("--out", default=None, help="Markdown 输出路径")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    baseline = Path(args.baseline) if args.baseline else None
    if baseline is None:
        for name in ("eval_baseline_20261207.json", "eval_baseline.json"):
            if (run_dir / name).exists():
                baseline = run_dir / name
                break
    if baseline is None or not baseline.exists():
        print(f"[ERR] baseline 不存在：{run_dir}/eval_baseline*.json", file=sys.stderr)
        return 2

    result = judge(run_dir, baseline, max_rounds=args.rounds, min_gain=args.min_gain)
    md = render_markdown(result)
    print(md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    return 0 if result["rounds"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
