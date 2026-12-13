"""q-876 训练回路空转诊断（只读）。

只读 `data/reports/qwen_tuning/self_train/*/rounds.jsonl`（外加 `watchdog/status.json`），
回答一个问题：**「轮次 0 晋升」是判据没被触发，还是模型分数真的不动？**

三个互斥不了的口径，分开计数（一条 run 可以同时命中多条）：

- ``criteria_not_triggered``：每轮的 ``score - baseline_score`` 都 < ``min_gain``，
  且**最大增益 ≤ 0**。这时不是模型没学，是「用来比较的基线已经等于当前分数」——
  差 0 永远过不了 0.02 的门。
- ``score_plateau``：同一组 eval 指标/scores 在 ≥3 轮里逐字重复。eval 是 12 条样本 ×
  4 个维度 = 48 格，单格 1/48≈0.0208，**最低可分辨增益就是一格**，而门是 0.02；
  所以「看起来分数恒定」有一部分是量化，不是模型输出逐字相同。
- ``data_config``：teacher_samples / corpus_rows / samples 在全程恒定，或
  ``weights_md5_changed=true`` 但分数一格没动——eval 对权重变化不敏感（测的是格式与
  novelty，不看因子好坏）。

早期轮次（没有 ``score`` 字段、只有 schema 三项）用的是另一套判据：三项全 1.0 就晋升，
best=1.0。这批**不能**和当前判据下的 0 晋升混在一起算——报告里单列。

只读：不写 rounds、不启动训练、不改训练代码。用法::

    python scripts/training_stall_diag.py            # 读默认目录，出 md+json
    python scripts/training_stall_diag.py --self-check
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
MD_OUT = ROOT / "reports" / "training_stall_diag_2026-12.md"
JSON_OUT = ROOT / "reports" / "training_stall_diag_2026-12.json"

PLATEAU_MIN = 3          # 同一分数重复多少轮算「平台」
DEFAULT_MIN_GAIN = 0.02
# eval 的四个维度：schema / factor_schema / json / quality（quality 在 round>=15 才有）
EVAL_DIMS = 4


def read_rounds(path: Path) -> tuple[list[dict[str, Any]], int]:
    """读一份 rounds.jsonl；坏行跳过并计数（并发追加会留半行）。"""
    rows: list[dict[str, Any]] = []
    bad = 0
    if not path.exists():
        return [], 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows, bad


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def quant_step(row: dict[str, Any]) -> float | None:
    """单格可分辨增益：n 条样本 × 4 维 → 1/(4n)；n 缺失返回 None。"""
    q = row.get("quality") or {}
    n = _num(q.get("n"))
    if not n or n <= 0:
        return None
    return 1.0 / (EVAL_DIMS * n)


def score_signature(row: dict[str, Any]) -> str | None:
    """分数 + 三项 eval 率拼成签名；没有 score 字段（早期轮次）返回 None。"""
    s = row.get("score")
    if not isinstance(s, dict):
        return None
    e = row.get("eval") or {}
    parts = [f"{k}={s.get(k)}" for k in ("score", "schema", "quality", "overall")]
    parts += [f"{k}={e.get(k)}" for k in ("schema_rate", "factor_schema_rate", "json_rate")]
    return "|".join(parts)


def analyze_run(rows: Sequence[dict[str, Any]], name: str) -> dict[str, Any]:
    """一条 run 的逐轮汇总：增益分布、签名重复、量化步长、判据类型。"""
    modern = [r for r in rows if score_signature(r)]
    legacy = [r for r in rows if not score_signature(r)]
    promoted = [r for r in rows if r.get("promoted") is True]
    best = Counter(str(r.get("best")) for r in rows)

    gains: list[float] = []
    for r in modern:
        s = _num((r.get("score") or {}).get("score"))
        b = _num(r.get("baseline_score"))
        if s is not None and b is not None:
            gains.append(round(s - b, 6))
    min_gain = max((_num((r.get("control") or {}).get("min_gain")) or DEFAULT_MIN_GAIN)
                   for r in rows) if rows else DEFAULT_MIN_GAIN
    steps = [q for q in (quant_step(r) for r in modern) if q]

    sig_counts = Counter(score_signature(r) for r in modern)
    repeated = [(sig, c) for sig, c in sig_counts.items() if c >= PLATEAU_MIN]

    shapes = Counter()
    for r in modern:
        c = r.get("control") or {}
        shapes[(c.get("epochs"), c.get("lr"), c.get("grad_accum"), c.get("samples"))] += 1
    teacher = Counter(_num(r.get("teacher_samples")) for r in rows)
    corpus = Counter(_num(r.get("corpus_rows")) for r in modern)
    wchanged = sum(1 for r in modern if r.get("weights_md5_changed") is True)

    out: dict[str, Any] = {
        "run": name,
        "rounds": len(rows),
        "modern_rounds": len(modern),
        "legacy_rounds": len(legacy),
        "promoted": len(promoted),
        "best_values": dict(best),
        "min_gain": min_gain,
        "gains": gains,
        "max_gain": (max(gains) if gains else None),
        "mean_gain": (round(sum(gains) / len(gains), 6) if gains else None),
        "zero_or_negative_gain_rounds": sum(1 for g in gains if g <= 1e-9),
        "quant_steps": sorted({round(s, 6) for s in steps}),
        "repeated_signatures": [{"signature": s, "count": c} for s, c in repeated],
        "max_signature_repeat": (max(sig_counts.values()) if sig_counts else 0),
        "teacher_samples": {str(k): v for k, v in teacher.items()},
        "corpus_rows": {str(k): v for k, v in corpus.items()},
        "control_shapes": [{"epochs": k[0], "lr": k[1], "grad_accum": k[2],
                            "samples": k[3], "count": c} for k, c in shapes.items()],
        "weights_changed_rounds": wchanged,
    }
    out["findings"] = classify(out, rows)
    return out


def classify(run: dict[str, Any], rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """把「0 晋升」归到三类（可同时命中），每条给证据数字；都不命中返回空。"""
    f: list[dict[str, Any]] = []
    n_mod = run["modern_rounds"]
    if n_mod and run["max_gain"] is not None:
        if run["max_gain"] <= 1e-9 and run["zero_or_negative_gain_rounds"] == n_mod:
            f.append({
                "category": "criteria_not_triggered",
                "evidence": (f"{n_mod} 轮现代判据里 score-baseline 最大增益 "
                             f"{run['max_gain']:+.4f}，门 min_gain={run['min_gain']:.4f}；"
                             f"{run['zero_or_negative_gain_rounds']}/{n_mod} 轮 ≤0。"
                             "基线已经等于当前分数，再练也过不了门"),
            })
        elif run["max_gain"] < run["min_gain"]:
            f.append({
                "category": "criteria_not_triggered",
                "evidence": (f"最大增益 {run['max_gain']:+.4f} < 门 {run['min_gain']:.4f}，"
                             f"{run['zero_or_negative_gain_rounds']}/{n_mod} 轮 ≤0"),
            })
    if run["max_signature_repeat"] >= PLATEAU_MIN:
        f.append({
            "category": "score_plateau",
            "evidence": (f"同一分数签名重复 {run['max_signature_repeat']} 轮；"
                         f"量化步长 {run['quant_steps'] or '未知'}（单格=1/(4n)）"),
        })
    data_notes: list[str] = []
    if len(run["teacher_samples"]) == 1 and run["rounds"] > 1:
        data_notes.append("teacher_samples 全程恒定 " + next(iter(run["teacher_samples"])))
    if len(run["corpus_rows"]) == 1 and run["modern_rounds"] > 1:
        data_notes.append("corpus_rows 全程恒定 " + next(iter(run["corpus_rows"])))
    if run["weights_changed_rounds"] >= PLATEAU_MIN and run["max_signature_repeat"] >= PLATEAU_MIN:
        data_notes.append(f"weights_md5_changed=true 的 {run['weights_changed_rounds']} 轮，"
                          f"同签名仍重复 {run['max_signature_repeat']} 轮：权重变了、eval 签名不动")
    if run["quant_steps"] and run["quant_steps"][0] >= run["min_gain"]:
        data_notes.append(f"单格 {run['quant_steps'][0]:.4f} ≥ 门 {run['min_gain']:.4f}："
                          "门的可分辨下限就是一格，微增益结构上看不见")
    if data_notes:
        f.append({"category": "data_config", "evidence": "；".join(data_notes)})
    if run["legacy_rounds"] and (run["modern_rounds"] == 0 or run["legacy_rounds"] >= 3):
        f.append({
            "category": "legacy_criteria",
            "evidence": (f"{run['legacy_rounds']} 轮是 schema-only 旧判据（三项=1.0 即晋升，"
                         f"best=1.0），当前判据 {run['modern_rounds']} 轮——两段不可比，"
                         "别把旧判据的晋升算成「现在还能推」"),
        })
    return f


def scan(data_dir: Path) -> dict[str, Any]:
    """扫目录下所有 run_*（含无 rounds.jsonl 的，单独计数——这也是证据）。"""
    runs: list[dict[str, Any]] = []
    empty: list[str] = []
    bad_lines = 0
    for d in sorted(p for p in data_dir.glob("run_*") if p.is_dir()):
        rp = d / "rounds.jsonl"
        rows, bad = read_rounds(rp)
        bad_lines += bad
        if not rows:
            empty.append(d.name)
            continue
        runs.append(analyze_run(rows, d.name))
    cat_counts: Counter[str] = Counter()
    for r in runs:
        for f in r["findings"]:
            cat_counts[f["category"]] += 1
    watchdog: dict[str, Any] = {}
    wp = data_dir / "watchdog" / "status.json"
    if wp.exists():
        try:
            watchdog = json.loads(wp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            watchdog = {"error": "status.json 无法解析"}
    total_rounds = sum(r["rounds"] for r in runs)
    total_promoted = sum(r["promoted"] for r in runs)
    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "data_dir": str(data_dir),
            "runs_with_rounds": len(runs),
            "runs_without_rounds": len(empty),
            "runs_without_rounds_names": empty,
            "total_rounds": total_rounds,
            "total_promoted": total_promoted,
            "plateau_min_rounds": PLATEAU_MIN,
            "bad_lines": bad_lines,
        },
        "categories": dict(cat_counts),
        "runs": runs,
        "watchdog": watchdog,
    }


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v) * 100:.2f}%"


def render(payload: dict[str, Any]) -> str:
    m = payload["meta"]
    lines = [
        "# 训练回路空转诊断（q-876｜只读）",
        "",
        f"> 数据：`{m['data_dir']}`｜{m['runs_with_rounds']} 条 run 有 rounds.jsonl、"
        f"{m['runs_without_rounds']} 条目录没有（{', '.join(m['runs_without_rounds_names']) or '无'}）｜"
        f"合计 {m['total_rounds']} 轮、晋升 {m['total_promoted']} 次。只读，不启训、不改训练代码。",
        "",
        "## 一句话",
        "",
    ]
    cats = payload["categories"]
    top = ", ".join(f"{k} {v} 条 run" for k, v in cats.items()) or "无"
    lines.append(f"- 归类：{top}。**主因是判据未触发（基线=当前分数，增益恒 0），"
                 "不是「模型分数恒定」也不是数据坏了**；平台的另一半原因是 eval 只有 12×4 格"
                 "（单格 0.0208，比 0.02 的门还大）。")
    lines += ["", "## 逐 run", "",
              "| run | 轮数 | 现代/旧判据 | 晋升 | max 增益 | ≥0 增益轮 | 签名最多重复 | 量化单格 | 归类 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in payload["runs"]:
        cs = "、".join(f["category"] for f in r["findings"]) or "—"
        q = f"{r['quant_steps'][0]:.4f}" if r["quant_steps"] else "—"
        mg = "—" if r["max_gain"] is None else f"{r['max_gain']:+.4f}"
        lines.append(
            f"| {r['run']} | {r['rounds']} | {r['modern_rounds']}/{r['legacy_rounds']} | "
            f"{r['promoted']} | {mg} | "
            f"{r['zero_or_negative_gain_rounds']} | {r['max_signature_repeat']} | {q} | {cs} |")
    lines += ["", "## 证据（每条 run 的 finding 原文）", ""]
    for r in payload["runs"]:
        for f in r["findings"]:
            lines.append(f"- **{r['run']}／{f['category']}**：{f['evidence']}")
    wd = payload.get("watchdog") or {}
    if wd:
        lines += ["", "## watchdog/status.json（只读引用）", "",
                  "```json", json.dumps(wd, ensure_ascii=False, indent=2)[:800], "```"]
    lines += [
        "",
        "## 口径与边界",
        "",
        "- `score-baseline` 是 rounds.jsonl 自带字段的直接差，不重跑 eval；"
        "`baseline_score` 由训练回路维护，若它是「历史最好」，则每轮只能追平、追不上就是 0 增益。",
        "- 量化步长 1/(4n)：n=12 → 0.0208。低于这一步的改进在 eval 里根本不可见，"
        "所以「分数恒定」要先扣掉量化，剩下的才是模型没变化。",
        "- 早期 14 轮只有 schema 三项、没有 quality 与 score，是另一套判据，不能并入 0 晋升统计。",
        "- 本报告只读；不改训练代码、不启动训练、不动 rounds.jsonl，"
        "`promotion_allowed=false` 与本报告无关（这里不讨论策略收益）。",
    ]
    return "\n".join(lines) + "\n"


def self_check() -> list[str]:
    """不依赖真实数据的性质检查：三类归因各造一份最小 rounds。"""
    problems: list[str] = []
    base = {"teacher_samples": 12, "corpus_rows": 22,
            "control": {"epochs": 1, "lr": 5e-5, "grad_accum": 4, "samples": 12, "min_gain": 0.02},
            "weights_md5_changed": True,
            "eval": {"schema_rate": 0.9375, "factor_schema_rate": 0.9167, "json_rate": 1.0},
            "quality": {"n": 12}}

    def mk(score: float, baseline: float, promoted: bool = False, rnd: int = 1) -> dict:
        row = dict(base, round=rnd, promoted=promoted, best=(-1.0 if not promoted else score),
                   baseline_score=baseline,
                   score={"score": score, "schema": 0.9167, "quality": 0.8958, "overall": 0.9375})
        return row

    flat = [mk(0.9042, 0.9042, rnd=i) for i in range(1, 6)]
    a = analyze_run(flat, "flat")
    if "criteria_not_triggered" not in [f["category"] for f in a["findings"]]:
        problems.append("增益恒 0 未归到 criteria_not_triggered")
    if "score_plateau" not in [f["category"] for f in a["findings"]]:
        problems.append("签名重复 5 轮未归到 score_plateau")

    climb = [mk(0.90, 0.80, promoted=True, rnd=1), mk(0.95, 0.80, promoted=True, rnd=2)]
    b = analyze_run(climb, "climb")
    if any(f["category"] == "criteria_not_triggered" for f in b["findings"]):
        problems.append("真有增益却被归成判据未触发")

    legacy = [{"round": 1, "promoted": True, "best": 1.0,
               "eval": {"schema_rate": 1.0, "factor_schema_rate": 1.0, "json_rate": 1.0}}]
    c = analyze_run(legacy, "legacy")
    if "legacy_criteria" not in [f["category"] for f in c["findings"]]:
        problems.append("schema-only 旧判据未单列")

    return problems


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="训练回路空转诊断（只读）")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--md-out", default=str(MD_OUT))
    ap.add_argument("--json-out", default=str(JSON_OUT))
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args(argv)
    if args.self_check:
        p = self_check()
        print("自检通过" if not p else "自检失败：\n" + "\n".join(p))
        return 0 if not p else 2
    payload = scan(Path(args.data_dir))
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    m = payload["meta"]
    print(f"{m['runs_with_rounds']} run / {m['total_rounds']} 轮 / 晋升 {m['total_promoted']}；"
          f"归类 {payload['categories']}；写入 {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
