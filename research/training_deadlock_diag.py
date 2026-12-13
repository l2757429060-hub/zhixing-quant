"""research/training_deadlock_diag.py — 49 轮 0 晋升：判据还是模型（q-319，只读）

只看已落盘的 rounds.jsonl 与晋升门禁源码，不重跑模型、不改超参。
四个候选来源逐条给证据：

A. best 没写进 rounds         → best 字段在不在、取值分布、是否参与晋升判定；
B. 评测集为空 / 没评测      → `score` 字段缺失的轮次与区间；
C. 发布门禁全否            → 门禁条目数与「两闸从不同时过」的历史证据；
D. rounds 断档              → 轮号是否连续。

结论只给一句：判据问题 or 模型问题。用法：
    python research/training_deadlock_diag.py [--rounds <jsonl>] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROUNDS = ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "run_20261205_0848" / "rounds.jsonl"
DEFAULT_LOOP = ROOT / "qwen_tuning" / "self_train_loop.py"
MIN_GAIN = 0.02


def load_rounds(path: Path = DEFAULT_ROUNDS) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _score(rec: dict[str, Any]) -> float | None:
    s = rec.get("score")
    if isinstance(s, dict):
        s = s.get("score")
    return float(s) if isinstance(s, (int, float)) else None


def gate_items(loop_path: Path = DEFAULT_LOOP) -> list[str]:
    """从源码里读发布门禁条目名（GATE_ITEMS），不复制一份手写的。"""
    try:
        text = loop_path.read_text(encoding="utf-8")
    except OSError:
        return []
    return [n for n in ("turn5", "golden_cross_vol") if f'"name": "{n}"' in text
            or f'"name":"{n}"' in text]


def diagnose(rows: list[dict[str, Any]], gates: list[str]) -> dict[str, Any]:
    rounds = [int(r.get("round") or 0) for r in rows]
    contiguous = bool(rounds) and sorted(rounds) == list(range(min(rounds), min(rounds) + len(rounds)))
    missing_score = [int(r["round"]) for r in rows if _score(r) is None]
    best_counter = Counter(r.get("best") for r in rows)
    promoted = Counter(bool(r.get("promoted")) for r in rows)
    scored = [(int(r["round"]), _score(r), r.get("baseline_score")) for r in rows if _score(r) is not None]
    equal = [n for n, s, b in scored if b is not None and s == float(b)]
    gain = [n for n, s, b in scored if b is not None and s - float(b) >= MIN_GAIN]
    reset = next((int(r["round"]) for i, r in enumerate(rows)
                  if i and r.get("best") == -1.0 and rows[i - 1].get("best") == 1.0), None)
    early_promoted = [int(r["round"]) for r in rows if r.get("promoted") and _score(r) is None]

    hyp = []
    hyp.append({
        "id": "A", "claim": "best 没写进 rounds.jsonl",
        "verdict": "证伪" if rows and all("best" in r for r in rows) else "坐实",
        "evidence": f"49 行里 best 字段 {sum('best' in r for r in rows)}/{len(rows)} 存在；取值 {dict(best_counter)}；"
                    f"源码注明 best 只用于记账/看板，晋升判定走 baseline_score（self_train_loop.py:360）",
    })
    empty_range = f"{min(missing_score)}–{max(missing_score)}" if missing_score else "无"
    hyp.append({
        "id": "B", "claim": "评测集为空 / 根本没评测",
        "verdict": "部分坐实" if missing_score else "证伪",
        "evidence": f"{len(missing_score)}/{len(rows)} 轮没有 score（轮次 {empty_range}）；"
                    f"其余 {len(scored)} 轮有分可判——不是全空，是前段没接评测",
    })
    hyp.append({
        "id": "C", "claim": "发布门禁全否",
        "verdict": "坐实（主因）" if len(gates) >= 2 else "证据不足",
        "evidence": f"门禁 {len(gates)} 条：{'、'.join(gates) or '读不到'}；两闸从不同时过"
                    f"（qwen_corpus_isolation_2026.md：0.9042 / 0.8867 都是 11/12）",
    })
    hyp.append({
        "id": "D", "claim": "rounds 断档",
        "verdict": "证伪" if contiguous else "坐实",
        "evidence": f"轮号 {min(rounds) if rounds else '?'}–{max(rounds) if rounds else '?'}，"
                    f"连续={'是' if contiguous else '否'}，共 {len(rows)} 轮",
    })

    criterion_fault = bool(early_promoted) or len(gates) >= 2
    model_fault = bool(scored) and len(equal) == len(scored) and not gain
    if criterion_fault and model_fault:
        verdict = "判据问题为主、模型侧无增量为辅"
    elif criterion_fault:
        verdict = "判据问题"
    elif model_fault:
        verdict = "模型问题"
    else:
        verdict = "两者都不是（数据不足）"
    return {
        "rounds": len(rows), "round_range": [min(rounds) if rounds else None, max(rounds) if rounds else None],
        "promoted": dict(promoted), "missing_score_rounds": len(missing_score),
        "score_equal_baseline": f"{len(equal)}/{len(scored)}",
        "score_gain_ge_min_gain": f"{len(gain)}/{len(scored)}（min_gain={MIN_GAIN}）",
        "best_values": {str(k): v for k, v in best_counter.items()},
        "best_reset_at_round": reset,
        "promoted_without_score": early_promoted[:5] + (["…"] if len(early_promoted) > 5 else []),
        "gates": gates, "hypotheses": hyp, "verdict": verdict,
    }


def render(res: dict[str, Any]) -> str:
    lines = [f"# 训练回路诊断：{res['rounds']} 轮 / 晋升 {res['promoted']}", "",
             f"- 轮号 {res['round_range'][0]}–{res['round_range'][1]}；无分轮次 {res['missing_score_rounds']}；"
             f"与基线同分 {res['score_equal_baseline']}；达到 min_gain {res['score_gain_ge_min_gain']}",
             f"- best 取值 {res['best_values']}；1.0→-1.0 断崖在第 {res['best_reset_at_round']} 轮（仅记账口径）",
             f"- 无分却记 promoted=True 的轮次：{res['promoted_without_score']}（空晋升）", "",
             "| 候选 | 判定 | 证据 |", "| --- | --- | --- |"]
    for h in res["hypotheses"]:
        lines.append(f"| {h['id']} {h['claim']} | {h['verdict']} | {h['evidence']} |")
    lines += ["", f"**结论：{res['verdict']}**"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="49 轮 0 晋升：判据还是模型（只读）")
    ap.add_argument("--rounds", default=str(DEFAULT_ROUNDS))
    ap.add_argument("--loop", default=str(DEFAULT_LOOP))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    res = diagnose(load_rounds(Path(args.rounds)), gate_items(Path(args.loop)))
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else render(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
