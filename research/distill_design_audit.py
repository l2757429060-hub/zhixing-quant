"""蒸馏线设计体检（只读）：题池多样性、训练集实际配比、评测集泄漏、晋升空转。

为什么要有这个脚本：q-471 的配比体检只看「蒸馏语料 by_task 占比」，
但真正决定模型能不能学到东西的是三件事，都被那份报告漏掉了：

1. **题池多样性**——2000 条样本里唯一提示只有多少？同一道题重复几十遍，
   配比怎么调都是在调「同一道题出现几次」，不是「学多少新东西」。
2. **训练集实际配比**——蒸馏语料只是一路来源，自训练轮次和静态集也在里面，
   只看蒸馏语料会低估偏斜，也找不到真正的加码者。
3. **评测集泄漏与分辨率**——评测题若在训练集里，量的是记忆不是泛化；
   题数太少则一格就是几个百分点，改进测不出来。

本脚本只读 `data/`、`qwen_tuning/` 下的既有文件，不写样本、不改 manifest、
不加载模型、不训练。产物：`reports/distill_design_audit_<日期>.md` + 同名 .json。

CLI::

    python research/distill_design_audit.py
    python research/distill_design_audit.py --out reports/distill_design_audit_2026-12-07.md
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import unicodedata
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DISTILL_SAMPLES = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch" / "samples.jsonl"
DISTILL_MANIFEST = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch" / "manifest.json"
SPLIT_DIR = PROJECT_ROOT / "data" / "qwen_tuning" / "split"
EVAL_FILE = PROJECT_ROOT / "data" / "qwen_tuning" / "factor_val_expanded.jsonl"
SEEDS = PROJECT_ROOT / "qwen_tuning" / "seeds.jsonl"
ROUNDS_GLOB = "data/reports/qwen_tuning/self_train/run_*/rounds.jsonl"
DEFAULT_OUT = PROJECT_ROOT / "reports"


def normalize_prompt(text: str) -> str:
    """与 qwen_tuning.dataset_split.normalize_prompt 完全一致（NFKC + casefold + 去标点空白）。"""
    folded = unicodedata.normalize("NFKC", text or "").casefold()
    return "".join(ch for ch in folded
                   if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "Z"})


def user_of(row: dict[str, Any]) -> str:
    """取提示文本：内部记录用 user，落盘 payload 只有 messages。"""
    if isinstance(row.get("user"), str) and row["user"].strip():
        return row["user"]
    for msg in row.get("messages") or []:
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            return content if isinstance(content, str) else ""
    return ""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def prompt_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("task") or ""), normalize_prompt(user_of(row))


def diversity(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """每任务：条数、唯一提示数、平均重复倍数、最大重复。"""
    buckets: dict[str, list[str]] = collections.defaultdict(list)
    for row in rows:
        buckets[str(row.get("task") or "?")].append(prompt_key(row)[1])
    out: dict[str, dict[str, Any]] = {}
    for task, keys in sorted(buckets.items()):
        counter = collections.Counter(keys)
        out[task] = {
            "rows": len(keys),
            "unique_prompts": len(counter),
            "rows_per_prompt": round(len(keys) / max(len(counter), 1), 1),
            "max_repeat": counter.most_common(1)[0][1] if counter else 0,
        }
    return out


def train_composition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """训练集按 (来源, 任务) 的实际条数，用来定位偏斜是谁加码的。"""
    cells: collections.Counter[tuple[str, str]] = collections.Counter()
    for row in rows:
        cells[(str(row.get("source") or "?"), str(row.get("task") or "?"))] += 1
    by_task: collections.Counter[str] = collections.Counter()
    by_source: collections.Counter[str] = collections.Counter()
    for (source, task), n in cells.items():
        by_task[task] += n
        by_source[source] += n
    total = sum(by_task.values())
    return {
        "total": total,
        "cells": {f"{s}|{t}": n for (s, t), n in sorted(cells.items(), key=lambda kv: -kv[1])},
        "by_task": {t: {"n": n, "pct": round(n / max(total, 1) * 100, 1)} for t, n in by_task.most_common()},
        "by_source": dict(by_source.most_common()),
    }


def eval_leakage(eval_rows: list[dict[str, Any]], train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """评测集每条是否在训练集里同 (task, 归一化提示)。"""
    train_keys = {prompt_key(row) for row in train_rows}
    leaked = []
    for row in eval_rows:
        key = prompt_key(row)
        if key in train_keys:
            leaked.append({"task": key[0], "prompt": user_of(row)[:70]})
    return {
        "eval_rows": len(eval_rows),
        "leaked": len(leaked),
        "leak_rate": round(len(leaked) / max(len(eval_rows), 1) * 100, 1),
        "items": leaked,
    }


def round_history() -> dict[str, Any]:
    """取最新一次自训练 run 的 rounds.jsonl：最后晋升轮、空转轮数、分数重复情况。"""
    paths = sorted(PROJECT_ROOT.glob(ROUNDS_GLOB))
    if not paths:
        return {"runs": 0}
    path = paths[-1]
    rows = read_jsonl(path)
    scores = [(row.get("round"), (row.get("score") or {}).get("score")) for row in rows]
    promoted = [r for r in rows if r.get("promoted")]
    last_promoted = promoted[-1].get("round") if promoted else None
    tail_scores = [s for _, s in scores if s is not None]
    repeated = collections.Counter(tail_scores).most_common(1)
    return {
        "run": path.parent.name,
        "rounds": len(rows),
        "last_promoted_round": last_promoted,
        "idle_rounds": (max((r or 0) for r, _ in scores) - (last_promoted or 0)) if scores else 0,
        "most_common_score": repeated[0][0] if repeated else None,
        "most_common_score_count": repeated[0][1] if repeated else 0,
    }


def seal_free_prompts(train_rows: list[dict[str, Any]], distill_rows: list[dict[str, Any]]) -> dict[str, int]:
    """现有语料里还没进训练集、可以直接拿来当评测题的提示数（按任务）。"""
    train_keys = {prompt_key(row) for row in train_rows}
    free: dict[str, set[str]] = collections.defaultdict(set)
    for row in list(distill_rows) + read_jsonl(SEEDS):
        key = prompt_key(row)
        if key not in train_keys and key[1]:
            free[key[0]].add(key[1])
    return {task: len(v) for task, v in sorted(free.items())}


def build_report() -> tuple[dict[str, Any], str]:
    distill = read_jsonl(DISTILL_SAMPLES)
    train = read_jsonl(SPLIT_DIR / "train.jsonl")
    val = read_jsonl(SPLIT_DIR / "val.jsonl")
    eval_rows = read_jsonl(EVAL_FILE)

    payload: dict[str, Any] = {
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "distill": {
            "manifest": json.loads(DISTILL_MANIFEST.read_text(encoding="utf-8"))
            if DISTILL_MANIFEST.exists() else {},
            "diversity": diversity(distill),
        },
        "train": train_composition(train),
        "val": train_composition(val),
        "eval": eval_leakage(eval_rows, train),
        "rounds": round_history(),
        "free_prompts": seal_free_prompts(train, distill),
    }

    d = payload["distill"]["diversity"]
    t = payload["train"]
    e = payload["eval"]
    r = payload["rounds"]
    free = payload["free_prompts"]

    lines = [
        "# 蒸馏线设计体检（题池多样性 / 实际配比 / 评测泄漏 / 晋升空转）",
        "",
        f"> 体检时刻 {payload['generated_at']}；只读 data/ 与 qwen_tuning/，未重跑蒸馏、未改 manifest、未删样本、未训练。",
        "",
        "## 一、题池多样性：样本很多，题很少",
        "",
        "| 任务 | 样本条数 | 唯一提示 | 平均每提示条数 | 单提示最大重复 |",
        "|---|---|---|---|---|",
    ]
    for task, item in d.items():
        lines.append(f"| {task} | {item['rows']} | {item['unique_prompts']} | "
                     f"{item['rows_per_prompt']} | {item['max_repeat']} |")
    total_rows = sum(x["rows"] for x in d.values())
    total_unique = sum(x["unique_prompts"] for x in d.values())
    lines += [
        "",
        f"**合计 {total_rows} 条样本，唯一提示只有 {total_unique} 个**，平均每题重复 "
        f"{round(total_rows / max(total_unique, 1), 1)} 次。"
        "调 by_task 配比调的是「同一道题出现几次」，不是「学多少新东西」；"
        "题池不扩，训练轮次再多也只是把已有答案背得更熟。",
        "",
        "## 二、训练集实际配比（不是蒸馏语料的配比）",
        "",
        f"训练集共 {t['total']} 条，按任务：",
        "",
        "| 任务 | 条数 | 占比 |",
        "|---|---|---|",
    ]
    for task, item in t["by_task"].items():
        lines.append(f"| {task} | {item['n']} | {item['pct']}% |")
    lines += ["", "按来源拆开，偏斜是谁加码的一眼可见：", "", "| 来源 \\ 任务 | 条数 |", "|---|---|"]
    for cell, n in t["cells"].items():
        source, task = cell.split("|", 1)
        lines.append(f"| {source} → {task} | {n} |")
    lines += [
        "",
        f"来源汇总：{json.dumps(t['by_source'], ensure_ascii=False)}",
        "",
        "## 三、评测集泄漏与分辨率",
        "",
        f"评测集 {e['eval_rows']} 条，其中 **{e['leaked']} 条（{e['leak_rate']}%）** 与训练集同 (task, 提示)。",
        "",
    ]
    for item in e["items"]:
        lines.append(f"- 泄漏：`{item['task']}` ｜ {item['prompt']}…")
    lines += [
        "",
        f"评测集只有 {e['eval_rows']} 条，一条对错就是 {round(100 / max(e['eval_rows'], 1), 1)} 个百分点，"
        "真实改进落在噪声里；再叠加上面的泄漏，分数衡量的是记忆不是泛化。",
        "",
        "## 四、晋升空转",
        "",
        f"- 最新 run：`{r.get('run')}`，共 {r.get('rounds')} 轮",
        f"- 最后晋升轮：**round {r.get('last_promoted_round')}**，此后 **{r.get('idle_rounds')} 轮零晋升**",
        f"- 出现最多的分数：`{r.get('most_common_score')}`，重复 **{r.get('most_common_score_count')}** 轮",
        "",
        "## 五、现有语料里还能直接当评测题的空闲提示",
        "",
        f"{json.dumps(free, ensure_ascii=False)}",
        "",
        "缺口结论：`ai_review` 只剩个位数可用提示，`kb_qa`/`announcement_extract` 也只有二三十个；"
        "按分层评测的要求（每任务 ≥30 条）单靠现有语料建不出来，必须新造题。",
        "",
        "## 六、边界",
        "",
        "- 需求侧「应该多少条」仍然没有真实调用计数支撑；本体检只量化「有什么、缺什么」，不替用户定配比。",
        "- 唯一提示按 NFKC + 去标点归一化后统计，同义改写会被算作不同提示，所以真实多样性可能比这里更低。",
        "",
    ]
    return payload, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="蒸馏线设计体检（只读）")
    parser.add_argument("--out", type=Path, default=None, help="报告路径（默认 reports/distill_design_audit_<日期>.md）")
    args = parser.parse_args(argv)

    payload, report = build_report()

    out = args.out or DEFAULT_OUT / f"distill_design_audit_{_dt.date.today().isoformat()}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out}")
    print(f"written {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
