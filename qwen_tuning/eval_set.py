"""构造固定的因子评测集。

原来 `factor_val_seeds.jsonl` 只有 4 条，学生的 schema_rate 永远是 1.0，
评测等于没做。这里把想法池展开成 16 条不同写法的 prompt（确定性、可复现），
再混入少量其它任务，让每轮评测有 20+ 条样本、且覆盖不同提问风格。

只生成 prompt，不带标准答案：因子评测看的是“生成的东西能不能用”，
不是和某条标准答案逐字比对。
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEEDS = PROJECT_ROOT / "data" / "qwen_tuning" / "factor_val_seeds.jsonl"
OUT = PROJECT_ROOT / "data" / "qwen_tuning" / "factor_val_expanded.jsonl"
MIXED = PROJECT_ROOT / "data" / "qwen_tuning" / "val.jsonl"

TEMPLATES = (
    "研究想法：{idea}",
    "研究想法：{idea}\n额外约束：只能使用当日及之前的数据，窗口不超过 60。",
    "研究想法：{idea}\n请给出一个和常见动量、反转写法都不相同的结构。",
    "研究想法：{idea}\n要求：在单只股票日线上能稳定求值，注意除零和缺失值。",
)

DEFAULT_IDEAS = (
    "20日反转", "60日动量", "换手率波动", "量价相关", "振幅收缩",
    "VWAP偏离", "成交额变化", "波动率反转", "高低点距离", "尾盘强度",
    "缩量回踩", "放量突破", "均线粘合", "连阳后休整", "跳空缺口回补", "筹码集中度",
)

MIXED_PICK = ("kb_qa", "kb_qa", "kb_qa", "kb_qa", "announcement_extract", "ai_review")


def _ideas() -> list[str]:
    try:
        from overnight.optimize import base_ideas

        ideas = [str(x) for x in base_ideas() if str(x).strip()]
        if ideas:
            return ideas
    except Exception:  # noqa: BLE001 - 想法池不可用时退回内置
        pass
    return list(DEFAULT_IDEAS)


def _seed_rows() -> list[dict]:
    rows: list[dict] = []
    if not SEEDS.exists():
        return rows
    for line in SEEDS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("task") == "factor_expr" and obj.get("user"):
            rows.append(obj)
    return rows


def build_factor_prompts(n_factor: int = 12) -> list[dict]:
    """factor_expr 的评测 prompt：先用原始种子，再用想法池铺满到 n_factor 条。"""
    from qwen_tuning.tasks import TASKS

    system = TASKS["factor_expr"].system_prompt
    prompts: list[str] = [row["user"].strip() for row in _seed_rows()]
    seen = set(prompts)
    ideas = _ideas()
    idx = 0
    while len(prompts) < n_factor and ideas:
        idea = ideas[idx % len(ideas)]
        tpl = TEMPLATES[(idx // len(ideas) + idx) % len(TEMPLATES)]
        prompt = tpl.format(idea=idea)
        idx += 1
        if prompt in seen:
            continue
        seen.add(prompt)
        prompts.append(prompt)
        if idx > n_factor * 6:
            break
    rows = []
    for prompt in prompts[:n_factor]:
        rows.append({
            "task": "factor_expr",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        })
    return rows


def build_mixed_rows(limit: int = 6) -> list[dict]:
    """其它任务的少量样本：确认特调没有把通用能力训坏。"""
    if not MIXED.exists():
        return []
    buckets: dict[str, list[dict]] = {}
    for line in MIXED.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        buckets.setdefault(row.get("task", ""), []).append(row)
    rows: list[dict] = []
    for task in MIXED_PICK[:limit]:
        pool = buckets.get(task) or []
        if pool:
            rows.append(pool[len(rows) % len(pool)])
    return rows


def build_eval_set(n_factor: int = 12, mixed: int = 4, force: bool = False) -> Path:
    """写成固定文件，跨轮复用同一套题，避免每轮题目变了导致分数不可比。"""
    if OUT.exists() and not force:
        return OUT
    rows = build_factor_prompts(n_factor) + build_mixed_rows(mixed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return OUT


if __name__ == "__main__":
    path = build_eval_set(force=True)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["task"]] = counts.get(row["task"], 0) + 1
    print(f"written {path} rows={len(rows)} {counts}")
