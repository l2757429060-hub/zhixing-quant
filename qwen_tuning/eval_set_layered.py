"""分层评测集 v1：按「设计用途」而不是「语料现状」配比，且与训练集零重叠。

背景（2026-12-07 体检结论）：

- 现役评测集 `factor_val_expanded.jsonl` 只有 16 条，其中 5 条与训练集同 (task, 提示)；
- 训练集 2157 条里 factor_expr 占 56.2%，评测 16 条里 factor 占 12 条——尺子本身也偏；
- 因此「分数卡在 15/16、35 轮不晋升」既包含记忆成分，也无法分辨真实改进。

本模块不改训练、不改默认、不覆盖旧评测集，只产出一份**新**的分层评测草案：

    任务                 设计配比   目标条数（total=160）
    factor_expr           40%        64   ← 5 分钟模型的 alpha 来源，离线生成/校验因子
    ai_review             30%        48   ← 每 5 分钟在线复核候选，唯一高频闸门
    announcement_extract  20%        32   ← 事件驱动，5 分钟内判断公告性质
    kb_qa                 10%        16   ← 规则/资料问答，辅助

题源见 `qwen_tuning.eval_prompt_sources`（空闲提示 → 真实日线合成 → 模板生成）。

产物：`data/qwen_tuning/eval_layered_v1.jsonl` + `_manifest.json`（含缺口与泄漏审计）。

CLI::

    python -m qwen_tuning.eval_set_layered
    python -m qwen_tuning.eval_set_layered --total 160 --seed 42
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

from qwen_tuning.eval_prompt_sources import (
    free_prompts,
    normalize_prompt,
    prompt_key,
    synth_ai_review,
    synth_announcement,
    synth_factor,
    train_keys,
    user_of,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "data" / "qwen_tuning" / "eval_layered_v1.jsonl"

#: 设计用途配比：服务「5 分钟级量化交易模型」的调用结构。
#: factor 管 alpha 源头（离线但决定一切），ai_review 是每 5 分钟一次的在线闸门，
#: announcement 是分钟级事件面，kb_qa 是辅助问答、不直接影响下单。
DESIGN_MIX: dict[str, float] = {
    "factor_expr": 0.40,
    "ai_review": 0.30,
    "announcement_extract": 0.20,
    "kb_qa": 0.10,
}

DEFAULT_TOTAL = 160
SEED = 42


def assemble(total: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from qwen_tuning.tasks import TASKS

    rng = random.Random(seed)
    keys = train_keys()
    free = free_prompts(keys)

    quota = {task: int(round(total * ratio)) for task, ratio in DESIGN_MIX.items()}
    # 取整误差塞给最大的桶，保证配额合计等于 total
    quota["factor_expr"] += total - sum(quota.values())

    picked: dict[str, list[tuple[str, str]]] = {task: [] for task in DESIGN_MIX}
    used_norm: set[tuple[str, str]] = set()

    def take(task: str, prompts: Iterable[str], source: str) -> None:
        cap = quota[task]
        for prompt in prompts:
            if len(picked[task]) >= cap:
                return
            key = (task, normalize_prompt(prompt))
            if not key[1] or key in used_norm or key in keys:
                continue
            used_norm.add(key)
            picked[task].append((prompt.strip(), source))

    # 1) 先吃空闲的真实语料（不用造题）
    for task in DESIGN_MIX:
        take(task, free.get(task, []), "free")

    # 2) 不够的用真实日线合成 / 模板补
    if len(picked["ai_review"]) < quota["ai_review"]:
        take("ai_review", synth_ai_review(quota["ai_review"] * 3, rng), "synth_real_bars")
    if len(picked["factor_expr"]) < quota["factor_expr"]:
        take("factor_expr", synth_factor(quota["factor_expr"] * 3, keys, rng), "synth_template")
    if len(picked["announcement_extract"]) < quota["announcement_extract"]:
        take("announcement_extract",
             synth_announcement(quota["announcement_extract"] * 3, keys, rng), "synth_template")

    rows: list[dict[str, Any]] = []
    gaps: dict[str, int] = {}
    for task in DESIGN_MIX:
        items = picked[task]
        gaps[task] = max(quota[task] - len(items), 0)
        system = TASKS[task].system_prompt
        rng.shuffle(items)
        for idx, (prompt, source) in enumerate(items):
            rows.append({
                "eval_id": f"L1-{task}-{idx:03d}",
                "task": task,
                "source": source,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            })

    manifest = {
        "schema": "eval_layered/v1",
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "design_mix": DESIGN_MIX,
        "total": total,
        "seed": seed,
        "quota": quota,
        "counts": {task: len(picked[task]) for task in DESIGN_MIX},
        "gaps": gaps,
        "sources": dict(collections.Counter(row["source"] for row in rows)),
        "train_prompt_keys": len(keys),
    }
    return rows, manifest


def leakage_audit(rows: list[dict[str, Any]], keys: set[tuple[str, str]]) -> dict[str, Any]:
    leaked = [row for row in rows if prompt_key(row) in keys]
    return {
        "eval_rows": len(rows),
        "leaked": len(leaked),
        "leak_rate_pct": round(len(leaked) / max(len(rows), 1) * 100, 1),
        "items": [{"task": row["task"], "prompt": user_of(row)[:60]} for row in leaked],
    }


def build(total: int = DEFAULT_TOTAL, seed: int = SEED,
          out: Path = DEFAULT_OUT) -> tuple[Path, dict[str, Any]]:
    rows, manifest = assemble(total, seed)
    audit = leakage_audit(rows, train_keys())
    manifest["leakage"] = audit
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    manifest["sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    out.with_name(out.stem + "_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="分层评测集 v1（按设计用途配比）")
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    out, manifest = build(total=args.total, seed=args.seed, out=args.out)
    print(f"written {out}")
    print(f"counts={manifest['counts']} quota={manifest['quota']} gaps={manifest['gaps']}")
    print(f"leakage={manifest['leakage']['leaked']}/{manifest['leakage']['eval_rows']} "
          f"({manifest['leakage']['leak_rate_pct']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
