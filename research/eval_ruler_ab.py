"""评测尺子 A/B：同一批 checkpoint，在旧 16 条尺子与分层 162 条尺子上各跑一遍。

背景：`self_train_loop.factor_val()` 默认走旧 16 条（factor 12 + kb_qa 4），
设 `SELF_TRAIN_EVAL_SET=layered` 走分层门禁集（factor 66 + ai_review 48 +
announcement 32 + kb_qa 16）。换尺子会让分数不可比，所以在切默认前先做 A/B：

  1. 分辨率：16 条 = 6.25pp/题，162 条 = 0.62pp/题；
  2. 泄漏：旧尺 5/16 与训练集同题（已核实），新尺 0/160（gate 两条刻意保留）；
  3. 判别力：r14 与 r49 在旧尺上都是 0.9042（28 轮同分），新尺能不能分开；
  4. 成本：同一 checkpoint 两把尺子各跑一遍的墙钟时间。

只读复用 `qwen_tuning.evaluate._generate` 的等价实现（带 token 计数），
评分口径与生产一致：0.4 * factor schema + 0.6 * 因子内容质量。

用法：
  .\.venv-qwen\Scripts\python.exe research\eval_ruler_ab.py --checkpoints best,round_49
  .\.venv-qwen\Scripts\python.exe research\eval_ruler_ab.py --limit 3   # 冒烟
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_BASE = r"D:\Models\Qwen3.5-4B"
ADAPTER_ROOT = PROJECT_ROOT / "data" / "models" / "qwen_tuning" / "self_train"
LEGACY = PROJECT_ROOT / "data" / "qwen_tuning" / "factor_val_expanded.jsonl"
LAYERED = PROJECT_ROOT / "data" / "qwen_tuning" / "eval_layered_v1_gate.jsonl"
SEEN_BASELINE = (
    PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
    / "run_20261205_0848" / "seen_baseline.json"
)
OUT_DIR = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "eval_ab"


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise SystemExit(f"评测集不存在：{path}")
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def _seen_sets() -> tuple[set[str], set[str]]:
    from qwen_tuning.scoring import normalize_expr, structural_key

    if not SEEN_BASELINE.exists():
        return set(), set()
    exprs = json.loads(SEEN_BASELINE.read_text(encoding="utf-8"))
    if not isinstance(exprs, list):
        return set(), set()
    expr_list = [str(x) for x in exprs if str(x).strip()]
    return {structural_key(e) for e in expr_list}, {normalize_expr(e) for e in expr_list}


def _generate(model, tokenizer, messages: list[dict[str, str]], max_new_tokens: int) -> tuple[str, int, float]:
    """与 qwen_tuning.evaluate._generate 同口径，额外返回新生成 token 数与耗时。"""
    import torch

    prompt_messages = list(messages)
    while prompt_messages and prompt_messages[-1].get("role") == "assistant":
        prompt_messages.pop()
    try:
        prompt = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True,
        )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    seconds = time.perf_counter() - t0
    generated = output[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    for marker in ("<|im_end|>", "<|endoftext|>", "\nuser\n", "\nassistant\n"):
        idx = text.find(marker)
        if idx > 0:
            text = text[:idx].strip()
    return text, int(generated.shape[0]), seconds


def _load_model(adapter: str | None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("A/B 评估需要 CUDA")
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BASE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForImageTextToText.from_pretrained(
        DEFAULT_BASE,
        trust_remote_code=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_kernels=False,
    )
    base.eval()
    model = base
    if adapter:
        model = PeftModel.from_pretrained(base, adapter)
        model.eval()
    return model, base, tokenizer


def _release(model, base):
    import torch

    if model is not base:
        del model
    gc.collect()
    torch.cuda.empty_cache()


def _build_messages(row: dict[str, Any]) -> tuple[list[dict[str, str]], str, str]:
    """对齐 evaluate：system 以当前代码为准；返回 (messages, task, 材料原文)。"""
    from qwen_tuning.tasks import TASKS

    task = str(row.get("task") or "")
    messages = [dict(m) for m in (row.get("messages") or [])]
    live = TASKS[task].system_prompt
    if messages and messages[0].get("role") == "system":
        messages[0] = {"role": "system", "content": live}
    elif messages:
        messages.insert(0, {"role": "system", "content": live})
    source = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
    return messages, task, source


def evaluate_ruler(model, tokenizer, rows: list[dict[str, Any]], *, ruler: str,
                   max_new_tokens: int = 256, kb_tokens: int = 420) -> dict[str, Any]:
    import torch  # noqa: F401 - 确保 generate 前已 import

    from qwen_tuning.scoring import quality_score, summarize, synthetic_frame
    from qwen_tuning.self_train_loop import answer_grounded
    from qwen_tuning.tasks import parse_json_object, validate_output

    frame = synthetic_frame()
    seen_structs, seen_exprs = _seen_sets()

    total = Counter()
    by_task: dict[str, Counter] = defaultdict(Counter)
    items: list[dict[str, Any]] = []
    factor_items: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for row in rows:
        messages, task, source = _build_messages(row)
        budget = kb_tokens if task == "kb_qa" else max_new_tokens
        text, ntok, seconds = _generate(model, tokenizer, messages, budget)
        total["n"] += 1
        by_task[task]["n"] += 1
        truncated = ntok >= budget - 2
        obj: Any = None
        json_ok = schema_ok = grounded = None
        errors: list[str] = []
        try:
            obj = parse_json_object(text)
            json_ok = True
            total["json"] += 1
            by_task[task]["json"] += 1
            errors = list(validate_output(task, obj) or [])
            if not errors:
                schema_ok = True
                total["schema"] += 1
                by_task[task]["schema"] += 1
        except Exception as exc:  # noqa: BLE001
            errors = [f"{type(exc).__name__}: {exc}"]
        item: dict[str, Any] = {
            "ruler": ruler, "task": task, "eval_id": row.get("eval_id", ""),
            "source": row.get("source", ""), "json": json_ok, "schema": bool(schema_ok),
            "errors": errors[:3], "tokens": ntok, "seconds": round(seconds, 2),
            "truncated": truncated,
        }
        if task in ("announcement_extract", "kb_qa"):
            grounded = bool(answer_grounded(task, obj, source)) if obj is not None else False
            item["grounded"] = grounded
            total[f"{task}_grounded_n"] += 1
            by_task[task]["grounded_n"] += 1
            if grounded:
                total[f"{task}_grounded"] += 1
                by_task[task]["grounded"] += 1
        if task == "factor_expr":
            if isinstance(obj, dict):
                q = quality_score(obj, frame, seen_structs, seen_exprs)
                q["name"] = str(obj.get("name", ""))
                if q["struct_key"]:
                    seen_structs.add(q["struct_key"])
                if q["expr_norm"]:
                    seen_exprs.add(q["expr_norm"])
            else:
                q = {"name": "", "expr_valid": False, "eval_ok": False, "nonconstant": False,
                     "coverage": 0.0, "std": 0.0, "schema_ok": False, "struct_novel": False,
                     "exact_novel": False, "struct_key": "", "expr_norm": "", "quality": 0.0,
                     "errors": ["输出不是 JSON 对象"]}
            factor_items.append(q)
            item["quality"] = q.get("quality", 0.0)
            item["schema_ok"] = q.get("schema_ok", False)
            item["expr_valid"] = q.get("expr_valid", False)
            item["nonconstant"] = q.get("nonconstant", False)
            item["struct_novel"] = q.get("struct_novel", False)
        items.append(item)

    elapsed = time.perf_counter() - t_start
    factor_schema = (by_task.get("factor_expr", Counter())["schema"]
                     / max(1, by_task.get("factor_expr", Counter())["n"]))
    quality = summarize(factor_items) if factor_items else {}
    n = total["n"]
    summary = {
        "ruler": ruler,
        "n": n,
        "json_valid": total["json"],
        "schema_valid": total["schema"],
        "json_rate": round(total["json"] / n, 4) if n else 0.0,
        "schema_rate": round(total["schema"] / n, 4) if n else 0.0,
        "by_task": {
            task: {
                "n": c["n"], "json": c["json"], "schema": c["schema"],
                "schema_rate": round(c["schema"] / c["n"], 4) if c["n"] else 0.0,
                "grounded_n": c["grounded_n"], "grounded": c["grounded"],
                "grounded_rate": round(c["grounded"] / c["grounded_n"], 4) if c["grounded_n"] else None,
            }
            for task, c in sorted(by_task.items())
        },
        "factor_schema": round(factor_schema, 4),
        "quality": quality,
        "composite": round(0.4 * factor_schema + 0.6 * float(quality.get("quality_mean", 0.0)), 4),
        "runtime_s": round(elapsed, 1),
        "avg_seconds": round(elapsed / n, 2) if n else 0.0,
        "avg_tokens": round(sum(i["tokens"] for i in items) / n, 1) if n else 0.0,
        "truncated": sum(1 for i in items if i["truncated"]),
        "n_factor_items": len(factor_items),
    }
    return {"summary": summary, "items": items}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评测尺子 A/B")
    parser.add_argument("--checkpoints", default="base,best,round_49",
                        help="逗号分隔：base 或 self_train 下的适配器目录名")
    parser.add_argument("--limit", type=int, default=None, help="冒烟用：每把尺子只跑前 N 条")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--only", default="legacy,layered", help="要跑的尺子")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rulers = [x.strip() for x in args.only.split(",") if x.strip()]
    datasets = {}
    if "legacy" in rulers:
        datasets["legacy"] = _read_jsonl(LEGACY, args.limit)
    if "layered" in rulers:
        datasets["layered"] = _read_jsonl(LAYERED, args.limit)

    requested = [x.strip() for x in args.checkpoints.split(",") if x.strip()]
    result: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_model": DEFAULT_BASE,
        "datasets": {name: {"path": str((LEGACY if name == "legacy" else LAYERED)),
                            "n": len(rows)} for name, rows in datasets.items()},
        "checkpoints": {},
    }

    for cp in requested:
        adapter = None if cp == "base" else str(ADAPTER_ROOT / cp)
        if adapter and not Path(adapter).exists():
            print(f"[skip] {cp} 不存在：{adapter}", flush=True)
            continue
        print(f"[load] {cp} adapter={adapter}", flush=True)
        t0 = time.perf_counter()
        model, base, tokenizer = _load_model(adapter)
        print(f"[load] {cp} 完成 {time.perf_counter() - t0:.1f}s", flush=True)
        block: dict[str, Any] = {"adapter": adapter, "rulers": {}}
        for name, rows in datasets.items():
            print(f"[eval] {cp} / {name} n={len(rows)}", flush=True)
            out = evaluate_ruler(model, tokenizer, rows, ruler=name,
                                 max_new_tokens=args.max_new_tokens)
            block["rulers"][name] = out["summary"]
            items_path = out_dir / f"items_{cp}_{name}.jsonl"
            items_path.write_text(
                "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in out["items"]),
                encoding="utf-8",
            )
            print(f"[eval] {cp} / {name} -> schema={out['summary']['schema_rate']} "
                  f"composite={out['summary']['composite']} {out['summary']['runtime_s']}s", flush=True)
        result["checkpoints"][cp] = block
        (out_dir / "summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        _release(model, base)
        del model, base
        gc.collect()

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
