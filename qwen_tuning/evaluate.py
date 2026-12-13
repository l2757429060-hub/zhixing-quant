"""在验证集上评估特调前后的 JSON 合法率与 schema 通过率。"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAL = PROJECT_ROOT / "data" / "qwen_tuning" / "val.jsonl"
DEFAULT_BASE = r"D:\Models\Qwen3.5-4B"


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def _generate(model, tokenizer, messages: list[dict[str, str]], max_new_tokens: int) -> str:
    import torch

    # 样本可能带 assistant 参考答案（旧格式），也可能只有 system+user（新评测集）
    prompt_messages = [m for m in messages]
    while prompt_messages and prompt_messages[-1].get("role") == "assistant":
        prompt_messages.pop()
    try:
        prompt = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True,
        )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    # 显式传 eos：这个基座仓里的 generation_config 曾经是下载失败的空壳，
    # eos_token_id=None 时 generate 不会停，模型会顺着把下一轮 user 也写出来。
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    # 双保险：万一 eos 又被绕过，至少把续写的假对话切掉
    for marker in ("<|im_end|>", "<|endoftext|>", "\nuser\n", "\nassistant\n"):
        idx = text.find(marker)
        if idx > 0:
            text = text[:idx].strip()
    return text


def prompt_fingerprint() -> str:
    """system prompt 指纹：改提示词等于换考卷，基准必须重测。"""
    import hashlib

    from qwen_tuning.tasks import TASKS

    raw = "\n".join(f"{k}::{v.system_prompt}" for k, v in sorted(TASKS.items()))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def eval_set_meta(path: str | Path) -> dict[str, Any]:
    """评测集指纹：换题了就说明分数不可比，基准必须重测。"""
    import hashlib

    p = Path(path)
    if not p.exists():
        return {"path": str(p.name), "n": 0, "sha1": ""}
    raw = p.read_bytes()
    n = len([ln for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()])
    return {"path": p.name, "n": n, "sha1": hashlib.sha1(raw).hexdigest()[:16]}


def _load_seen(path: str | Path | None) -> tuple[set[str], set[str]]:
    """读取历史表达式（json 数组或 jsonl），返回 (结构签名集合, 表达式集合)。"""
    from qwen_tuning.scoring import normalize_expr, structural_key

    exprs: list[str] = []
    if path:
        p = Path(path)
        if p.exists():
            text = p.read_text(encoding="utf-8").strip()
            try:
                data = json.loads(text) if text.startswith("[") else None
            except json.JSONDecodeError:
                data = None
            if isinstance(data, list):
                exprs = [str(x) for x in data if str(x).strip()]
            else:
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        exprs.append(str(obj.get("expression", "")) if isinstance(obj, dict) else str(obj))
                    except json.JSONDecodeError:
                        exprs.append(line)
    structs = {structural_key(e) for e in exprs if e.strip()}
    return structs, {normalize_expr(e) for e in exprs if e.strip()}


def evaluate(
    val_path: Path,
    *,
    model_name: str = DEFAULT_BASE,
    adapter: str | None = None,
    limit: int | None = None,
    max_new_tokens: int = 256,
    content_score: bool = True,
    seen_path: str | Path | None = None,
) -> dict[str, Any]:
    try:
        import torch
        from peft import PeftModel
        from transformers import (
            AutoModelForImageTextToText,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
    except ImportError as exc:
        raise SystemExit(f"缺少评估依赖：{exc}") from exc

    from qwen_tuning.tasks import parse_json_object, validate_output

    if not torch.cuda.is_available():
        raise SystemExit("评估需要 CUDA；CPU 4B 生成过慢，不在本机执行")

    rows = _read_jsonl(val_path, limit)
    frame = None
    seen_structs: set[str] = set()
    seen_exprs: set[str] = set()
    if content_score:
        from qwen_tuning.scoring import quality_score, summarize, synthetic_frame

        frame = synthetic_frame()
        seen_structs, seen_exprs = _load_seen(seen_path)
    # 历史基线（评测前的已有因子），本轮新生成的不算进来
    import hashlib as _hashlib

    history_n = len(seen_exprs)
    history_sha = (
        _hashlib.sha1("\n".join(sorted(seen_exprs)).encode("utf-8")).hexdigest()[:16]
        if seen_exprs else ""
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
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
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    total = Counter()
    by_task: dict[str, Counter] = defaultdict(Counter)
    samples: list[dict[str, Any]] = []
    factor_items: list[dict[str, Any]] = []
    for row in rows:
        task = row.get("task", "")
        messages = list(row.get("messages") or [])
        # system prompt 永远以当前代码为准：评测集只固定“问什么”，不锁“怎么问”
        try:
            from qwen_tuning.tasks import TASKS

            live = TASKS[task].system_prompt
            if messages and messages[0].get("role") == "system":
                messages[0] = {"role": "system", "content": live}
            elif messages:
                messages.insert(0, {"role": "system", "content": live})
        except KeyError:
            pass
        expected = messages[-1]["content"] if messages else ""
        # kb_qa 要写 100~300 字答案，144 token 会被截断成半截 JSON
        budget = max(max_new_tokens, 420) if task == "kb_qa" else max_new_tokens
        text = _generate(model, tokenizer, messages, budget)
        total["n"] += 1
        by_task[task]["n"] += 1
        obj: Any = None
        try:
            obj = parse_json_object(text)
            total["json"] += 1
            by_task[task]["json"] += 1
            errors = validate_output(task, obj)
            if not errors:
                total["schema"] += 1
                by_task[task]["schema"] += 1
            else:
                samples.append({"task": task, "type": "schema", "errors": errors,
                                "output": text[:600], "expected": expected[:300]})
        except Exception as exc:  # noqa: BLE001
            samples.append({"task": task, "type": "json", "error": str(exc),
                            "output": text[:600], "expected": expected[:300]})

        if content_score and task == "factor_expr":
            if isinstance(obj, dict):
                item = quality_score(obj, frame, seen_structs, seen_exprs)
                item["name"] = str(obj.get("name", ""))
                if item["struct_key"]:
                    seen_structs.add(item["struct_key"])
                if item["expr_norm"]:
                    seen_exprs.add(item["expr_norm"])
            else:
                item = {"name": "", "expr_valid": False, "eval_ok": False, "nonconstant": False,
                        "coverage": 0.0, "std": 0.0, "schema_ok": False,
                        "struct_novel": False, "exact_novel": False,
                        "struct_key": "", "expr_norm": "", "quality": 0.0,
                        "errors": ["输出不是 JSON 对象"]}
            factor_items.append(item)

    report = {
        "model": model_name,
        "adapter": adapter,
        "n": total["n"],
        "json_valid": total["json"],
        "schema_valid": total["schema"],
        "json_rate": round(total["json"] / total["n"], 4) if total["n"] else 0,
        "schema_rate": round(total["schema"] / total["n"], 4) if total["n"] else 0,
        "by_task": {
            task: {
                "n": counter["n"],
                "json": counter["json"],
                "schema": counter["schema"],
                "schema_rate": round(counter["schema"] / counter["n"], 4) if counter["n"] else 0,
            }
            for task, counter in sorted(by_task.items())
        },
        "failures": samples[:20],
        "eval_set": eval_set_meta(val_path),
        "prompt_sha": prompt_fingerprint(),
        "seen": {
            "n": history_n,
            "sha1": history_sha,
            "generated": max(0, len(seen_exprs) - history_n),
        },
    }
    if content_score:
        report["quality"] = summarize(factor_items)
        report["quality_items"] = [
            {k: item.get(k) for k in ("name", "quality", "struct_novel", "exact_novel",
                                      "eval_ok", "nonconstant", "coverage", "struct_key")}
            for item in factor_items[:60]
        ]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评估 Qwen 特调适配器")
    parser.add_argument("--val", default=str(DEFAULT_VAL))
    parser.add_argument("--model", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seen", default=None, help="历史表达式文件（json 数组或 jsonl），用于新颖度判定")
    parser.add_argument("--no-content-score", dest="content_score", action="store_false",
                        help="关闭内容评分，只做原来的 JSON/schema 统计")
    parser.set_defaults(content_score=True)
    args = parser.parse_args(argv)
    report = evaluate(
        Path(args.val), model_name=args.model, adapter=args.adapter,
        limit=args.limit, max_new_tokens=args.max_new_tokens,
        content_score=args.content_score, seen_path=args.seen,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
