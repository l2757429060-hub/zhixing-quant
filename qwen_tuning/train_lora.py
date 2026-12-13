"""Qwen 4B QLoRA 训练入口。

默认目标是 Qwen3.5-4B（官方 Qwen4 目前只有 35B-A3B，没有 4B）。
训练只更新 LoRA 适配器，不合并基座、不覆盖原模型。

示例::

    .\\.venv-qwen\\Scripts\\python.exe -m qwen_tuning.train_lora --dry-run
    .\\.venv-qwen\\Scripts\\python.exe -m qwen_tuning.train_lora --smoke
    .\\.venv-qwen\\Scripts\\python.exe -m qwen_tuning.train_lora --epochs 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = PROJECT_ROOT / "data" / "qwen_tuning" / "train.jsonl"
DEFAULT_VAL = PROJECT_ROOT / "data" / "qwen_tuning" / "val.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "models" / "qwen_tuning" / "qwen35_4b_lora"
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


def plan_sample_slice(total: int, *, skip: int = 0, max_steps: int = -1,
                      batch_size: int = 1, grad_accum: int = 1) -> dict[str, int]:
    """把一条训练序列切成互不重叠、首尾相接的窗口（切窗续训用）。

    ``total`` 是可用样本数（已经过 tokenize 过滤），不是原始 JSONL 行数。
    一次优化步消费 ``batch_size × grad_accum`` 条样本，所以窗口按整步对齐，
    晚与晚之间不会重叠；``max_steps < 0`` 表示吃到末尾。
    """
    total = int(total)
    skip = int(skip)
    if total < 0:
        raise ValueError("total 不能为负")
    if skip < 0:
        raise ValueError("skip 不能为负")
    if skip > total:
        raise ValueError(f"skip={skip} 超过可用样本数 {total}")
    effective = max(int(batch_size), 1) * max(int(grad_accum), 1)
    remaining = total - skip
    if max_steps is None or int(max_steps) < 0:
        take = remaining
    else:
        take = min(remaining, int(max_steps) * effective)
    steps = (take + effective - 1) // effective if take else 0
    return {"total": total, "skip": skip, "stop": skip + take, "samples": take,
            "steps": steps, "effective_batch": effective}


def deadline_expired(started_at: float, max_seconds: float, now: float | None = None) -> bool:
    """墙钟硬停判断：max_seconds<=0 表示不设 deadline。"""
    if float(max_seconds or 0) <= 0:
        return False
    current = time.monotonic() if now is None else float(now)
    return current - float(started_at) >= float(max_seconds)


def consumed_samples(global_step: int, effective_batch: int, slice_samples: int) -> int:
    """本晚实际消费的样本数：按已完成的优化步 × 每步样本，末步不超过切片总量。"""
    step = max(int(global_step), 0) * max(int(effective_batch), 1)
    return min(step, max(int(slice_samples), 0))


class _SliceView:
    """对已 tokenize 的数据集做按窗口切片，避免每晚上重复 tokenize。"""

    def __init__(self, base: Any, start: int, stop: int):
        self.base = base
        self.start = max(int(start), 0)
        self.stop = min(int(stop), len(base))

    def __len__(self) -> int:
        return max(self.stop - self.start, 0)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return self.base[self.start + index]


def _dry_run(args: argparse.Namespace) -> int:
    from collections import Counter
    train = _read_jsonl(Path(args.train))
    val = _read_jsonl(Path(args.val))
    counts = Counter(row.get("task", "?") for row in train)
    print(json.dumps({
        "base_model": args.model,
        "train": len(train),
        "val": len(val),
        "by_task": dict(sorted(counts.items())),
        "max_length": args.max_length,
        "output": args.output,
        "skip_samples": args.skip_samples,
        "note": "dry-run 只检查数据，不加载模型；切片按可用样本数生效",
    }, ensure_ascii=False, indent=2))
    return 0


def _tokenize_example(tokenizer: Any, messages: list[dict[str, str]], max_length: int):
    prompt_messages = messages[:-1]
    answer = messages[-1]["content"]
    try:
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True,
        )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is not None:
        answer_ids = answer_ids + [eos]
    if len(answer_ids) > max_length - 8:
        answer_ids = answer_ids[: max_length - 8]
    room = max_length - len(answer_ids)
    prompt_ids = prompt_ids[-room:] if room > 0 else []
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


class _SFTDataset:
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.items: list[dict[str, list[int]]] = []
        self.kept_rows: list[dict[str, Any]] = []
        for row in rows:
            messages = row.get("messages") or []
            if len(messages) < 2:
                continue
            item = _tokenize_example(tokenizer, messages, max_length)
            if sum(1 for x in item["labels"] if x != -100) < 4:
                continue
            self.items.append(item)
            self.kept_rows.append(row)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.items[index]


class _Collator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch
        max_len = max(len(x["input_ids"]) for x in features)
        input_ids, labels, attention = [], [], []
        for item in features:
            pad = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad)
            labels.append(item["labels"] + [-100] * pad)
            attention.append(item["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


def _train(args: argparse.Namespace) -> int:
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
        from transformers import (
            AutoModelForImageTextToText,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        print(f"缺少微调依赖：{exc}\n请先安装 requirements-qwen.txt", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("当前 torch 没有 CUDA，4B QLoRA 无法在 CPU 上实际训练；"
              "请先安装 CUDA 版 torch。", file=sys.stderr)
        return 3

    from collections import Counter
    train_rows = _read_jsonl(Path(args.train))
    val_rows = _read_jsonl(Path(args.val))
    if args.smoke:
        train_rows = train_rows[: min(8, len(train_rows))]
        val_rows = val_rows[:2]
    if not train_rows:
        print("训练集为空，先运行 python -m qwen_tuning.build_dataset", file=sys.stderr)
        return 4
    if args.skip_samples and not args.smoke:
        # 原始行数与可用样本数不同（tokenize 会过滤），真正的切片在数据集建好后做；
        # 这里只提前拦住明显越界的调用，省一次模型加载。
        if args.skip_samples >= len(train_rows):
            print(f"--skip-samples={args.skip_samples} 超过训练集行数 {len(train_rows)}，"
                  f"没有可训样本", file=sys.stderr)
            return 6

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        trust_remote_code=True,
        quantization_config=bnb,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds_full = _SFTDataset(train_rows, tokenizer, args.max_length)
    val_ds = _SFTDataset(val_rows, tokenizer, args.max_length) if val_rows else None
    if not train_ds_full:
        print("没有可用训练样本（标签被截断或 messages 不完整）", file=sys.stderr)
        return 5
    try:
        slice_info = plan_sample_slice(
            len(train_ds_full), skip=args.skip_samples, max_steps=args.max_steps,
            batch_size=args.batch_size, grad_accum=args.grad_accum,
        )
    except ValueError as exc:
        print(f"切片参数无效：{exc}", file=sys.stderr)
        return 6
    train_ds = _SliceView(train_ds_full, slice_info["skip"], slice_info["stop"])
    if not train_ds:
        print(f"切片为空：skip={slice_info['skip']} total={slice_info['total']}", file=sys.stderr)
        return 6
    print(f"[slice] skip={slice_info['skip']} samples={len(train_ds)} "
          f"/{slice_info['total']} steps={slice_info['steps']} "
          f"effective_batch={slice_info['effective_batch']}", flush=True)

    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=0,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        max_steps=args.max_steps,
    )

    callbacks: list[Any] = []
    hit_deadline = False
    started_at = time.monotonic()
    if float(args.max_train_seconds or 0) > 0:
        from transformers import TrainerCallback

        class _DeadlineStop(TrainerCallback):
            def on_step_end(self, _args: Any, _state: Any, control: Any, **_kw: Any) -> Any:
                nonlocal hit_deadline
                if deadline_expired(started_at, args.max_train_seconds):
                    control.should_training_stop = True
                    hit_deadline = True
                return control

        callbacks.append(_DeadlineStop())

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=_Collator(tokenizer.pad_token_id),
        processing_class=tokenizer,
        callbacks=callbacks or None,
    )
    train_result = trainer.train()
    runtime_s = float(getattr(train_result, "metrics", {}).get("train_runtime", 0.0) or 0.0)
    global_step = int(trainer.state.global_step)
    taken = consumed_samples(global_step, slice_info["effective_batch"], len(train_ds))
    slice_completed = taken >= len(train_ds)
    hit_deadline = bool(hit_deadline and not slice_completed)
    print(f"[slice] consumed={taken}/{len(train_ds)} global_step={global_step} "
          f"deadline_hit={hit_deadline} runtime={runtime_s:.0f}s", flush=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)

    meta = {
        "base_model": args.model,
        "adapter": str(output),
        "train": len(train_ds),
        "val": len(val_ds) if val_ds else 0,
        "by_task": dict(sorted(Counter(
            r.get("task", "?") for r in train_ds_full.kept_rows[slice_info["skip"]:slice_info["stop"]]
        ).items())),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "smoke": args.smoke,
        "sample_slice": slice_info,
        "global_step": global_step,
        "train_runtime_s": round(runtime_s, 1),
        "per_sample_s": round(runtime_s / len(train_ds), 2) if len(train_ds) else 0.0,
        "max_train_seconds": float(args.max_train_seconds or 0),
        "consumed_samples": taken,
        "slice_completed": slice_completed,
        "deadline_hit": hit_deadline,
    }
    (output / "training_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"adapter={output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen 4B QLoRA 领域特调")
    parser.add_argument("--model", default=DEFAULT_BASE)
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--val", default=str(DEFAULT_VAL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--init-adapter", default=None, help="从已有 LoRA 继续训练（自训练循环用）")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--skip-samples", type=int, default=0,
                        help="跳过前 N 条可用样本，用于切窗续训（与 --max-steps 配合）")
    parser.add_argument("--max-train-seconds", type=float, default=0.0,
                        help="墙钟硬停：训练到 N 秒即停并正常保存（0=不限）")
    parser.add_argument("--smoke", action="store_true", help="只取少量样本并跑 2 步")
    parser.add_argument("--dry-run", action="store_true", help="只检查数据")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke and args.max_steps < 0:
        args.max_steps = 2
    if args.dry_run:
        return _dry_run(args)
    return _train(args)


if __name__ == "__main__":
    raise SystemExit(main())
