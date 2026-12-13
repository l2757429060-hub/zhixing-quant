"""把 PEFT LoRA 适配器合并回基座，供 llama.cpp 转 GGUF。"""
from __future__ import annotations

import argparse
from pathlib import Path


def merge(base: str, adapter: str, output: str) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        base,
        trust_remote_code=True,
        dtype=torch.float16,
        device_map={"": "cpu"},
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(model, adapter)
    model = model.merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="合并 Qwen LoRA 适配器")
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    path = merge(args.base, args.adapter, args.out)
    print(f"merged={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
