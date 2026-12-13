"""夜间窗口加载闸门。

目的：把"脚本环境没问题"和"模型真能加载"分开。窗口启动前必须真实加载一次并生成几个
token；加载不了就直接非零退出，night_train.ps1 据此不解暂停、不启动训练，避免整夜空转。

闸门必须**照生产加载路径**验证，否则会给出假绿灯。qwen_tuning 的评估/训练用的是
``AutoModelForImageTextToText`` + ``trust_remote_code=True`` + 4bit(nf4/double_quant) +
``device_map={"": 0}``。

本机另有一条硬约束：transformers 5.x 默认 ``USE_HUB_KERNELS=YES``，会去 HF Hub 拉
``kernels-community/activation`` / ``fla`` 内核包；本机到 HF 的连接被墙（WinError 10060），
发布者信任无法校验 -> 直接 ValueError，4bit GPU 路径全部失败。故这里显式
``use_kernels=False``（与 night_train.ps1 里导出的 ``USE_HUB_KERNELS=NO`` 一致），
让它回退参考实现。

退出码：
    0 = 生产等价路径加载并生成成功
    1 = 生产等价路径加载失败
    2 = 加载成功但生成失败
"""
from __future__ import annotations

import os
import sys
import time
import traceback

MODEL_DIR = os.environ.get("QWEN_MODEL_DIR", r"D:\Models\Qwen3.5-4B")
MAX_NEW_TOKENS = int(os.environ.get("LOAD_GATE_TOKENS", "8"))
# 关掉 Hub 内核拉取：本机网络到 HF 不可达，强制本地参考实现
os.environ.setdefault("USE_HUB_KERNELS", "NO")


def log(msg: str) -> None:
    print(f"[load-gate {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def try_load():
    """按生产路径加载；返回 (model, tokenizer, 标注)。"""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    common = dict(low_cpu_mem_usage=True, trust_remote_code=True, use_kernels=False)
    t0 = time.time()
    if torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        label = "4bit-gpu"
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR, quantization_config=bnb, device_map={"": 0}, **common)
    else:
        label = "bf16-cpu-no-cuda"
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, device_map="cpu", **common)
    log(f"[生产路径] {label} 加载成功 {time.time()-t0:.1f}s")
    return model, tok, label


def main() -> int:
    log(f"python={sys.version.split()[0]} model={MODEL_DIR} kernels={os.environ.get('USE_HUB_KERNELS')}")
    try:
        model, tok, label = try_load()
    except Exception:
        traceback.print_exc()
        log("GATE=FAIL(load)")
        return 1

    try:
        import torch

        msgs = [{"role": "user", "content": "只回答两个字：可以"}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt")
        if hasattr(model, "device") and str(model.device) != "cpu":
            ids = {k: v.to(model.device) for k, v in ids.items()}
        t1 = time.time()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen = tok.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True)
        log(f"generate {time.time()-t1:.1f}s via {label}")
        log(f"OUTPUT<<{gen.strip()}>>")
        log("GATE=PASS")
        return 0
    except Exception:
        traceback.print_exc()
        log("GATE=FAIL(generate)")
        return 2


if __name__ == "__main__":
    sys.exit(main())
