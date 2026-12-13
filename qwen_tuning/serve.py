"""OpenAI 兼容的 Qwen3.5-4B LoRA 本地服务（端口 8082）。

用 transformers 直接加载 4-bit 基座 + 适配器，避免 GGUF 转换链路。
只服务本机，不暴露外网。
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = r"D:\Models\Qwen3.5-4B"
DEFAULT_ADAPTER = PROJECT_ROOT / "data" / "models" / "qwen_tuning" / "qwen35_4b_lora"
MODEL_ID = "qwen35-4b-lora"

_model = None
_tokenizer = None
_lock = threading.Lock()


def load(model_name: str, adapter: str | None) -> None:
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    global _model, _tokenizer
    _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    _model = AutoModelForImageTextToText.from_pretrained(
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
        _model = PeftModel.from_pretrained(_model, adapter)
    _model.eval()


def generate(messages: list[dict[str, str]], max_tokens: int, temperature: float) -> str:
    import torch

    try:
        prompt = _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072)
    inputs = {key: value.to(_model.device) for key, value in inputs.items()}
    with _lock, torch.inference_mode():
        output = _model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            repetition_penalty=1.08,
            eos_token_id=_tokenizer.eos_token_id,
            pad_token_id=_tokenizer.eos_token_id,
            stop_strings=["\nuser", "\nassistant"],
            tokenizer=_tokenizer,
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return _tokenizer.decode(generated, skip_special_tokens=True).strip()


class Handler(BaseHTTPRequestHandler):
    server_version = "QwenLoRA/1.0"

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/health", "/v1/health"):
            self._json(200, {"status": "ok", "model": MODEL_ID})
        elif self.path in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            messages = payload.get("messages") or []
            if not messages:
                raise ValueError("messages 不能为空")
            max_tokens = int(payload.get("max_tokens") or 512)
            temperature = float(payload.get("temperature") or 0.0)
            started = time.monotonic()
            content = generate(messages, max_tokens, temperature)
            self._json(200, {
                "id": f"chatcmpl-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "elapsed_s": round(time.monotonic() - started, 3),
            })
        except Exception as exc:  # noqa: BLE001
            self._json(500, {"error": {"message": str(exc), "type": "server_error"}})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {fmt % args}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--no-adapter", action="store_true")
    args = parser.parse_args()

    adapter = None if args.no_adapter else args.adapter
    print(f"loading {args.model} adapter={adapter}", flush=True)
    load(args.model, adapter)
    print(f"ready http://{args.host}:{args.port}/v1", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
