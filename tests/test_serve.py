"""qwen_tuning/serve.py 单测（上）：常量、load 的量化/适配器装配、generate 的采样参数。

torch / peft / transformers 全部以假模块塞进 sys.modules，不加载任何真实权重，
不触碰显卡，也不起 HTTP 服务。
"""
from __future__ import annotations

import contextlib
import sys
import types

import pytest

from qwen_tuning import serve


# ---------------------------------------------------------------- fakes
class _Tensor:
    def __init__(self, rows):
        self.rows = rows
        self.device = None

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]))

    def to(self, device):
        self.device = device
        return self


class _FakeTokenizer:
    def __init__(self, pad=None, eos="</s>", chat_type_error=False):
        self.pad_token = pad
        self.eos_token = eos
        self.eos_token_id = 2
        self.chat_type_error = chat_type_error
        self.template_calls = []
        self.tensor_calls = []
        self.decode_calls = []

    def apply_chat_template(self, messages, **kw):
        self.template_calls.append((messages, kw))
        if self.chat_type_error and "enable_thinking" in kw:
            raise TypeError("apply_chat_template() got an unexpected keyword argument")
        return "PROMPT"

    def __call__(self, prompt, **kw):
        self.tensor_calls.append((prompt, kw))
        return {"input_ids": _Tensor([[1, 2, 3]]), "attention_mask": _Tensor([[1, 1, 1]])}

    def decode(self, ids, skip_special_tokens=False):
        self.decode_calls.append((list(ids), skip_special_tokens))
        return "  生成结果  "


class _FakeModel:
    def __init__(self):
        self.device = "cuda:0"
        self.eval_called = 0
        self.generate_calls = []

    def eval(self):
        self.eval_called += 1

    def generate(self, **kw):
        self.generate_calls.append(kw)
        return [[11, 12, 13, 99]]


class _FakeLock:
    def __init__(self):
        self.enter = 0
        self.exit = 0

    def __enter__(self):
        self.enter += 1
        return self

    def __exit__(self, *exc):
        self.exit += 1
        return False


def _install(monkeypatch, *, pad=None, chat_type_error=False):
    """把假 torch/peft/transformers 装进 sys.modules，返回捕获字典。"""
    calls = {"bnb": None, "auto_model": None, "adapter": None, "tokenizer": None}
    tok = _FakeTokenizer(pad=pad, chat_type_error=chat_type_error)
    model = _FakeModel()

    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "float16"
    torch_mod.inference_mode = lambda: contextlib.nullcontext()

    def _bnb(**kw):
        calls["bnb"] = kw
        return "bnb-config"

    class _AutoModel:
        @staticmethod
        def from_pretrained(name, **kw):
            calls["auto_model"] = (name, kw)
            return model

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kw):
            calls["tokenizer"] = (name, kw)
            return tok

    class _PeftModel:
        @staticmethod
        def from_pretrained(base, adapter):
            calls["adapter"] = (base, adapter)
            wrapped = _FakeModel()
            wrapped.base = base
            wrapped.adapter = adapter
            return wrapped

    transformers = types.ModuleType("transformers")
    transformers.AutoModelForImageTextToText = _AutoModel
    transformers.AutoTokenizer = _AutoTokenizer
    transformers.BitsAndBytesConfig = _bnb

    peft = types.ModuleType("peft")
    peft.PeftModel = _PeftModel

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setattr(serve, "_model", None)
    monkeypatch.setattr(serve, "_tokenizer", None)
    return {"calls": calls, "tok": tok, "model": model}


# ---------------------------------------------------------------- 常量
def test_constants():
    assert serve.MODEL_ID == "qwen35-4b-lora"
    assert serve.DEFAULT_MODEL == r"D:\Models\Qwen3.5-4B"
    assert isinstance(serve.DEFAULT_ADAPTER, type(serve.PROJECT_ROOT))
    assert serve.DEFAULT_ADAPTER.name == "qwen35_4b_lora"
    assert serve.DEFAULT_ADAPTER.parent.name == "qwen_tuning"
    assert serve.DEFAULT_ADAPTER.parent.parent.name == "models"
    assert serve.PROJECT_ROOT.name == "a-share-quant-selector"


# ---------------------------------------------------------------- load
def test_load_fills_pad_token_from_eos(monkeypatch):
    fx = _install(monkeypatch, pad=None)
    serve.load("m", None)
    assert fx["tok"].pad_token == "</s>"
    assert fx["calls"]["tokenizer"] == ("m", {"trust_remote_code": True})


def test_load_keeps_existing_pad_token(monkeypatch):
    fx = _install(monkeypatch, pad="<pad>")
    serve.load("m", None)
    assert fx["tok"].pad_token == "<pad>"


def test_load_model_kwargs(monkeypatch):
    fx = _install(monkeypatch)
    serve.load("Qwen3.5-4B", None)
    name, kw = fx["calls"]["auto_model"]
    assert name == "Qwen3.5-4B"
    assert kw["trust_remote_code"] is True
    assert kw["dtype"] == "float16"
    assert kw["device_map"] == {"": 0}
    assert kw["attn_implementation"] == "sdpa"
    assert kw["use_kernels"] is False
    assert kw["quantization_config"] == "bnb-config"


def test_load_quantization_config(monkeypatch):
    fx = _install(monkeypatch)
    serve.load("m", None)
    bnb = fx["calls"]["bnb"]
    assert bnb == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "float16",
        "bnb_4bit_use_double_quant": True,
    }


def test_load_applies_adapter(monkeypatch):
    fx = _install(monkeypatch)
    serve.load("m", "ADAPTER_DIR")
    base, adapter = fx["calls"]["adapter"]
    assert base is fx["model"] and adapter == "ADAPTER_DIR"
    assert serve._model is not fx["model"]
    assert serve._model.base is fx["model"]
    assert serve._model.adapter == "ADAPTER_DIR"
    # 适配器包完仍要对包好的模型 eval，而不是对裸基座
    assert serve._model.eval_called == 1
    assert fx["model"].eval_called == 0


@pytest.mark.parametrize("adapter", [None, ""])
def test_load_skips_adapter(monkeypatch, adapter):
    fx = _install(monkeypatch)
    serve.load("m", adapter)
    assert fx["calls"]["adapter"] is None
    assert serve._model is fx["model"]


def test_load_always_evals_and_sets_globals(monkeypatch):
    fx = _install(monkeypatch)
    serve.load("m", None)
    assert fx["model"].eval_called == 1
    assert serve._model is fx["model"]
    assert serve._tokenizer is fx["tok"]


# ---------------------------------------------------------------- generate
def _generate_setup(monkeypatch, **kw):
    fx = _install(monkeypatch, **kw)
    lock = _FakeLock()
    monkeypatch.setattr(serve, "_lock", lock)
    serve._tokenizer = fx["tok"]
    serve._model = fx["model"]
    return fx, lock


def test_generate_template_and_tensor_kwargs(monkeypatch):
    fx, _ = _generate_setup(monkeypatch)
    serve.generate([{"role": "user", "content": "hi"}], 64, 0.7)
    messages, tkw = fx["tok"].template_calls[0]
    assert messages == [{"role": "user", "content": "hi"}]
    assert tkw == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    prompt, ckw = fx["tok"].tensor_calls[0]
    assert prompt == "PROMPT"
    assert ckw == {"return_tensors": "pt", "truncation": True, "max_length": 3072}


def test_generate_template_falls_back_without_enable_thinking(monkeypatch):
    fx, _ = _generate_setup(monkeypatch, chat_type_error=True)
    serve.generate([{"role": "user", "content": "hi"}], 8, 0.0)
    assert len(fx["tok"].template_calls) == 2
    assert "enable_thinking" in fx["tok"].template_calls[0][1]
    assert "enable_thinking" not in fx["tok"].template_calls[1][1]
    assert fx["tok"].template_calls[1][1]["add_generation_prompt"] is True


def test_generate_sampling_params(monkeypatch):
    fx, _ = _generate_setup(monkeypatch)
    serve.generate([{"role": "user", "content": "hi"}], 128, 0.7)
    kw = fx["model"].generate_calls[0]
    assert kw["max_new_tokens"] == 128
    assert kw["do_sample"] is True
    assert kw["temperature"] == pytest.approx(0.7)
    assert kw["repetition_penalty"] == pytest.approx(1.08)
    assert kw["eos_token_id"] == 2
    assert kw["pad_token_id"] == 2
    assert kw["stop_strings"] == ["\nuser", "\nassistant"]
    assert kw["tokenizer"] is fx["tok"]


def test_generate_happy_temperature_clamped(monkeypatch):
    fx, _ = _generate_setup(monkeypatch)
    serve.generate([{"role": "user", "content": "hi"}], 8, 0.0)
    kw = fx["model"].generate_calls[0]
    assert kw["do_sample"] is False
    assert kw["temperature"] == pytest.approx(1e-5)


def test_generate_negative_temperature_clamped(monkeypatch):
    fx, _ = _generate_setup(monkeypatch)
    serve.generate([{"role": "user", "content": "hi"}], 8, -3.0)
    assert fx["model"].generate_calls[0]["temperature"] == pytest.approx(1e-5)


def test_generate_slices_output_and_decodes(monkeypatch):
    fx, _ = _generate_setup(monkeypatch)
    out = serve.generate([{"role": "user", "content": "hi"}], 8, 0.2)
    assert out == "生成结果"
    ids, skip = fx["tok"].decode_calls[0]
    assert ids == [99]
    assert skip is True


def test_generate_moves_inputs_to_model_device(monkeypatch):
    fx, _ = _generate_setup(monkeypatch)
    serve.generate([{"role": "user", "content": "hi"}], 8, 0.2)
    kw = fx["model"].generate_calls[0]
    assert kw["input_ids"].device == "cuda:0"
    assert kw["attention_mask"].device == "cuda:0"


def test_generate_holds_lock(monkeypatch):
    fx, lock = _generate_setup(monkeypatch)
    serve.generate([{"role": "user", "content": "hi"}], 8, 0.2)
    assert lock.enter == 1
    assert lock.exit == 1
