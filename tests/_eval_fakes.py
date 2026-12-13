"""qwen_tuning/evaluate.py 测试用的假运行时：不加载模型、不联网、不需要 CUDA。

被 test_evaluate.py 与 test_evaluate_flow.py 共用；pytest 会把这个目录放进 sys.path，
所以这里用顶层模块名导入，不需要 tests 包。
"""
from __future__ import annotations

import contextlib
import sys
import types
from types import SimpleNamespace

from qwen_tuning import tasks as tasks_mod


class _Ids:
    def __init__(self, n: int) -> None:
        self.shape = (1, n)


class _Inputs(dict):
    def to(self, device):  # noqa: ANN001, ANN201
        self.device = device
        return self


class FakeTokenizer:
    def __init__(self, text: str = '{"name": "x"}', texts=None, *,
                 fail_thinking: bool = False) -> None:
        self.eos_token_id = 7
        self.pad_token = "<pad>"
        self.text = text
        self.texts = list(texts) if texts is not None else None
        self._n = 0
        self.fail_thinking = fail_thinking
        self.template_calls: list[dict] = []
        self.decode_calls: list[list] = []
        self.last_inputs = None

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):  # noqa: ANN001, ANN201
        self.template_calls.append({"msgs": [dict(m) for m in msgs], "kw": dict(kw)})
        if self.fail_thinking and "enable_thinking" in kw:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        return "PROMPT"

    def __call__(self, prompt, return_tensors="pt"):  # noqa: ANN001, ANN201
        self.prompt_text = prompt
        self.last_inputs = _Inputs(input_ids=_Ids(3))
        return self.last_inputs

    def decode(self, ids, skip_special_tokens=True):  # noqa: ANN001, ANN201
        self.decode_calls.append(list(ids))
        if self.texts:
            out = self.texts[min(self._n, len(self.texts) - 1)]
        else:
            out = self.text
        self._n += 1
        return out


class FakeModel:
    device = "cuda:0"

    def __init__(self, tokens=(("t0", "t1", "t2", "t3", "t4"),)) -> None:
        self.tokens = [list(t) for t in tokens]
        self.calls: list[dict] = []
        self.eval_called = False

    def generate(self, **kw):  # noqa: ANN003, ANN201
        self.calls.append(kw)
        idx = min(len(self.calls) - 1, len(self.tokens) - 1)
        return [list(self.tokens[idx])]

    def eval(self):  # noqa: ANN201
        self.eval_called = True
        return self


def _fake_torch(cuda: bool = True):
    mod = types.ModuleType("torch")
    mod.cuda = SimpleNamespace(is_available=lambda: cuda)
    mod.float16 = "float16"
    mod.no_grad = contextlib.nullcontext
    return mod


def patch_runtime(monkeypatch, tokenizer=None, model=None, cuda: bool = True):
    """把 torch / transformers / peft 换成假模块，返回 (tokenizer, model)。"""
    tok = tokenizer or FakeTokenizer()
    mdl = model or FakeModel()
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: tok)
    tf.AutoModelForImageTextToText = SimpleNamespace(from_pretrained=lambda *a, **k: mdl)
    tf.BitsAndBytesConfig = lambda **k: dict(k)
    peft = types.ModuleType("peft")
    peft.PeftModel = SimpleNamespace(
        from_pretrained=lambda m, a: SimpleNamespace(base=m, adapter=a)
    )
    for name, mod in (("torch", _fake_torch(cuda)), ("transformers", tf), ("peft", peft)):
        monkeypatch.setitem(sys.modules, name, mod)
    return tok, mdl


def wire_tasks(monkeypatch, live: str = "LIVE"):
    """替换 TASKS / parse_json_object / validate_output，避免依赖真实题库内容。"""
    monkeypatch.setattr(tasks_mod, "TASKS", {
        "factor_expr": SimpleNamespace(system_prompt=live),
        "db_query": SimpleNamespace(system_prompt="SQL"),
    })
    monkeypatch.setattr(tasks_mod, "parse_json_object", lambda text: __import__("json").loads(text))

    def _validate(task, obj):
        return [] if obj.get("ok") else ["missing ok"]

    monkeypatch.setattr(tasks_mod, "validate_output", _validate)
