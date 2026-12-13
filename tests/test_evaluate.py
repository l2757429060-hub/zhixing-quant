"""qwen_tuning/evaluate.py 单测（一）：读集、生成后处理、指纹与新表达式判重。

全部离线：假 tokenizer / 假模型顶替（见 tests/_eval_fakes.py），不加载权重、不联网。
"""
from __future__ import annotations

import json

import pytest

from tests._eval_fakes import FakeTokenizer, patch_runtime
from qwen_tuning import evaluate as ev
from qwen_tuning import tasks as tasks_mod


# ---------------------------------------------------------------- _read_jsonl
def test_read_jsonl_skips_blank_lines(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"a": 1}\n\n  \n{"a": 2}\n', encoding="utf-8")
    assert ev._read_jsonl(p) == [{"a": 1}, {"a": 2}]


def test_read_jsonl_limit_stops_early(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("\n".join(json.dumps({"i": i}) for i in range(10)), encoding="utf-8")
    assert len(ev._read_jsonl(p, limit=3)) == 3


def test_read_jsonl_bad_line_raises(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"a": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        ev._read_jsonl(p)


# ---------------------------------------------------------------- _generate
def test_generate_drops_trailing_assistant(monkeypatch):
    tok, model = patch_runtime(monkeypatch)
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "old answer"},
    ]
    ev._generate(model, tok, msgs, 64)
    assert [m["role"] for m in tok.template_calls[0]["msgs"]] == ["system", "user"]


def test_generate_keeps_mid_history_assistant(monkeypatch):
    tok, model = patch_runtime(monkeypatch)
    msgs = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
    ]
    ev._generate(model, tok, msgs, 64)
    assert len(tok.template_calls[0]["msgs"]) == 3


def test_generate_falls_back_without_enable_thinking(monkeypatch):
    tok, model = patch_runtime(monkeypatch, tokenizer=FakeTokenizer(fail_thinking=True))
    ev._generate(model, tok, [{"role": "user", "content": "u"}], 64)
    assert len(tok.template_calls) == 2
    assert "enable_thinking" in tok.template_calls[0]["kw"]
    assert "enable_thinking" not in tok.template_calls[1]["kw"]


def test_generate_passes_eos_and_pad_and_max_new(monkeypatch):
    tok, model = patch_runtime(monkeypatch)
    ev._generate(model, tok, [{"role": "user", "content": "u"}], 77)
    call = model.calls[0]
    assert call["max_new_tokens"] == 77
    assert call["do_sample"] is False
    assert call["eos_token_id"] == tok.eos_token_id
    assert call["pad_token_id"] == tok.eos_token_id


def test_generate_moves_inputs_to_model_device(monkeypatch):
    tok, model = patch_runtime(monkeypatch)
    ev._generate(model, tok, [{"role": "user", "content": "u"}], 8)
    assert tok.last_inputs.device == "cuda:0"


def test_generate_slices_prompt_tokens(monkeypatch):
    tok, model = patch_runtime(monkeypatch)
    ev._generate(model, tok, [{"role": "user", "content": "u"}], 8)
    assert tok.decode_calls[0] == ["t3", "t4"]


@pytest.mark.parametrize("marker", ["<|im_end|>", "<|endoftext|>", "\nuser\n", "\nassistant\n"])
def test_generate_truncates_continuation(monkeypatch, marker):
    tok = FakeTokenizer(text=f'{{"k": 1}}{marker}garbage')
    _, model = patch_runtime(monkeypatch, tokenizer=tok)
    out = ev._generate(model, tok, [{"role": "user", "content": "u"}], 8)
    assert out == '{"k": 1}'


def test_generate_keeps_text_when_marker_at_start(monkeypatch):
    tok = FakeTokenizer(text="<|im_end|>tail")
    _, model = patch_runtime(monkeypatch, tokenizer=tok)
    out = ev._generate(model, tok, [{"role": "user", "content": "u"}], 8)
    assert out == "<|im_end|>tail"


# ---------------------------------------------------------------- 指纹
def test_prompt_fingerprint_is_short_sha1():
    fp = ev.prompt_fingerprint()
    assert len(fp) == 16
    assert all(c in "0123456789abcdef" for c in fp)
    assert fp == ev.prompt_fingerprint()


def test_prompt_fingerprint_changes_with_prompt(monkeypatch):
    from types import SimpleNamespace

    base = {
        "t1": SimpleNamespace(system_prompt="A"),
        "t2": SimpleNamespace(system_prompt="B"),
    }
    monkeypatch.setattr(tasks_mod, "TASKS", dict(base))
    fp1 = ev.prompt_fingerprint()
    monkeypatch.setattr(tasks_mod, "TASKS", {**base, "t1": SimpleNamespace(system_prompt="A2")})
    assert ev.prompt_fingerprint() != fp1


def test_eval_set_meta_missing_file(tmp_path):
    meta = ev.eval_set_meta(tmp_path / "nope.jsonl")
    assert meta == {"path": "nope.jsonl", "n": 0, "sha1": ""}


def test_eval_set_meta_counts_nonblank_lines(tmp_path):
    p = tmp_path / "val.jsonl"
    p.write_text('{"a":1}\n\n{"a":2}\n', encoding="utf-8")
    meta = ev.eval_set_meta(p)
    assert meta["path"] == "val.jsonl"
    assert meta["n"] == 2
    assert len(meta["sha1"]) == 16


def test_eval_set_meta_sha_tracks_bytes(tmp_path):
    p = tmp_path / "val.jsonl"
    p.write_text('{"a":1}\n', encoding="utf-8")
    first = ev.eval_set_meta(p)["sha1"]
    p.write_text('{"a":2}\n', encoding="utf-8")
    assert ev.eval_set_meta(p)["sha1"] != first


def test_eval_set_meta_tolerates_non_utf8(tmp_path):
    p = tmp_path / "val.jsonl"
    p.write_bytes(b'{"a":1}\n\xff\xfe\n')
    assert ev.eval_set_meta(p)["n"] == 2


# ---------------------------------------------------------------- _load_seen
def test_load_seen_none_and_missing(tmp_path):
    assert ev._load_seen(None) == (set(), set())
    assert ev._load_seen(tmp_path / "nope.json") == (set(), set())


def test_load_seen_json_array(tmp_path):
    p = tmp_path / "seen.json"
    p.write_text(json.dumps(["rank(close)", "  ", "mean(volume,5)"]), encoding="utf-8")
    structs, exprs = ev._load_seen(p)
    assert len(exprs) == 2
    assert len(structs) == 2


def test_load_seen_jsonl_dicts(tmp_path):
    p = tmp_path / "seen.jsonl"
    p.write_text('\n'.join([
        json.dumps({"expression": "rank(close)"}),
        json.dumps({"name": "no expr"}),
        json.dumps({"expression": "mean(volume,5)"}),
    ]), encoding="utf-8")
    _, exprs = ev._load_seen(p)
    assert len(exprs) == 2


def test_load_seen_jsonl_plain_and_broken_lines(tmp_path):
    p = tmp_path / "seen.jsonl"
    p.write_text("rank(close)\n{bad json\n\nstd(ret,20)\n", encoding="utf-8")
    _, exprs = ev._load_seen(p)
    assert len(exprs) == 3


def test_load_seen_dedupes_same_expression(tmp_path):
    p = tmp_path / "seen.json"
    p.write_text(json.dumps(["rank( close )", "rank(close)"]), encoding="utf-8")
    structs, exprs = ev._load_seen(p)
    assert len(exprs) == 1
    assert len(structs) == 1
