"""qwen_tuning.model_probe 的纯函数单测（不需要 GPU / 模型）。"""
from __future__ import annotations

import json

import pytest

from qwen_tuning import model_probe as mp
from qwen_tuning.tasks import parse_json_object as mp_parse_json


def test_score_json_outputs_counts_only_parseable_dicts():
    records = [
        {"parsed": {"a": 1}, "schema_ok": True},
        {"parsed": {"a": 2}, "schema_ok": False},
        {"parsed": None, "schema_ok": None},
        {"parsed": None, "schema_ok": None},
    ]
    out = mp.score_json_outputs(records)
    assert out["n"] == 4
    assert out["json_valid"] == 2
    assert out["json_valid_rate"] == 0.5
    assert out["schema_pass"] == 1
    assert out["schema_pass_rate"] == 0.25


def test_score_json_outputs_empty_is_zero_not_nan():
    out = mp.score_json_outputs([])
    assert out["json_valid_rate"] == 0.0 and out["schema_pass_rate"] == 0.0


def test_score_tool_output_requires_name_args_and_fragment():
    ok = mp.score_tool_output(
        [{"name": "tdx_quote", "arguments": {"code": "600519"}}],
        "tdx_quote", ("code",), {"code": "600519"},
    )
    assert ok["ok"] is True

    wrong_name = mp.score_tool_output(
        [{"name": "tdx_kline", "arguments": {"code": "600519"}}],
        "tdx_quote", ("code",), {},
    )
    assert wrong_name["ok"] is False

    missing = mp.score_tool_output([{"name": "tdx_quote", "arguments": {}}], "tdx_quote", ("code",), {})
    assert missing["ok"] is False and "code" in missing["detail"]

    bad_value = mp.score_tool_output(
        [{"name": "tdx_quote", "arguments": {"code": "000001"}}],
        "tdx_quote", ("code",), {"code": "600519"},
    )
    assert bad_value["ok"] is False

    assert mp.score_tool_output([], "tdx_quote", ("code",), {})["ok"] is False


def test_values_match_numeric_tolerance_and_string_normalization():
    assert mp.values_match(3.5e8, 350000000.0) is True
    assert mp.values_match(100.0, 100.5) is True
    assert mp.values_match(100.0, 130.0) is False
    assert mp.values_match("Major_Contract", " major_contract ") is True
    assert mp.values_match(None, 1) is False


def test_extraction_f1_micro_average():
    records = [
        {"gold": {"event_type": "major_contract", "amount_yuan": 3.5e8, "ratio_pct": None},
         "pred": {"event_type": "major_contract", "amount_yuan": 350000000.0, "ratio_pct": 1.0}},
        {"gold": {"event_type": "buyback", "direction": 1},
         "pred": {"event_type": "dividend", "direction": 1}},
    ]
    out = mp.extraction_f1(records)
    # 金标非空 4 个字段；预测给出 4 个；命中 3 个
    assert out["gold_fields"] == 4
    assert out["pred_fields"] == 4
    assert out["tp"] == 3
    assert out["precision"] == 0.75 and out["recall"] == 0.75 and out["f1"] == 0.75


def test_extraction_f1_handles_missing_prediction():
    out = mp.extraction_f1([{"gold": {"event_type": "buyback"}, "pred": None}])
    assert out["tp"] == 0 and out["recall"] == 0.0 and out["f1"] == 0.0


def test_resolve_adapter_falls_back_when_missing(tmp_path):
    missing, flag = mp.resolve_adapter(tmp_path / "nope")
    assert missing is None and flag is False
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA"}), encoding="utf-8")
    found, flag2 = mp.resolve_adapter(adapter_dir)
    assert found == str(adapter_dir) and flag2 is True


def test_build_json_tasks_skips_rows_without_messages():
    rows = [{"task": "kb_qa", "messages": [{"role": "user", "content": "x"}]}, {"task": "kb_qa"}]
    tasks = mp.build_json_tasks(rows)
    assert len(tasks) == 1 and tasks[0]["kind"] == "json" and tasks[0]["task"] == "kb_qa"


def test_build_extract_tasks_parses_gold_and_respects_limit():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    rows = [
        {"task": "announcement_extract",
         "messages": msgs + [{"role": "assistant", "content": json.dumps({"event_type": "buyback"})}]},
        {"task": "announcement_extract",
         "messages": msgs + [{"role": "assistant", "content": "not json"}]},
        {"task": "kb_qa", "messages": msgs + [{"role": "assistant", "content": "{}"}]},
    ]
    tasks = mp.build_extract_tasks(rows, limit=5)
    assert len(tasks) == 1
    assert tasks[0]["gold"] == {"event_type": "buyback"}
    assert tasks[0]["messages"][-1]["role"] == "user"
    assert mp.build_extract_tasks(rows, limit=1)[0]["kind"] == "extract"


def test_build_tool_tasks_injects_catalog_and_limit():
    tasks = mp.build_tool_tasks(limit=3)
    assert len(tasks) == 3
    assert tasks[0]["kind"] == "tool"
    system = tasks[0]["messages"][0]["content"]
    assert "<tool_call>" in system and "tdx_quote" in system


def test_classify_json_failure_truncated_is_distinguished_from_other_breakage():
    """截断（撞 max_new_tokens）是首要怀疑对象，必须和引号/逗号问题分开。"""
    assert mp.classify_json_failure("") == "empty"
    assert mp.classify_json_failure("好的，我来看一下这只股票。") == "no_object"
    # 尾部没闭合，即便引号也没闭合，也归 truncated —— 因为根因是预算
    assert mp.classify_json_failure('{"event_type": "buyback", "amount_yu') == "truncated"
    # 括号闭合但字符串悬空
    assert mp.classify_json_failure('{"a": "oops}') == "unterminated_string"
    assert mp.classify_json_failure('{"a": 1,}') == "trailing_comma"
    assert mp.classify_json_failure("{'a': 1}") == "single_quotes"
    assert mp.classify_json_failure('{"a": 1}') == "other"


def test_classify_json_failure_ignores_markdown_fence():
    body = '```json\n{"event_type": "buyback"\n```'
    assert mp.classify_json_failure(body) == "truncated"
    assert mp.classify_json_failure('```json\n{"a": 1}\n```') == "other"


def test_summarize_failures_counts_by_reason():
    rows = [{"reason": "truncated"}, {"reason": "truncated"}, {"reason": "single_quotes"}, {}]
    assert mp.summarize_failures(rows) == {"truncated": 2, "single_quotes": 1, "other": 1}


def test_output_budget_json_gets_own_larger_budget():
    """json 类装不下金标会被判 truncate，属于评测协议自身的坑，必须能单独给预算。"""
    assert mp.output_budget({"kind": "json"}, 192, 448) == 448
    assert mp.output_budget({"kind": "json"}, 192, None) == 192
    assert mp.output_budget({"kind": "json"}, 512, 448) == 512
    assert mp.output_budget({"kind": "extract"}, 192) == 420
    assert mp.output_budget({"kind": "tool"}, 192, 448) == 192


def test_score_outputs_attaches_failures_without_changing_headline_numbers():
    """失败要留原始片段和归因，但三个头条数字的口径不能变。"""
    tasks = [
        {"kind": "json", "task": "kb_qa", "messages": []},
        {"kind": "json", "task": "kb_qa", "messages": []},
    ]
    outputs = ['{"answer": "ok"}', '{"answer": "被截断的']
    result = mp.score_outputs(
        tasks, outputs,
        parse_json=mp_parse_json, validate=lambda task, obj: [],
        parse_tool_calls=lambda text: [],
    )
    assert result["json"]["json_valid"] == 1
    assert result["json"]["json_valid_rate"] == 0.5
    assert result["json"]["fail_reasons"] == {"truncated": 1}
    assert result["json"]["failures"][0]["raw"].startswith('{"answer"')
    assert result["counts"] == {"json": 2, "tool": 0, "extract": 0}


def test_format_summary_shows_fail_reason_line_only_when_failures_exist():
    result = {
        "model": {"adapter": None, "base": "b"},
        "json": {"n": 2, "json_valid": 1, "json_valid_rate": 0.5,
                 "schema_pass": 1, "schema_pass_rate": 0.5,
                 "fail_reasons": {"truncated": 1}},
        "tool": {"n": 0, "ok": 0, "ok_rate": 0.0},
        "extract": {"n": 0, "f1": 0.0, "precision": 0.0, "recall": 0.0},
        "determinism": {"checked": 0, "identical": 0},
    }
    text = mp.format_summary(result)
    assert "失败归因: truncated×1" in text
    result["json"]["fail_reasons"] = {}
    assert "失败归因" not in mp.format_summary(result)
