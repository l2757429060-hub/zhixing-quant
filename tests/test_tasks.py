"""qwen_tuning/tasks.py 单测：四个校验器、解析器与任务注册表。

只测结构/取值边界，不涉及模型。表达式校验走真实白名单（factor_discovery）。
"""
from __future__ import annotations

import pytest

from qwen_tuning import tasks as t


def _ann(**kw):
    base = {
        "event_type": "buyback", "direction": 1, "strength": 0.5, "confidence": 0.6,
        "amount_yuan": 1.0e8, "ratio_pct": 2.0, "horizon_days": 30,
        "horizon_derived": False, "summary": "回购",
    }
    base.update(kw)
    return base


# ---------------------------------------------------------------- 注册表
def test_task_ids_and_spec_fields():
    assert t.TASK_IDS == ("kb_qa", "announcement_extract", "ai_review", "factor_expr")
    for tid, spec in t.TASKS.items():
        assert spec.task_id == tid
        assert tid in spec.system_prompt
        assert spec.validator is not None


def test_validate_output_unknown_task_raises():
    with pytest.raises(KeyError, match="未知任务"):
        t.validate_output("nope", {})


def test_validate_output_delegates(monkeypatch):
    monkeypatch.setitem(t._TASKS, "fake", t.TaskSpec("fake", "", "", lambda o: ["e"], ""))
    assert t.validate_output("fake", {}) == ["e"]


# ---------------------------------------------------------------- kb_qa
def test_kb_qa_ok():
    assert t.validate_kb_qa({"answer": "a", "sources": ["x.md"]}) == []
    assert t.validate_kb_qa({"answer": "a", "sources": []}) == []


@pytest.mark.parametrize("obj,msg", [
    (["a"], "根节点必须是对象"),
    ({"answer": "   ", "sources": []}, "answer 必须是非空字符串"),
    ({"answer": "a", "sources": "x"}, "sources 必须是字符串数组"),
    ({"answer": "a", "sources": ["x", 1]}, "sources 必须是字符串数组"),
    ({}, "answer 必须是非空字符串"),
])
def test_kb_qa_errors(obj, msg):
    assert any(msg in e for e in t.validate_kb_qa(obj))


# ---------------------------------------------------------------- announcement
def test_announcement_ok():
    assert t.validate_announcement(_ann()) == []
    assert t.validate_announcement(_ann(amount_yuan=None, ratio_pct=None)) == []


def test_announcement_root_type():
    assert t.validate_announcement("x") == ["根节点必须是对象"]


def test_announcement_missing_fields_listed():
    errs = t.validate_announcement({})
    assert any("缺少字段 event_type" in e for e in errs)
    assert any("缺少字段 summary" in e for e in errs)


@pytest.mark.parametrize("kw,frag", [
    ({"event_type": "unknown_type"}, "event_type 不在允许枚举内"),
    ({"event_type": ""}, "event_type 必须是非空字符串"),
    ({"direction": 2}, "direction 必须是 -1/0/1"),
    ({"strength": 1.5}, "strength 必须是 0~1 的数字"),
    ({"confidence": -0.1}, "confidence 必须是 0~1 的数字"),
    ({"strength": True}, "strength 必须是 0~1 的数字"),
    ({"amount_yuan": "100"}, "amount_yuan 必须是数字或 null"),
    ({"ratio_pct": []}, "ratio_pct 必须是数字或 null"),
    ({"horizon_days": 0}, "horizon_days 必须是 1~120 的整数"),
    ({"horizon_days": 121}, "horizon_days 必须是 1~120 的整数"),
    ({"horizon_days": "30"}, "horizon_days 必须是 1~120 的整数"),
    ({"summary": "x" * 61}, "summary 必须是 1~60 字字符串"),
    ({"summary": " "}, "summary 必须是 1~60 字字符串"),
])
def test_announcement_boundaries(kw, frag):
    assert any(frag in e for e in t.validate_announcement(_ann(**kw)))


def test_announcement_horizon_null_allowed():
    """q-457：规范冲突修好后，原文没写期限要能合法填 null，不再被逼着编整数。"""
    assert t.validate_announcement(_ann(horizon_days=None)) == []
    assert t.validate_announcement(_ann(horizon_days=None, horizon_derived=False)) == []


def test_announcement_horizon_null_derived_contradiction():
    errs = t.validate_announcement(_ann(horizon_days=None, horizon_derived=True))
    assert any("horizon_days 为 null 时 horizon_derived 不能为 true" in e for e in errs)


def test_announcement_horizon_bool_rejected():
    # 以前 isinstance(True, int) 把 true 当成 1 放行；布尔不是天数
    assert any("horizon_days 必须是 1~120 的整数或 null"
               in e for e in t.validate_announcement(_ann(horizon_days=True)))


def test_announcement_horizon_derived_must_be_bool():
    errs = t.validate_announcement(_ann(horizon_derived="yes"))
    assert any("horizon_derived 必须是布尔值" in e for e in errs)


def test_announcement_prompt_states_null_and_derived():
    """提示词本身不能再自相矛盾：既要提 null，也不能再教「拿不准就写 30」。"""
    prompt = t.TASKS["announcement_extract"].system_prompt
    flat = prompt.replace(" ", "").replace("\n", "")
    assert "horizon_days\":1~120的整数或null" in flat
    assert "horizon_derived" in prompt
    assert "拿不准就写 30" not in prompt
    assert "不要按事件类型套默认数" in prompt


def test_announcement_all_enum_values_ok():
    for et in ("buyback", "shareholder_increase", "shareholder_decrease",
               "earnings_forecast", "major_contract", "dividend", "suspension", "other"):
        assert t.validate_announcement(_ann(event_type=et)) == []


# ---------------------------------------------------------------- ai_review
def test_ai_review_ok():
    assert t.validate_ai_review({"confidence": 50, "veto": False, "boost": False,
                                 "reason": "中性"}) == []


@pytest.mark.parametrize("obj,frag", [
    ([], "根节点必须是对象"),
    ({"confidence": True, "veto": False, "boost": False, "reason": "r"},
     "confidence 必须是 0~100 的整数"),
    ({"confidence": 101, "veto": False, "boost": False, "reason": "r"},
     "confidence 必须是 0~100 的整数"),
    ({"confidence": 50, "veto": "no", "boost": False, "reason": "r"}, "veto 必须是布尔值"),
    ({"confidence": 50, "veto": False, "boost": 1, "reason": "r"}, "boost 必须是布尔值"),
    ({"confidence": 50, "veto": False, "boost": False, "reason": "r" * 61},
     "reason 必须是 1~60 字字符串"),
    ({"confidence": 50, "veto": True, "boost": True, "reason": "r"},
     "veto 与 boost 不能同时为 true"),
])
def test_ai_review_boundaries(obj, frag):
    assert any(frag in e for e in t.validate_ai_review(obj))


# ---------------------------------------------------------------- factor_expr
def _factor(**kw):
    base = {"name": "rev20", "hypothesis": "超跌反转",
            "expression": "-pct_change(close,20)", "direction": 1,
            "rationale": "跌幅越大反弹概率越高"}
    base.update(kw)
    return base


def test_factor_ok():
    assert t.validate_factor_expr(_factor()) == []


@pytest.mark.parametrize("kw,frag", [
    ({"name": ""}, "name 必须是非空字符串"),
    ({"hypothesis": " "}, "hypothesis 必须是非空字符串"),
    ({"rationale": ""}, "rationale 必须是非空字符串"),
    ({"direction": 0}, "direction 必须是 -1 或 1"),
    ({"direction": -1}, ""),
])
def test_factor_field_errors(kw, frag):
    errs = t.validate_factor_expr(_factor(**kw))
    if frag:
        assert any(frag in e for e in errs)


def test_factor_rejects_non_whitelisted_expression():
    errs = t.validate_factor_expr(_factor(expression="__import__('os')"))
    assert any("expression 未通过白名单校验" in e for e in errs)


def test_factor_root_type():
    assert t.validate_factor_expr(None) == ["根节点必须是对象"]


# ---------------------------------------------------------------- 转义
def test_escape_controls_inside_string_only():
    raw = '{"a": "x\ny", "b": 1}'
    assert t._escape_ctrl_in_strings(raw) == '{"a": "x\\ny", "b": 1}'


def test_escape_tabs_and_cr():
    assert t._escape_ctrl_in_strings('{"a": "x\ty\r"}') == '{"a": "x\\ty\\r"}'


def test_escape_keeps_escaped_quotes():
    raw = '{"a": "he said \\"hi\\""}'
    assert t._escape_ctrl_in_strings(raw) == raw


def test_escape_leaves_newline_outside_string():
    assert t._escape_ctrl_in_strings('{"a": 1}\n') == '{"a": 1}\n'


# ---------------------------------------------------------------- parse_json_object
def test_parse_plain_object():
    assert t.parse_json_object('{"a": 1}') == {"a": 1}


def test_parse_fenced_json():
    assert t.parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert t.parse_json_object('```\n{"a": 2}\n```') == {"a": 2}


def test_parse_with_prose_around():
    assert t.parse_json_object('结果如下：{"a": 1} 以上。') == {"a": 1}


def test_parse_nested_object():
    assert t.parse_json_object('{"a": {"b": [1, 2]}}') == {"a": {"b": [1, 2]}}


def test_parse_raw_newline_in_string_is_repaired():
    assert t.parse_json_object('{"answer": "第一行\n第二行"}') == {"answer": "第一行\n第二行"}


def test_parse_empty_raises():
    with pytest.raises(ValueError, match="输出为空"):
        t.parse_json_object("   ")


def test_parse_garbage_raises_with_preview():
    with pytest.raises(ValueError, match="不是合法 JSON"):
        t.parse_json_object("no json here")


def test_parse_array_is_returned_as_is():
    # 现状：函数名说 object，但数组也能解析成功并原样返回
    assert t.parse_json_object("[1, 2]") == [1, 2]
