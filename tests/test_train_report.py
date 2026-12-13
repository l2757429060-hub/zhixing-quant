"""qwen_tuning.train_report 的离线单测：全部用临时目录与字符串，不读真实 run 目录。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_tuning import train_report as tr


# ---------- 基础读取 ----------

def test_read_json_missing_and_broken(tmp_path):
    assert tr._read_json(tmp_path / "none.json") is None
    (tmp_path / "bad.json").write_text("{oops", encoding="utf-8")
    assert tr._read_json(tmp_path / "bad.json") is None


def test_read_json_ok(tmp_path):
    (tmp_path / "a.json").write_text('{"x":1}', encoding="utf-8")
    assert tr._read_json(tmp_path / "a.json") == {"x": 1}


def test_read_jsonl_skips_blank_and_bad(tmp_path):
    assert tr._read_jsonl(tmp_path / "none.jsonl") == []
    path = tmp_path / "a.jsonl"
    path.write_text('{"a":1}\n\nnot-json\n{"b":2}\n', encoding="utf-8")
    assert tr._read_jsonl(path) == [{"a": 1}, {"b": 2}]


# ---------- JSON 抽取 ----------

def test_extract_plain_object():
    assert tr._extract_json_object('{"expression":"x"}') == {"expression": "x"}


def test_extract_strips_code_fence():
    text = '```json\n{"expression": "x"}\n```'
    assert tr._extract_json_object(text) == {"expression": "x"}


def test_extract_ignores_prose_around_object():
    text = '好的，结果如下：{"expression": "x", "note": "前{后}"} 希望有帮助'
    assert tr._extract_json_object(text) == {"expression": "x", "note": "前{后}"}


def test_extract_nested_braces_and_escaped_quotes():
    text = '{"a": {"b": 1}, "c": "say \\"hi\\" }"}'
    assert tr._extract_json_object(text) == {"a": {"b": 1}, "c": 'say "hi" }'}


def test_extract_unbalanced_returns_none():
    assert tr._extract_json_object('{"a": 1') is None
    assert tr._extract_json_object("no object here") is None
    assert tr._extract_json_object("") is None


def test_extract_scalar_json_returns_none():
    # [] / 数字不是 dict，_extract 只找 {，故返回 None
    assert tr._extract_json_object("[1,2]") is None


# ---------- 因子解析 ----------

def _row(answer: str, task: str = "factor_expr") -> dict:
    return {"task": task, "messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": answer},
    ]}


def test_parse_factors_dedupes_and_keeps_order(tmp_path):
    path = tmp_path / "train_round_01.jsonl"
    rows = [
        _row('{"name":"动量","expression":"ts_mean(close,20)","direction":1}'),
        _row('{"name":"动量2","expression":"ts_mean(close,20)","direction":1}'),  # 同表达式去重
        _row('{"name":"反转","expression":"-pct_change(close,5)","direction":-1}'),
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    got = tr.parse_factors(path)
    assert [f["expression"] for f in got] == ["ts_mean(close,20)", "-pct_change(close,5)"]
    assert got[0]["name"] == "动量" and got[0]["direction"] == 1
    assert got[1]["direction"] == -1


def test_parse_factors_skips_other_tasks_and_empty_answer(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
        _row('{"expression":"x"}', task="kb_qa"),
        _row("没有 JSON 的回答"),
        _row('{"name":"无表达式"}'),
        _row('{"expression":"ok"}'),
    ]), encoding="utf-8")
    assert [f["expression"] for f in tr.parse_factors(path)] == ["ok"]


def test_parse_factors_defaults_and_direction_normalization(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
        _row('{"expression":"a","direction":"true"}'),
        _row('{"expression":"b","direction":"1.0"}'),
        _row('{"expression":"c","direction":0}'),
        _row('{"expression":"d"}'),
        _row('{"expression":"  e  ","name":"  "}'),
    ]), encoding="utf-8")
    got = tr.parse_factors(path)
    assert [f["direction"] for f in got] == [1, 1, -1, -1, -1]
    assert got[-1]["expression"] == "e"
    # 纯空白 name 当前实现 strip 成空串（只有 None/缺字段才写“(未命名)”）：按现状钉住，不改被测模块
    assert got[-1]["name"] == ""


def test_parse_factors_uses_last_assistant_and_fenced_json(tmp_path):
    path = tmp_path / "t.jsonl"
    row = {"task": "factor_expr", "messages": [
        {"role": "assistant", "content": '{"expression":"old"}'},
        {"role": "assistant", "content": '```json\n{"expression":"new"}\n```'},
    ]}
    path.write_text(json.dumps(row), encoding="utf-8")
    assert [f["expression"] for f in tr.parse_factors(path)] == ["new"]


# ---------- 单轮装载 ----------

def test_load_round_prefers_eval_file_and_falls_back(tmp_path):
    row = {"round": 3, "teacher_samples": 5, "elapsed_s": 60.0, "promoted": 1,
           "baseline_score": 0.5, "eval": {"schema_rate": 0.7, "json_rate": 0.9},
           "score": {"score": 0.66}, "quality": {"quality_mean": 0.4}}
    (tmp_path / "eval_round_03.json").write_text(json.dumps({
        "n": 16, "schema_rate": 0.8, "json_rate": 0.95, "schema_valid": 13,
        "failures": [{"task": "factor_expr", "type": "invalid", "errors": ["e1", "e2", "e3", "e4"],
                      "output": "line1\nline2"}],
    }), encoding="utf-8")
    got = tr.load_round(tmp_path, row)
    assert got["round"] == 3 and got["promoted"] is True
    assert got["eval"]["schema_rate"] == 0.8 and got["eval"]["json_rate"] == 0.95
    assert got["eval"]["n"] == 16 and got["eval"]["schema_valid"] == 13
    f = got["eval"]["failures"][0]
    assert f["errors"] == ["e1", "e2", "e3"]  # 最多 3 条
    assert f["preview"] == "line1 line2"     # 换行压平


def test_load_round_without_eval_file_uses_round_summary(tmp_path):
    got = tr.load_round(tmp_path, {"round": 4, "eval": {"schema_rate": 0.5, "json_rate": 0.6},
                                   "quality": {"quality_mean": 0.3}})
    assert got["eval"]["schema_rate"] == 0.5 and got["eval"]["json_rate"] == 0.6
    assert got["eval"]["n"] is None and got["eval"]["failures"] == []
    assert got["factors"] == [] and got["factors_count"] == 0
    assert got["quality"] == {"quality_mean": 0.3}


def test_load_round_failure_with_legacy_error_field(tmp_path):
    (tmp_path / "eval_round_02.json").write_text(json.dumps({
        "failures": [{"task": "x", "error": "single"}],
    }), encoding="utf-8")
    got = tr.load_round(tmp_path, {"round": 2})
    assert got["eval"]["failures"][0]["errors"] == ["single"]


def test_load_rounds_filters_rows_without_round(tmp_path):
    (tmp_path / "rounds.jsonl").write_text("\n".join([
        json.dumps({"round": 1}), json.dumps({"foo": 1}), "bad", json.dumps({"round": 2}),
    ]), encoding="utf-8")
    rounds = tr.load_rounds(tmp_path)
    assert [r["round"] for r in rounds] == [1, 2]


# ---------- 汇总 ----------

def _round(no, promoted=False, baseline=None, elapsed=None, factors=(), score=None,
           quality_spot=None, novelty=None):
    r = {"round": no, "promoted": promoted, "baseline_score": baseline, "elapsed_s": elapsed,
         "factors": list(factors), "factors_count": len(factors), "score": score or {}}
    if quality_spot is not None:
        r["spot_quality"] = quality_spot
    if novelty is not None:
        r["spot_novelty"] = novelty
    return r


def test_summary_none_run_dir():
    assert tr.summary(None) == {"rounds_total": 0, "promoted": 0, "factors_unique": 0, "avg_elapsed_s": None}


def test_summary_aggregates_rounds():
    rounds = [
        _round(1, promoted=True, baseline=0.5, elapsed=30, factors=[{"expression": "a"}, {"expression": "b"}],
               score={"score": 0.6}, quality_spot=0.5, novelty=1.0),
        _round(2, promoted=True, baseline=None, elapsed=50, factors=[{"expression": "b"}, {"expression": "c"}],
               score={"score": 0.7}, quality_spot=0.7, novelty=0.5),
    ]
    got = tr.summary(Path("ignored"), rounds)
    assert got["rounds_total"] == 2
    assert got["promoted"] == 1  # 第二条没有 baseline，不算晋升
    assert got["factors_unique"] == 3 and got["factors_total"] == 4
    assert got["avg_elapsed_s"] == 40.0
    assert got["quality_mean"] == 0.6 and got["novelty_mean"] == 0.75
    assert got["score_mean"] == 0.65 and got["last_round"] == 2


def test_summary_empty_means_are_none():
    got = tr.summary(Path("x"), [])
    assert got["avg_elapsed_s"] is None and got["quality_mean"] is None
    assert got["last_round"] is None and got["promoted"] == 0


# ---------- 文本与分类 ----------

def test_short_trims_with_ellipsis_and_flattens_newlines():
    assert tr._short("a\nb") == "a b"
    assert tr._short(None) == ""
    long = "x" * (tr.EXPR_LIMIT + 10)
    got = tr._short(long)
    assert len(got) == tr.EXPR_LIMIT and got.endswith("…")


@pytest.mark.parametrize("name,expr,expected", [
    ("turnover_20", "", "换手"),
    ("reversal", "", "反转"),
    ("momentum_x", "", "动量"),
    ("ma_cross", "", "趋势"),
    ("volatility", "", "波动率"),
    ("breakout", "", "位置形态"),
    ("", "turnover_rate", "换手"),
    ("", "ts_mean(volume,5)", "量能"),
    ("", "ts_std(close,20)", "波动率"),
    ("", "ts_max(high,10)", "位置形态"),
    ("", "pct_change(close,5)", "动量反转"),
    ("", "close / open", "其他"),
])
def test_cat_of_name_then_expression(name, expr, expected):
    assert tr._cat_of(name, expr) == expected


def test_build_train_text_without_run(monkeypatch):
    monkeypatch.setattr(tr, "latest_run", lambda: None)
    assert "没找到自训练记录" in tr.build_train_text()


def test_build_history_without_run(monkeypatch):
    monkeypatch.setattr(tr, "latest_run", lambda: None)
    assert tr.build_history() == {"run_dir": None, "summary": tr.summary(None), "rounds": []}
