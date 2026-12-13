"""qwen_tuning/scoring.py 单测：合成行情、表达式规范化、结构去重、真实求值与质量分。

真求值走 factor_discovery 的白名单求值器（不 mock）；需要造覆盖率/异常时再替换
FactorExpression，保证「评分器怎么算」和「求值器怎么跑」两条线都有证据。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_discovery import expression as fe
from qwen_tuning import scoring as s

GOOD = {
    "name": "量价背离", "hypothesis": "价涨量缩后回落",
    "expression": "ts_mean(close, 20) / ts_std(close, 20)", "rationale": "趋势强度",
    "direction": 1,
}


class _FakeExpr:
    """替换 FactorExpression：source 决定行为，values 决定输出。"""

    values: np.ndarray = np.array([1.0, 2.0])
    raise_on_eval = False

    def __init__(self, source: str):
        if not source or source == "bad":
            raise ValueError("bad expression")
        self.source = source

    def eval(self, df: pd.DataFrame) -> np.ndarray:
        if _FakeExpr.raise_on_eval:
            raise RuntimeError("列缺失")
        return _FakeExpr.values


def _patch_expr(monkeypatch, values=None, raise_on_eval=False):
    _FakeExpr.values = np.asarray(values) if values is not None else np.array([1.0, 2.0])
    _FakeExpr.raise_on_eval = raise_on_eval
    monkeypatch.setattr(fe, "FactorExpression", _FakeExpr)


# ---------------------------------------------------------------- synthetic_frame
def test_frame_fields_and_default_shape():
    df = s.synthetic_frame()
    assert s.FRAME_FIELDS == ("open", "high", "low", "close", "volume", "amount", "turnover", "market_cap")
    assert tuple(df.columns) == s.FRAME_FIELDS
    assert df.shape == (240, 8)
    assert isinstance(df.index, pd.RangeIndex)


def test_frame_deterministic_and_seed_sensitive():
    a = s.synthetic_frame(rows=30, seed=7)
    b = s.synthetic_frame(rows=30, seed=7)
    c = s.synthetic_frame(rows=30, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a["close"].equals(c["close"])


def test_frame_ohlc_sanity_and_derived_columns():
    df = s.synthetic_frame(rows=60)
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df[["close", "volume", "turnover", "market_cap"]] > 0).all().all()
    assert np.allclose(df["amount"], df["volume"] * df["close"])


# ---------------------------------------------------------------- normalize_expr
def test_normalize_collapses_spacing():
    assert s.normalize_expr("  ts_mean( close ,20 )/ts_std(close,20) ") == "ts_mean(close, 20) / ts_std(close, 20)"


def test_normalize_drops_redundant_parens():
    assert s.normalize_expr("(close)") == "close"
    assert s.normalize_expr("((close + open))") == "close + open"


def test_normalize_invalid_falls_back_to_collapsed_text():
    assert s.normalize_expr("close +") == "close +"
    assert s.normalize_expr("  a   +  ") == "a +"


def test_normalize_empty_and_none():
    assert s.normalize_expr("") == ""
    assert s.normalize_expr(None) == ""
    assert s.normalize_expr("   ") == ""


# ---------------------------------------------------------------- structural_key
def test_struct_key_ignores_window_and_coefficient():
    a = s.structural_key("ts_mean(close,20)/ts_std(close,20)")
    b = s.structural_key("ts_mean(close,60)/ts_std(close,60)")
    assert a == b == "ts_mean(close, 0) / ts_std(close, 0)"
    assert s.structural_key("close * 2") == s.structural_key("close * 7")
    assert s.structural_key("close * 2") != s.structural_key("close * 2 + 0.01")


def test_struct_key_distinguishes_shape():
    assert s.structural_key("close/delay(close,1)-1") != s.structural_key("close/delay(close,5)")


def test_struct_key_keeps_bool_constants():
    """现状：NodeTransformer 明确排除 bool，True/False 不被抹成 0。"""
    assert s.structural_key("close > True") != s.structural_key("close > False")


def test_struct_key_invalid_and_empty():
    assert s.structural_key("close +") == "close +"
    assert s.structural_key("") == ""


# ---------------------------------------------------------------- check_expression
def test_check_real_dynamic_expression():
    out = s.check_expression("close / delay(close, 20) - 1")
    assert out["expr_valid"] and out["eval_ok"] and out["nonconstant"]
    assert 0.0 < out["coverage"] <= 1.0
    assert out["std"] > 0 and out["error"] == ""


def test_check_constant_expression_not_nonconstant():
    out = s.check_expression("1.0")
    assert out["eval_ok"] and out["coverage"] == 1.0
    assert out["std"] == 0.0 and out["nonconstant"] is False


def test_check_unknown_field_rejected():
    out = s.check_expression("bad_field + 1")
    assert out["expr_valid"] is False and out["eval_ok"] is False
    assert out["error"].startswith("expression 未通过白名单")


def test_check_empty_expression():
    out = s.check_expression("")
    assert out["expr_valid"] is False
    assert "表达式为空" in out["error"]


def test_check_zero_row_frame():
    out = s.check_expression("close", s.synthetic_frame(rows=0))
    assert out["expr_valid"] and out["eval_ok"]
    assert out["coverage"] == 0.0 and out["std"] == 0.0
    assert out["nonconstant"] is False


def test_check_custom_frame_rows():
    out = s.check_expression("close", s.synthetic_frame(rows=5))
    assert out["coverage"] == 1.0 and out["std"] > 0


@pytest.mark.parametrize(
    "values, cover, nonconst",
    [
        ([1.0, 2.0, np.nan, np.nan, np.nan], 0.4, False),
        ([1.0, 2.0, np.nan, 4.0, np.nan], 0.6, True),
        ([1.0, 2.0, 3.0], 1.0, True),
    ],
)
def test_check_coverage_threshold(monkeypatch, values, cover, nonconst):
    _patch_expr(monkeypatch, values)
    out = s.check_expression("close")
    assert out["coverage"] == cover
    assert out["nonconstant"] is nonconst


def test_check_flat_values_not_nonconstant(monkeypatch):
    _patch_expr(monkeypatch, [5.0, 5.0, 5.0])
    out = s.check_expression("close")
    assert out["coverage"] == 1.0 and out["std"] == 0.0
    assert out["nonconstant"] is False


def test_check_eval_raises(monkeypatch):
    _patch_expr(monkeypatch, raise_on_eval=True)
    out = s.check_expression("close")
    assert out["expr_valid"] is True and out["eval_ok"] is False
    assert out["error"].startswith("求值失败")


def test_check_empty_values(monkeypatch):
    _patch_expr(monkeypatch, np.array([]))
    out = s.check_expression("close")
    assert out["eval_ok"] is True
    assert out["coverage"] == 0.0 and out["nonconstant"] is False


# ---------------------------------------------------------------- quality_score
def test_quality_new_factor_full_score():
    out = s.quality_score(dict(GOOD))
    assert out["schema_ok"] is True and out["errors"] == []
    assert out["struct_novel"] is True and out["exact_novel"] is True
    assert out["quality"] == 1.0
    assert out["struct_key"] == "ts_mean(close, 0) / ts_std(close, 0)"


def test_quality_seen_struct_gets_partial():
    key = s.structural_key(GOOD["expression"])
    out = s.quality_score(dict(GOOD), seen_structs=[key])
    assert out["struct_novel"] is False and out["exact_novel"] is True
    assert out["quality"] == 0.75


def test_quality_seen_expr_only_keeps_struct_novelty():
    norm = s.normalize_expr(GOOD["expression"])
    out = s.quality_score(dict(GOOD), seen_exprs=[norm])
    assert out["exact_novel"] is False and out["struct_novel"] is True
    assert out["quality"] == 1.0


def test_quality_both_seen():
    out = s.quality_score(
        dict(GOOD),
        seen_structs=[s.structural_key(GOOD["expression"])],
        seen_exprs=[s.normalize_expr(GOOD["expression"])],
    )
    assert out["quality"] == 0.65


def test_quality_constant_expression():
    out = s.quality_score({**GOOD, "expression": "1.0"})
    assert out["schema_ok"] is True and out["nonconstant"] is False
    assert out["quality"] == 0.65


def test_quality_invalid_schema_skips_eval(monkeypatch):
    monkeypatch.setattr(s, "check_expression", lambda *a, **k: pytest.fail("不该求值"))
    out = s.quality_score({"name": "x"})
    assert out["schema_ok"] is False and out["quality"] == 0.0
    assert out["error"] == "schema 未通过" and len(out["errors"]) >= 1


def test_quality_non_dict():
    out = s.quality_score("not-a-dict")
    assert out["errors"] == ["根节点不是对象"]
    assert out["quality"] == 0.0 and out["expr_norm"] == ""


@pytest.mark.parametrize(
    "coverage, expected",
    [(0.725, 0.825), (0.95, 1.0), (0.30, 0.65)],
)
def test_quality_coverage_scaling(monkeypatch, coverage, expected):
    monkeypatch.setattr(
        s, "check_expression",
        lambda expr, frame=None: {
            "expr_valid": True, "eval_ok": True, "nonconstant": True,
            "coverage": coverage, "std": 1.0, "error": "",
        },
    )
    out = s.quality_score(dict(GOOD))
    assert out["quality"] == expected


# ---------------------------------------------------------------- summarize
def test_summarize_empty():
    out = s.summarize([])
    assert out["n"] == 0
    assert set(out) == {"n", "eval_rate", "nonconstant_rate", "coverage_mean",
                        "struct_novelty_rate", "exact_novelty_rate",
                        "name_distinct_rate", "quality_mean"}
    assert all(v == 0.0 for k, v in out.items() if k != "n")


def test_summarize_rates_and_means():
    items = [
        {"name": "A", "eval_ok": True, "nonconstant": True, "coverage": 0.8,
         "struct_novel": True, "exact_novel": False, "quality": 0.9},
        {"name": " a ", "eval_ok": False, "nonconstant": False, "coverage": 0.2,
         "struct_novel": False, "exact_novel": True, "quality": 0.3},
    ]
    out = s.summarize(items)
    assert out["n"] == 2
    assert out["eval_rate"] == 0.5 and out["nonconstant_rate"] == 0.5
    assert out["coverage_mean"] == 0.5 and out["quality_mean"] == 0.6
    assert out["struct_novelty_rate"] == 0.5 and out["exact_novelty_rate"] == 0.5
    assert out["name_distinct_rate"] == 0.5


def test_summarize_missing_keys_and_blank_names():
    out = s.summarize([{}, {"name": "  "}, {"name": ""}])
    assert out["n"] == 3
    assert out["eval_rate"] == 0.0 and out["coverage_mean"] == 0.0
    assert out["name_distinct_rate"] == 0.0
