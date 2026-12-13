"""因子输出的内容级评分。

原来的评测只看“是不是合法 JSON、字段齐不齐”，结构校验对 4B 学生来说是送分题，
每轮都 100%，所以晋升判断等于没有。这里补三件更硬的事：

1. 能不能真的求值：拿一份合成 OHLCV，跑一遍表达式，看有没有报错、非 NaN 覆盖率多少。
2. 是不是常量：返回数组标准差为 0 的“因子”没有任何区分股票的能力。
3. 是不是新因子：把表达式里的常数统一抹掉再比结构，`+0.01` 改成 `+0.02` 不算新想法。

只读复用 factor_discovery.expression 的白名单求值器，不改动选股侧任何代码。
"""
from __future__ import annotations

import ast
from typing import Any, Iterable

import numpy as np
import pandas as pd

FRAME_FIELDS = ("open", "high", "low", "close", "volume", "amount", "turnover", "market_cap")


def synthetic_frame(rows: int = 240, seed: int = 20261205) -> pd.DataFrame:
    """确定性合成一只股票的日线，字段与真实数据口径一致（vwap/ret/amplitude 由求值器派生）。"""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.019, rows)
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = close * np.exp(rng.normal(0, 0.006, rows))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.010, rows)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.010, rows)))
    volume = rng.lognormal(15.5, 0.55, rows)
    amount = volume * close
    shares = rng.lognormal(18.6, 0.35, rows)
    turnover = volume / shares * 100.0
    market_cap = close * shares
    return pd.DataFrame(
        {
            "open": open_, "high": high, "low": low, "close": close,
            "volume": volume, "amount": amount, "turnover": turnover,
            "market_cap": market_cap,
        },
        index=pd.RangeIndex(rows),
    )


class _ConstNormalizer(ast.NodeTransformer):
    """把数值常数统一成占位 0，用于判断“结构”是否重复。"""

    def visit_Constant(self, node: ast.Constant) -> ast.Constant:  # noqa: N802 - ast 约定
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return ast.copy_location(ast.Constant(value=0), node)
        return node


def normalize_expr(expr: str) -> str:
    """语法层面的规范化：去掉空格、括号冗余差异，用于精确去重。"""
    text = (expr or "").strip()
    try:
        return ast.unparse(ast.parse(text, mode="eval").body)
    except Exception:  # noqa: BLE001 - 语法本身有问题时退回字符串
        return " ".join(text.split())


def structural_key(expr: str) -> str:
    """抹掉所有常数后的结构签名：只换窗口/系数不算新因子。"""
    text = (expr or "").strip()
    try:
        tree = ast.parse(text, mode="eval")
        tree = _ConstNormalizer().visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree.body)
    except Exception:  # noqa: BLE001
        return " ".join(text.split())


def check_expression(expr: str, frame: pd.DataFrame | None = None) -> dict[str, Any]:
    """真跑一遍：能求值、不是常量、覆盖率够不够。"""
    from factor_discovery.expression import FactorExpression

    data = frame if frame is not None else synthetic_frame()
    out: dict[str, Any] = {
        "expr_valid": False, "eval_ok": False, "nonconstant": False,
        "coverage": 0.0, "std": 0.0, "error": "",
    }
    try:
        compiled = FactorExpression(expr)
    except Exception as exc:  # noqa: BLE001 - 白名单/语法不合规
        out["error"] = f"expression 未通过白名单: {exc}"
        return out
    out["expr_valid"] = True
    try:
        values = compiled.eval(data)
    except Exception as exc:  # noqa: BLE001 - 运行时缺列/运算异常
        out["error"] = f"求值失败: {exc}"
        return out
    out["eval_ok"] = True
    if values.size:
        finite = np.isfinite(values)
        out["coverage"] = round(float(finite.mean()), 4)
        out["std"] = round(float(np.nanstd(values)), 8)
    out["nonconstant"] = bool(out["coverage"] >= 0.5 and out["std"] > 1e-9)
    return out


def quality_score(
    obj: dict[str, Any],
    frame: pd.DataFrame | None = None,
    seen_structs: Iterable[str] = (),
    seen_exprs: Iterable[str] = (),
) -> dict[str, Any]:
    """单个因子样本的综合质量分（0~1）。

    schema 0.30 + 可求值/非常量 0.35 + 结构新颖 0.35；只换常数的“新因子”拿不到新颖分。
    """
    from qwen_tuning.tasks import validate_factor_expr

    errors = validate_factor_expr(obj) if isinstance(obj, dict) else ["根节点不是对象"]
    expr = str(obj.get("expression", "")) if isinstance(obj, dict) else ""
    detail = check_expression(expr, frame) if not errors else {
        "expr_valid": False, "eval_ok": False, "nonconstant": False,
        "coverage": 0.0, "std": 0.0, "error": "schema 未通过",
    }

    seen_s = set(seen_structs)
    seen_e = set(seen_exprs)
    norm = normalize_expr(expr)
    struct = structural_key(expr)
    exact_novel = bool(expr) and norm not in seen_e
    struct_novel = bool(struct) and struct not in seen_s

    schema_ok = not errors
    score = 0.0
    score += 0.30 if schema_ok else 0.0
    if detail["eval_ok"] and detail["nonconstant"]:
        score += 0.35 * min(1.0, max(0.0, (detail["coverage"] - 0.5) / 0.45))
    if struct_novel:
        score += 0.35
    elif exact_novel:
        score += 0.10  # 同一结构换个常数，给一点但不当作新因子

    return {
        **detail,
        "schema_ok": schema_ok,
        "errors": errors,
        "expr_norm": norm,
        "struct_key": struct,
        "exact_novel": exact_novel,
        "struct_novel": struct_novel,
        "quality": round(score, 4),
    }


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    """把一批因子样本的质量明细汇总成评测报告里的一段。"""
    n = len(items)
    if not n:
        return {"n": 0, "eval_rate": 0.0, "nonconstant_rate": 0.0, "coverage_mean": 0.0,
                "struct_novelty_rate": 0.0, "exact_novelty_rate": 0.0,
                "name_distinct_rate": 0.0, "quality_mean": 0.0}
    names = [str(i.get("name", "")).strip().lower() for i in items]
    names = [x for x in names if x]

    def ratio(key: str) -> float:
        return round(sum(1 for i in items if i.get(key)) / n, 4)

    return {
        "n": n,
        "eval_rate": ratio("eval_ok"),
        "nonconstant_rate": ratio("nonconstant"),
        "coverage_mean": round(float(np.mean([i.get("coverage", 0.0) for i in items])), 4),
        "struct_novelty_rate": ratio("struct_novel"),
        "exact_novelty_rate": ratio("exact_novel"),
        "name_distinct_rate": round(len(set(names)) / len(names), 4) if names else 0.0,
        "quality_mean": round(float(np.mean([i.get("quality", 0.0) for i in items])), 4),
    }


__all__ = [
    "FRAME_FIELDS",
    "synthetic_frame",
    "normalize_expr",
    "structural_key",
    "check_expression",
    "quality_score",
    "summarize",
]
