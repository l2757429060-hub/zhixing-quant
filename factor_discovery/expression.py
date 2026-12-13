"""受限因子表达式：解析、校验、逐股时序求值。

只允许白名单字段、函数与四则运算，不使用 ``eval``；表达式在进入回测前
必须通过本模块解析，模型生成的任意文本不会被直接执行。

表达式是“逐股时间序列”语义：``rank``/``ts_rank`` 是滚动窗口内的时序排名，
不是横截面排名；横截面比较由 IC 评估阶段完成。
"""
from __future__ import annotations

import ast
from typing import Any, Callable

import numpy as np
import pandas as pd

MAX_EXPRESSION_LENGTH = 500
MAX_AST_NODES = 80
MAX_DEPTH = 10
MAX_WINDOW = 250

FIELD_HELP = {
    "open": "开盘价",
    "high": "最高价",
    "low": "最低价",
    "close": "收盘价（后复权）",
    "volume": "成交量（股）",
    "amount": "成交额（元）",
    "turnover": "换手率（%）",
    "market_cap": "流通市值（元）",
    "vwap": "成交均价 amount/volume",
    "ret": "日收益率 close/delay(close,1)-1",
    "amplitude": "(high-low)/delay(close,1)",
}

FUNCTION_HELP = {
    "abs": "绝对值 abs(x)",
    "log": "自然对数 log(abs(x))，已做下限保护",
    "sign": "符号 -1/0/1",
    "sqrt": "平方根 sqrt(max(x,0))",
    "rank": "滚动时序百分位排名 rank(x[,n])，默认 n=20",
    "ts_rank": "同 rank，滚动时序排名 ts_rank(x,n)",
    "delay": "滞后 delay(x,n)，n>=1",
    "delta": "差分 x-delay(x,n)",
    "pct_change": "变化率 x/delay(x,n)-1",
    "ts_mean": "滚动均值 ts_mean(x,n)",
    "ts_sum": "滚动求和 ts_sum(x,n)",
    "ts_std": "滚动标准差 ts_std(x,n)",
    "ts_min": "滚动最小值 ts_min(x,n)",
    "ts_max": "滚动最大值 ts_max(x,n)",
    "zscore": "滚动标准化 (x-mean)/std",
    "ts_corr": "滚动相关 ts_corr(x,y,n)",
    "max": "逐元素较大值 max(x,y)",
    "min": "逐元素较小值 min(x,y)",
    "where": "条件选择 where(cond,x,y)，cond>0 取 x",
    "greater": "a>b 返回 1，否则 0",
    "less": "a<b 返回 1，否则 0",
}

# 函数名 -> (最少参数, 最多参数)
_FUNC_ARITY = {
    "abs": (1, 1),
    "log": (1, 1),
    "sign": (1, 1),
    "sqrt": (1, 1),
    "rank": (1, 2),
    "ts_rank": (1, 2),
    "delay": (2, 2),
    "delta": (2, 2),
    "pct_change": (2, 2),
    "ts_mean": (2, 2),
    "ts_sum": (2, 2),
    "ts_std": (2, 2),
    "ts_min": (2, 2),
    "ts_max": (2, 2),
    "zscore": (2, 2),
    "ts_corr": (3, 3),
    "max": (2, 2),
    "min": (2, 2),
    "where": (3, 3),
    "greater": (2, 2),
    "less": (2, 2),
}

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_ALLOWED_CMPOPS = (ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.Eq, ast.NotEq)

# 函数名 -> 窗口参数所在位置（0 基）；rank/ts_rank 的窗口可省略
_WINDOW_ARG_POS = {
    "rank": 1,
    "ts_rank": 1,
    "delay": 1,
    "delta": 1,
    "pct_change": 1,
    "ts_mean": 1,
    "ts_sum": 1,
    "ts_std": 1,
    "ts_min": 1,
    "ts_max": 1,
    "zscore": 1,
    "ts_corr": 2,
}


class ExpressionError(ValueError):
    """表达式非法或求值失败。"""


def _field(df: pd.DataFrame, name: str) -> pd.Series:
    index = df.index
    if name == "vwap":
        volume = pd.to_numeric(df["volume"], errors="coerce").astype(float)
        amount = pd.to_numeric(df["amount"], errors="coerce").astype(float)
        return (amount / volume.where(volume.abs() > 1e-12)).replace([np.inf, -np.inf], np.nan)
    if name == "ret":
        close = pd.to_numeric(df["close"], errors="coerce").astype(float)
        return (close / close.shift(1) - 1).replace([np.inf, -np.inf], np.nan)
    if name == "amplitude":
        high = pd.to_numeric(df["high"], errors="coerce").astype(float)
        low = pd.to_numeric(df["low"], errors="coerce").astype(float)
        prev_close = pd.to_numeric(df["close"], errors="coerce").astype(float).shift(1)
        return ((high - low) / prev_close.where(prev_close.abs() > 1e-12)).replace(
            [np.inf, -np.inf], np.nan
        )
    if name not in df.columns:
        return pd.Series(np.nan, index=index, dtype=float)
    return pd.to_numeric(df[name], errors="coerce").astype(float)


def _as_series(value: Any, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value.astype(float)
    if isinstance(value, np.ndarray):
        return pd.Series(value, index=index, dtype=float)
    return pd.Series(float(value), index=index, dtype=float)


def _window(value: Any) -> int:
    if isinstance(value, pd.Series) or isinstance(value, np.ndarray):
        raise ExpressionError("窗口参数必须是整数常量")
    n = int(float(value))
    if n < 1 or n > MAX_WINDOW:
        raise ExpressionError(f"窗口必须在 1..{MAX_WINDOW}，收到 {n}")
    return n


def _binary(op: type, a: Any, b: Any, index: pd.Index) -> pd.Series:
    left, right = _as_series(a, index), _as_series(b, index)
    if op is ast.Add:
        return left + right
    if op is ast.Sub:
        return left - right
    if op is ast.Mult:
        return left * right
    if op is ast.Div:
        return (left / right.where(right.abs() > 1e-12)).replace([np.inf, -np.inf], np.nan)
    raise ExpressionError("不支持的双目运算")


def _call(name: str, args: list[Any], index: pd.Index) -> pd.Series:
    if name == "abs":
        return _as_series(args[0], index).abs()
    if name == "log":
        x = _as_series(args[0], index).abs()
        return np.log(x.where(x > 1e-12))
    if name == "sign":
        return np.sign(_as_series(args[0], index))
    if name == "sqrt":
        x = _as_series(args[0], index)
        return np.sqrt(x.where(x >= 0))
    if name in ("rank", "ts_rank"):
        n = _window(args[1]) if len(args) > 1 else 20
        return _as_series(args[0], index).rolling(n, min_periods=2).rank(pct=True)
    if name == "delay":
        return _as_series(args[0], index).shift(_window(args[1]))
    if name == "delta":
        x = _as_series(args[0], index)
        return x - x.shift(_window(args[1]))
    if name == "pct_change":
        x = _as_series(args[0], index)
        prev = x.shift(_window(args[1]))
        return (x / prev.where(prev.abs() > 1e-12) - 1).replace([np.inf, -np.inf], np.nan)
    if name == "ts_mean":
        return _as_series(args[0], index).rolling(_window(args[1]), min_periods=1).mean()
    if name == "ts_sum":
        return _as_series(args[0], index).rolling(_window(args[1]), min_periods=1).sum()
    if name == "ts_std":
        return _as_series(args[0], index).rolling(_window(args[1]), min_periods=2).std()
    if name == "ts_min":
        return _as_series(args[0], index).rolling(_window(args[1]), min_periods=1).min()
    if name == "ts_max":
        return _as_series(args[0], index).rolling(_window(args[1]), min_periods=1).max()
    if name == "zscore":
        x = _as_series(args[0], index)
        mean = x.rolling(_window(args[1]), min_periods=2).mean()
        std = x.rolling(_window(args[1]), min_periods=2).std()
        return ((x - mean) / std.where(std > 1e-12)).replace([np.inf, -np.inf], np.nan)
    if name == "ts_corr":
        a, b = _as_series(args[0], index), _as_series(args[1], index)
        return a.rolling(_window(args[2]), min_periods=3).corr(b)
    if name == "max":
        return pd.concat([_as_series(args[0], index), _as_series(args[1], index)], axis=1).max(axis=1)
    if name == "min":
        return pd.concat([_as_series(args[0], index), _as_series(args[1], index)], axis=1).min(axis=1)
    if name == "where":
        cond = _as_series(args[0], index) > 0
        return pd.Series(
            np.where(cond, _as_series(args[1], index), _as_series(args[2], index)),
            index=index,
            dtype=float,
        )
    if name == "greater":
        return (_as_series(args[0], index) > _as_series(args[1], index)).astype(float)
    if name == "less":
        return (_as_series(args[0], index) < _as_series(args[1], index)).astype(float)
    raise ExpressionError(f"未知函数 {name}")


def _validate_node(node: ast.AST, depth: int, counter: list[int]) -> None:
    counter[0] += 1
    if counter[0] > MAX_AST_NODES:
        raise ExpressionError(f"表达式节点超过 {MAX_AST_NODES}")
    if depth > MAX_DEPTH:
        raise ExpressionError(f"表达式嵌套超过 {MAX_DEPTH} 层")

    if isinstance(node, ast.Expression):
        _validate_node(node.body, depth, counter)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError("只允许数值常量")
        if abs(float(node.value)) > 1000:
            raise ExpressionError("常量绝对值不能超过 1000")
        return
    if isinstance(node, ast.Name):
        if node.id not in FIELD_HELP:
            raise ExpressionError(f"未知字段 {node.id}")
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise ExpressionError(f"不支持运算符 {type(node.op).__name__}")
        _validate_node(node.left, depth + 1, counter)
        _validate_node(node.right, depth + 1, counter)
        return
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or not isinstance(node.ops[0], _ALLOWED_CMPOPS):
            raise ExpressionError("只支持单次 >、>=、<、<=、==、!= 比较")
        _validate_node(node.left, depth + 1, counter)
        _validate_node(node.comparators[0], depth + 1, counter)
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.USub, ast.UAdd)):
            raise ExpressionError("只支持正负号")
        _validate_node(node.operand, depth + 1, counter)
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNC_ARITY:
            raise ExpressionError("只能调用白名单函数")
        if node.keywords:
            raise ExpressionError("不支持关键字参数")
        low, high = _FUNC_ARITY[node.func.id]
        if not low <= len(node.args) <= high:
            raise ExpressionError(
                f"{node.func.id} 参数数量应为 {low}..{high}，收到 {len(node.args)}"
            )
        window_pos = _WINDOW_ARG_POS.get(node.func.id)
        if window_pos is not None and len(node.args) > window_pos:
            window_node = node.args[window_pos]
            if not isinstance(window_node, ast.Constant) or isinstance(window_node.value, bool):
                raise ExpressionError(f"{node.func.id} 的窗口必须是整数常量")
            if not float(window_node.value).is_integer():
                raise ExpressionError(f"{node.func.id} 的窗口必须是整数")
            window = int(window_node.value)
            if not 1 <= window <= MAX_WINDOW:
                raise ExpressionError(f"窗口必须在 1..{MAX_WINDOW}，收到 {window}")
        for arg in node.args:
            _validate_node(arg, depth + 1, counter)
        return
    raise ExpressionError(f"不允许的语法 {type(node).__name__}")


class FactorExpression:
    """已校验的因子表达式，可对单只股票的 DataFrame 求值。"""

    def __init__(self, source: str):
        text = (source or "").strip()
        if not text:
            raise ExpressionError("表达式为空")
        if len(text) > MAX_EXPRESSION_LENGTH:
            raise ExpressionError(f"表达式超过 {MAX_EXPRESSION_LENGTH} 字符")
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError as exc:
            raise ExpressionError(f"语法错误: {exc.msg}") from exc
        _validate_node(tree, 0, [0])
        self.source = text
        self.formula = ast.unparse(tree.body)
        self._body = tree.body

    def eval(self, df: pd.DataFrame) -> np.ndarray:
        """返回与 df 等长的 float 数组，非法值统一为 NaN。"""
        if df is None or df.empty:
            return np.array([], dtype=float)
        try:
            value = self._eval(self._body, df)
        except ExpressionError:
            raise
        except Exception as exc:  # 列缺失/长度异常等统一转成表达式错误
            raise ExpressionError(f"求值失败: {exc}") from exc
        series = _as_series(value, df.index)
        return series.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)

    def _eval(self, node: ast.AST, df: pd.DataFrame) -> Any:
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return _field(df, node.id)
        if isinstance(node, ast.BinOp):
            return _binary(
                type(node.op), self._eval(node.left, df), self._eval(node.right, df), df.index
            )
        if isinstance(node, ast.Compare):
            left = _as_series(self._eval(node.left, df), df.index)
            right = _as_series(self._eval(node.comparators[0], df), df.index)
            op = node.ops[0]
            if isinstance(op, ast.Lt):
                result = left < right
            elif isinstance(op, ast.Gt):
                result = left > right
            elif isinstance(op, ast.LtE):
                result = left <= right
            elif isinstance(op, ast.GtE):
                result = left >= right
            elif isinstance(op, ast.Eq):
                result = left == right
            else:
                result = left != right
            return result.astype(float)
        if isinstance(node, ast.UnaryOp):
            value = self._eval(node.operand, df)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Call):
            name = node.func.id
            args = [self._eval(arg, df) for arg in node.args]
            return _call(name, args, df.index)
        raise ExpressionError(f"无法求值节点 {type(node).__name__}")

    def __repr__(self) -> str:
        return f"FactorExpression({self.formula!r})"


__all__ = [
    "ExpressionError",
    "FactorExpression",
    "FIELD_HELP",
    "FUNCTION_HELP",
]
