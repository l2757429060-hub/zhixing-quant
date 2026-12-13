"""内置基线因子。

这些不是"策略"，只是拿来做对照组的最小集合。任何自研策略都必须在同一套
成交口径、同一段样本外区间上打赢它们与随机基准，否则收益只是市场 beta
与风格暴露的副产品。

因子函数签名统一为 ``(bars, code, date_int) -> float | None``，
返回 None 表示当日样本不足、不参与排序。数值越大越优先买入。
"""

from __future__ import annotations

import math
import zlib

from .bars import StockBars


def _window_closes(bars: StockBars, date_int: int, window: int) -> list[float] | None:
    """取截至 date_int（含）的最近 ``window`` 个收盘价，不足返回 None。"""
    end = bars.index_on_or_before(date_int)
    if end is None or end + 1 < window:
        return None
    return list(bars.close[end - window + 1: end + 1])


def momentum(window: int = 20):
    """N 日动量：过去 N 个交易日涨幅。"""

    def score(bars: StockBars, code: str, date_int: int) -> float | None:
        closes = _window_closes(bars, date_int, window + 1)
        if not closes or closes[0] <= 0:
            return None
        return closes[-1] / closes[0] - 1.0

    score.__name__ = f"momentum_{window}"
    return score


def reversal(window: int = 5):
    """短期反转：过去 N 日跌幅越大越买（A 股短周期反转效应）。"""

    def score(bars: StockBars, code: str, date_int: int) -> float | None:
        closes = _window_closes(bars, date_int, window + 1)
        if not closes or closes[0] <= 0:
            return None
        return -(closes[-1] / closes[0] - 1.0)

    score.__name__ = f"reversal_{window}"
    return score


def low_volatility(window: int = 60):
    """低波动：过去 N 日收益率标准差越小越买。"""

    def score(bars: StockBars, code: str, date_int: int) -> float | None:
        closes = _window_closes(bars, date_int, window + 1)
        if not closes or any(value <= 0 for value in closes):
            return None
        returns = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
        mean = sum(returns) / len(returns)
        variance = sum((value - mean) ** 2 for value in returns) / len(returns)
        return -math.sqrt(variance)

    score.__name__ = f"lowvol_{window}"
    return score


def small_size(window: int = 20):
    """小市值代理：用近 N 日均成交额当规模代理，越小越买。

    项目本地数据没有可靠的历史市值列，成交额是能拿到的、与规模最相关的
    代理变量。它同时混入了流动性，所以只当参考，不能当纯市值因子用。
    """

    def score(bars: StockBars, code: str, date_int: int) -> float | None:
        end = bars.index_on_or_before(date_int)
        if end is None or end + 1 < window:
            return None
        total = 0.0
        for idx in range(end - window + 1, end + 1):
            amount = bars.amount[idx]
            if amount <= 0:
                amount = bars.close[idx] * bars.volume[idx]
            total += amount
        average = total / window
        return -math.log(average) if average > 0 else None

    score.__name__ = f"size_{window}"
    return score


def random_baseline(seed: int = 0):
    """确定性随机基准：零信息，用来判断策略是否只是"随便选"。

    用 crc32 而不是 Python 内置 hash，后者受 PYTHONHASHSEED 影响，
    同一份数据两次运行会选出不同股票，评测就不可复现了。
    """

    def score(bars: StockBars, code: str, date_int: int) -> float | None:
        key = f"{seed}:{code}:{date_int}".encode("utf-8")
        return zlib.crc32(key) / 2**32

    score.__name__ = f"random_{seed}"
    return score


def all_equal(bars: StockBars, code: str, date_int: int) -> float | None:
    """全池等权：基准组合用，所有票同分。"""
    return 1.0


BUILTIN = {
    "momentum": lambda spec: momentum(int(spec) if spec else 20),
    "reversal": lambda spec: reversal(int(spec) if spec else 5),
    "lowvol": lambda spec: low_volatility(int(spec) if spec else 60),
    "size": lambda spec: small_size(int(spec) if spec else 20),
    "random": lambda spec: random_baseline(int(spec) if spec else 0),
    "all": lambda spec: all_equal,
}


def resolve(name: str, spec: str | None = None):
    """把 ``"momentum:20"`` 这样的写法解析成因子函数。"""
    key = name.strip().lower()
    if key not in BUILTIN:
        raise KeyError(f"未知因子 {name}，可选: {', '.join(sorted(BUILTIN))}")
    return BUILTIN[key](spec)
