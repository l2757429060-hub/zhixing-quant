"""时点股票池：决定"某年某月某日，哪些股票在当时是可选、可买的"。

这部分决定了整个评测有没有幸存者偏差，所以规则必须显式、可审计：

* 股票在某日"活着"= 有该日或更早的记录，且最后一个记录不早于该日。
  退市股在退市之前一直在池内，退市之后自然消失——不会因为它今天不在
  行情里，就把它历史上赚过的钱从回测里抹掉。
* ST 股剔除。ST 的涨跌停是 5%、且有退市风险，和普通票不是同一个游戏。
* 上市不足 ``min_listed_days`` 的次新股剔除，避免"上市首日爆炒"混进因子。
* 近 ``liquidity_window`` 日均成交额低于门槛的剔除。小票因子收益里很大
  一块来自"根本买不进"，这一条是在给回测去水分，不是在挑好票。

所有剔除都会计数并写进报告，方便你在看到高收益时先怀疑是不是池子太挑。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .bars import StockBars, parse_date

# 默认排除：科创板（688/689，50 万门槛）、北交所（8/4）、B 股（9）
DEFAULT_EXCLUDED_PREFIXES = ("688", "689", "8", "4", "9")


@dataclass(slots=True)
class UniverseConfig:
    """股票池门槛。数值都有默认值，改之前先想清楚为什么要改。"""

    min_listed_days: int = 60
    min_price: float = 2.0
    min_avg_amount: float = 5_000_000.0   # 近 20 日均成交额 ≥ 500 万
    liquidity_window: int = 20
    exclude_st: bool = True
    excluded_prefixes: tuple[str, ...] = DEFAULT_EXCLUDED_PREFIXES
    include_prefixes: tuple[str, ...] = ("00", "30", "60")

    def describe(self) -> dict:
        return {
            "上市满(交易日)": self.min_listed_days,
            "最低股价": self.min_price,
            "近20日均成交额下限": self.min_avg_amount,
            "剔除ST": self.exclude_st,
            "包含板块前缀": list(self.include_prefixes),
            "排除板块前缀": list(self.excluded_prefixes),
        }


@dataclass(slots=True)
class StockMeta:
    """单只股票的静态属性 + 当前是否在池。"""

    code: str
    name: str = ""
    first_date: int = 0
    last_date: int = 0
    bar_count: int = 0
    is_st: bool = False


def load_names(path: str | Path | None) -> dict[str, str]:
    """读取 ``stock_names.json``，兼容三种常见结构。

    1. ``{"000001": "平安银行"}``
    2. ``[{"code": "000001", "name": "平安银行"}]``
    3. ``{"000001": {"name": "平安银行"}}``
    """
    if not path:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    names: dict[str, str] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, str):
                names[str(key)] = value
            elif isinstance(value, dict):
                name = value.get("name") or value.get("股票简称") or value.get("名称")
                if name:
                    names[str(key)] = str(name)
    elif isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            code = item.get("code") or item.get("代码") or item.get("symbol")
            name = item.get("name") or item.get("名称") or item.get("股票简称")
            if code and name:
                names[str(code)] = str(name)
    return names


def is_st_name(name: str) -> bool:
    if not name:
        return False
    upper = name.upper().replace(" ", "")
    return "ST" in upper or "退" in name


def limit_ratio(code: str) -> float:
    """涨跌停比例。主板 10%，创业板/科创板 20%，北交所 30%。"""
    if code.startswith(("30", "68")):
        return 0.20
    if code.startswith(("8", "4")):
        return 0.30
    return 0.10


def build_meta(market: dict[str, StockBars], names: dict[str, str]) -> dict[str, StockMeta]:
    meta: dict[str, StockMeta] = {}
    for code, bars in market.items():
        name = names.get(code, "")
        meta[code] = StockMeta(
            code=code,
            name=name,
            first_date=bars.first_date,
            last_date=bars.last_date,
            bar_count=len(bars),
            is_st=is_st_name(name),
        )
    return meta


def _avg_amount(bars: StockBars, date_int: int, window: int) -> float:
    """截至 date_int（含）的最近 window 个交易日平均成交额。

    部分数据源的 amount 列为 0，此时回退为 close*volume 的近似值。
    """
    end = bars.d2i.get(date_int)
    if end is None:
        return 0.0
    start = max(0, end - window + 1)
    total = 0.0
    count = 0
    for idx in range(start, end + 1):
        amount = bars.amount[idx]
        if amount <= 0:
            amount = bars.close[idx] * bars.volume[idx]
        total += amount
        count += 1
    return total / count if count else 0.0


@dataclass(slots=True)
class FilterStats:
    """被剔除的原因计数，写进报告用。"""

    not_alive: int = 0
    too_new: int = 0
    st: int = 0
    low_price: int = 0
    illiquid: int = 0
    board: int = 0
    passed: int = 0
    by_period: dict[int, dict[str, int]] = field(default_factory=dict)


def eligible_codes(
    market: dict[str, StockBars],
    meta: dict[str, StockMeta],
    date_int: int,
    config: UniverseConfig,
    stats: FilterStats | None = None,
) -> list[str]:
    """返回在 ``date_int`` 这一天进入初选池的代码列表。

    注意：这里只回答"能不能进池"，不回答"当天能不能成交"。
    成交可行性（停牌、涨跌停）由组合引擎按执行日判断。
    """
    result: list[str] = []
    for code, bars in market.items():
        info = meta[code]
        if not code.startswith(config.include_prefixes) or code.startswith(config.excluded_prefixes):
            if stats:
                stats.board += 1
            continue
        # 活着：最后一条记录不早于当日（退市/长期停牌会在 last_date 之后掉出）
        if info.last_date < date_int or info.first_date > date_int:
            if stats:
                stats.not_alive += 1
            continue
        if config.exclude_st and info.is_st:
            if stats:
                stats.st += 1
            continue
        listed = bars.index_on_or_before(date_int)
        if listed is None or listed + 1 < config.min_listed_days:
            if stats:
                stats.too_new += 1
            continue
        close = bars.close_at(date_int)
        if close <= 0 or close < config.min_price:
            if stats:
                stats.low_price += 1
            continue
        if _avg_amount(bars, date_int, config.liquidity_window) < config.min_avg_amount:
            if stats:
                stats.illiquid += 1
            continue
        result.append(code)

    if stats:
        stats.passed += len(result)
    return result


def month_end_days(days: list[int]) -> list[int]:
    """每个自然月最后一个交易日（升序）。

    用真实交易日序列取月末，而不是"每月 30 日"，避免月末休市。
    """
    if not days:
        return []
    result: list[int] = []
    previous = days[0]
    last_key = days[0] // 100
    for day in days[1:]:
        key = day // 100
        if key != last_key:
            result.append(previous)
        previous = day
        last_key = key
    result.append(previous)
    return result


def filter_by_range(days: list[int], start: int, end: int) -> list[int]:
    return [day for day in days if start <= day <= end]


def parse_bound(text: str) -> int:
    """``2025-01-01`` / ``20250101`` / ``2025-01`` → 整数日期边界。"""
    raw = parse_date(text)
    if raw:
        return raw
    # 允许只给年月：2025-01 → 20250101
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) == 6:
        return int(digits) * 100 + 1
    if len(digits) == 4:
        return int(digits) * 10000 + 101
    raise ValueError(f"无法解析日期边界: {text}")
