"""行情读取层：把 ``data/<前两位>/<代码>.csv`` 读进内存。

刻意只用标准库。评测必须在任何一台只装了 Python 的机器上能跑起来，
不能因为评测机没有项目 ``.venv``（pandas/numpy）就停摆。

文件契约沿用项目既有约定：列名为
``date,open,high,low,close,volume,amount,turnover,market_cap``，日期倒序。
本层负责把它转成按日期升序的平行数组，价格缺失用 0 表示，停牌用
``volume <= 0`` 识别。

内存：5000 只 × 5 年约 600 万个 Bar。用 ``array('d')`` 存数值，
避免 Python float 对象膨胀，全市场常驻约 300 MB。
"""

from __future__ import annotations

import csv
import re
from array import array
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Iterable

_DATE_RE = re.compile(r"(\d{4})\D+(\d{1,2})\D+(\d{1,2})")

# 标准列名 → 兼容的别名（项目历史上出现过中文表头和带空格的表头）
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "日期", "trade_date", "datetime"),
    "open": ("open", "开盘", "开盘价"),
    "high": ("high", "最高", "最高价"),
    "low": ("low", "最低", "最低价"),
    "close": ("close", "收盘", "收盘价"),
    "volume": ("volume", "成交量", "vol"),
    "amount": ("amount", "成交额", "turnover_amount"),
}


def parse_date(raw: object) -> int:
    """把各种日期写法归一成 ``YYYYMMDD`` 整数，失败返回 0。

    支持 ``2025-01-02`` / ``2025/1/2`` / ``20250102`` / 带时分秒的时间戳。
    用 int 比较，比字符串排序快，也省内存。
    """
    if raw is None:
        return 0
    text = str(raw).strip()
    if not text:
        return 0
    match = _DATE_RE.search(text)
    if not match:
        digits = re.sub(r"\D", "", text)
        if len(digits) >= 8:
            year, month, day = int(digits[:4]), int(digits[4:6]), int(digits[6:8])
        else:
            return 0
    else:
        year, month, day = (int(part) for part in match.groups())
    if 1990 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31:
        return year * 10000 + month * 100 + day
    return 0


def _to_float(raw: object) -> float:
    if raw is None:
        return 0.0
    text = str(raw).strip().replace(",", "")
    if not text or text in {"-", "--", "nan", "None", "null"}:
        return 0.0
    try:
        value = float(text)
    except (TypeError, ValueError):
        return 0.0
    # 非有限值一律当缺失，避免 NaN 顺着净值传播
    if value != value or value in (float("inf"), float("-inf")):
        return 0.0
    return value


class StockBars:
    """单只股票按日期升序的日线。

    ``dates`` 与各价格数组等长且一一对应。``d2i`` 是日期到下标的索引，
    供"某个交易日这只股票是否有数据"的 O(1) 判断。
    """

    __slots__ = ("code", "dates", "d2i", "open", "high", "low", "close", "volume", "amount")

    def __init__(self, code: str) -> None:
        self.code = code
        self.dates: list[int] = []
        self.d2i: dict[int, int] = {}
        self.open = array("d")
        self.high = array("d")
        self.low = array("d")
        self.close = array("d")
        self.volume = array("d")
        self.amount = array("d")

    def __len__(self) -> int:
        return len(self.dates)

    # ---- 查询 -----------------------------------------------------------
    def index_of(self, date_int: int) -> int | None:
        """该日期在序列中的下标；当日无数据（停牌/未上市/已退市）返回 None。"""
        return self.d2i.get(date_int)

    def index_on_or_before(self, date_int: int) -> int | None:
        """不晚于给定日期的最后一个下标，用于停牌时取最后有效价。"""
        pos = bisect_right(self.dates, date_int) - 1
        return pos if pos >= 0 else None

    def index_on_or_after(self, date_int: int) -> int | None:
        pos = bisect_left(self.dates, date_int)
        return pos if pos < len(self.dates) else None

    def is_suspended(self, date_int: int) -> bool:
        """停牌判定：当日无记录，或成交量为 0。"""
        idx = self.d2i.get(date_int)
        return idx is None or self.volume[idx] <= 0

    def close_at(self, date_int: int) -> float:
        """当日收盘价；停牌则取此前最后收盘价；完全没有数据返回 0。"""
        idx = self.d2i.get(date_int)
        if idx is None:
            idx = self.index_on_or_before(date_int)
        if idx is None:
            return 0.0
        return self.close[idx]

    def prev_close(self, date_int: int) -> float:
        """给定日期之前最近一个交易日的收盘价，用于涨跌停判定。"""
        pos = bisect_left(self.dates, date_int) - 1
        if pos < 0:
            return 0.0
        return self.close[pos]

    @property
    def first_date(self) -> int:
        return self.dates[0] if self.dates else 0

    @property
    def last_date(self) -> int:
        return self.dates[-1] if self.dates else 0


def _normalize_header(fieldnames: Iterable[str] | None) -> dict[str, str]:
    """把文件表头映射到标准列名（去 BOM、去空格、大小写归一）。"""
    mapping: dict[str, str] = {}
    if not fieldnames:
        return mapping
    cleaned = {str(name).strip().lstrip("\ufeff").lower(): str(name) for name in fieldnames}
    for canonical, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            key = alias.lower()
            if key in cleaned:
                mapping[canonical] = cleaned[key]
                break
    return mapping


def load_bars(path: Path, code: str | None = None) -> StockBars | None:
    """读取单个 CSV，返回按日期升序的 :class:`StockBars`；空文件返回 None。"""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return None

    stock_code = code or path.stem
    rows: dict[int, tuple[float, float, float, float, float, float]] = {}

    # utf-8-sig 兼容 Excel 导出的 BOM；少量历史文件是 GBK
    for encoding in ("utf-8-sig", "gbk"):
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                reader = csv.DictReader(handle)
                columns = _normalize_header(reader.fieldnames)
                if "date" not in columns or "close" not in columns:
                    return None
                for record in reader:
                    date_int = parse_date(record.get(columns["date"]))
                    if not date_int:
                        continue
                    def value(name: str) -> float:
                        key = columns.get(name)
                        return _to_float(record.get(key)) if key else 0.0
                    # 同日重复记录以文件中靠后的一行为准（文件为倒序，即更早写入的那份）
                    rows[date_int] = (
                        value("open"), value("high"), value("low"),
                        value("close"), value("volume"), value("amount"),
                    )
            break
        except UnicodeDecodeError:
            rows.clear()
            continue
        except OSError:
            return None

    if not rows:
        return None

    bars = StockBars(stock_code)
    for date_int in sorted(rows):
        o, h, l, c, v, a = rows[date_int]
        if c <= 0:
            # 收盘价缺失的行不进入序列：它无法用于估值，也无法用于成交
            continue
        bars.d2i[date_int] = len(bars.dates)
        bars.dates.append(date_int)
        bars.open.append(o if o > 0 else c)
        bars.high.append(h if h > 0 else c)
        bars.low.append(l if l > 0 else c)
        bars.close.append(c)
        bars.volume.append(v)
        bars.amount.append(a)

    return bars if bars.dates else None


def load_market(
    data_dir: str | Path,
    codes: Iterable[str] | None = None,
    *,
    progress: bool = False,
) -> dict[str, StockBars]:
    """批量读取整个行情目录。

    ``data_dir`` 下按前两位分目录存放，也兼容平铺。``codes`` 为 None 时
    扫描全部 6 位数字代码，并跳过 ``881xxx`` 行业指数。
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"行情目录不存在: {root}")

    if codes is None:
        targets = []
        for csv_path in root.rglob("*.csv"):
            stem = csv_path.stem
            if len(stem) == 6 and stem.isdigit() and not stem.startswith("881"):
                targets.append(csv_path)
    else:
        targets = []
        for code in codes:
            prefix = code[:2] if len(code) >= 2 else code
            candidate = root / prefix / f"{code}.csv"
            if candidate.exists():
                targets.append(candidate)
            else:
                flat = root / f"{code}.csv"
                if flat.exists():
                    targets.append(flat)

    market: dict[str, StockBars] = {}
    total = len(targets)
    for position, csv_path in enumerate(targets, 1):
        bars = load_bars(csv_path)
        if bars is not None and len(bars) > 0:
            market[bars.code] = bars
        if progress and position % 500 == 0:
            print(f"  已读取 {position}/{total}", flush=True)
    return market


def trading_days(market: dict[str, StockBars]) -> list[int]:
    """全市场交易日并集（升序）。

    用并集而不是某只股票或外部日历：停牌、退市都不会让某一天凭空消失，
    而节假日、周末自然不会被任何股票记录到。
    """
    days: set[int] = set()
    for bars in market.values():
        days.update(bars.dates)
    return sorted(days)
