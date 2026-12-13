"""合成行情生成器。

评测框架最怕"看起来很对但算错"。在真实数据不到位时，用可控的合成数据
把每一条数学关系钉死：净值、回撤、换手、退市清算、成本单调性。

合成数据刻意包含三类真实世界的麻烦：中途退市的股票、随机停牌日、
以及上市时间晚于区间起点的次新股。
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path


def trading_days_between(start: date, count: int) -> list[date]:
    """从 start 起取 count 个工作日（跳过周六周日，不处理法定节假日）。"""
    days: list[date] = []
    cursor = start
    while len(days) < count:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def _code_for(index: int) -> str:
    """按板块前缀分配代码，顺带覆盖不同的涨跌停比例。"""
    if index % 3 == 0:
        return f"00{index:04d}"
    if index % 3 == 1:
        return f"60{index:04d}"
    return f"30{index:04d}"


def make_synthetic_market(
    out_dir: str | Path,
    *,
    n_stocks: int = 60,
    n_days: int = 300,
    seed: int = 42,
    delisted: int = 5,
    late_listed: int = 5,
    suspend_probability: float = 0.01,
) -> dict:
    """生成一份可直接被 ``load_market`` 读取的行情目录。

    返回元信息：生成的代码、交易日、退市股票、停牌统计，供断言使用。
    """
    rng = random.Random(seed)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    days = trading_days_between(date(2024, 1, 2), n_days)

    # 市场共同因子：所有股票都吃这一份 beta
    market_returns = [rng.gauss(0.0002, 0.010) for _ in days]

    codes: list[str] = []
    delisted_codes: set[str] = set()
    late_codes: set[str] = set()
    suspended_days = 0

    for index in range(n_stocks):
        code = _code_for(index)
        codes.append(code)
        subdir = root / code[:2]
        subdir.mkdir(exist_ok=True)

        beta = rng.uniform(0.7, 1.3)
        idiosyncratic = rng.uniform(0.008, 0.020)
        price = rng.uniform(8.0, 40.0)

        start_offset = 0
        end_offset = len(days)
        if index < late_listed:
            start_offset = rng.randint(1, max(1, len(days) // 3))
            late_codes.add(code)
        if index >= n_stocks - delisted:
            end_offset = rng.randint(int(len(days) * 0.5), len(days) - 30)
            delisted_codes.add(code)

        rows = []
        previous_close = price
        for position in range(start_offset, end_offset):
            shock = beta * market_returns[position] + rng.gauss(0.0, idiosyncratic)
            close = max(1.0, price * (1.0 + shock))
            open_price = previous_close * (1.0 + rng.gauss(0.0, 0.004))
            high = max(open_price, close) * (1.0 + abs(rng.gauss(0.0, 0.003)))
            low = min(open_price, close) * (1.0 - abs(rng.gauss(0.0, 0.003)))
            volume = float(rng.randint(200_000, 5_000_000))
            if rng.random() < suspend_probability:
                volume = 0.0          # 停牌：当天无成交
                open_price = previous_close
                close = previous_close
                high = low = close
                suspended_days += 1
            amount = volume * (high + low) / 2.0
            rows.append(
                {
                    "date": days[position].isoformat(),
                    "open": round(open_price, 2),
                    "high": round(high, 2),
                    "low": round(low, 2),
                    "close": round(close, 2),
                    "volume": int(volume),
                    "amount": round(amount, 2),
                    "turnover": 1.0,
                    "market_cap": 0,
                }
            )
            price = close
            previous_close = close

        # 与生产数据一致：日期倒序存储
        with (subdir / f"{code}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(reversed(rows))

    return {
        "dir": str(root),
        "codes": codes,
        "days": [day.isoformat() for day in days],
        "delisted": sorted(delisted_codes),
        "late_listed": sorted(late_codes),
        "suspended_days": suspended_days,
    }


def write_names_file(path: str | Path, codes: list[str], st_codes: list[str] | None = None) -> Path:
    """写一份 stock_names.json，把指定代码标成 ST 以验证剔除逻辑。"""
    import json

    st_codes = set(st_codes or [])
    payload = {
        code: (f"ST测试{code[-3:]}" if code in st_codes else f"测试{code[-3:]}")
        for code in codes
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
