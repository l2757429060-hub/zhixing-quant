"""只读日线历史审计；识别歧义，不自行去重或选择复权口径。"""
import numpy as np
import pandas as pd

from utils.trading_calendar import calendar_info, is_trading_day


def audit_daily_bars(frame: pd.DataFrame) -> dict:
    result = {
        "rows": len(frame), "invalid_date_count": 0,
        "duplicate_day_count": 0, "conflicting_ohlc_day_count": 0,
        "nontrading_day_count": 0, "unknown_calendar_years": [],
        "duplicate_examples": [], "conflict_examples": [],
        "invalid_price_row_count": 0, "invalid_ohlc_range_count": 0,
        "invalid_price_examples": [], "invalid_ohlc_range_examples": [],
        "nontrading_examples": [], "errors": [],
    }
    if frame.empty or "date" not in frame:
        result["errors"].append("日线为空或缺少 date 字段")
        return result
    # CSV 允许日期和时分秒混排，但不推断数字日期或混合时区。
    try:
        dates = pd.to_datetime(frame["date"].astype(str), format="mixed", errors="coerce")
        if dates.dt.tz is not None:
            raise ValueError("日线日期必须使用无时区的本地交易日期")
        days = dates.dt.normalize()
    except (ValueError, TypeError, AttributeError):
        result["errors"].append("日期格式或时区不受支持")
        return result
    result["invalid_date_count"] = int(days.isna().sum())
    duplicates = days[days.notna() & days.duplicated(keep=False)]
    duplicate_days = sorted(duplicates.unique())
    result["duplicate_day_count"] = len(duplicate_days)
    result["duplicate_examples"] = [str(day.date()) for day in duplicate_days[:5]]
    ohlc = [column for column in ("open", "high", "low", "close") if column in frame]
    if len(ohlc) != 4:
        result["errors"].append("缺少完整 OHLC 字段，无法核验价格冲突")
    # 在独立数值副本上核验，不补零、不修正价格、不改调用方数据。
    prices = frame[ohlc].apply(pd.to_numeric, errors="coerce")
    valid_prices = (prices.notna() & np.isfinite(prices) & prices.gt(0)).all(axis=1)
    # True/False 虽可转换为 1/0，但不是合法的价格记录。
    boolean_prices = frame[ohlc].apply(
        lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_)))
    ).any(axis=1)
    invalid_prices = ~valid_prices | boolean_prices
    result["invalid_price_row_count"] = int(invalid_prices.sum())

    def examples(mask):
        return [{"row_number": int(position) + 1, "date": str(frame["date"].iloc[position])}
                for position in np.flatnonzero(mask.to_numpy())[:5]]

    result["invalid_price_examples"] = examples(invalid_prices)
    if len(ohlc) == 4:
        invalid_range = ~invalid_prices & (
            prices["low"].gt(prices["high"])
            | prices["open"].lt(prices["low"]) | prices["open"].gt(prices["high"])
            | prices["close"].lt(prices["low"]) | prices["close"].gt(prices["high"])
        )
        result["invalid_ohlc_range_count"] = int(invalid_range.sum())
        result["invalid_ohlc_range_examples"] = examples(invalid_range)
    conflicts = []
    for day in duplicate_days:
        prices = frame.loc[days == day, ohlc]
        if (prices.nunique(dropna=False) > 1).any():
            conflicts.append(str(day.date()))
    result["conflicting_ohlc_day_count"] = len(conflicts)
    result["conflict_examples"] = conflicts[:5]
    covered = set(calendar_info()["covered_years"])
    unknown = set()
    nontrading = []
    for day in sorted(days.dropna().unique()):
        if day.year not in covered:
            unknown.add(day.year)
        if day.weekday() >= 5 or (day.year in covered and not is_trading_day(day)):
            nontrading.append(str(day.date()))
    result["unknown_calendar_years"] = sorted(unknown)
    result["nontrading_day_count"] = len(nontrading)
    result["nontrading_examples"] = nontrading[:5]
    for key, label in (("invalid_date_count", "无效日期行"),
                       ("invalid_price_row_count", "无效价格行（非有限正数）"),
                       ("invalid_ohlc_range_count", "OHLC价格区间矛盾"),
                       ("duplicate_day_count", "同日重复"),
                       ("conflicting_ohlc_day_count", "同日 OHLC 冲突"),
                       ("nontrading_day_count", "非交易日记录")):
        if result[key]:
            result["errors"].append(f"{label}: {result[key]}")
    return result
