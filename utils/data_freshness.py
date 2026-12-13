"""DataContext 和数据质量门禁共享的样本新鲜度判定。"""
from collections import Counter
from datetime import date

from utils.trading_calendar import is_trading_day, trading_days_between

MIN_FRESH_RATIO = 0.9


def summarize_freshness(latest_dates, expected_day, sample_size):
    """latest_dates 为 code -> 最新日期；读取失败也保留在样本分母中。"""
    dates = Counter()
    invalid = []
    lag_by_code = {}
    for code, value in latest_dates.items():
        try:
            day = value if isinstance(value, date) else date.fromisoformat(str(value)[:10])
            if day > expected_day:
                invalid.append(f"{code}: {day} 晚于应有完整日线 {expected_day}")
                continue
            if not is_trading_day(day):
                invalid.append(f"{code}: {day} 为休市日")
                continue
            lag_by_code[code] = trading_days_between(day, expected_day)
            dates[str(day)] += 1
        except (TypeError, ValueError) as exc:
            invalid.append(f"{code}: 日期无效 ({exc})")

    # 同票时取较旧日期：一个新文件不能掩盖同样多的旧文件。
    distribution = sorted(dates.items(), key=lambda item: (-item[1], item[0]))
    mode_date, mode_count = distribution[0] if distribution else (None, 0)
    lag = trading_days_between(mode_date, expected_day) if mode_date else None
    fresh_count = dates.get(str(expected_day), 0)
    fresh_ratio = fresh_count / sample_size if sample_size else 0.0
    ok = lag == 0 and fresh_ratio >= MIN_FRESH_RATIO and not invalid
    return {
        "ok": ok,
        "status": "ok" if ok else ("invalid" if invalid else "stale"),
        "sampled": sample_size,
        "checked": len(lag_by_code),
        "mode_date": mode_date,
        "mode_count": mode_count,
        "latest_date": max(dates) if dates else None,
        "latest_trading_day": str(expected_day),
        "staleness_days": lag,
        "staleness_unit": "trading_days",
        "fresh_count": fresh_count,
        "fresh_ratio": round(fresh_ratio, 4),
        "required_fresh_ratio": MIN_FRESH_RATIO,
        "date_distribution": distribution[:5],
        "read_error_count": max(0, sample_size - len(latest_dates)),
        "invalid_samples": invalid[:10],
    }
