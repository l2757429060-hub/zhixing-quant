"""
数据校验工具 — 回测前检查数据完整性，防止脏数据导致错误结论。
"""
import pandas as pd


def validate_backtest_data(data: dict) -> list:
    """检查回测输入数据质量。

    Args:
        data: {code: DataFrame} 股票数据字典

    Returns:
        list[str]: 警告信息列表。空列表 = 数据健康。
    """
    warnings = []
    if not data:
        return ["无数据：data 字典为空"]

    for code, df in data.items():
        name = str(code)

        # 行数不足
        if len(df) < 60:
            warnings.append(f"{name}: 仅 {len(df)} 行 (<60 最低要求)")
            continue

        # NaN 价格
        for col in ['open', 'high', 'low', 'close']:
            if col in df.columns and df[col].isna().any():
                nan_count = df[col].isna().sum()
                warnings.append(
                    f"{name}: {col} 列含 {nan_count} 个 NaN"
                )

        # 零成交量
        if 'volume' in df.columns:
            zero_vol = (df['volume'] <= 0).sum()
            if zero_vol > 0:
                warnings.append(
                    f"{name}: {zero_vol} 个交易日成交量为0（可能停牌）"
                )

        # high < low
        if 'high' in df.columns and 'low' in df.columns:
            invalid = (df['high'] < df['low']).sum()
            if invalid > 0:
                warnings.append(
                    f"{name}: {invalid} 行 high < low（数据错误）"
                )

        # close 不在 [low, high] 范围
        if all(c in df.columns for c in ['close', 'low', 'high']):
            out_of_range = (
                (df['close'] < df['low']) | (df['close'] > df['high'])
            ).sum()
            if out_of_range > 0:
                warnings.append(
                    f"{name}: {out_of_range} 行 close 超出 [low, high] 范围"
                )

    return warnings


def check_data_freshness(csv_manager, stock_codes: list,
                         sample_size: int = 100) -> dict:
    """抽样检查 CSV 数据新鲜度。

    Returns:
        {'latest_dates': [date, ...], 'has_today': bool, 'mode_date': date}
    """
    from datetime import datetime
    today = datetime.now().date()
    latest_dates = []

    check_codes = stock_codes[:min(sample_size, len(stock_codes))]
    for code in check_codes:
        try:
            df = csv_manager.read_stock(code)
            if not df.empty:
                latest = pd.to_datetime(df.iloc[0]['date']).date()
                latest_dates.append(latest)
        except Exception:
            pass

    if not latest_dates:
        return {'latest_dates': [], 'has_today': False, 'mode_date': None}

    from collections import Counter
    mode_date = Counter(latest_dates).most_common(1)[0][0]
    has_today = mode_date == today

    return {
        'latest_dates': latest_dates,
        'has_today': has_today,
        'mode_date': mode_date,
    }
