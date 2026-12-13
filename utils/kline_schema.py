"""
统一K线数据契约 — 借鉴 adata 的 StockMarketTemplate 标准列名思想。

所有数据源（TDX直连 / 腾讯HTTP / 百度PAE / akshare…）的K线输出都映射到这套标准列，
调度器和调用方只依赖标准列名，不依赖某个源的原始字段。新增数据源时在此注册列名映射。

标准列语义：
  date     交易日 (datetime)
  open/high/low/close  开盘/最高/最低/收盘 (float)
  volume   成交量 (股, shares)
  amount   成交额 (元)
  turnover 换手率 (%)
  market_cap 总市值 (元, 历史行不含则填0)
"""
import pandas as pd

# 标准K线列顺序（新增列需同步更新各源映射）
KLINE_COLUMNS = ['date', 'open', 'high', 'low', 'close',
                 'volume', 'amount', 'turnover', 'market_cap']

# 各源列名 → 标准列名 的映射（value 为 None 表示该源不提供，填 0）
SOURCE_COLUMN_MAP = {
    'tdx': {'date': 'date', 'open': 'open', 'high': 'high', 'low': 'low',
            'close': 'close', 'volume': 'volume', 'amount': 'amount',
            'turnover': 'turnover', 'market_cap': 'market_cap'},
    'tencent': {'date': 'date', 'open': 'open', 'high': 'high', 'low': 'low',
                'close': 'close', 'volume': 'volume', 'amount': 'amount',
                'turnover': 'turnover', 'market_cap': 'market_cap'},
    'baidu': {'date': 'date', 'open': 'open', 'high': 'high', 'low': 'low',
              'close': 'close', 'volume': 'volume', 'amount': 'amount',
              'turnover': 'turnover', 'market_cap': 'market_cap'},
    # akshare (东财) 中文列，未来接入时启用
    'akshare': {'date': '日期', 'open': '开盘', 'close': '收盘',
                'high': '最高', 'low': '最低', 'volume': '成交量',
                'amount': '成交额', 'turnover': '换手率',
                'change_pct': '涨跌幅', 'market_cap': None},
}

# 各源成交量换算系数（手 → 股）
SOURCE_VOLUME_FACTOR = {
    'tdx': 100.0,      # TDX vol 单位: 手
    'tencent': 100.0,  # 腾讯 fqkline vol 单位: 手
    'baidu': 1.0,      # 百度 PAE vol 已是股
    'akshare': 1.0,    # 东财已返回股
}


# 日线的价格和成交量是同一交易日记录是否可安全合并的最小事实集。成交额、
# 换手率和市值会由不同来源/时点补充，因此它们不同并不单独代表日线价格冲突。
DAILY_BAR_IDENTITY_COLUMNS = ('open', 'high', 'low', 'close', 'volume')


class DailyBarConflictError(ValueError):
    """同一自然日存在不一致 OHLCV 记录，不能安全落盘。"""


def normalize_daily_dates(df: pd.DataFrame, *, strict: bool = False) -> pd.DataFrame:
    """将日线时间戳规范为无时区的本地自然日。

    日线数据源有时会混用 ``00:00``、``15:00`` 和仅日期格式。这里仅去掉
    时分秒，不推断跨日、更不把盘中时间滚动到相邻交易日。非严格模式保持
    ``normalize_kline`` 原有的宽容性，把无法解析的日期置为 ``NaT``；落盘前
    调用严格模式则拒绝无效或带时区的日期，避免产生不可审计的 CSV。
    """
    if 'date' not in df.columns:
        raise ValueError("日线缺少 date 字段")

    normalized = df.copy()
    try:
        # ``format='mixed'`` 逐项解析，避免首行只有日期时把随后带时分秒的行
        # 意外解析为 NaT。
        dates = pd.to_datetime(
            normalized['date'].astype(str), format='mixed', errors='coerce'
        )
        if dates.dt.tz is not None:
            raise ValueError("日线日期必须使用无时区的本地交易日期")
        normalized['date'] = dates.dt.normalize()
    except (TypeError, ValueError, AttributeError) as exc:
        if strict:
            raise ValueError("日线日期格式或时区不受支持，拒绝持久化") from exc
        normalized['date'] = pd.Series(pd.NaT, index=normalized.index)

    if strict and normalized['date'].isna().any():
        raise ValueError("日线存在无效或空日期，拒绝持久化")
    return normalized


def canonicalize_daily_bars(df: pd.DataFrame) -> pd.DataFrame:
    """规范日线日期并仅合并可证明相同的同日记录。

    同一自然日的 OHLCV 任一字段不同，就无法判断哪个来源/复权口径正确，
    因而抛出 :class:`DailyBarConflictError` 而不是静默覆盖。OHLCV 完全一致
    的重复记录按稳定输入顺序保留第一条，并输出日期倒序的单日记录。
    """
    canonical = normalize_daily_dates(df, strict=True)
    if canonical.empty:
        return canonical

    duplicate_mask = canonical['date'].duplicated(keep=False)
    if duplicate_mask.any():
        missing = [column for column in DAILY_BAR_IDENTITY_COLUMNS
                   if column not in canonical.columns]
        if missing:
            raise DailyBarConflictError(
                "同日重复日线缺少 OHLCV 字段，无法安全去重: "
                + ', '.join(missing)
            )

        conflict_days = []
        for day, group in canonical.loc[duplicate_mask].groupby('date', sort=True):
            if (group.loc[:, DAILY_BAR_IDENTITY_COLUMNS]
                    .nunique(dropna=False) > 1).any():
                conflict_days.append(str(day.date()))
        if conflict_days:
            raise DailyBarConflictError(
                "同一交易日 OHLCV 冲突，拒绝覆盖 CSV: "
                + ', '.join(conflict_days[:5])
            )

    # mergesort 保留原始行顺序作为同日完全重复记录的确定性决胜规则。
    canonical = canonical.sort_values('date', ascending=False, kind='mergesort')
    return canonical.drop_duplicates(subset=['date'], keep='first').reset_index(drop=True)


def normalize_kline(df: pd.DataFrame, source: str,
                    volume_factor: float = None,
                    amount_factor: float = 1.0) -> pd.DataFrame:
    """将任意源的K线DataFrame映射到标准schema。

    Args:
        df: 源DataFrame（列名为该源原始列名）
        source: 数据源标识，见 SOURCE_COLUMN_MAP
        volume_factor: 覆盖默认成交量换算系数（手→股）
        amount_factor: 成交额换算系数，默认1.0

    Returns:
        标准schema的DataFrame（列顺序 = KLINE_COLUMNS，缺失列填0），
        输入为空/无法映射时返回空DataFrame。
    """
    mapping = SOURCE_COLUMN_MAP.get(source)
    if df is None or df.empty or mapping is None:
        return pd.DataFrame(columns=KLINE_COLUMNS)

    std = pd.DataFrame()
    for std_col, src_col in mapping.items():
        if src_col and src_col in df.columns:
            std[std_col] = df[src_col]
        else:
            std[std_col] = 0  # 源列缺失或该源不提供 → 填0

    # 成交量单位换算（手→股）；未覆盖时用源默认系数
    if 'volume' in std.columns:
        factor = volume_factor if volume_factor is not None \
            else SOURCE_VOLUME_FACTOR.get(source, 1.0)
        if factor != 1.0:
            std['volume'] = pd.to_numeric(std['volume'], errors='coerce') * factor

    # 数值列类型统一 + 缺失填0
    numeric = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turnover']
    for c in numeric:
        std[c] = pd.to_numeric(std[c], errors='coerce').fillna(0.0)
    std['market_cap'] = pd.to_numeric(std['market_cap'], errors='coerce').fillna(0).astype(int)

    # 日线按自然日存储；00:00、15:00 等同日时间戳不得制造两根日K。
    if 'date' in std.columns:
        std = normalize_daily_dates(std)

    return std[KLINE_COLUMNS]
