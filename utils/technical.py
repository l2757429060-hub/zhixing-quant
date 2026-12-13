"""
技术指标计算模块 - 通达信公式函数实现
"""
import pandas as pd
import numpy as np


def _check_descending(df):
    """校验数据为降序（最新在前），如果不是则报错而非静默计算错误。"""
    if 'date' in df.columns and len(df) > 1:
        if not (df['date'].iloc[0] > df['date'].iloc[-1]):
            raise ValueError("技术指标要求数据降序（最新在前），当前数据为升序")

def MA(series, n):
    """
    简单移动平均 - 正确处理倒序排列的数据

    对于倒序数据，MA(n)应该取当前及之后n-1个数据的平均值
    实现方式：反转数据 -> 计算rolling -> 反转回来
    """
    # 反转数据，使数据按时间正序排列
    reversed_series = series.iloc[::-1]
    
    # 在正序数据上计算MA（向前看n个值）
    ma_reversed = reversed_series.rolling(window=n, min_periods=1).mean()
    
    # 反转回来，恢复倒序
    return ma_reversed.iloc[::-1].reset_index(drop=True).set_axis(series.index)


def EMA(series, n):
    """
    指数移动平均 - 正确处理倒序排列的数据
    """
    reversed_series = series.iloc[::-1]
    ema_reversed = reversed_series.ewm(span=n, adjust=False, min_periods=1).mean()
    return ema_reversed.iloc[::-1].reset_index(drop=True).set_axis(series.index)


def LLV(series, n):
    """
    N周期最低值 - 正确处理倒序排列的数据
    """
    reversed_series = series.iloc[::-1]
    llv_reversed = reversed_series.rolling(window=n, min_periods=1).min()
    return llv_reversed.iloc[::-1].reset_index(drop=True).set_axis(series.index)


def HHV(series, n):
    """
    N周期最高值 - 正确处理倒序排列的数据
    """
    reversed_series = series.iloc[::-1]
    hhv_reversed = reversed_series.rolling(window=n, min_periods=1).max()
    return hhv_reversed.iloc[::-1].reset_index(drop=True).set_axis(series.index)


def SMA(X, n, m):
    """
    移动平均 - 通达信风格
    SMA(X,N,M): X的N日移动平均, M为权重
    公式: Y = (X*M + Y'*(N-M)) / N

    When m=1 (the most common case in KDJ/brick): uses vectorized ewm.
    alpha = M/N, which equals ewm(alpha=M/N, adjust=False).
    """
    if m == 1:
        # SMA(X,N,1) = EMA with alpha=1/N, adjust=False
        # ewm(alpha=1/n, adjust=False): Y[0]=X[0], Y[i]=alpha*X[i]+(1-alpha)*Y[i-1]
        alpha = 1.0 / n
        result = pd.Series(X.values, index=X.index).ewm(
            alpha=alpha, adjust=False, min_periods=1
        ).mean()
        result.iloc[0] = X.iloc[0]  # enforce starting value
        return result
    # General case (m > 1): fallback to loop (rarely used)
    result = pd.Series(index=X.index, dtype=float)
    result.iloc[0] = X.iloc[0]
    for i in range(1, len(X)):
        result.iloc[i] = (X.iloc[i] * m + result.iloc[i-1] * (n - m)) / n
    return result


def REF(series, n):
    """
    向前引用N周期 - 正确处理倒序排列的数据
    
    对于倒序数据（最新在前），REF(series, 1)应该获取"前一天"的数据
    实现方式：反转数据 -> shift -> 反转回来
    """
    reversed_series = series.iloc[::-1]
    ref_reversed = reversed_series.shift(n)
    return ref_reversed.iloc[::-1].reset_index(drop=True).set_axis(series.index)


def EXIST(cond, n):
    """
    N周期内是否存在满足COND的情况 - 正确处理倒序排列的数据
    """
    reversed_cond = cond.iloc[::-1]
    exist_reversed = reversed_cond.rolling(window=n, min_periods=1).max().astype(bool)
    return exist_reversed.iloc[::-1].reset_index(drop=True).set_axis(cond.index)


def get_board_from_code(code: str) -> str:
    """根据股票代码返回板块类型，用于涨跌停幅度判断"""
    code = str(code).zfill(6)
    if code.startswith('300') or code.startswith('301'):
        return 'gem'       # 创业板 ±20%
    elif code.startswith('688'):
        return 'star'      # 科创板 ±20%
    elif code.startswith(('8', '92', '4')):
        return 'bse'       # 北交所 ±30%
    elif code.startswith(('6', '0', '2')):
        return 'main'      # 主板 ±10%
    return 'main'


_LIMIT_PCT = {
    'main': 0.10,
    'gem': 0.20,
    'star': 0.20,
    'bse': 0.30,
    'st': 0.05,
}


def compute_limit_prices(code: str, prev_close: float, stock_name: str = ""):
    """根据股票代码和前日收盘价计算涨停价/跌停价。

    A股涨跌幅规则:
      - 主板 ±10%  (ST ±5%)
      - 创业板/科创板 ±20%
      - 北交所 ±30%
      - 新股首日 ±44% (暂不处理)
    """
    name = str(stock_name) if stock_name else ""
    if name.startswith("ST") or name.startswith("*ST") or "ST" in name:
        pct = 0.05
    else:
        board = get_board_from_code(str(code))
        pct = _LIMIT_PCT.get(board, 0.10)
    limit_up = round(prev_close * (1 + pct), 2)
    limit_down = round(prev_close * (1 - pct), 2)
    return limit_up, limit_down


def get_lot_size(code: str) -> int:
    """返回最小交易单位（股）。
    主板/创业板: 100股 | 科创板: 200股 | 北交所: 100股
    """
    code = str(code).zfill(6)
    if code.startswith('688'):
        return 200
    return 100


def is_at_limit_up(code: str, prev_close: float, today_close: float) -> bool:
    """判断当日是否涨停（容忍 0.5% 的浮点误差）"""
    limit_up, _ = compute_limit_prices(code, prev_close)
    return today_close >= limit_up * 0.995


def is_at_limit_down(code: str, prev_close: float, today_close: float) -> bool:
    """判断当日是否跌停（容忍 0.5% 的浮点误差）"""
    _, limit_down = compute_limit_prices(code, prev_close)
    return today_close <= limit_down * 1.005


def calculate_atr(df, period: int = 14):
    """Average True Range — 处理降序/升序数据均可。
    df 需含 high, low, close 列。返回与原 index 对齐的 Series。
    """
    df_calc = df.sort_values('date') if 'date' in df.columns else df.copy()
    high = df_calc['high']
    low = df_calc['low']
    prev_close = df_calc['close'].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False, min_periods=1).mean()
    return atr.reindex(df.index).fillna(atr.iloc[-1] if len(atr) > 0 else 0)


def FINANCE(df, field_code):
    """
    财务数据获取
    39: 总市值（注意：原通达信39是流通市值，本项目使用总市值）
    """
    if field_code == 39:
        return df.get('market_cap', pd.Series([0] * len(df), index=df.index))
    return pd.Series([0] * len(df), index=df.index)


def KDJ(df, n=9, m1=3, m2=3):
    """
    KDJ指标 — 向量化 RSV + 精确 SMA 递归。
    通达信：RSV = (C-LLV(L,N))/(HHV(H,N)-LLV(L,N))*100
           K = SMA(RSV,M1,1) / D = SMA(K,M2,1) / J = 3K-2D
    """
    if len(df) == 0:
        return pd.DataFrame({"K": [], "D": [], "J": []})
    is_descending = df['date'].iloc[0] > df['date'].iloc[-1]
    df_calc = df.iloc[::-1].reset_index(drop=True) if is_descending else df.copy().reset_index(drop=True)

    # 向量化 RSV
    low_n = df_calc['low'].rolling(window=n, min_periods=1).min()
    high_n = df_calc['high'].rolling(window=n, min_periods=1).max()
    rng = high_n - low_n
    rsv = pd.Series(50.0, index=df_calc.index)
    # 前 n-1 个周期用默认 50，有有效 range 的才计算
    valid = (rng > 0) & (np.arange(len(df_calc)) >= n - 1)
    rsv[valid] = (df_calc['close'][valid] - low_n[valid]) / rng[valid] * 100

    # 精确 SMA 递归（与通达信一致：初始值 50）
    k = pd.Series(50.0, index=df_calc.index)
    d = pd.Series(50.0, index=df_calc.index)
    for i in range(1, len(df_calc)):
        k.iloc[i] = (rsv.iloc[i] + k.iloc[i-1] * (m1 - 1)) / m1
        d.iloc[i] = (k.iloc[i] + d.iloc[i-1] * (m2 - 1)) / m2
    j = 3 * k - 2 * d

    result = pd.DataFrame({'K': k, 'D': d, 'J': j})
    if is_descending:
        result = result.iloc[::-1].reset_index(drop=True)
    result.index = df.index
    return result


def calculate_zhixing_trend(df, m1=14, m2=28, m3=57, m4=114):
    """
    计算知行趋势线指标

    指标定义:
    - 知行短期趋势线 = EMA(EMA(CLOSE,10),10)
      对收盘价连续做两次10日指数移动平均

    - 知行多空线 = (MA(CLOSE,m1) + MA(CLOSE,m2) + MA(CLOSE,m3) + MA(CLOSE,m4)) / 4
      四条均线平均值，默认使用 14, 28, 57, 114

    参数:
        m1, m2, m3, m4: 多空线计算用的MA周期，默认14, 28, 57, 114
    """
    # 知行短期趋势线 = EMA(EMA(CLOSE,10),10)
    short_term_trend = EMA(EMA(df['close'], 10), 10)
    
    # 知行多空线 = (MA(m1) + MA(m2) + MA(m3) + MA(m4)) / 4
    bull_bear_line = (MA(df['close'], m1) + MA(df['close'], m2) + 
                      MA(df['close'], m3) + MA(df['close'], m4)) / 4
    
    return pd.DataFrame({
        'short_term_trend': short_term_trend,
        'bull_bear_line': bull_bear_line
    }, index=df.index)


def calculate_brick_chart(df):
    """
    砖型图（Z哥战法核心指标）

    公式：
    VAR1A := (HHV(HIGH,4)-CLOSE)/(HHV(HIGH,4)-LLV(LOW,4))*100-90
    VAR2A := SMA(VAR1A,4,1)+100
    VAR3A := (CLOSE-LLV(LOW,4))/(HHV(HIGH,4)-LLV(LOW,4))*100
    VAR4A := SMA(VAR3A,6,1)
    VAR5A := SMA(VAR4A,6,1)+100
    VAR6A := VAR5A-VAR2A
    砖型图 := IF(VAR6A>4, VAR6A-4, 0)

    Returns DataFrame with columns:
        brick_value: 砖型图值（>0 为红砖，0 为无信号）
        brick_color: 1=红砖(看多), 0=持平, -1=绿砖(看空)
        brick_xg: 首次红转绿后的再次翻红（选股信号）
    """
    df = df.copy()
    original_index = df.index
    if 'date' in df.columns:
        df = df.sort_values('date')
    n = len(df)

    # --- Vectorized HHV(4) / LLV(4) ---
    high_s = pd.Series(df['high'].values)
    low_s = pd.Series(df['low'].values)
    close_s = pd.Series(df['close'].values)
    hhv4 = high_s.rolling(4, min_periods=1).max()
    llv4 = low_s.rolling(4, min_periods=1).min()
    denom = hhv4 - llv4

    # VAR1A: (HHV(H,4)-C)/(HHV(H,4)-LLV(L,4))*100 - 90
    # VAR3A: (C-LLV(L,4))/(HHV(H,4)-LLV(L,4))*100
    var1a = np.zeros(n)
    var3a = np.zeros(n)

    valid = denom > 0
    var1a[valid] = (hhv4[valid] - close_s[valid]) / denom[valid] * 100 - 90
    var3a[valid] = (close_s[valid] - llv4[valid]) / denom[valid] * 100

    # Fill denom=0: i=0 uses default (0/50), then propagate forward（向量化 ffill）
    valid_arr = valid.values
    var1a = np.where(valid_arr, var1a, np.nan)
    var3a = np.where(valid_arr, var3a, np.nan)
    var1a = pd.Series(var1a).ffill().fillna(0).values
    var3a = pd.Series(var3a).ffill().fillna(50).values

    # --- SMA stages (same as original) ---
    var2a = SMA(pd.Series(var1a), 4, 1).values + 100
    var4a = SMA(pd.Series(var3a), 6, 1).values
    var5a = SMA(pd.Series(var4a), 6, 1).values + 100
    var6a = var5a - var2a

    # 砖型图 := IF(VAR6A>4, VAR6A-4, 0)
    brick_value = np.where(var6a > 4, var6a - 4, 0)

    # --- Vectorized brick_color ---
    # diff[i-1]>0→1, <0→-1, ==0→继承前一个；brick_color[0] 取第一个非零 diff 方向
    diff = np.diff(brick_value)
    sign = np.where(diff > 0, 1, np.where(diff < 0, -1, 0))
    nonzero = sign[sign != 0]
    init_dir = int(nonzero[0]) if len(nonzero) > 0 else 0
    sign_f = sign.astype(float)
    sign_f[sign_f == 0] = np.nan
    sign_ffill = pd.Series(sign_f).ffill().fillna(init_dir).values.astype(int)
    brick_color = np.zeros(n, dtype=int)
    brick_color[0] = init_dir
    brick_color[1:] = sign_ffill

    # --- Vectorized XG ---
    brick_xg = np.zeros(n, dtype=bool)
    brick_xg[1:] = (brick_color[1:] == 1) & (brick_color[:-1] <= 0)

    result = pd.DataFrame({
        'brick_value': brick_value,
        'brick_color': brick_color,
        'brick_xg': brick_xg,
    }, index=df.index)
    return result.reindex(original_index)


def calculate_macd(df, fast=12, slow=26, signal=9, trend_smooth=1):
    """
    MACD 指标计算（Z哥战法：一票否决权指标，趋势型 DIF）

    原始通达信公式：
    DIF_raw:EMA(CLOSE,12)-EMA(CLOSE,26)
    DEA:EMA(DIF_raw,9)
    MACD:(DIF-DEA)*2

    趋势型 DIF（Z哥战法核心改进）：
    DIF = EMA(DIF_raw, trend_smooth)
    对原始DIF做二次平滑，过滤短期噪声，反映真正的趋势方向。
    用法：
      - DIF>0 = 多头趋势确立（不是简单穿过零轴，而是趋势确认在零轴上）
      - DIF<0 = 空头趋势，一票否决
      - 趋势DIF斜率 = 趋势强弱（陡峭=加速，走平=衰减）
      - DIF_raw 仍用于金叉/死叉计算（捕捉转折点）

    金叉:=CROSS(DIF_raw,DEA)
    零下二金/零上二金同原逻辑。

    Returns DataFrame with columns:
        dif (趋势型), dif_raw (原始), dea, macd,
        golden_cross, death_cross,
        zero_below_second_golden, zero_above_second_golden
    """
    if len(df) == 0:
        return pd.DataFrame({
            "dif": [], "dif_raw": [], "dea": [], "macd": [],
            "golden_cross": [], "death_cross": [],
            "zero_below_second_golden": [], "zero_above_second_golden": [],
            "dif_danger": [],
        })
    original_index = df.index
    if 'date' in df.columns:
        df = df.sort_values('date')

    close = df['close'].values
    n = len(close)

    # DIF_raw = EMA(C,12) - EMA(C,26)
    close_series = pd.Series(close)
    ema12 = close_series.ewm(span=fast, adjust=False, min_periods=1).mean().values
    ema26 = close_series.ewm(span=slow, adjust=False, min_periods=1).mean().values
    dif_raw = ema12 - ema26

    # 趋势型 DIF = EMA(DIF_raw, trend_smooth) — 二次平滑，过滤噪声
    dif_trend = pd.Series(dif_raw).ewm(span=trend_smooth, adjust=False, min_periods=1).mean().values

    # DEA = EMA(DIF_raw, 9) — 仍用原始DIF计算，保持金叉灵敏度
    dea = pd.Series(dif_raw).ewm(span=signal, adjust=False, min_periods=1).mean().values

    # MACD = (DIF_trend - DEA)*2 — 用趋势DIF计算柱，反映趋势动能
    macd = (dif_trend - dea) * 2

    # 金叉 / 死叉 — 用原始DIF捕捉转折，趋势DIF确认方向
    golden_cross = np.zeros(n, dtype=bool)
    death_cross = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if dif_raw[i] > dea[i] and dif_raw[i-1] <= dea[i-1]:
            golden_cross[i] = True
        elif dif_raw[i] < dea[i] and dif_raw[i-1] >= dea[i-1]:
            death_cross[i] = True

    # 零下金次: 统计自 DEA 最近一次 >=0 以来金叉次数
    # BARSLAST(DEA>=0): 距离最近一次 DEA>=0 的周期数
    bars_since_dea_above = np.zeros(n, dtype=int)
    last_dea_above = -1
    for i in range(n):
        if dea[i] >= 0:
            last_dea_above = i
        bars_since_dea_above[i] = i - last_dea_above if last_dea_above >= 0 else i + 1

    # 零上金次: 统计自 DEA 最近一次 <=0 以来金叉次数
    bars_since_dea_below = np.zeros(n, dtype=int)
    last_dea_below = -1
    for i in range(n):
        if dea[i] <= 0:
            last_dea_below = i
        bars_since_dea_below[i] = i - last_dea_below if last_dea_below >= 0 else i + 1

    # COUNT(金叉, BARSLAST(DEA>=0)) → 零下金的次数
    gold_count_below_zero = np.zeros(n, dtype=int)
    for i in range(n):
        count = 0
        start = i - bars_since_dea_above[i] + 1
        if start < 0:
            start = 0
        for j in range(start, i + 1):
            if golden_cross[j]:
                count += 1
        gold_count_below_zero[i] = count

    # COUNT(金叉, BARSLAST(DEA<=0)) → 零上金的次数
    gold_count_above_zero = np.zeros(n, dtype=int)
    for i in range(n):
        count = 0
        start = i - bars_since_dea_below[i] + 1
        if start < 0:
            start = 0
        for j in range(start, i + 1):
            if golden_cross[j]:
                count += 1
        gold_count_above_zero[i] = count

    # 零下二金: 金叉 AND DEA<0 AND COUNT(零下金次=2, 21)=1
    zero_below_second_golden = np.zeros(n, dtype=bool)
    for i in range(n):
        if golden_cross[i] and dea[i] < 0:
            # COUNT(零下金次=2, 21)
            count_in_21 = 0
            start_21 = max(0, i - 20)
            for k in range(start_21, i + 1):
                if gold_count_below_zero[k] == 2:
                    count_in_21 += 1
            if count_in_21 == 1:
                zero_below_second_golden[i] = True

    # 零上二金: 金叉 AND DEA>0 AND 零上金次>=2
    zero_above_second_golden = np.zeros(n, dtype=bool)
    for i in range(n):
        if golden_cross[i] and dea[i] > 0 and gold_count_above_zero[i] >= 2:
            zero_above_second_golden[i] = True

    # DIF危险区: 趋势DIF向下衰减、逼近零轴 → 即使还在零轴上也要警惕
    # 条件：DIF斜率<0（下降中） AND DIF < 近期峰值的30%
    dif_danger = np.zeros(n, dtype=bool)
    lookback = 20
    for i in range(lookback, n):
        recent_peak = np.max(dif_trend[i-lookback:i+1])
        if recent_peak > 0.5:  # 只对之前有过明显多头趋势的做判断
            # DIF正从上方逼近零轴
            declining = dif_trend[i] < dif_trend[i-1] < dif_trend[i-2]  # 连续3天下降
            near_zero = dif_trend[i] < recent_peak * 0.3  # 不到峰值的30%
            if declining and near_zero:
                dif_danger[i] = True

    result = pd.DataFrame({
        'dif': dif_trend,       # 趋势型DIF（用于一票否决、趋势判断）
        'dif_raw': dif_raw,     # 原始DIF（用于金叉死叉计算）
        'dea': dea,
        'macd': macd,           # (趋势DIF - DEA) * 2
        'golden_cross': golden_cross,
        'death_cross': death_cross,
        'zero_below_second_golden': zero_below_second_golden,
        'zero_above_second_golden': zero_above_second_golden,
        'dif_danger': dif_danger,  # DIF衰减逼近零轴预警
    }, index=df.index)

    return result.reindex(original_index)

# ═══════════════════════════════════════════
# 单针下二十 — 多周期随机指标
# ═══════════════════════════════════════════

def calculate_single_needle(df, n1=5, n2=60):
    """
    单针下二十指标：四周期 Stochastic 位置线 + 四类买入信号

    公式逻辑：
      短期 = 100*(C-LLV(L,N1))/(HHV(C,N1)-LLV(L,N1))
      中期 = 100*(C-LLV(L,10))/(HHV(C,10)-LLV(L,10))
      中长期 = 100*(C-LLV(L,20))/(HHV(C,20)-LLV(L,20))
      长期 = 100*(C-LLV(L,N2))/(HHV(C,N2)-LLV(L,N2))

    买入信号：
      1. 四线归零: 所有周期同时见底 (四线 ≤ 6)
      2. 白线下30: 短期回调 + 长期强势 (短期≤30 AND 长期≥85)
      3. 白穿红线: 短期上穿长期 + 长期低位 (CROSS + 长期<20)
      4. 白穿黄线: 短期上穿中期 + 中期低位 (CROSS + 中期<30)
    """
    close = df['close'].values.astype(float)
    low = df['low'].values.astype(float)
    high = df['high'].values.astype(float)
    n = len(close)

    def llv(arr, period):
        return pd.Series(arr).rolling(period, min_periods=1).min().values

    def hhv(arr, period):
        return pd.Series(arr).rolling(period, min_periods=1).max().values

    # 四条位置线
    short_line = 100 * (close - llv(low, n1)) / (hhv(close, n1) - llv(low, n1) + 1e-10)
    mid_line = 100 * (close - llv(low, 10)) / (hhv(close, 10) - llv(low, 10) + 1e-10)
    mid_long_line = 100 * (close - llv(low, 20)) / (hhv(close, 20) - llv(low, 20) + 1e-10)
    long_line = 100 * (close - llv(low, n2)) / (hhv(close, n2) - llv(low, n2) + 1e-10)

    # 四类买入信号（向量化，等价于原逐元素比较）
    signal_zero = (short_line <= 6) & (mid_line <= 6) & (mid_long_line <= 6) & (long_line <= 6)
    signal_under30 = (short_line <= 30) & (long_line >= 85)

    signal_cross_long = np.zeros(n, dtype=bool)
    signal_cross_long[1:] = ((short_line[1:] > long_line[1:]) &
                             (short_line[:-1] <= long_line[:-1]) &
                             (long_line[1:] < 20))
    signal_cross_mid = np.zeros(n, dtype=bool)
    signal_cross_mid[1:] = ((short_line[1:] > mid_line[1:]) &
                            (short_line[:-1] <= mid_line[:-1]) &
                            (mid_line[1:] < 30))

    # Any buy signal
    any_signal = signal_zero | signal_under30 | signal_cross_long | signal_cross_mid

    # Generate signal name
    signal_name = np.full(n, '', dtype=object)
    for i in range(n):
        names = []
        if signal_zero[i]: names.append('四线归零')
        if signal_under30[i]: names.append('白线下30')
        if signal_cross_long[i]: names.append('白穿红线')
        if signal_cross_mid[i]: names.append('白穿黄线')
        signal_name[i] = '+'.join(names) if names else ''

    result = pd.DataFrame({
        'sn_short': short_line,
        'sn_mid': mid_line,
        'sn_mid_long': mid_long_line,
        'sn_long': long_line,
        'sn_signal_zero': signal_zero,
        'sn_signal_under30': signal_under30,
        'sn_signal_cross_long': signal_cross_long,
        'sn_signal_cross_mid': signal_cross_mid,
        'sn_any_signal': any_signal,
        'sn_signal_name': signal_name,
    }, index=df.index)

    return result.reindex(df.index)
