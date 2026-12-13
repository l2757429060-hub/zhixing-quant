"""
砖型图独立选股策略（Z哥战法核心指标）

公式：
  VAR1A := (HHV(HIGH,4)-CLOSE)/(HHV(HIGH,4)-LLV(LOW,4))*100-90
  VAR2A := SMA(VAR1A,4,1)+100
  VAR3A := (CLOSE-LLV(LOW,4))/(HHV(HIGH,4)-LLV(LOW,4))*100
  VAR4A := SMA(VAR3A,6,1)
  VAR5A := SMA(VAR4A,6,1)+100
  VAR6A := VAR5A-VAR2A
  砖型图 := IF(VAR6A>4, VAR6A-4, 0)

信号规则（Z哥战法）：
  - 红砖（砖型图递增）= 持有/看多
  - 绿砖（砖型图递减）= 减仓/离场
  - XG（首次翻红）= 买入信号，绿转红当天
  - "红持绿空" = 红砖持有，绿砖空仓

选股逻辑：
  1. 当天砖型图为红砖（继续持有）或 XG 触发（新买入信号）
  2. 绿砖直接过滤（空仓信号）
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from strategy_lab.e01_score_ema.base_strategy import BaseStrategy
from utils.technical import calculate_brick_chart, calculate_macd


class BrickChartStrategy(BaseStrategy):
    """砖型图独立选股策略"""

    def __init__(self, params=None):
        default_params = {
            'min_red_days': 1,      # 最少连续红砖天数
            'avoid_green': True,    # 过滤绿砖（强制执行）
            # 可选：只在知行多空线上方指定幅度内做砖型图。
            # None 保持历史策略口径；单位为百分比。
            'bullbear_entry_pct': None,
            # MACD 一票否决权参数
            'macd': {
                'enabled': True,
                'fast': 12,
                'slow': 26,
                'signal': 9,
                'signal_lookback': 21,
                'veto_mode': 'moderate',
            }
        }
        if params:
            default_params.update(params)
        super().__init__("砖型图策略", default_params)

    def calculate_indicators(self, df, realtime_caps: dict = None) -> pd.DataFrame:
        """轻量：共享指标（MACD/砖型图）已由 _calculate_shared_indicators 预计算，
        这里只补砖型图特有的红绿连续天数。"""
        # 连续天数按时间正序累计，再恢复调用方顺序。
        original_index = df.index
        result = df.sort_values('date').copy()

        # 砖型图已在共享指标中计算，这里只补 streak
        if 'brick_color' in result.columns:
            brick = result['brick_color'].values
            # 连续红/绿天数（向量化：段内 cumsum，等价于原逐行循环）
            is_red = pd.Series(brick == 1)
            red_streak = is_red.groupby((~is_red).cumsum()).cumsum().values.astype(int)
            is_green = pd.Series(brick == -1)
            green_streak = is_green.groupby((~is_green).cumsum()).cumsum().values.astype(int)
            result['brick_red_streak'] = red_streak
            result['brick_green_streak'] = green_streak

        return result.reindex(original_index)

    def select_stocks(self, df, stock_name='') -> list:
        """
        选股逻辑（修复版）：
        - 绿砖：直接过滤（"绿空"原则）
        - 红砖：不再是独立买入信号，仅作为持有参考
        - XG + 趋势确认：砖型翻红且短期趋势线上穿或J值低位，才作为买入信号
        """
        if df.empty:
            return []

        # 过滤退市/ST
        if stock_name:
            invalid = ['退', '未知', '退市', '已退']
            if any(kw in stock_name for kw in invalid):
                return []
            if stock_name.startswith('ST') or stock_name.startswith('*ST'):
                return []

        latest = df.iloc[0]

        # 最新一天无效交易
        if latest['volume'] <= 0 or pd.isna(latest['close']):
            return []

        # ===== 指标开关 =====
        feats = self.params.get('features', {})

        # 前置条件：趋势线在上
        if feats.get('trend_check', True):
            if latest.get('short_term_trend', 0) <= latest.get('bull_bear_line', 0):
                return []

        # 线附近的砖型图：价格必须在多空线上方，且不超过指定距离。
        # 使用已完成日线，信号仍由回测引擎在下一可成交开盘执行。
        band_pct = feats.get('bullbear_entry_pct', self.params.get('bullbear_entry_pct'))
        if band_pct is not None:
            bullbear = latest.get('bull_bear_line', 0)
            close = latest.get('close', 0)
            if bullbear <= 0 or close < bullbear or close > bullbear * (1 + float(band_pct) / 100):
                return []

        brick_color = latest['brick_color']
        brick_xg = latest['brick_xg']
        brick_value = latest['brick_value']
        red_streak = latest['brick_red_streak']
        green_streak = latest['brick_green_streak']

        # 绿砖过滤
        if feats.get('avoid_green', self.params.get('avoid_green', True)):
            if brick_color == -1:
                return []

        # MACD 一票否决权
        if feats.get('macd_filter', self.params.get('macd', {}).get('enabled', True)):
            dif_val = latest.get('dif', 0)
            if dif_val < 0:
                return []
            if latest.get('dif_danger', False):
                return []

        # ===== XG 信号 =====
        if brick_xg or (brick_color == 1 and red_streak >= 2):
            if feats.get('brick_confirm', True):
                if not self._confirm_xg(df):
                    return []

            reasons = ['砖型翻红/XG买入信号(趋势共振确认)']

            # MACD 信号加分标记
            macd_params = self.params.get('macd', {})
            if macd_params.get('enabled', True):
                lookback = macd_params.get('signal_lookback', 21)
                lookback_macd = df.head(lookback)
                if lookback_macd['zero_above_second_golden'].any():
                    reasons.append('零上二金(主升)')

            category = 'brick_xg'
        else:
            # 纯红砖不做买入信号
            return []

        signal = {
            'date': latest['date'],
            'close': round(latest['close'], 2),
            'brick_value': round(brick_value, 2),
            'brick_color': int(brick_color),
            'brick_xg': bool(brick_xg),
            'red_streak': int(red_streak),
            'green_streak': int(green_streak),
            'reasons': reasons,
            'category': category,
        }

        return [signal]

    @staticmethod
    def _confirm_xg(df) -> bool:
        """
        XG 信号确认：砖型翻红必须配合趋势/动能共振。
        条件（满足其一即可）：
        1. 价格上涨（今日收盘 > 昨日收盘）+ 砖型值增幅 > 10（有效突破）
        2. J 值 < 30（超卖区反转）
        3. 价格在 10 日均线附近（±3%）有支撑
        """
        if len(df) < 10:
            return False

        latest = df.iloc[0]
        prev = df.iloc[1]
        close = latest.get('close', 0)
        prev_close = prev.get('close', 0)

        # 条件1: 价格上行 + 砖型值有效跃升
        brick_vals = df['brick_value'].values[:3]
        if close > prev_close and len(brick_vals) >= 2:
            if brick_vals[0] - brick_vals[1] > 10:
                return True

        # 条件2: J 值低位
        j_val = latest.get('J', None)
        if j_val is not None and not pd.isna(j_val) and j_val < 30:
            return True

        # 条件3: 价格在10日均线 ±3%
        if len(df) >= 10:
            ma10 = df['close'].head(10).mean()
            if ma10 > 0 and abs(close - ma10) / ma10 <= 0.03:
                return True

        # 都不满足 = XG 信号不可靠
        return False
