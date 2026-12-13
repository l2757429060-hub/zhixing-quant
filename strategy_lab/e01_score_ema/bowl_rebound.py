"""普通B1：N型上涨结构、缩量回踩、双线支撑、J低位与MACD零上红柱。"""
import pandas as pd
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from strategy_lab.e01_score_ema.base_strategy import BaseStrategy
from utils.technical import (
    MA, EMA, LLV, HHV, REF, EXIST,
    KDJ, calculate_zhixing_trend, calculate_macd
)

logger = logging.getLogger(__name__)

# 市值缺失告警限流：全市场扫描时避免逐股刷警告（曾造成上万行日志洪水）
_MISSING_CAPS_STATE = {"count": 0, "warned": set()}


class BowlReboundStrategy(BaseStrategy):
    """碗口反弹策略 - 分类标记版"""
    
    def __init__(self, params=None):
        # 默认参数（与 config/strategy_params.yaml 保持一致）
        default_params = {
            'N': 3,              # 与配置文件一致；未重新选优
            'M': 20,             # 回溯天数
            'CAP': 4000000000,   # 总市值>40亿
            'J_VAL': 12,         # 普通B1：J值硬上限
            'duokong_pct': 5,    # 碗口容差：多空线上方±5%视为碗底下方
            'short_pct': 3,      # 与配置文件一致
            'prior_shrink_days': 5,  # 倍量前缩量确认：前N天均量<倍量日量
            'M1': 14,            # MA周期1 (多空线)
            'M2': 28,            # MA周期2 (多空线)
            'M3': 57,            # MA周期3 (多空线)
            'M4': 114,           # MA周期4 (多空线)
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
        
        # 合并用户参数
        if params:
            default_params.update(params)
        
        super().__init__("碗口反弹策略", default_params)
    
    def calculate_indicators(self, df, realtime_caps: dict = None) -> pd.DataFrame:
        """计算 B1 特有指标 — 对齐参考文献"""
        result = df.sort_values('date', ascending=False).copy()

        # 1. 上升趋势
        result['trend_above'] = result['short_term_trend'] > result['bull_bear_line']

        # 2. 碗口位置 — 参考："股价在短期趋势线之下、多空线之上"
        # fall_in_bowl: 收盘价严格在双线之间
        result['fall_in_bowl'] = (
            (result['close'] >= result['bull_bear_line']) &
            (result['close'] <= result['short_term_trend'])
        )
        # near_duokong: 收盘在多空线上方 duokong_pct% 内（碗底附近）
        duokong_pct = self.params['duokong_pct'] / 100
        result['near_duokong'] = (
            (result['close'] >= result['bull_bear_line']) &
            (result['close'] <= result['bull_bear_line'] * (1 + duokong_pct))
        )
        # near_short_trend: 收盘在短期趋势线下方 short_pct% 内（碗口附近）
        short_pct = self.params['short_pct'] / 100
        result['near_short_trend'] = (
            (result['close'] <= result['short_term_trend']) &
            (result['close'] >= result['short_term_trend'] * (1 - short_pct))
        )

        # 3. 放量阳线 + 前期缩量确认 — 参考："缩量后出现倍量阳线"
        if 'vol_ratio' not in result.columns:
            from utils.technical import REF
            prev_vol = REF(result['volume'], 1)
            prev_vol[prev_vol == 0] = 1
            result['vol_ratio'] = result['volume'] / prev_vol
        result['vol_surge'] = result['vol_ratio'] >= self.params['N']
        result['positive_candle'] = result['close'] > result['open']
        result['market_cap_ok'] = self._check_market_cap(result, realtime_caps)

        # 前期缩量：倍量日前 prior_shrink_days 天均量明显低于倍量日
        prior_days = self.params.get('prior_shrink_days', 5)
        from utils.technical import MA
        avg_vol = MA(result['volume'], prior_days).shift(-1)
        result['prior_shrink'] = result['volume'] >= avg_vol * 1.5  # 倍量日量 > 前N日均量 * 1.5

        result['key_candle'] = (
            result['vol_surge'] &
            result['positive_candle'] &
            result['market_cap_ok'] &
            result['prior_shrink']
        )

        # 4. 异动
        from utils.technical import EXIST
        result['abnormal'] = EXIST(result['key_candle'], self.params['M'])

        # 5. J值低位 + 拐头向上（最近3日内，降序数据：shift(-1)=昨天）
        result['j_low'] = result['J'] <= self.params['J_VAL']
        j_up = (result['J'] > result['J'].shift(-1)).fillna(False)
        result['j_turning_up'] = (
            j_up | j_up.shift(-1).fillna(False) | j_up.shift(-2).fillna(False)
        )

        # 6. K线金叉确认（最近3日内，降序数据：shift(-1)=昨天）
        k_cross = (result['K'] > result['D']) & (result['K'].shift(-1) <= result['D'].shift(-1))
        k_cross.iloc[-1] = False  # 末行无历史
        result['k_golden_cross'] = (
            k_cross | k_cross.shift(-1).fillna(False) | k_cross.shift(-2).fillna(False)
        )

        from strategy_lab.e01_score_ema.b1_reference import reference_indicators
        return reference_indicators(result, self.params)
    
    def _check_market_cap(self, df, realtime_caps: dict = None) -> pd.Series:
        """
        检查总市值是否达标。
        优先 realtime_caps（单位：元），其次 CSV market_cap 列。
        """
        cap_threshold = self.params['CAP']
        stock_code = str(df['code'].iloc[0]) if 'code' in df.columns else '?'

        # 1. 批量预取的实时市值（market_caps.json，单位：元）
        if realtime_caps:
            if stock_code and stock_code in realtime_caps:
                mcap = realtime_caps[stock_code]
                if mcap and mcap > 0:
                    historical = df.get('market_cap', pd.Series(float('nan'), index=df.index))
                    checks = historical.gt(cap_threshold) | historical.isna()
                    checks.iloc[0] = mcap > cap_threshold
                    return checks

        # 2. CSV 中的市值列
        if 'market_cap' in df.columns:
            cap = df['market_cap']
            if not cap.dropna().empty and (cap > 0).any():
                return cap > cap_threshold

        # 3. 无市值数据 — 默认通过（限流告警：首个样例 + 每1000只汇总一次）
        state = _MISSING_CAPS_STATE
        state["count"] += 1
        if stock_code not in state["warned"]:
            if len(state["warned"]) < 5:
                state["warned"].add(stock_code)
                logger.warning(
                    f"无市值数据 {stock_code}，默认通过市值过滤 (阈值={cap_threshold})"
                )
            elif state["count"] % 1000 == 0:
                logger.warning(
                    f"无市值数据已累计 {state['count']} 只（默认通过市值过滤，"
                    f"阈值={cap_threshold}），样例: {sorted(state['warned'])}"
                )
        return pd.Series([True] * len(df), index=df.index)
    
    def select_stocks(self, df, stock_name='') -> list:
        from strategy_lab.e01_score_ema.b1_reference import reference_signal
        return reference_signal(df, self.params, stock_name)
