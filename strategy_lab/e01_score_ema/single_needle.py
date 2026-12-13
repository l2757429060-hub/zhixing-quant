"""
B2 补票战法（单针下二十）— Z哥战法超短线补救策略

核心逻辑（对应通达信公式）：
  散户线(白) = 100*(C-LLV(L,N1))/(HHV(C,N1)-LLV(L,N1))   短期随机
  机构线(红) = 100*(C-LLV(L,N2))/(HHV(C,N2)-LLV(L,N2))   长期随机
  中短线(黄) = 100*(C-LLV(L,10))/(HHV(C,10)-LLV(L,10))
  中长线(紫) = 100*(C-LLV(L,20))/(HHV(C,20)-LLV(L,20))

B2 主信号（补票买入）:
  条件: 机构线(红) > 80 + 散户线(白) < 20 + MACD DIF > 0
  含义: 长期强势（机构控盘），短期超卖（散户恐慌），MACD仍在多头区域
  纪律: 未脱离成本区 → 次日开盘清仓（超短线，不过夜犹豫）

辅助信号（原公式保留）:
  - 四线归零: 极限超跌，全周期见底
  - 白线下30: 牛回头（放宽版 B2，散户线≤30 + 机构线≥85）
  - 白穿红线: 大级别反转（CROSS(散户线,机构线) + 机构线<20）
  - 白穿黄线: 短线反弹（CROSS(散户线,中短线) + 中短线<30）
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from strategy_lab.e01_score_ema.base_strategy import BaseStrategy
from utils.technical import calculate_single_needle, calculate_macd


class SingleNeedleStrategy(BaseStrategy):
    """B2补票战法（单针下二十）"""

    def __init__(self, params=None):
        default_params = {
            'N1': 5,              # 散户线周期（短期）
            'N2': 60,             # 机构线周期（长期）
            'enable_b2': True,     # ★ B2主信号: 机构线>80 + 散户线<20 + DIF>0
            'enable_under30': True,  # 辅助: 白线下30买（牛回头放宽版）
            'enable_cross_red': True,  # 辅助: 白穿红线买（大级别反转）
            'enable_cross_yellow': True,  # 辅助: 白穿黄线买（短线反弹）
            'enable_zero': False,  # 四线归零（默认关闭，信号极少）
            'macd': {
                'enabled': True,
                'fast': 12,
                'slow': 26,
                'signal': 9,
                'signal_lookback': 21,
                'veto_mode': 'moderate',
            }
        }
        merged = {**default_params, **(params or {})}
        merged['macd'] = {**default_params['macd'], **((params or {}).get('macd', {}))}
        super().__init__("SingleNeedleStrategy", merged)

    def calculate_indicators(self, df, realtime_caps: dict = None):
        df = df.sort_values('date')
        sn = calculate_single_needle(df, n1=self.params['N1'], n2=self.params['N2'])
        for col in sn.columns:
            df[col] = sn[col].values
        # MACD 已在共享指标中预计算，仅补缺
        if 'dif' not in df.columns or df['dif'].isna().all():
            macd = calculate_macd(df)
            for col in ['dif', 'dea', 'macd', 'golden_cross',
                         'zero_above_second_golden', 'zero_below_second_golden']:
                if col in macd.columns:
                    df[col] = macd[col].values
        df = df.sort_values('date', ascending=False)
        return df

    def select_stocks(self, df, stock_name='') -> list:
        if df.empty or len(df) < 60:
            return []

        latest = df.iloc[0]
        close = float(latest.get('close', 0))
        if close <= 0:
            return []

        # 指标开关
        feats = self.params.get('features', {})

        # 趋势线在上
        if feats.get('trend_check', True):
            if latest.get('short_term_trend', 0) <= latest.get('bull_bear_line', 0):
                return []

        # MACD 过滤（关闭时跳过 DIF 检查）
        if feats.get('macd_filter', self.params.get('macd', {}).get('enabled', True)):
            dif = latest.get('dif', None)
            if dif is not None and not pd.isna(dif) and float(dif) < 0:
                return []
            if latest.get('dif_danger', False):
                return []

        signals = []
        recent = df.head(5)

        for _, row in recent.iterrows():
            date = row.get('date')
            if date is None:
                continue

            short_val = float(row.get('sn_short', 50))
            long_val = float(row.get('sn_long', 50))
            mid_val = float(row.get('sn_mid', 50))
            mid_long_val = float(row.get('sn_mid_long', 50))
            dif_val = float(row.get('dif', 0))

            # ★ B2 主信号
            if feats.get('b2_main', self.params.get('enable_b2', True)):
                if long_val > 80 and short_val < 20 and dif_val > 0 and not pd.isna(dif_val):
                    signals.append({
                        'date': str(date)[:10] if hasattr(date, 'strftime') else str(date),
                        'close': round(close, 2),
                        'J': '-',
                        'category': 'b2_main',
                        'reasons': ['B2补票: 机构>80 散户<20 DIF>0（超短线，次日开盘清仓）'],
                        'retail_line': round(short_val, 1),
                        'inst_line': round(long_val, 1),
                        'dif': round(float(dif_val), 3),
                    })

            # 白线下30
            if feats.get('under30', self.params.get('enable_under30', True)) and row.get('sn_signal_under30'):
                signals.append({
                    'date': str(date)[:10] if hasattr(date, 'strftime') else str(date),
                    'close': round(close, 2),
                    'J': '-',
                    'category': 'b2_under30',
                    'reasons': ['B2牛回头: 散户线下30 + 机构线≥85'],
                    'retail_line': round(short_val, 1),
                    'inst_line': round(long_val, 1),
                })

            # 白穿红线
            if feats.get('cross_red', self.params.get('enable_cross_red', True)) and row.get('sn_signal_cross_long'):
                signals.append({
                    'date': str(date)[:10] if hasattr(date, 'strftime') else str(date),
                    'close': round(close, 2),
                    'J': '-',
                    'category': 'b2_cross_red',
                    'reasons': ['B2大级别反转: 散户线上穿机构线 + 机构线<20'],
                    'retail_line': round(short_val, 1),
                    'inst_line': round(long_val, 1),
                })

            # 白穿黄线
            if feats.get('cross_yellow', self.params.get('enable_cross_yellow', True)) and row.get('sn_signal_cross_mid'):
                signals.append({
                    'date': str(date)[:10] if hasattr(date, 'strftime') else str(date),
                    'close': round(close, 2),
                    'J': '-',
                    'category': 'b2_cross_yellow',
                    'reasons': ['B2短线反弹: 散户线上穿中短线 + 中短线<30'],
                    'retail_line': round(short_val, 1),
                    'mid_line': round(mid_val, 1),
                })

            # 四线归零
            if feats.get('zero_signal', self.params.get('enable_zero', False)) and row.get('sn_signal_zero'):
                signals.append({
                    'date': str(date)[:10] if hasattr(date, 'strftime') else str(date),
                    'close': round(close, 2),
                    'J': '-',
                    'category': 'b2_zero',
                    'reasons': ['B2极限超跌: 四线归零'],
                    'retail_line': round(short_val, 1),
                    'inst_line': round(long_val, 1),
                })

        # 去重：同一类信号只保留最近一个。以数据本身的最新日期为
        # 截止日，避免历史回测被机器当前日期错误地判为过期。
        as_of = (pd.to_datetime(df['date'], errors='coerce').max()
                 if 'date' in df.columns else pd.NaT)
        if pd.isna(as_of):
            return []
        as_of_date = as_of.date()
        seen_cats = set()
        filtered = []
        for s in signals:
            try:
                sig_date = pd.to_datetime(s['date'][:10], errors='coerce')
                if pd.isna(sig_date) or (as_of_date - sig_date.date()).days > 5:
                    continue
            except (ValueError, TypeError, KeyError, IndexError):
                continue
            cat = s['category']
            if cat not in seen_cats:
                seen_cats.add(cat)
                filtered.append(s)

        return filtered
