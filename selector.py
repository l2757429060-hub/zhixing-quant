"""
选股核心模块 — 委托给 Pipeline 架构。

保留 Selector 类用于向后兼容（main.py / 回测仍可调用），
内部通过 DataContext + Pipeline 执行。

新增代码建议直接使用:
    from pipeline import Pipeline, PipelineContext
    from data_sources.context import DataContext
"""
import json
import os
from pathlib import Path
from datetime import datetime

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)


class Selector:
    """选股器 — 向后兼容封装，内部委托给 Pipeline。

    旧接口保持不变，新代码可用 Pipeline 直接调用。
    """

    def __init__(self, csv_manager, fetcher, market_service, registry):
        self.csv_manager = csv_manager
        self.fetcher = fetcher
        self.market_service = market_service
        self.registry = registry
        self.data_dir = csv_manager.data_dir
        # 离线夹具测试置 True 时跳过质量/AMV 门禁；生产入口保持 False。
        self.synthetic_data = False
        # 统一数据门面（懒加载）
        self._ctx_data = None

    def _get_data_context(self):
        """懒加载 DataContext（注入 csv_manager 以兼容测试 mock）。"""
        if self._ctx_data is None:
            from data_sources.context import DataContext
            self._ctx_data = DataContext(
                str(self.data_dir),
                csv_manager=self.csv_manager,
            )
        return self._ctx_data

    # ── 股票名称 ──────────────────────────────────────
    def load_stock_names(self, stock_data: dict = None) -> dict:
        """加载股票名称（通过 DataContext）。"""
        return self._get_data_context().get_stock_names()

    # ── 批量市值 ──────────────────────────────────────
    def batch_fetch_market_caps(self, codes: list) -> dict:
        """批量预取实时市值（通过 DataContext）。"""
        return self._get_data_context().get_market_caps(codes)

    # ── 碗口结构校验 ──────────────────────────────────
    @staticmethod
    def validate_bowl_structure(df) -> bool:
        """硬性结构校验：确认碗口形态是否真实成立。
        条件：短期趋势线 > 股价 > 多空线，趋势向上，J值不追高（<70）。
        """
        if df.empty or len(df) < 10:
            return False

        latest = df.iloc[0]
        short_trend = latest.get('short_term_trend', 0)
        bull_bear = latest.get('bull_bear_line', 0)
        close = latest.get('close', 0)
        j_val = latest.get('J', 50)

        if short_trend <= 0 or bull_bear <= 0 or close <= 0:
            return False

        is_in_bowl = short_trend > close > bull_bear
        trend_above = short_trend > bull_bear
        j_ok = not pd.isna(j_val) and j_val < 70

        return is_in_bowl and trend_above and j_ok

    # ── 并行 worker ──────────────────────────────────
    def _process_chunk(self, chunk, stock_names, strategy_names, strategies,
                       realtime_caps, category, return_data):
        """处理一批股票（独立线程/进程安全）。"""
        local_results = {name: [] for name in strategy_names}
        local_indicators = {}
        local_cat_count = {}
        valid = 0
        invalid = 0

        for code in chunk:
            name = stock_names.get(code, '未知')

            invalid_kw = ['退', '未知', '退市', '已退']
            if any(kw in name for kw in invalid_kw):
                invalid += 1; continue
            if name.startswith('ST') or name.startswith('*ST'):
                invalid += 1; continue

            try:
                df = self.csv_manager.read_stock(code)
            except Exception:
                continue
            if df.empty or len(df) < 60:
                continue

            valid += 1
            df = df.copy()
            df['code'] = code

            try:
                # 优先从共享指标日报加载
                si = self._get_si()
                cached = si.load_daily(code) if si.today_ready() else None
                if cached is not None:
                    df = cached.copy()
                    df['code'] = code
                else:
                    df = calculate_shared_indicators(df)
            except Exception:
                continue

            for s_name in strategy_names:
                try:
                    strategy = strategies[s_name]
                    df_s = strategy.calculate_indicators(df, realtime_caps)
                    signal_list = strategy.select_stocks(df_s, name)

                    if signal_list:
                        for s in signal_list:
                            cat = s.get('category', 'unknown')
                            local_cat_count[cat] = local_cat_count.get(cat, 0) + 1
                            if category == 'all' or cat == category:
                                local_results[s_name].append({
                                    'code': code, 'name': name,
                                    'signals': [s]
                                })
                                if return_data:
                                    local_indicators[code] = df_s
                except Exception:
                    logger.warning(f"策略 {s_name} 处理 {code} 失败", exc_info=False)

        return local_results, local_indicators, local_cat_count, valid, invalid

    # ── 全量选股 ──────────────────────────────────────
    def select_stocks(self, category='all', max_stocks=None,
                      return_data=False, parallel=True):
        """执行选股 — 委托给 Pipeline 架构。"""
        from pipeline.pipeline import run_selection

        self.registry.auto_register_from_directory("strategy")
        strategies = self.registry.strategies
        if not strategies:
            logger.info("没有找到可用策略")
            return {}, {}

        dc = self._get_data_context()
        ctx = run_selection(
            updater=self.fetcher.daily_update,
            data_context=dc,
            category=category,
            max_stocks=max_stocks or 0,
            enable_ai=True,
            enable_signals=True,
            parallel=parallel,
            strategies=strategies,
            synthetic_data=self.synthetic_data,
        )

        # 无股票数据 → 返回空（兼容旧测试预期）
        if not ctx.stock_data and not ctx.stock_codes:
            if return_data:
                return {}, {}, {}
            return {}, {}

        # 输出汇总日志
        for s_name, signals in ctx.results.items():
            logger.info(f"{s_name}: {len(signals)} 只")
        for cat_label, cat_key in [
            ('回落碗中', 'bowl_center'), ('靠近多空线', 'near_duokong'),
            ('靠近短期趋势线', 'near_short_trend'), ('砖型翻红/XG', 'brick_xg'),
        ]:
            cnt = ctx.stats.get('cat_counts', {}).get(cat_key, 0)
            if cnt:
                logger.info(f"  {cat_label}: {cnt} 只")

        if return_data:
            return ctx.results, ctx.stock_names, ctx.indicators
        return ctx.results, ctx.stock_names

    # ── B1 完美图形匹配 ────────────────────────────────
    def select_with_b1_match(self, category='all', max_stocks=None,
                             min_similarity=None, lookback_days=None):
        """执行选股 + B1完美图形匹配 — 委托给 Pipeline。"""
        from pipeline.pipeline import run_selection

        self.registry.auto_register_from_directory("strategy")
        strategies = self.registry.strategies
        if not strategies:
            return {'results': {}, 'stock_names': {}, 'matched': [], 'total_selected': 0}

        dc = self._get_data_context()
        ctx = run_selection(
            updater=self.fetcher.daily_update,
            data_context=dc,
            category=category,
            max_stocks=max_stocks or 0,
            enable_ai=True,
            enable_signals=True,
            parallel=True,
            strategies=strategies,
            min_similarity=min_similarity,
            lookback_days=lookback_days,
            synthetic_data=self.synthetic_data,
        )

        total_selected = sum(len(v) for v in ctx.results.values())
        return {
            'results': ctx.results,
            'stock_names': ctx.stock_names,
            'matched': ctx.matched,
            'total_selected': total_selected,
            'stock_data_dict': ctx.indicators,
        }
