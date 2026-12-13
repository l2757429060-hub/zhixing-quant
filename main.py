#!/usr/bin/env python3
"""
A股量化选股系统 - 主程序

使用方法:
    python main.py init      # 首次全量抓取
    python main.py update    # 每日增量更新（内部使用）
    python main.py select    # 执行选股
    python main.py run       # 完整流程（更新+选股+通知）
    python main.py schedule  # 启动定时调度
"""
import sys
import os
import logging
import argparse
import platform
import pandas as pd
from pathlib import Path
from datetime import datetime, time as dt_time
import time

from utils.logger import get_logger, run_scope
from utils.config_validator import validate_main_config

logger = get_logger(__name__)

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 版本信息
__version__ = "1.0.0"

from core import Services
from strategy.strategy_registry import get_registry
from utils.kline_chart import generate_kline_chart
from selector import Selector
import yaml

# data_sources module (optional, config-driven)
try:
    from data_sources import get_signal_service, get_market_service
    HAS_DATA_SOURCES = True
except ImportError:
    HAS_DATA_SOURCES = False


class QuantSystem:
    """量化系统主类"""

    def __init__(self, config_file="config/config.yaml"):
        self.config = self._load_config(config_file)
        validate_main_config(self.config)  # 启动时 fail fast
        self.data_dir = self.config.get('data_dir', 'data')
        self.services = Services(config=self.config, data_dir=self.data_dir)
        self.csv_manager = self.services.store
        self.fetcher = self._init_fetcher()
        self.notifier = self._init_notifier()
        self.registry = get_registry("config/strategy_params.yaml")
        self.signal_service = None
        self.market_service = None
        self._init_data_sources()
        self.selector = Selector(
            csv_manager=self.csv_manager,
            fetcher=self.fetcher,
            market_service=self.market_service,
            registry=self.registry,
        )
        logger.event("system.init", config=str(config_file),
                     data_dir=str(self.data_dir),
                     data_source=self.config.get('data_source', 'tdx'),
                     notify_channel=self.config.get('notify', {}).get('channel'),
                     fetcher=type(self.fetcher).__name__,
                     notifier=type(self.notifier).__name__,
                     strategies=len(self.registry.strategies or {}),
                     signals=self.signal_service is not None)

    def _init_fetcher(self):
        """按 config.data_source 取日线取数器（实现见 core/providers.py）"""
        fetcher = self.services.bars
        logger.info(f"[数据源] {type(fetcher).__name__} (data_source={self.services.bars_name})")
        return fetcher
    
    def _load_config(self, config_file):
        """加载配置文件（统一解析 ${VAR} 环境变量占位符）"""
        from utils.config_loader import load_yaml_config
        return load_yaml_config(config_file)
    
    def _init_notifier(self):
        """按 config.notify.channel 选微信/钉钉，环境变量优先"""
        return self.services.notifier

    def _init_data_sources(self):
        """按配置加载多源数据信号服务"""
        if not HAS_DATA_SOURCES:
            return
        ds_config = self.config.get('data_sources', {})
        if not ds_config.get('enabled', False):
            return
        try:
            self.signal_service = self.services.signals
            self.market_service = self.services.quotes
            logger.info("[数据源] 多源信号层已启用 (同花顺/北向/百度/龙虎榜)")
        except Exception as e:
            logger.info(f"[数据源] 初始化失败: {e}")
    
    def _load_stock_names(self, stock_data):
        """委托给 Selector.load_stock_names"""
        return self.selector.load_stock_names(stock_data)
    
    def init_data(self, max_stocks=None):
        """首次全量抓取"""
        logger.info("=" * 60)
        logger.info("🚀 首次全量数据抓取")
        logger.info("=" * 60)
        with run_scope("init", max_stocks=max_stocks):
            self.fetcher.init_full_data(max_stocks=max_stocks)
        logger.info("\n✓ 数据初始化完成")

    def smart_update(self, max_stocks=None, check_latest=True):
        """智能更新：盘中(9:30-15:00)不更新，盘后/凌晨更新最新交易日数据"""
        from datetime import datetime, time as dt_time
        import pandas as pd

        today = datetime.now().date()
        current_time = datetime.now().time()
        market_open = dt_time(9, 30)
        market_close = dt_time(15, 0)

        # 仅盘中（9:30-15:00）数据未定不更新；
        # 凌晨(0:00-9:30)/盘后(15:00-24:00)均正常更新（上一交易日收盘数据已完整）
        if market_open <= current_time <= market_close:
            logger.info("\n⏰ 当前处于交易时段 (9:30-15:00)，盘中数据未定")
            logger.info("  使用本地已有数据，跳过网络更新")
            logger.event("update.skipped", reason="intraday", now=current_time.strftime('%H:%M'))
            return

        # 检查每只股票是否有当天数据
        if check_latest:
            logger.info("\n🔍 检查数据更新状态...")
            stock_codes = self.csv_manager.list_all_stocks()
            if max_stocks:
                stock_codes = stock_codes[:max_stocks]

            total = len(stock_codes)
            has_today = 0
            no_today = 0
            check_limit = min(100, total)  # 抽样检查100只

            for code in stock_codes[:check_limit]:
                df = self.csv_manager.read_stock(code)
                if not df.empty:
                    latest_date = pd.to_datetime(df.iloc[0]['date']).date()
                    if latest_date == today:
                        has_today += 1
                    else:
                        no_today += 1

            # 如果100%股票都有今天数据，跳过更新
            if check_limit > 0 and has_today == check_limit:
                logger.info(f"  ✓ 已检查 {check_limit} 只股票，全部已有今天数据")
                logger.info("  数据已是最新，跳过网络更新")
                logger.event("update.skipped", reason="data_is_fresh",
                             checked=check_limit)
                return
            else:
                logger.info(f"  已检查 {check_limit} 只，{has_today} 只有今天数据，{no_today} 只需要更新")
                logger.event("update.check", checked=check_limit, fresh=has_today,
                             stale=no_today, total=total)

        # 执行更新
        logger.info("\n🔄 执行数据更新...")
        self.fetcher.daily_update(max_stocks=max_stocks)
        logger.info("\n✓ 数据更新完成")
        logger.event("update.done", max_stocks=max_stocks)

    def update_data(self, max_stocks=None):
        """每日增量更新"""
        logger.info("=" * 60)
        logger.info("🔄 每日增量更新")
        logger.info("=" * 60)
        self.fetcher.daily_update(max_stocks=max_stocks)
        logger.info("\n✓ 数据更新完成")

    def _batch_fetch_market_caps(self, codes: list) -> dict:
        """委托给 Selector.batch_fetch_market_caps"""
        return self.selector.batch_fetch_market_caps(codes)

    def _calculate_shared_indicators(self, df) -> pd.DataFrame:
        """一次性计算所有策略共享的技术指标。
        委托给 utils/shared_indicators.py 独立模块。"""
        from utils.shared_indicators import calculate_shared_indicators
        return calculate_shared_indicators(df)

    def select_stocks(self, category='all', max_stocks=None, return_data=False):
        """委托给 Selector.select_stocks"""
        return self.selector.select_stocks(
            category=category, max_stocks=max_stocks, return_data=return_data)
    
    def run_full(self, category='all', max_stocks=None):
        """完整流程：更新 + 选股 + 通知（带K线图）
        :param max_stocks: 限制处理的股票数量（用于快速测试）
        """
        from datetime import datetime
        import json
        from pathlib import Path

        logger.info("=" * 60)
        logger.info("🚀 执行完整流程")
        if max_stocks:
            logger.info(f"   快速测试模式：只处理前 {max_stocks} 只股票")
        logger.info("=" * 60)

        with run_scope("run", category=category, max_stocks=max_stocks):
            # 1. 更新数据（内置逻辑：3点前不更新，检查每只股票是否有当天数据）
            self.smart_update(max_stocks=max_stocks)

            # 2. 选股（返回数据和结果）
            results, stock_names, stock_data_dict = self.select_stocks(
                category=category, max_stocks=max_stocks, return_data=True)

            # 3. 发送通知（带K线图）
            if results:
                logger.event("notify.start", channel=type(self.notifier).__name__,
                             strategies=list(results), selected=sum(len(v) for v in results.values()))
                # 使用带K线图的发送方法
                self.notifier.send_stock_selection_with_charts(
                    results,
                    stock_names,
                    category_filter=category,
                    stock_data_dict=stock_data_dict,
                    params=self.registry.strategies.get('BowlReboundStrategy', {}).params if self.registry.strategies else {},
                    send_text_first=True
                )
                logger.event("notify.done", channel=type(self.notifier).__name__)
            else:
                logger.event("notify.skipped", reason="no_results")

        return results
    
    @staticmethod
    def _validate_bowl_structure(df) -> bool:
        """委托给 Selector.validate_bowl_structure"""
        return Selector.validate_bowl_structure(df)

    def select_with_b1_match(self, category='all', max_stocks=None,
                             min_similarity=None, lookback_days=None):
        """委托给 Selector.select_with_b1_match"""
        return self.selector.select_with_b1_match(
            category=category, max_stocks=max_stocks,
            min_similarity=min_similarity, lookback_days=lookback_days)
    
    def run_with_b1_match(self, category='all', max_stocks=None, min_similarity=60.0, lookback_days=25):
        """
        完整流程：更新 + 选股 + B1完美图形匹配 + 通知

        Args:
            category: 股票分类筛选
            max_stocks: 限制处理的股票数量
            min_similarity: 最小相似度阈值
            lookback_days: 回看天数，默认25天
        """
        from datetime import datetime

        logger.info("=" * 60)
        logger.info("🚀 执行完整流程（含B1完美图形匹配）")
        if max_stocks:
            logger.info(f"   快速测试模式：只处理前 {max_stocks} 只股票")
        logger.info(f"   回看天数: {lookback_days}天")
        logger.info("=" * 60)

        with run_scope("run_b1", category=category, max_stocks=max_stocks,
                       min_similarity=min_similarity, lookback_days=lookback_days):
            # 1. 更新数据
            self.smart_update(max_stocks=max_stocks)

            # 2. 选股 + B1完美图形匹配
            match_result = self.select_with_b1_match(
                category=category,
                max_stocks=max_stocks,
                min_similarity=min_similarity,
                lookback_days=lookback_days
            )

            # 3. 发送通知
            if match_result.get('matched'):
                logger.info("\n📤 发送钉钉通知...")
                logger.event("notify.start", channel=type(self.notifier).__name__,
                             mode="b1_match", matched=len(match_result['matched']))
                self.notifier.send_b1_match_results(
                    match_result['matched'],
                    match_result.get('total_selected', 0)
                )
                logger.info("✓ 通知发送完成")
                logger.event("notify.done", channel=type(self.notifier).__name__)
            else:
                logger.info("\n⚠️ 没有匹配结果，跳过通知")
                logger.event("notify.skipped", reason="no_b1_match")

        return match_result

    def run_full_with_signals(self, category='all', max_stocks=None):
        """
        增强流程：更新 + 选股 + 信号矩阵增强 + 通知。
        在标准选股结果上叠加 data_sources 信号评分重排。
        """
        logger.info("=" * 60)
        logger.info("🚀 执行完整流程（含信号增强）")
        if max_stocks:
            logger.info(f"   快速测试模式：只处理前 {max_stocks} 只股票")
        logger.info("=" * 60)

        # 1. 更新数据
        self.smart_update(max_stocks=max_stocks)

        # 2. 标准选股
        results, stock_names = self.select_stocks(
            category=category, max_stocks=max_stocks, return_data=False
        )

        # 3. 信号增强 (Z哥多源验证)
        signal_matrix = None
        if self.signal_service and results:
            logger.info("\n📡 信号增强中...")
            try:
                all_codes = list(set(
                    s['code']
                    for signals in results.values()
                    for s in signals
                ))
                if all_codes:
                    boost_weights = (
                        self.config.get('data_sources', {})
                        .get('signal_boost', {})
                    )
                    signal_matrix = self.signal_service.build_signal_matrix(
                        all_codes,
                        weights=boost_weights if boost_weights else None,
                    )
                    logger.info(f"  信号矩阵: {len(signal_matrix)} 只股票")
                    logger.event("signal.boost", codes=len(all_codes),
                                 rows=len(signal_matrix))
                    if not signal_matrix.empty:
                        top3 = signal_matrix.head(3)
                        for _, row in top3.iterrows():
                            logger.info(f"    {row['code']}: composite={row['composite_score']:.0f} "
                                  f"{row.get('details','')[:60]}")
            except Exception as e:
                logger.info(f"  ⚠ 信号增强失败: {e}")
                logger.event("signal.boost", level=logging.ERROR, status="error",
                             error=f"{type(e).__name__}: {e}", exc_info=True)

        # 4. 发送通知
        if results:
            logger.event("notify.start", channel=type(self.notifier).__name__,
                         mode="signals", selected=sum(len(v) for v in results.values()))
            self.notifier.send_stock_selection_with_charts(
                results, stock_names,
                category_filter=category,
                stock_data_dict={},
                params=(self.registry.strategies.get('BowlReboundStrategy', {})
                        .params if self.registry.strategies else {}),
                send_text_first=True,
            )
            logger.event("notify.done", channel=type(self.notifier).__name__)
        else:
            logger.event("notify.skipped", reason="no_results")

        return results, signal_matrix

    def run_schedule(self):
        """启动定时调度"""
        try:
            import schedule
        except ImportError:
            logger.info("✗ 请安装 schedule: pip install schedule")
            return
        
        schedule_time = self.config.get('schedule', {}).get('time', '15:05')
        
        logger.info("=" * 60)
        logger.info(f"⏰ 启动定时调度")
        logger.info(f"   每日 {schedule_time} 执行选股任务")
        logger.info("=" * 60)
        
        # 设置定时任务
        schedule.every().day.at(schedule_time).do(self.run_full)
        
        logger.info("\n按 Ctrl+C 停止")
        
        while True:
            schedule.run_pending()
            time.sleep(60)


def print_version():
    """打印版本信息"""
    import akshare
    import pandas
    
    logger.info(f"A-Share Quant v{__version__}")
    logger.info(f"Python: {sys.version.split()[0]}")
    logger.info(f"akshare: {akshare.__version__}")
    logger.info(f"pandas: {pandas.__version__}")
    logger.info(f"System: {platform.system()}")
    logger.info(f"B1 Pattern Match: 支持（基于双线+量比+形态三维匹配，10个历史案例）")


def main():
    parser = argparse.ArgumentParser(
        description='A股量化选股系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py init                          # 首次抓取6年历史数据
  python main.py run                           # 完整流程（更新+选股+通知）
  python main.py run --b1-match                # 完整流程+B1完美图形匹配排序
  python main.py run --b1-match --min-similarity 70  # 匹配+提高相似度阈值到70%
  python main.py run --b1-match --lookback-days 30   # 使用30天回看期
  python main.py --version                     # 显示版本信息

Web界面:
  python webui/gateway.py                      # 启动 webui 对话式选股网关（默认8090）

分类说明:
  all              - 全部（回落碗中 + 靠近多空线 + 靠近短期趋势线）
  bowl_center      - 回落碗中（优先级最高）
  near_duokong     - 靠近多空线（±duokong_pct%，默认3%）
  near_short_trend - 靠近短期趋势线（±short_pct%，默认2%）

B1完美图形匹配:
  基于10个历史成功案例（双线+量比+形态三维相似度匹配）
  使用 --b1-match 参数启用，--lookback-days 调整回看天数（默认25天）
  使用 --min-similarity 调整匹配阈值（默认60%，范围0-100）
        """
    )

    parser.add_argument(
        '--version',
        action='store_true',
        help='显示版本信息并退出'
    )

    parser.add_argument(
        'command',
        choices=['init', 'run', 'sidechain'],
        nargs='?',
        help='要执行的命令: init(初始化数据), run(执行选股), sidechain(侧链晋升因子独立选股)'
    )

    parser.add_argument(
        '--max-stocks',
        type=int,
        default=None,
        help='限制处理的股票数量（用于快速测试）'
    )

    parser.add_argument(
        '--config',
        default='config/config.yaml',
        help='配置文件路径'
    )

    parser.add_argument(
        '--category',
        type=str,
        choices=['all', 'bowl_center', 'near_duokong', 'near_short_trend'],
        default='all',
        help='筛选股票分类: all(全部), bowl_center(回落碗中), near_duokong(靠近多空线), near_short_trend(靠近短期趋势线)'
    )
    
    # 从配置读取B1PatternMatch默认值
    try:
        from strategy.pattern_config import MIN_SIMILARITY_SCORE, DEFAULT_LOOKBACK_DAYS
        default_min_similarity = MIN_SIMILARITY_SCORE
        default_lookback_days = DEFAULT_LOOKBACK_DAYS
    except ImportError:
        default_min_similarity = 60.0
        default_lookback_days = 25
    
    parser.add_argument(
        '--min-similarity',
        type=float,
        default=None,
        help=f'B1完美图形匹配的最小相似度阈值 (默认: {default_min_similarity})'
    )
    
    parser.add_argument(
        '--b1-match',
        action='store_true',
        help='启用B1完美图形匹配排序（在run命令中使用）'
    )
    
    parser.add_argument(
        '--lookback-days',
        type=int,
        default=None,
        help=f'B1完美图形匹配的回看天数 (默认: {default_lookback_days})'
    )

    parser.add_argument(
        '--top-n', type=int, default=20,
        help='sidechain 命令：侧链选股取前多少只（默认 20）'
    )

    parser.add_argument(
        '--stocks', type=int, default=300,
        help='sidechain 命令：参与打分的股票池大小（默认 300）'
    )

    args = parser.parse_args()

    # 处理 --version 参数
    if args.version:
        print_version()
        sys.exit(0)

    # 检查命令是否提供
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # 切换工作目录
    os.chdir(project_root)

    # 侧链独立适配层：不加载主选股系统，只读 overlay 里的晋升因子
    if args.command == 'sidechain':
        from sidechain.adapter import run as sidechain_run

        out = sidechain_run(top_n=args.top_n, stocks=args.stocks)
        import json as _json
        print(_json.dumps({
            "as_of": out.get("as_of"),
            "candidates": len(out.get("candidates") or []),
            "factors": [f.get("id") for f in out.get("factors") or []],
            "path": out.get("path"),
            "top": (out.get("candidates") or [])[:10],
        }, ensure_ascii=False, indent=2))
        sys.exit(0)

    # 创建系统实例
    quant = QuantSystem(args.config)
    
    # 执行命令
    if args.command == 'init':
        quant.init_data(max_stocks=args.max_stocks)
    
    elif args.command == 'run':
        # 原有选股流程（支持B1完美图形匹配）
        if args.b1_match:
            # 启用B1完美图形匹配
            # 如果命令行未指定，使用配置文件中的默认值
            min_sim = args.min_similarity if args.min_similarity is not None else default_min_similarity
            lookback = args.lookback_days if args.lookback_days is not None else default_lookback_days
            quant.run_with_b1_match(
                category=args.category,
                max_stocks=args.max_stocks,
                min_similarity=min_sim,
                lookback_days=lookback
            )
        else:
            # 原有选股流程（不带B1匹配）
            quant.run_full(category=args.category, max_stocks=args.max_stocks)


if __name__ == '__main__':
    main()
