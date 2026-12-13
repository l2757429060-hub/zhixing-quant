"""
回测报告 — 格式化输出与可视化
"""
import logging
import pandas as pd
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)


class BacktestReport:
    """回测结果报告器"""

    def __init__(self, engine):
        self.engine = engine
        self.summary = engine.summary()

    def print(self):
        s = self.summary
        if 'error' in s:
            logger.info(f"Error: {s['error']}")
            return

        logger.info()
        logger.info("=" * 70)
        logger.info("  回测结果报告")
        logger.info("=" * 70)

        logger.info(f"\n  {'初始资金:':<16} {s['initial_cash']:>12,.0f}")
        logger.info(f"  {'最终净值:':<16} {s['final_nav']:>12,.0f}")
        logger.info(f"  {'总收益率:':<16} {s['total_return']:>12}")
        logger.info(f"  {'年化收益率:':<16} {s['annual_return']:>12}")
        logger.info(f"  {'最大回撤:':<16} {s['max_drawdown']:>12}")
        logger.info(f"  {'夏普比率:':<16} {s['sharpe_ratio']:>12}")

        logger.info(f"\n  ---- 交易统计 ----")
        logger.info(f"  {'总交易次数:':<16} {s['total_trades']:>12}")
        logger.info(f"  {'胜率:':<16} {s['win_rate']:>12}")
        logger.info(f"  {'平均盈利:':<16} {s['avg_win']:>12}")
        logger.info(f"  {'平均亏损:':<16} {s['avg_loss']:>12}")
        logger.info(f"  {'最大单笔盈利:':<16} {s['max_win']:>12}")
        logger.info(f"  {'最大单笔亏损:':<16} {s['max_loss']:>12}")
        logger.info(f"  {'盈亏比:':<16} {s['profit_factor']:>12}")

        # 按退出原因
        by_exit = s.get('by_exit', {})
        if by_exit:
            logger.info(f"\n  ---- 按退出原因 ----")
            logger.info(f"  {'原因':<16} {'次数':>6} {'平均盈亏':>10}")
            logger.info(f"  {'-'*34}")
            for reason, info in sorted(by_exit.items()):
                logger.info(f"  {reason:<16} {info['count']:>6} {info['avg_pnl']:>9.1%}")

        # 按策略
        by_strat = s.get('by_strategy', {})
        if by_strat:
            logger.info(f"\n  ---- 按策略 ----")
            logger.info(f"  {'策略':<24} {'交易':>5} {'胜率':>7} {'累计盈亏':>10}")
            logger.info(f"  {'-'*50}")
            for name, info in by_strat.items():
                wr = f"{info['wins']/info['trades']:.0%}" if info['trades'] else 'N/A'
                logger.info(f"  {name:<24} {info['trades']:>5} {wr:>7} {info['total_pnl']:>9.1%}")

        # 最近交易
        trades = self.engine.closed_trades
        if trades:
            logger.info(f"\n  ---- 最近 10 笔交易 ----")
            logger.info(f"  {'日期':<12} {'代码':<10} {'方向':<4} {'盈亏':>8} {'原因':<14}")
            logger.info(f"  {'-'*52}")
            for t in trades[-10:]:
                d = str(t.entry_date.date()) if hasattr(t.entry_date, 'date') else str(t.entry_date)[:10]
                emoji = '+' if t.pnl_pct > 0 else '-'
                logger.info(f"  {d:<12} {t.code:<10} {emoji:<4} {t.pnl_pct:>7.1%} {t.exit_reason:<14}")

        logger.info("\n" + "=" * 70)

    def plot(self, save_path=None):
        """绘制净值曲线"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            # 只在非交互环境设置 Agg，不污染全局后端
            if matplotlib.get_backend() != 'Agg':
                matplotlib.use('Agg')
        except ImportError:
            logger.info("matplotlib 未安装，跳过绘图")
            return

        nav_df = pd.DataFrame(self.engine.daily_nav)
        if nav_df.empty:
            return

        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        # 净值曲线
        ax = axes[0]
        ax.plot(nav_df['date'], nav_df['nav'] / self.engine.initial_cash, 'b-', linewidth=1)
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
        ax.set_title('Portfolio NAV')
        ax.set_ylabel('Net Value (relative)')
        ax.grid(True, alpha=0.3)

        # 回撤曲线
        ax2 = axes[1]
        peak = nav_df['nav'].cummax()
        drawdown = (nav_df['nav'] - peak) / peak
        ax2.fill_between(nav_df['date'], 0, drawdown, color='red', alpha=0.3)
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown %')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=100)
            logger.info(f"净值曲线已保存: {save_path}")
        else:
            plt.show()
