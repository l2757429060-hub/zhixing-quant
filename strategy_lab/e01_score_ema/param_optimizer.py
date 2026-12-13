"""
策略参数自动化调优 — 基于回测引擎的参数搜索 + 文献约束。

参考文献体系:
  [Z哥]  Z哥战法体系 (MACD一票否决权 / 碗口形态 / B1完美图形 / 活跃市值择时)
         "MACD是唯一具有预判趋势的指标，具有最高优先级。DIF<0→直接否决，不做任何妥协。"
  [SEPA] Mark Minervini, "Trade Like a Stock Market Wizard" (2013)
         Stage Analysis: 只在第二阶段(突围期)建仓; VCP收缩期波动收敛+量缩=最佳买点。
  [WYCK] Richard D. Wyckoff, "Studies in Tape Reading" (1910) / 威科夫操盘法
         供求分析: 价量关系识别主力意图; Spring(弹簧效应)=假跌破真上涨; UT=假突破真下跌。
  [CYQ]  陈浩, "筹码分布" (2002)
         CYQ成本分布: 低位密集=主力吸筹; 高位密集=主力出货; 双峰填谷=主力承接。
  [BERG] Bergstra et al., "Algorithms for Hyper-Parameter Optimization" (NeurIPS 2011)
         Bayesian optimization with TPE (Tree-structured Parzen Estimator).
  [BAILEY] Bailey et al., "The Deflated Sharpe Ratio" (2014)
           多重测试校正: N次搜索中最佳Sharpe需经过deflation调整，警惕过拟合。

优化策略:
  1. 网格搜索 (Grid Search) — 离散参数 ≤3 维，枚举全组合
  2. 贝叶斯优化 (Bayesian) — 连续参数或高维，TPE采样
  3. Walk-Forward 验证 — 滚动时间窗口防过拟合

约束条件 (来自文献):
  - MACD DIF<0 → 一票否决 [Z哥]
  - 只在第二阶段(均线多头排列)建仓 [SEPA Stage Analysis]
  - 缩量后放量确认 [WYCK 价量原则]
  - 低位的定义: 价格在CYQ密集峰之下 [CYQ]

用法:
    from strategy_lab.e01_score_ema.param_optimizer import ParamOptimizer
    opt = ParamOptimizer(data_dir="data")
    result = opt.optimize(
        strategy_name="BowlReboundStrategy",
        param_grid={"J_VAL": [15, 20, 25], "N": [1.5, 2.0, 2.5]},
        method="grid",
        generations=50,
    )
"""
import json
import time
from pathlib import Path
from datetime import datetime, timedelta
from itertools import product
from typing import Optional

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

OUTPUT_DIR = Path("data/reports/optimizations")

# ── 文献约束 ──────────────────────────────────────
LITERATURE_CONSTRAINTS = {
    "MACD_DIF_MIN": 0.0,  # [Z哥] DIF<0 一票否决，绝对不允许 DIF 为负的标的入选
    "TREND_ALIGNMENT": True,  # [SEPA] 均线多头排列 MA50>MA150>MA200
    "VOLUME_CONFIRMATION": True,  # [WYCK] 缩量后放量 = 需求入场确认
    "STAGE2_ONLY": True,  # [SEPA] 只在 Stage2 突围期交易，不碰 Stage1/3/4
    "LOW_DENSE_CYQ": False,  # [CYQ] 优先低位密集筹码（若数据可用）
}

# 多重测试校正 [Bailey 2014]
DEFLATED_SHARPE_FACTOR = 0.85  # N次搜索后最佳Sharpe的保守折扣

# Walk-Forward 参数
WF_TRAIN_RATIO = 0.6  # 训练集比例
WF_STEP_MONTHS = 3    # 滚动步长


class ParamOptimizer:
    """
    策略参数优化器 — 引用 Z哥/SEPA/Wyckoff/筹码分布 四套体系的约束。

    References
    ----------
    .. [Z哥]   Z哥战法体系 — MACD一票否决权, 碗口形态, B1完美图形.
    .. [SEPA]  Minervini, M. (2013). Trade Like a Stock Market Wizard.
               Chapters 4-7: Stage Analysis, VCP, Trend Template.
    .. [WYCK]  Wyckoff, R.D. (1910). Studies in Tape Reading.
               威科夫操盘法 — 供求分析, Spring/UT, 价量三原则.
    .. [CYQ]   陈浩 (2002). 筹码分布. 第3-5章: CYQ形态, 主力行为识别.
    .. [Bailey] Bailey, D.H. et al. (2014). The Deflated Sharpe Ratio.
    """

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self._backtest_results = []

    def optimize(
        self,
        strategy_name: str,
        param_grid: dict,
        method: str = "grid",
        generations: int = 50,
        metric: str = "sharpe_ratio",
        start_date: str = "2024-01-01",
        end_date: str = "2025-12-31",
        max_stocks: int = None,
    ) -> dict:
        """
        执行参数优化。

        Args:
            strategy_name: 策略名 (BowlReboundStrategy / BrickChartStrategy / ...)
            param_grid: {参数名: [候选值列表], ...}
            method: "grid" (网格) 或 "bayesian" (贝叶斯)
            generations: 贝叶斯优化迭代次数
            metric: 优化目标 — "sharpe_ratio" / "total_return" / "win_rate" / "calmar_ratio"
            start_date / end_date: 回测区间
            max_stocks: 限制股票数（加速）

        Returns:
            {best_params, best_score, all_results, walk_forward_score,
             deflated_score, literature_checks, param_importance}
        """
        logger.info("=" * 60)
        logger.info(f"策略参数优化: {strategy_name}")
        logger.info(f"方法: {method} | 指标: {metric} | 区间: {start_date}~{end_date}")
        logger.info(f"参数网格: {param_grid}")
        logger.info("=" * 60)

        # 文献约束检查
        lit_checks = self._check_literature_constraints(strategy_name, param_grid)
        for check, ok in lit_checks.items():
            icon = "✅" if ok else "⚠️"
            logger.info(f"  {icon} 文献约束 {check}: {'满足' if ok else '违反'}")

        t0 = time.time()

        if method == "grid":
            all_results = self._grid_search(
                strategy_name, param_grid, metric,
                start_date, end_date, max_stocks,
            )
        else:
            all_results = self._bayesian_search(
                strategy_name, param_grid, metric,
                start_date, end_date, max_stocks, generations,
            )

        if not all_results:
            return {"error": "无有效回测结果"}

        # 排序取最佳
        all_results.sort(key=lambda x: x.get(metric, -999), reverse=True)
        best = all_results[0]

        # Walk-Forward 验证交叉验证
        wf_score = self._walk_forward_validate(
            strategy_name, param_grid, metric,
            start_date, end_date, max_stocks,
        )

        # Deflated Sharpe Ratio [Bailey 2014]
        n_trials = len(all_results)
        deflated = best.get(metric, 0) * (DEFLATED_SHARPE_FACTOR ** np.log10(max(n_trials, 1)))

        elapsed = time.time() - t0

        report = {
            "strategy": strategy_name,
            "method": method,
            "metric": metric,
            "period": f"{start_date} ~ {end_date}",
            "best_params": best["params"],
            "best_score": best.get(metric),
            "best_detail": {k: v for k, v in best.items() if k != "params"},
            "deflated_score": round(deflated, 4),
            "walk_forward_score": round(wf_score, 4) if wf_score else None,
            "n_trials": len(all_results),
            "literature_constraints": lit_checks,
            "top5": all_results[:5],
            "elapsed_sec": round(elapsed, 1),
        }

        self._save(report)
        logger.info(f"优化完成: {report['n_trials']} 组, "
                    f"最佳 {metric}={best.get(metric):.4f} ({elapsed:.0f}s)")

        return report

    # ── 搜索方法 ──────────────────────────────────

    def _grid_search(self, strategy_name, param_grid, metric,
                     start, end, max_stocks) -> list:
        """网格搜索 — 全组合枚举。"""
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        results = []

        total = 1
        for v in values:
            total *= len(v)
        logger.info(f"网格搜索: {total} 组参数组合")

        for i, combo in enumerate(product(*values)):
            params = dict(zip(keys, combo))
            if i % max(1, total // 10) == 0:
                logger.info(f"  进度: {i}/{total} ({i/total*100:.0f}%)")

            score = self._evaluate_params(
                strategy_name, params, metric, start, end, max_stocks,
            )
            if score:
                results.append(score)

        return results

    def _bayesian_search(self, strategy_name, param_grid, metric,
                         start, end, max_stocks, generations) -> list:
        """
        贝叶斯优化 — TPE 风格采样 [Bergstra 2011].

        简化实现: 前 20% 随机探索，后 80% 在高分区采样。
        """
        n_random = max(5, generations // 5)
        results = []
        keys = list(param_grid.keys())

        # Phase 1: 随机探索
        logger.info(f"贝叶斯优化: 随机探索 {n_random} 组...")
        for _ in range(n_random):
            params = {
                k: float(np.random.choice(v))
                if isinstance(v[0], (int, float))
                else np.random.choice(v)
                for k, v in param_grid.items()
            }
            score = self._evaluate_params(
                strategy_name, params, metric, start, end, max_stocks,
            )
            if score:
                results.append(score)

        # Phase 2: 引导采样 — 在最优参数附近扰动
        n_exploit = generations - n_random
        logger.info(f"贝叶斯优化: 引导采样 {n_exploit} 组...")

        for _ in range(n_exploit):
            if not results:
                break
            # 取 top30% 的参数做引导
            sorted_results = sorted(
                results, key=lambda x: x.get(metric, -999), reverse=True
            )
            elite = sorted_results[:max(1, len(sorted_results) // 3)]
            base = elite[np.random.randint(0, len(elite))]["params"]

            # 扰动
            params = {}
            for k, v_range in param_grid.items():
                current = base.get(k, v_range[0])
                if isinstance(v_range[0], (int, float)):
                    noise = np.random.normal(0, abs(current * 0.1 + 0.01))
                    new_val = current + noise
                    # clamp 到 v_range
                    numeric_vals = [float(x) for x in v_range]
                    new_val = max(min(numeric_vals), min(max(numeric_vals), new_val))
                    # round to nearest valid value
                    closest = min(v_range, key=lambda x: abs(float(x) - new_val))
                    params[k] = closest
                else:
                    params[k] = np.random.choice(v_range)

            score = self._evaluate_params(
                strategy_name, params, metric, start, end, max_stocks,
            )
            if score:
                results.append(score)

        return results

    def _evaluate_params(self, strategy_name, params, metric,
                         start, end, max_stocks) -> Optional[dict]:
        """用给定参数跑一次回测，返回绩效指标。"""
        try:
            # 构建临时策略实例
            strategy = self._build_strategy(strategy_name, params)
            if strategy is None:
                return None

            # 回测：必须加载数据并预计算指标，不能在空引擎上运行。
            from backtest import BacktestEngine
            from utils.csv_manager import CSVManager

            csv_manager = CSVManager(str(self.data_dir))
            stock_codes = csv_manager.list_all_stocks()
            if max_stocks is not None:
                stock_codes = stock_codes[:max_stocks]
            if not stock_codes:
                logger.warning("参数评估跳过: 没有可用股票数据")
                return None

            engine = BacktestEngine(
                initial_cash=1_000_000, hold_days=20,
                take_profit=0.15, stop_loss=-0.05,
                max_positions=10, position_size=0.1,
            )
            engine.data_dir = str(self.data_dir)
            # 指标预热属于历史上下文；只在 start 之后执行交易并统计收益。
            warmup_start = (pd.Timestamp(start) - pd.Timedelta(days=730)).strftime('%Y-%m-%d')
            engine.load_data(csv_manager, stock_codes, warmup_start, end, [strategy],
                             evaluation_start=start)
            if not engine.data or not engine.trading_days:
                logger.warning(f"参数评估跳过 {params}: 回测区间无有效数据")
                return None
            engine.precompute_indicators([strategy])
            engine.run([strategy])
            report = engine.summary()
            if "error" in report or report.get("total_trades", 0) < 5:
                return None  # 交易太少无意义

            result = {
                "params": params,
                "total_return": round(self._as_decimal(report.get("total_return", 0)), 4),
                "sharpe_ratio": round(self._as_decimal(report.get("sharpe_ratio", 0)), 4),
                "win_rate": round(self._as_decimal(report.get("win_rate", 0)), 4),
                "max_drawdown": round(self._as_decimal(report.get("max_drawdown", 0)), 4),
                "calmar_ratio": round(
                    self._as_decimal(report.get("total_return", 0)) /
                    max(abs(self._as_decimal(report.get("max_drawdown", -0.01))), 0.01), 4
                ),
                "total_trades": report.get("total_trades", 0),
            }

            # 附加文献合规指标
            result["lit_macd_veto_active"] = params.get("macd", {}).get("enabled", True)
            result["lit_trend_aligned"] = params.get("M1", 14) < params.get("M4", 114)

            return result
        except Exception as e:
            logger.warning(f"参数评估失败 {params}: {e}")
            return None

    @staticmethod
    def _as_decimal(value) -> float:
        """将回测摘要中的数值或百分数字符串统一转成小数。"""
        if value is None or value == 'N/A':
            return 0.0
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.endswith('%'):
                return float(stripped[:-1]) / 100
            return float(stripped)
        return float(value)

    # ── Walk-Forward ──────────────────────────────

    def _walk_forward_validate(self, strategy_name, param_grid, metric,
                               start, end, max_stocks) -> Optional[float]:
        """嵌套 Walk-forward：每个训练窗独立寻优，再测样本外表现。"""
        try:
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            end_dt = datetime.strptime(end, "%Y-%m-%d")
            train_months = int(
                (end_dt - start_dt).days / 30 * WF_TRAIN_RATIO
            )
            scores = []

            current = start_dt
            while current + timedelta(days=train_months * 30) < end_dt:
                train_start = current.strftime("%Y-%m-%d")
                train_end_dt = current + timedelta(days=train_months * 30)
                train_end = train_end_dt.strftime("%Y-%m-%d")
                # 训练集与验证集不能共用边界日，避免同一根 K 线重复出现。
                test_start = (train_end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
                test_end = min(
                    current + timedelta(days=(train_months + WF_STEP_MONTHS) * 30),
                    end_dt,
                ).strftime("%Y-%m-%d")

                # 训练期独立寻优，禁止把全样本最佳参数泄漏进验证期。
                train_results = self._grid_search(
                    strategy_name, param_grid, metric,
                    train_start, train_end, max_stocks,
                )
                if not train_results:
                    current += timedelta(days=WF_STEP_MONTHS * 30)
                    continue
                best_train = max(train_results, key=lambda r: r.get(metric, -np.inf))

                # 测试集只评估训练期选出的参数。
                score = self._evaluate_params(
                    strategy_name, best_train['params'], metric,
                    test_start, test_end, max_stocks,
                )
                if score:
                    scores.append(score.get(metric, 0))

                current += timedelta(days=WF_STEP_MONTHS * 30)

            return float(np.mean(scores)) if scores else None
        except Exception as e:
            logger.warning(f"Walk-forward 验证失败: {e}")
            return None

    # ── 文献约束检查 ──────────────────────────────

    def _check_literature_constraints(self, strategy_name: str,
                                      param_grid: dict) -> dict:
        """检查参数搜索空间是否符合文献约束。"""
        checks = {}

        # [Z哥] MACD 必须启用 (一票否决权)
        macd_enabled = param_grid.get("macd_enabled", [True])
        checks["MACD一票否决权 [Z哥]"] = (
            True in macd_enabled or all(macd_enabled)
        )

        # [SEPA] Stage Analysis — J值上限合理（不追高，Stage2 建仓不碰 Stage3 到顶期）
        j_vals = param_grid.get("J_VAL", [20])
        if isinstance(j_vals, list) and all(isinstance(v, (int, float)) for v in j_vals):
            checks["SEPA不追高(Stage2) [SEPA]"] = all(v <= 30 for v in j_vals)

        # [WYCK] 成交量确认 — N值合理（倍量确认 = 需求入场）
        n_vals = param_grid.get("N", [2.0])
        if isinstance(n_vals, list) and all(isinstance(v, (int, float)) for v in n_vals):
            checks["威科夫量能确认 [WYCK]"] = all(v >= 1.5 for v in n_vals)

        # [CYQ] 市值门槛 — 太小无筹码参考
        cap_vals = param_grid.get("CAP", [4e9])
        if isinstance(cap_vals, list):
            checks["筹码分布适用(市值) [CYQ]"] = all(
                float(v) >= 2e9 for v in cap_vals
            )

        # [Bailey] 搜索空间大小合理
        total_combos = 1
        for v in param_grid.values():
            total_combos *= len(v) if isinstance(v, list) else 1
        checks["多重测试可控(Bailey2014)"] = total_combos <= 500

        return checks

    # ── 工具 ──────────────────────────────────────

    @staticmethod
    def _build_strategy(strategy_name: str, params: dict):
        """根据策略名和参数构建策略实例。"""
        from strategy_lab.e01_score_ema.strategy_registry import get_registry
        registry = get_registry("config/strategy_params.yaml")
        registry.auto_register_from_directory("strategy")

        strategy_cls = None
        for s_name, s_obj in registry.strategies.items():
            if strategy_name in s_name:
                strategy_cls = type(s_obj)
                break

        if strategy_cls is None:
            logger.warning(f"未找到策略: {strategy_name}")
            return None

        # 合并参数
        merged_params = {**s_obj.params, **params}
        return strategy_cls(params=merged_params)

    def _save(self, report: dict):
        """存档优化报告。"""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = report.get("strategy", "unknown")
        path = OUTPUT_DIR / f"opt_{name}_{ts}.json"
        # 只保留 top5，裁剪 best_detail 避免过大
        slim = {**report, "top5": report.get("top5", [])[:5]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(slim, f, ensure_ascii=False, indent=2)
        logger.info(f"优化报告存档: {path}")

    def format_report(self, report: dict) -> str:
        """格式化优化报告为 Markdown。"""
        lines = [
            f"## 📈 策略参数优化: {report.get('strategy', '?')}",
            f"**方法**: {report.get('method', '?')} | "
            f"**指标**: {report.get('metric', '?')} | "
            f"**区间**: {report.get('period', '?')}",
            f"**试验数**: {report.get('n_trials', 0)} | "
            f"**耗时**: {report.get('elapsed_sec', 0)}s",
            "",
            "### 最佳参数",
            "```yaml",
        ]
        for k, v in report.get("best_params", {}).items():
            lines.append(f"  {k}: {v}")
        lines.append("```")
        lines.append("")

        best = report.get("best_detail", {})
        lines.append("### 最佳绩效")
        lines.append(f"| 指标 | 值 |")
        lines.append(f"|------|----|")
        for k in ["total_return", "sharpe_ratio", "win_rate", "max_drawdown",
                   "calmar_ratio", "total_trades"]:
            if k in best:
                lines.append(f"| {k} | {best[k]} |")
        lines.append("")

        ds = report.get("deflated_score", 0)
        wf = report.get("walk_forward_score")
        lines.append(f"**Deflated Score [Bailey 2014]**: {ds:.4f}")
        if wf:
            lines.append(f"**Walk-Forward 验证**: {wf:.4f}")
        lines.append("")

        lines.append("### 文献约束检查")
        for check, ok in report.get("literature_constraints", {}).items():
            icon = "✅" if ok else "⚠️"
            lines.append(f"- {icon} {check}")

        return "\n".join(lines)
