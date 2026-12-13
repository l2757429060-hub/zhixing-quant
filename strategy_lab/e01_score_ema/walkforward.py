"""
Walk-Forward 动态调优 + 曼城阵容仓位分配

核心流程:
  1. 滚动窗口切分 — 全量历史 → N 个 train/valid 窗口
  2. 策略参数网格搜索 — 每个窗口训练期搜索最优参数
  3. 样本外验证 — 最优参数在验证期跑回测
  4. 仓位分配优化 — 基于 AI 置信度/风险/类别的自适应仓位
  5. 稳定性评分 — 参数在各窗口的一致性

用法:
    from strategy_lab.e01_score_ema.walkforward import WalkForwardOptimizer, LineupPositionSizer

    wfo = WalkForwardOptimizer(data_dir="data")
    report = wfo.run(strategies=[bowl, brick], param_grid={...})

    sizer = LineupPositionSizer()
    allocation = sizer.allocate(lineup_stocks, total_capital=1_000_000)
"""
from __future__ import annotations
import itertools
import json
from copy import deepcopy
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

# ── 常量 ──────────────────────────────────────────
CONFIDENCE_HIGH = 70       # ≥70 高置信度
CONFIDENCE_MID = 50        # 50-69 中置信度
CATEGORY_ORDER = {          # 类别优先级系数
    "bowl_center": 1.0,
    "near_duokong": 0.8,
    "near_short_trend": 0.6,
    "brick_xg": 0.7,
    None: 0.5,
}
RISK_MULTIPLIER = {         # 风险仓位系数
    "低": 1.0,
    "中": 0.7,
    "高": 0.4,
    "未知": 0.5,
}
DEFAULT_MAX_SINGLE = 0.15   # 单票上限 15%
DEFAULT_MAX_CATEGORY = 0.40 # 单类别上限 40%

# ── ATR 动态仓位参数 ──────────────────────────
ATR_LOOKBACK = 14           # ATR 计算周期
ATR_VOLATILITY_CAP = 0.03   # 波动率上限（日ATR/价格>3%=高波动，减仓）
ATR_BOOST_FLOOR = 0.01      # 波动率下限（日ATR/价格<1%=低波动，可加仓）
ATR_MAX_MULTIPLIER = 1.5    # ATR调整最大倍数
ATR_MIN_MULTIPLIER = 0.3    # ATR调整最小倍数

# ── 4231 阵型仓位配比 ─────────────────────────
FORMATION_4231 = {
    "defender":  {"ratio": 0.40, "max_per_stock": 0.08,  "count": 4,
                  "categories": ["lowvol_dividend", "near_duokong"],
                  "risk_tolerance": "低"},
    "midfield":  {"ratio": 0.20, "max_per_stock": 0.10,  "count": 2,
                  "categories": ["bowl_center", "brick_xg"],
                  "risk_tolerance": "中"},
    "forward":   {"ratio": 0.30, "max_per_stock": 0.15,  "count": 3,
                  "categories": ["bowl_center", "near_short_trend"],
                  "risk_tolerance": "高"},
    "playmaker": {"ratio": 0.10, "max_per_stock": 0.10,  "count": 1,
                  "categories": ["b2_main", "b2_cross_red", "brick_xg"],
                  "risk_tolerance": "高"},
}


# ═══════════════════════════════════════════
# 曼城阵容仓位分配器
# ═══════════════════════════════════════════

@dataclass
class Allocation:
    code: str
    name: str
    category: str
    ai_confidence: int
    ai_risk: str
    weight: float        # 仓位权重 0~1 (占总资金)
    amount: float = 0    # 金额
    reason: str = ""     # 配比原因
    atr_mult: float = 1.0  # ATR调整系数
    position_role: str = ""  # 4231阵型角色
    amount: float        # 绝对金额
    reason: str


class LineupPositionSizer:
    """曼城阵容仓位合理配比"""

    def __init__(self,
                 max_single: float = DEFAULT_MAX_SINGLE,
                 max_category: float = DEFAULT_MAX_CATEGORY,
                 max_total_positions: int = 10):
        self.max_single = max_single
        self.max_category = max_category
        self.max_total_positions = max_total_positions

    def allocate(self, stocks: list[dict],
                 total_capital: float = 1_000_000) -> list[Allocation]:
        """
        对入选股票计算仓位配比。

        Args:
            stocks: [{"stock_code", "stock_name", "category",
                       "ai_confidence", "ai_risk"}, ...]
            total_capital: 总资金

        Returns:
            按仓位降序的 Allocation 列表
        """
        if not stocks:
            return []

        # 1. 计算原始得分
        scores = []
        for s in stocks:
            conf = s.get("ai_confidence", 50)
            risk = s.get("ai_risk", "未知")
            cat = s.get("category")
            conf_score = 0.3 + 0.7 * (conf / 100)
            risk_mult = RISK_MULTIPLIER.get(risk, 0.5)
            cat_mult = CATEGORY_ORDER.get(cat, 0.5)
            scores.append(conf_score * risk_mult * cat_mult)

        # 2. 标准化 → 迭代截断 → 归一化再分配
        n = len(stocks)
        total_score = sum(scores) or 1
        weights = [s / total_score for s in scores]
        capped = [False] * n

        for _ in range(n):
            over = False
            for i in range(n):
                if not capped[i] and weights[i] > self.max_single:
                    weights[i] = self.max_single
                    capped[i] = True
                    over = True
            if not over:
                break
            # 归一化未封顶的权重，保持总和=1.0
            uncapped = [i for i in range(n) if not capped[i]]
            if not uncapped:
                break
            fixed = sum(weights[i] for i in range(n) if capped[i])
            free = 1.0 - fixed
            if free <= 1e-10:
                break
            free_score = sum(scores[i] for i in uncapped) or 1
            for i in uncapped:
                weights[i] = free * (scores[i] / free_score)

        # 3. 构建 Allocation
        allocations = []
        for i, s in enumerate(stocks):
            allocations.append(Allocation(
                code=s.get("stock_code", ""),
                name=s.get("stock_name", ""),
                category=s.get("category", ""),
                ai_confidence=s.get("ai_confidence", 0),
                ai_risk=s.get("ai_risk", "未知"),
                weight=round(weights[i], 4),
                amount=round(total_capital * weights[i], 0),
                reason=self._describe(conf=s.get("ai_confidence", 50),
                                      risk=s.get("ai_risk", "未知"),
                                      cat=s.get("category", "")),
            ))

        # 4. 类别上限约束 — 超出则按比例缩
        allocations = self._apply_category_cap(allocations)

        # 5. 最多 N 只，按权重重排
        allocations.sort(key=lambda a: a.weight, reverse=True)
        allocations = allocations[:self.max_total_positions]

        # 6. 二次归一化（让剩余仓位变现金占比）
        used = sum(a.weight for a in allocations)
        if used < 1.0:
            for a in allocations:
                a.weight = round(a.weight / used * min(used, 1.0), 4)
                a.amount = round(total_capital * a.weight, 0)

        return allocations

    def apply_atr_sizing(self, allocations: list[Allocation],
                         stock_data: dict = None) -> list[Allocation]:
        """ATR动态仓位调整：波动大的减仓，波动小的加仓。

        Args:
            allocations: 已分配的仓位列表
            stock_data: {code: DataFrame with ATR column} 或 None（跳过）

        Returns:
            调整后的 allocations（atr_mult 字段已更新）
        """
        if not stock_data:
            return allocations

        for a in allocations:
            df = stock_data.get(a.code)
            if df is None or df.empty:
                continue
            try:
                close = float(df.iloc[0]['close']) if 'close' in df.columns else 0
                atr = None
                if 'ATR' in df.columns:
                    atr = float(df.iloc[0]['ATR'])
                elif 'atr' in df.columns:
                    atr = float(df.iloc[0]['atr'])

                # 优先用归档中预计算的 ATR_pct
                if 'ATR_pct' in df.columns:
                    atr_pct = float(df.iloc[0]['ATR_pct'])
                elif atr and close > 0:
                    atr_pct = atr / close
                else:
                    continue

                if atr_pct > 0:
                    if atr_pct > ATR_VOLATILITY_CAP:
                        a.atr_mult = max(ATR_MIN_MULTIPLIER,
                                         ATR_VOLATILITY_CAP / atr_pct)
                    elif atr_pct < ATR_BOOST_FLOOR:
                        a.atr_mult = min(ATR_MAX_MULTIPLIER,
                                         ATR_BOOST_FLOOR / max(atr_pct, 0.001))
                    a.weight *= a.atr_mult
                    a.amount *= a.atr_mult
            except Exception:
                continue

        # 重新归一化
        total_w = sum(a.weight for a in allocations)
        if total_w > 0:
            for a in allocations:
                a.weight = round(a.weight / total_w, 4)
        return allocations

    def allocate_4231(self, stocks: list[dict],
                      total_capital: float = 1_000_000,
                      stock_data: dict = None) -> list[Allocation]:
        """4231 阵型仓位配比。

        将候选股票按类别分入四层阵型，每层独立分配仓位后再汇合。
        后卫(40%)/中场(20%)/前锋(30%)/自由人(10%)。

        优先填满后卫和前锋，剩余资金做中场和自由人。
        """
        if not stocks:
            return []

        # 分类
        lineup = {"defender": [], "midfield": [], "forward": [], "playmaker": []}
        for s in stocks:
            cat = s.get("category", "")
            for role, cfg in FORMATION_4231.items():
                if cat in cfg["categories"]:
                    lineup[role].append(s)
                    break
            else:
                # 未匹配的归入中场
                lineup["midfield"].append(s)

        allocations = []

        for role, cfg in FORMATION_4231.items():
            pool = lineup[role]
            if not pool:
                continue

            # 按 AI 置信度排序，取前 N 只
            pool.sort(key=lambda s: s.get("ai_confidence", 0), reverse=True)
            selected = pool[:cfg["count"]]

            # 该层总预算是 ratio * total_capital
            role_budget = total_capital * cfg["ratio"]
            per_stock_base = role_budget / len(selected)

            for i, s in enumerate(selected):
                conf = s.get("ai_confidence", 50)
                risk = s.get("ai_risk", "未知")
                conf_mult = 0.5 + 0.5 * (conf / 100)
                risk_mult = RISK_MULTIPLIER.get(risk, 0.5)

                weight = (per_stock_base / total_capital) * conf_mult * risk_mult
                weight = min(weight, cfg["max_per_stock"])
                weight = round(weight, 4)

                allocations.append(Allocation(
                    code=s.get("stock_code", s.get("code", "")),
                    name=s.get("stock_name", s.get("name", "")),
                    category=s.get("category", ""),
                    ai_confidence=conf,
                    ai_risk=risk,
                    weight=weight,
                    amount=round(total_capital * weight, 0),
                    reason=f"4231-{role}[{i+1}/{len(selected)}] {s.get('category','')}",
                    position_role=role,
                ))

        # 归一化
        used = sum(a.weight for a in allocations)
        if used > 0 and used != 1.0:
            for a in allocations:
                a.weight = round(a.weight / used, 4)
                a.amount = round(total_capital * a.weight, 0)

        # 单票上限 + 类别上限
        allocations = self._apply_category_cap(allocations)
        allocations = [a for a in allocations if a.weight > 0]

        # ATR 动态调整
        if stock_data:
            allocations = self.apply_atr_sizing(allocations, stock_data)

        allocations.sort(key=lambda a: a.weight, reverse=True)
        allocations = allocations[:self.max_total_positions]

        # 最终归一化
        used = sum(a.weight for a in allocations)
        if used > 0:
            for a in allocations:
                a.weight = round(a.weight / used, 4)
                a.amount = round(total_capital * a.weight, 0)

        return allocations

    def _apply_category_cap(self, allocations: list[Allocation]) -> list[Allocation]:
        """类别层面仓位上限约束"""
        by_cat: dict[str, list[Allocation]] = {}
        for a in allocations:
            by_cat.setdefault(a.category, []).append(a)

        result = []
        for cat, items in by_cat.items():
            cat_weight = sum(a.weight for a in items)
            if cat_weight > self.max_category:
                scale = self.max_category / cat_weight
                for a in items:
                    a.weight = round(a.weight * scale, 4)
                    a.amount = round(a.amount * scale, 0)
            result.extend(items)
        return result

    @staticmethod
    def _describe(conf: int, risk: str, cat: str) -> str:
        parts = []
        if conf >= CONFIDENCE_HIGH:
            parts.append("高置信")
        elif conf >= CONFIDENCE_MID:
            parts.append("中置信")
        else:
            parts.append("低置信")
        if risk == "低":
            parts.append("低风险→加仓")
        elif risk == "高":
            parts.append("高风险→减仓")
        parts.append(f"类别:{cat or '未知'}")
        return ", ".join(parts)

    def format_report(self, allocations: list[Allocation],
                      total_capital: float = 1_000_000) -> str:
        """生成仓位分配 Markdown 报告"""
        if not allocations:
            return "无待分配股票"

        lines = [
            "## 曼城阵容仓位配比",
            "",
            f"| 股票 | 类别 | AI置信 | 风险 | 仓位 | 金额 |",
            f"|------|------|--------|------|------|------|",
        ]
        for a in allocations:
            lines.append(
                f"| {a.name}({a.code}) | {a.category} | {a.ai_confidence}% "
                f"| {a.ai_risk} | {a.weight:.1%} | {a.amount/1e4:.1f}万 |"
            )

        total_used = sum(a.weight for a in allocations)
        cash = 1 - total_used
        lines.append("")
        lines.append(f"总仓位: {total_used:.1%} | 现金: {cash:.1%}")
        return "\n".join(lines)


# ═══════════════════════════════════════════
# Walk-Forward 动态调优
# ═══════════════════════════════════════════

@dataclass
class WindowResult:
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    best_params: dict
    train_sharpe: float
    valid_sharpe: float
    valid_return: float
    valid_max_dd: float
    n_trades: int


@dataclass
class WalkForwardReport:
    windows: list[WindowResult] = field(default_factory=list)
    best_overall_params: dict = field(default_factory=dict)
    param_stability: dict = field(default_factory=dict)
    avg_valid_sharpe: float = 0.0
    avg_valid_return: float = 0.0
    baseline_sharpe: float = 0.0
    baseline_return: float = 0.0


class WalkForwardOptimizer:
    """Walk-Forward 参数动态调优"""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.baseline_params = {}

    # ── 主入口 ────────────────────────────────────

    def run(self,
            strategies: list,
            param_grid: dict,
            stock_codes: list[str],
            start_date: str = "2020-01-01",
            end_date: str = None,
            n_train_years: int = 3,
            n_valid_years: int = 1,
            initial_cash: float = 1_000_000,
            metric: str = "sharpe_ratio",
            max_stocks: int = 500,
            ) -> WalkForwardReport:
        """
        Walk-Forward 调优主循环

        Args:
            strategies: 策略实例列表
            param_grid: 参数网格，如 {"J_VAL": [15,20,25], "N": [2,3,4]}
            stock_codes: 股票代码列表
            start_date: 全量数据起始
            end_date: 全量数据截止
            n_train_years: 训练窗口年数
            n_valid_years: 验证窗口年数
            metric: 优化目标指标

        Returns:
            WalkForwardReport
        """
        from utils.csv_manager import CSVManager
        from backtest.engine import BacktestEngine

        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        # 加载市值数据
        market_caps = self._load_market_caps()

        report = WalkForwardReport()

        # 1. 切分窗口
        windows = self._make_windows(start_date, end_date,
                                     n_train_years, n_valid_years)
        if not windows:
            logger.warning("数据不足，无法切分 walk-forward 窗口")
            return report

        # 2. 保存 baseline 参数
        strategy_cls = type(strategies[0]) if strategies else None
        if strategy_cls:
            self.baseline_params = dict(strategies[0].params)

        # 3. baseline 全量回测
        baseline = self._run_backtest(
            strategies, self.baseline_params,
            stock_codes, start_date, end_date,
            initial_cash, max_stocks, market_caps,
        )
        report.baseline_sharpe = baseline.get("sharpe_ratio", 0)
        report.baseline_return = float(str(baseline.get("total_return", "0%")).rstrip("%")) / 100

        # 4. 逐窗口 walk-forward
        all_best_params = []
        for w in windows:
            logger.info(f"Walk-Forward: train={w[0]}~{w[1]} valid={w[2]}~{w[3]}")

            # 训练期网格搜索
            best_params, train_sharpe = self._grid_search(
                strategies, param_grid, stock_codes,
                w[0], w[1], initial_cash, metric, max_stocks, market_caps,
            )

            # 验证期样本外回测
            valid_result = self._run_backtest(
                strategies, best_params, stock_codes,
                w[2], w[3], initial_cash, max_stocks, market_caps,
            )

            wr = WindowResult(
                train_start=w[0], train_end=w[1],
                valid_start=w[2], valid_end=w[3],
                best_params=best_params,
                train_sharpe=train_sharpe,
                valid_sharpe=valid_result.get("sharpe_ratio", 0),
                valid_return=float(str(valid_result.get("total_return", "0%")).rstrip("%")) / 100,
                valid_max_dd=float(str(valid_result.get("max_drawdown", "0%")).rstrip("%")) / 100,
                n_trades=valid_result.get("total_trades", 0),
            )
            report.windows.append(wr)
            all_best_params.append(best_params)

        # 5. 参数稳定性评分 + 最优参数
        report.param_stability = self._param_stability(all_best_params, param_grid)
        report.best_overall_params = self._best_overall(all_best_params, report.windows)

        # 6. 汇总
        if report.windows:
            report.avg_valid_sharpe = np.mean([w.valid_sharpe for w in report.windows])
            report.avg_valid_return = np.mean([w.valid_return for w in report.windows])

        return report

    # ── 内部方法 ────────────────────────────────────

    def _make_windows(self, start: str, end: str,
                      n_train: int, n_valid: int) -> list[tuple]:
        """生成滚动窗口"""
        sd = datetime.strptime(start, "%Y-%m-%d")
        ed = datetime.strptime(end, "%Y-%m-%d")
        current = sd
        windows = []
        while True:
            train_end = current + timedelta(days=int(n_train * 365))
            valid_end = train_end + timedelta(days=int(n_valid * 365))
            if valid_end > ed:
                break
            windows.append((
                current.strftime("%Y-%m-%d"),
                train_end.strftime("%Y-%m-%d"),
                train_end.strftime("%Y-%m-%d"),
                valid_end.strftime("%Y-%m-%d"),
            ))
            current = current + timedelta(days=365)
        return windows

    def _grid_search(self, strategies, param_grid: dict,
                     stock_codes, train_start, train_end,
                     initial_cash, metric, max_stocks, market_caps) -> tuple[dict, float]:
        """网格搜索最优参数"""
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        best_params = None
        best_score = -999

        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            # 更新策略参数
            for s in strategies:
                s.params.update(params)

            result = self._run_backtest(
                strategies, params, stock_codes,
                train_start, train_end, initial_cash, max_stocks, market_caps,
            )

            score = self._extract_metric(result, metric)
            if score > best_score:
                best_score = score
                best_params = dict(params)

        # 恢复 baseline
        for s in strategies:
            s.params.update(self.baseline_params)

        return best_params or {}, best_score

    def _run_backtest(self, strategies, params: dict,
                      stock_codes, start, end,
                      initial_cash, max_stocks, market_caps) -> dict:
        """单次回测封装"""
        from utils.csv_manager import CSVManager
        from backtest.engine import BacktestEngine

        mgr = CSVManager(str(self.data_dir))
        engine = BacktestEngine(
            initial_cash=initial_cash,
            max_positions=10, position_size=0.10,
            market_caps=market_caps,
        )

        # 限制股票数
        codes = stock_codes[:max_stocks] if len(stock_codes) > max_stocks else stock_codes

        # 临时应用参数
        for s in strategies:
            original = dict(s.params)
            s.params.update(params)

        try:
            engine.load_data(mgr, codes, start, end, strategies)
            engine.precompute_indicators(strategies)
            engine.run(strategies)
            summary = engine.summary()
        finally:
            # 恢复参数
            for s in strategies:
                s.params.update(original)

        return summary

    def _load_market_caps(self) -> dict:
        """加载独立存储的市值数据"""
        cap_file = self.data_dir / 'market_caps.json'
        if cap_file.exists():
            try:
                with open(cap_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        return {}

    @staticmethod
    def _extract_metric(result: dict, metric: str) -> float:
        """从回测 summary 提取优化目标值"""
        if "error" in result:
            return -999
        if metric == "sharpe_ratio":
            return float(result.get("sharpe_ratio", 0) or 0)
        if metric == "total_return":
            s = str(result.get("total_return", "0%")).rstrip("%")
            try:
                return float(s) / 100
            except ValueError:
                return -999
        return 0

    def _param_stability(self, all_params: list[dict],
                         param_grid: dict) -> dict:
        """参数稳定性评分：各窗口最优参数的一致性"""
        stability = {}
        for key in param_grid:
            values = [p.get(key) for p in all_params if key in p]
            if not values:
                stability[key] = {"stable": False, "score": 0}
                continue
            # 众数占比 = 稳定性分数
            from collections import Counter
            counts = Counter(values)
            most_common, most_count = counts.most_common(1)[0]
            score = most_count / len(values)
            stability[key] = {
                "stable": score >= 0.6,
                "score": round(score, 2),
                "mode": most_common,
                "values": values,
            }
        return stability

    def _best_overall(self, all_params: list[dict],
                      windows: list[WindowResult]) -> dict:
        """综合各窗口选出全局最优参数（优先验证期表现）"""
        if not windows:
            return {}
        # 按验证期夏普排名
        ranked = sorted(windows, key=lambda w: w.valid_sharpe, reverse=True)
        best_params = ranked[0].best_params

        # 合并：窗口最优 + 取众数
        result = {}
        if all_params:
            from collections import Counter
            for key in all_params[0]:
                vals = [p.get(key) for p in all_params if key in p]
                if vals:
                    result[key] = Counter(vals).most_common(1)[0][0]
        return result or best_params

    def format_report(self, report: WalkForwardReport) -> str:
        """生成 Markdown 格式的 Walk-Forward 报告"""
        lines = [
            "## Walk-Forward 动态调优报告",
            "",
            f"### 基准 vs Walk-Forward",
            f"| 指标 | 基准(YAML) | WF均值 | WF最优窗 |",
            f"|------|-----------|--------|----------|",
        ]
        wf_avg = report.avg_valid_sharpe
        wf_best = max((w.valid_sharpe for w in report.windows), default=0)
        lines.append(f"| 夏普比率 | {report.baseline_sharpe:.2f} | {wf_avg:.2f} | {wf_best:.2f} |")
        lines.append(f"| 年化收益 | {report.baseline_return:.1%} | {report.avg_valid_return:.1%} | — |")

        lines.append("")
        lines.append("### 参数稳定性")
        lines.append("| 参数 | 最优值 | 稳定性 |")
        lines.append("|------|--------|--------|")
        for key, info in report.param_stability.items():
            icon = "稳定" if info["stable"] else "不稳定"
            lines.append(f"| {key} | {info.get('mode', '?')} | {icon} ({info['score']:.0%}) |")

        lines.append("")
        lines.append("### 全局最优参数")
        lines.append("```yaml")
        for k, v in report.best_overall_params.items():
            lines.append(f"  {k}: {v}")
        lines.append("```")

        return "\n".join(lines)


# ═══════════════════════════════════════════
# 指标组合动态调优
# ═══════════════════════════════════════════

STRATEGY_FEATURES = {
    "BowlReboundStrategy": {
        "macd_filter": "MACD过滤 (DIF<0否决，可关闭并调优参数)",
        "trend_check": "趋势线在上 (短期>多空线)",
        "j_check": "J值低位+拐头+K金叉 (J<J_VAL且拐头向上且K>D)",
        "volume_surge": "倍量阳线+前期缩量 (M天内存在关键K线)",
        "max_vol_filter": "最大量阴线标记 (震仓不否决)",
        "category_filter": "碗口位置分类 (碗中/碗口上沿/碗底下沿)",
    },
    "BrickChartStrategy": {
        "macd_filter": "MACD过滤 (DIF<0否决，可关闭并调优参数)",
        "trend_check": "趋势线在上",
        "brick_confirm": "XG趋势共振确认",
        "avoid_green": "绿砖过滤",
    },
    "SingleNeedleStrategy": {
        "macd_filter": "MACD过滤",
        "trend_check": "趋势线在上",
        "b2_main": "B2主信号 (机构>80 散户<20 DIF>0)",
        "under30": "白线下30 (牛回头放宽版)",
        "cross_red": "白穿红线 (大级别反转)",
        "cross_yellow": "白穿黄线 (短线反弹)",
        "zero_signal": "四线归零 (极限超跌)",
    },
}

# MACD 参数调优网格
DEFAULT_MACD_GRID = {
    "macd_fast": [8, 12, 16],
    "macd_slow": [20, 26, 32],
    "macd_signal": [6, 9, 12],
}


@dataclass
class FeatureResult:
    mask: dict
    sharpe: float
    return_pct: float
    trades: int
    rank: int = 0


@dataclass
class IndicatorComboReport:
    strategy_name: str
    baseline_sharpe: float
    best_mask: dict
    best_sharpe: float
    best_macd_params: dict = field(default_factory=dict)
    all_results: list[FeatureResult] = field(default_factory=list)
    top_combos: list[FeatureResult] = field(default_factory=list)


class IndicatorComposer:
    """指标组合动态调优 — 遍历所有指标开关组合找最优"""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)

    def find_best_combo(self,
                        strategy,
                        strategy_name: str,
                        stock_codes: list[str],
                        start_date: str = "2020-01-01",
                        end_date: str = None,
                        base_params: dict = None,
                        metric: str = "sharpe_ratio",
                        max_stocks: int = 300,
                        ) -> IndicatorComboReport:
        """遍历指标开关组合，找到最优配置"""
        features = STRATEGY_FEATURES.get(strategy_name, {})
        if not features:
            return IndicatorComboReport(
                strategy_name=strategy_name,
                baseline_sharpe=0, best_mask={}, best_sharpe=0,
                all_results=[], top_combos=[],
            )

        from utils.csv_manager import CSVManager
        from backtest.engine import BacktestEngine

        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        market_caps = self._load_market_caps()
        feature_names = list(features.keys())
        if base_params is None:
            base_params = dict(strategy.params)

        # baseline（全开）
        baseline = self._single_backtest(
            strategy, base_params, stock_codes,
            start_date, end_date, max_stocks, market_caps,
        )
        baseline_sharpe = baseline.get("sharpe_ratio", 0)

        # 生成所有组合（排除全关）
        all_combos = []
        for n in range(1, len(feature_names) + 1):
            for combo in itertools.combinations(feature_names, n):
                mask = {f: (f in combo) for f in feature_names}
                all_combos.append(mask)

        logger.info(f"指标组合搜索: {strategy_name} | "
                    f"指标={feature_names} | 组合数={len(all_combos)}")

        # 逐组合回测
        results = []
        for i, mask in enumerate(all_combos):
            params = dict(base_params)
            params["features"] = mask
            if "macd_filter" in mask:
                params.setdefault("macd", {})["enabled"] = mask["macd_filter"]

            summary = self._single_backtest(
                strategy, params, stock_codes,
                start_date, end_date, max_stocks, market_caps,
            )
            sharpe = summary.get("sharpe_ratio", 0) or 0
            total_ret = float(str(summary.get("total_return", "0%")).rstrip("%")) / 100
            trades = summary.get("total_trades", 0)

            results.append(FeatureResult(
                mask=mask, sharpe=sharpe, return_pct=total_ret, trades=trades,
            ))

            active = sum(1 for v in mask.values() if v)
            logger.info(f"  [{i+1}/{len(all_combos)}] 激活{active}/{len(mask)} | "
                        f"SHARPE={sharpe:.2f} | 交易={trades}")

        results.sort(key=lambda r: r.sharpe, reverse=True)
        for rank, r in enumerate(results, 1):
            r.rank = rank

        best = results[0] if results else FeatureResult(mask={}, sharpe=0, return_pct=0, trades=0)

        return IndicatorComboReport(
            strategy_name=strategy_name,
            baseline_sharpe=baseline_sharpe,
            best_mask=best.mask,
            best_sharpe=best.sharpe,
            all_results=results,
            top_combos=results[:5],
        )

    def _single_backtest(self, strategy, params, stock_codes,
                         start, end, max_stocks, market_caps) -> dict:
        from utils.csv_manager import CSVManager
        from backtest.engine import BacktestEngine

        mgr = CSVManager(str(self.data_dir))
        engine = BacktestEngine(
            initial_cash=1_000_000,
            max_positions=10, position_size=0.10,
            market_caps=market_caps,
        )
        codes = stock_codes[:max_stocks] if len(stock_codes) > max_stocks else stock_codes

        original = dict(strategy.params)
        strategy.params.update(params)
        try:
            engine.load_data(mgr, codes, start, end, [strategy])
            engine.precompute_indicators([strategy])
            engine.run([strategy])
            return engine.summary()
        finally:
            strategy.params.update(original)

    def _load_market_caps(self) -> dict:
        cap_file = self.data_dir / 'market_caps.json'
        if cap_file.exists():
            try:
                with open(cap_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        return {}

    def format_report(self, report: IndicatorComboReport) -> str:
        lines = [
            f"## 指标组合调优: {report.strategy_name}",
            "",
            f"基准夏普 (全开): {report.baseline_sharpe:.2f}",
            f"最优夏普: {report.best_sharpe:.2f}",
            "",
            "### 最优指标组合",
            "```yaml",
            "features:",
        ]
        for k, v in report.best_mask.items():
            desc = STRATEGY_FEATURES.get(report.strategy_name, {}).get(k, k)
            lines.append(f"  {k}: {v}  # {desc}")
        lines.append("```")
        lines.append("")
        lines.append("### Top 5 组合")
        lines.append("| 排名 | 夏普 | 收益 | 交易 | 激活指标 |")
        lines.append("|------|------|------|------|----------|")
        for r in report.top_combos:
            active = [f for f, v in r.mask.items() if v]
            lines.append(f"| {r.rank} | {r.sharpe:.2f} | {r.return_pct:.1%} "
                         f"| {r.trades} | {', '.join(active)} |")
        return "\n".join(lines)
