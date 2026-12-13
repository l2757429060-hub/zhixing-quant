"""
策略协同评分 — 收拢多策略信号合成综合评分。

核心理念:
  - 单一策略信号噪声大，多策略共振信号可信度高
  - MACD 一票否决权始终最高优先级
  - 各策略按可配置权重投票，加权合成 composite_score

用法:
    from strategy_lab.e01_score_ema.consensus import ConsensusScorer
    scorer = ConsensusScorer(registry, params)
    scored = scorer.score(results, stock_data_dict)
    # scored: [{code, name, composite_score, strategy_votes, macd_status, ...}]
"""
from collections import defaultdict
import pandas as pd
import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

# ── 默认权重 ──────────────────────────────────────
DEFAULT_WEIGHTS = {
    "B1OptimizedStrategy": 2.5,      # B1动态调优 (63组合验证最优, 权重最高)
    "BowlReboundStrategy": 2.0,      # B1 核心主战法
    "BrickChartStrategy": 1.5,       # XG 砖型翻红，确认信号
    "SingleNeedleStrategy": 1.0,     # 单针下20，B2补票
    "LowVolDividendStrategy": 0.8,   # 低波红利，防守型
}
DIF_POSITIVE_BONUS = 0.3
DIF_NEGATIVE_MULTIPLIER = 0.5

CATEGORY_STRENGTH = {
    "bowl_center": 1.0,
    "near_duokong": 0.7,
    "near_short_trend": 0.5,
    "brick_xg": 0.9,
    "any": 0.6,                      # B1优化版放宽后的信号
    "b2_main": 0.8,
    "b2_under30": 0.6,
    "b2_cross_red": 0.7,
    "b2_cross_yellow": 0.5,
    "b2_zero": 0.4,
}

# B1 动态调优版继承自 B1 基线，不能作为独立 Alpha 与基线叠加投票。
# 未列出的策略各自构成一个独立策略族。
STRATEGY_FAMILIES = {
    "BowlReboundStrategy": "B1",
    "B1OptimizedStrategy": "B1",
}


class ConsensusScorer:
    """多策略协同评分器"""

    def __init__(self, registry=None, weights: dict = None):
        """
        registry: StrategyRegistry 实例，用于获取 MACD 参数
        weights: {"StrategyName": weight, ...}，不传则用默认
        """
        self.registry = registry
        self.weights = weights or DEFAULT_WEIGHTS

    def score(
        self,
        results: dict,
        stock_data_dict: dict,
        lookback_days: int = 25,
        as_of=None,
    ) -> list:
        """
        对多策略选股结果进行协同评分。

        Args:
            results: select_stocks 返回值 → {strategy_name: [{code, name, signals}]}
            stock_data_dict: {code: DataFrame} 含完整指标
            lookback_days: 同分排序的波动率、流动性回看窗口（至少 2 日）
            as_of: 可选评分截止日；排除该日以后的数据

        Returns:
            [{code, name, composite_score, strategy_count, votes, macd_status, ...}]
            按 composite_score、ranking_score 降序，最后按代码稳定排序。
            ranking_score 仅打破同分，不改变策略权重或交易分数门槛。
        """
        if not results:
            return []

        # Step 1: 按股票聚合原始信号
        stock_signals = self._aggregate(results)

        # Step 2: 逐只计算协同评分
        scored = []
        for code, info in stock_signals.items():
            df = self._ordered_data(stock_data_dict.get(code), as_of)
            score_detail = self._compute_score(
                code, info["name"], info, df
            )
            if score_detail:
                score_detail['ranking_features'] = self._ranking_features(df, info, lookback_days)
                score_detail['score_version'] = 'consensus-v2-tiebreak'
                scored.append(score_detail)

        # Step 3: 排序
        self._rank_ties(scored)
        scored.sort(key=self.sort_key)
        return scored

    @staticmethod
    def sort_key(item):
        return (-item['composite_score'], -item.get('ranking_score', 0), item['code'])

    @staticmethod
    def _ordered_data(df, as_of=None):
        if df is None or df.empty:
            return None
        if 'date' not in df.columns:
            # 没有日期时无法保证历史截断；实时评分兼容原有倒序输入。
            return None if as_of is not None else df
        ordered = df.copy()
        ordered['date'] = pd.to_datetime(ordered['date'], errors='coerce')
        ordered = ordered.dropna(subset=['date']).sort_values('date', ascending=False)
        if as_of is not None:
            ordered = ordered[ordered['date'].dt.date <= pd.Timestamp(as_of).date()]
        return ordered.drop_duplicates('date').reset_index(drop=True)

    @staticmethod
    def _finite(value):
        try:
            number = float(value)
            return number if np.isfinite(number) else None
        except (ValueError, TypeError):
            return None

    def _ranking_features(self, df, info, lookback_days):
        features = {'similarity': info.get('max_sim') or None, 'dif_pct': None,
                    'volatility': None, 'amount': None}
        if df is None or df.empty or 'close' not in df.columns:
            return features
        close = pd.to_numeric(df['close'], errors='coerce')
        latest_close = self._finite(close.iloc[0])
        for column in ('dif', 'DIF', 'MACD_DIF'):
            if column in df.columns:
                dif = self._finite(df[column].iloc[0])
                if latest_close is not None and latest_close > 0 and dif is not None:
                    features['dif_pct'] = 100 * dif / latest_close
                break
        window = max(2, int(lookback_days))
        sample = close.head(window + 1)
        if len(sample) == window + 1 and sample.notna().all() and (sample > 0).all():
            returns = sample.iloc[::-1].pct_change(fill_method=None).dropna()
            features['volatility'] = self._finite(returns.std() * 100)
        if 'amount' in df.columns:
            amount = pd.to_numeric(df['amount'].head(window), errors='coerce')
            if len(amount) == window and amount.notna().all() and (amount > 0).all():
                features['amount'] = self._finite(amount.mean())
        return features

    @staticmethod
    def _rank_ties(scored):
        """四个连续特征的等权横截面分位；缺失项不赠送分位分。"""
        if not scored:
            return
        for item in scored:
            item['ranking_components'] = {}
        totals = [0.0] * len(scored)
        for feature in ('similarity', 'dif_pct', 'volatility', 'amount'):
            values = pd.Series([s['ranking_features'][feature] for s in scored], dtype=float)
            valid = values.notna() & np.isfinite(values)
            count = int(valid.sum())
            ranks = values[valid].rank(method='average', ascending=feature != 'volatility')
            percentiles = (ranks - 1) / (count - 1) if count > 1 else ranks * 0 + 0.5
            for index, item in enumerate(scored):
                value = float(percentiles.get(index, 0))
                item['ranking_components'][feature] = round(value, 6)
                totals[index] += value
        for index, item in enumerate(scored):
            item['ranking_score'] = round(25 * totals[index], 6)
            item['ranking_data_coverage'] = sum(v is not None for v in item['ranking_features'].values()) / 4

    # ── 内部 ──────────────────────────────────────

    def _strategy_sort_key(self, strategy_name: str) -> tuple:
        """权重优先、名称兜底的稳定策略排序键。"""
        return (-self.weights.get(strategy_name, 1.0), strategy_name)

    def _select_vote_representatives(self, strategy_names: list) -> tuple:
        """每个同源策略族只保留权重最高的一个代表参与投票。"""
        source_strategies = sorted(set(strategy_names), key=self._strategy_sort_key)
        grouped = defaultdict(list)
        for strategy_name in source_strategies:
            grouped[STRATEGY_FAMILIES.get(strategy_name, strategy_name)].append(strategy_name)

        strategy_families = {}
        family_representatives = {}
        for family in sorted(grouped):
            members = sorted(grouped[family], key=self._strategy_sort_key)
            strategy_families[family] = members
            family_representatives[family] = members[0]

        representatives = sorted(
            family_representatives.values(), key=self._strategy_sort_key
        )
        return (source_strategies, representatives, strategy_families,
                family_representatives)

    def _aggregate(self, results: dict) -> dict:
        """按股票聚合所有策略信号 → {code: {name, strategies, ...}}"""
        stock_signals = defaultdict(lambda: {
            "name": "",
            "strategies": [],
            "strongest_signal": "",
            "max_sim": 0,
        })

        for sname, signals in results.items():
            for sig in signals:
                code = sig.get("code", "")
                if not code:
                    continue
                name = sig.get("name", "")
                stock_signals[code]["name"] = name
                stock_signals[code]["strategies"].append(sname)

                # 提取相似度（如果有）
                for s in sig.get("signals", []):
                    sim = self._finite(s.get("similarity_score")) or 0
                    sim = max(0, min(100, sim))
                    if sim > stock_signals[code]["max_sim"]:
                        stock_signals[code]["max_sim"] = sim
                    # category 不依赖 similarity：大部分原始策略信号没有相似度字段。
                    category = s.get("category", "")
                    current = stock_signals[code]["strongest_signal"]
                    strength = CATEGORY_STRENGTH.get(category, 0.5)
                    current_strength = CATEGORY_STRENGTH.get(current, 0.5)
                    if category and (not current or strength > current_strength or
                                     (strength == current_strength and category < current)):
                        stock_signals[code]["strongest_signal"] = category

        return dict(stock_signals)

    def _compute_score(self, code: str, name: str, info: dict,
                       df: pd.DataFrame = None) -> dict | None:
        """计算单只股票的协同评分。"""
        strategy_names = info["strategies"]
        if not strategy_names:
            return None

        # 1. 每个独立策略族仅由权重最高的来源代表投票。原始来源
        # 仍会写入结果，便于审计同源策略同时命中的情况。
        (source_strategies, unique_strategies, strategy_families,
         family_representatives) = self._select_vote_representatives(strategy_names)
        vote_score = sum(
            self.weights.get(sn, 1.0) for sn in unique_strategies
        )

        # 2. 信号强度分（来自 category）
        cat = info.get("strongest_signal", "")
        signal_strength = CATEGORY_STRENGTH.get(cat, 0.5)

        # 3. 多策略共振 bonus（≥2 个策略同时信号 +20%）
        resonance = 1.0
        if len(unique_strategies) >= 2:
            resonance = 1.2
        if len(unique_strategies) >= 3:
            resonance = 1.4

        # 4. MACD 状态调节
        macd_status = self._get_macd_status(df)

        # 5. 合成
        raw = vote_score * signal_strength * resonance
        if macd_status == "dif_positive":
            raw *= (1 + DIF_POSITIVE_BONUS)
        elif macd_status == "dif_negative":
            raw *= DIF_NEGATIVE_MULTIPLIER

        # 归一化到 0-100
        max_possible = sum(self.weights.values()) * 1.0 * 1.4 * 1.3  # ~8.5
        composite = min(round(raw / max_possible * 100, 1), 100.0)

        return {
            "code": code,
            "name": name,
            "composite_score": composite,
            "strategy_count": len(unique_strategies),
            "strategies": unique_strategies,
            "source_strategies": source_strategies,
            "strategy_families": strategy_families,
            "family_representatives": family_representatives,
            "macd_status": macd_status,
            "strongest_signal": cat,
            "max_similarity": info.get("max_sim", 0),
            "resonance": "multi" if len(unique_strategies) >= 2 else "single",
        }

    @staticmethod
    def _get_macd_status(df: pd.DataFrame = None) -> str:
        """从 DataFrame 中提取 MACD DIF 状态。"""
        if df is None or df.empty:
            return "unknown"
        try:
            if "dif" in df.columns:
                latest_dif = df.iloc[0]["dif"]
            elif "DIF" in df.columns:
                latest_dif = df.iloc[0]["DIF"]
            elif "MACD_DIF" in df.columns:
                latest_dif = df.iloc[0]["MACD_DIF"]
            else:
                return "unknown"

            if pd.isna(latest_dif) or not np.isfinite(float(latest_dif)):
                return "unknown"
            return "dif_positive" if latest_dif > 0 else "dif_negative"
        except Exception:
            return "unknown"

    def format_report(self, scored: list, top_n: int = 10) -> str:
        """生成协同评分报告文本。"""
        if not scored:
            return "无协同评分数据"

        lines = [
            f"## 多策略协同评分 Top {min(top_n, len(scored))}",
            f"",
            f"| # | 代码 | 名称 | 协同分 | 同分排序分 | 策略数 | MACD | 共振 |",
            f"|---|------|------|--------|------------|--------|------|------|",
        ]

        for i, s in enumerate(scored[:top_n], 1):
            resonance_icon = "🔥" if s["resonance"] == "multi" else "-"
            macd_icon = {
                "dif_positive": "✅",
                "dif_negative": "⛔",
                "unknown": "❓",
            }.get(s["macd_status"], "❓")
            strategies = "+".join(
                n.replace("Strategy", "")[:8] for n in s["strategies"]
            )
            lines.append(
                f"| {i} | {s['code']} | {s['name']} | "
                f"**{s['composite_score']:.0f}** | "
                f"{s.get('ranking_score', 0):.2f} | "
                f"{s['strategy_count']} ({strategies}) | "
                f"{macd_icon} | {resonance_icon} |"
            )

        # 统计
        multi = sum(1 for s in scored if s["resonance"] == "multi")
        vetoed = sum(1 for s in scored if s["macd_status"] == "dif_negative")
        lines.append("")
        lines.append(f"多策略共振: {multi}/{len(scored)} | MACD减分: {vetoed}")
        lines.append("同分排序分仅用于协同分相同时排序：相似度、DIF/股价、低波动和成交额的等权分位；缺失项记零。")

        return "\n".join(lines)
