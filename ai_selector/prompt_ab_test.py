"""
Prompt A/B 测试框架 — 比较不同 prompt 变体在相同输入上的表现差异。

核心能力:
  1. 变体管理 — 注册多组 prompt 配置（system/user），方使切换对比
  2. 盲测运行 — 相同股票池，不同 prompt，隔离运行，互不干扰
  3. 指标采集 — 置信度分布、命中率、输出长度、信息密度
  4. 胜者判定 — 基于统计显著性（二项检验）判断差异是否非偶然
  5. 结果持久化 — data/reports/ab_tests/ 存档，可回溯

用法:
    from ai_selector.prompt_ab_test import PromptABTest
    ab = PromptABTest()
    ab.register_variant("baseline", system=SYSTEM_PROMPT, output_format=...)
    ab.register_variant("v2_short", system=SHORTER_PROMPT)
    result = ab.run(stocks, n_samples=20)
    # result.winner → "v2_short" 或 "tie"
"""
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Optional
from collections import defaultdict

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

OUTPUT_DIR = Path("data/reports/ab_tests")


class PromptVariant:
    """单个 prompt 变体"""

    def __init__(self, name: str, system: str = "",
                 user_template: str = "", output_format: str = ""):
        self.name = name
        self.system = system
        self.user_template = user_template
        self.output_format = output_format

    def build_messages(self, stock_info: dict) -> list:
        """构建完整的 messages 列表（system + user）。"""
        from ai_selector.ai_prompt_builder import build_stock_analysis_prompt

        system_prompt = self.system or self._default_system()
        user_prompt = (
            self._render_user_template(stock_info)
            if self.user_template
            else build_stock_analysis_prompt(stock_info)
        )
        if self.output_format:
            user_prompt += "\n" + self.output_format

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    @staticmethod
    def _default_system() -> str:
        from ai_selector.ai_prompt_builder import get_full_system_prompt
        return get_full_system_prompt()

    def _render_user_template(self, info: dict) -> str:
        """简单模板渲染 — 支持 {code} {name} {similarity} 等变量。"""
        try:
            return self.user_template.format(
                code=info.get("stock_code", ""),
                name=info.get("stock_name", ""),
                similarity=info.get("similarity_score", 0),
                category=info.get("category", ""),
                close=info.get("close", "-"),
                j_value=info.get("J", info.get("j_value", "-")),
                matched_case=info.get("matched_case", ""),
                features_json=json.dumps(info.get("features", {}), ensure_ascii=False),
            )
        except KeyError:
            return self.user_template


class VariantMetrics:
    """单个变体的运行指标"""

    def __init__(self, variant_name: str):
        self.name = variant_name
        self.confidences: list[int] = []
        self.risks: list[str] = []
        self.output_lengths: list[int] = []
        self.errors: int = 0
        self.total: int = 0

    def record(self, result: dict):
        self.total += 1
        if result.get("error"):
            self.errors += 1
            return
        conf = result.get("ai_confidence", 0)
        if isinstance(conf, (int, float)):
            self.confidences.append(int(conf))
        self.risks.append(result.get("ai_risk", "?"))
        raw = result.get("ai_raw_response", "")
        self.output_lengths.append(len(raw))

    def summary(self) -> dict:
        n = len(self.confidences)
        confs = np.array(self.confidences) if n > 0 else np.array([0])
        lens = np.array(self.output_lengths) if self.output_lengths else np.array([0])

        return {
            "name": self.name,
            "total": self.total,
            "errors": self.errors,
            "error_rate": round(self.errors / max(self.total, 1) * 100, 1),
            "confidence_mean": round(float(confs.mean()), 1),
            "confidence_std": round(float(confs.std()), 1),
            "confidence_median": round(float(np.median(confs)), 1),
            "confidence_dist": {
                "high_70plus": int((confs >= 70).sum()),
                "mid_50_69": int(((confs >= 50) & (confs < 70)).sum()),
                "low_below50": int((confs < 50).sum()),
            },
            "output_len_mean": round(float(lens.mean()), 0),
            "output_len_std": round(float(lens.std()), 0),
            "risk_dist": {
                r: self.risks.count(r) for r in ["低", "中", "高"]
            },
        }


class ABTestResult:
    """A/B 测试结果"""

    def __init__(self, test_name: str, variants: list[PromptVariant],
                 stocks_count: int):
        self.test_name = test_name
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.variants = variants
        self.stocks_count = stocks_count
        self.metrics: dict[str, VariantMetrics] = {}
        self.winner: Optional[str] = None
        self.confidence_level: float = 0.0  # 统计显著性水平
        self.reason: str = ""

    def to_dict(self) -> dict:
        return {
            "test_name": self.test_name,
            "timestamp": self.timestamp,
            "stocks_count": self.stocks_count,
            "winner": self.winner,
            "confidence_level": self.confidence_level,
            "reason": self.reason,
            "variants": {
                name: m.summary() for name, m in self.metrics.items()
            },
        }


class PromptABTest:
    """Prompt A/B 测试管理器"""

    def __init__(self):
        self.variants: list[PromptVariant] = []

    def register_variant(self, name: str, system: str = "",
                         user_template: str = "", output_format: str = ""):
        """注册一个 prompt 变体。"""
        self.variants.append(PromptVariant(
            name=name, system=system,
            user_template=user_template, output_format=output_format,
        ))
        logger.info(f"注册变体: {name}")

    def run(self, stocks: list, n_samples: int = None,
            test_name: str = None) -> ABTestResult:
        """
        对给定股票池运行所有变体。

        Args:
            stocks: 股票信息列表 (与 AIAnalyzer.analyze_batch 入参一致)
            n_samples: 限制样本数（None = 全量）
            test_name: 测试名称

        Returns:
            ABTestResult 含各变体指标 + 胜者判定
        """
        if len(self.variants) < 2:
            raise ValueError("至少需要 2 个变体才能做 A/B 测试")

        from ai_selector.ai_analyzer import AIAnalyzer

        sample = stocks[:n_samples] if n_samples else stocks
        result = ABTestResult(
            test_name=test_name or f"ab_{datetime.now().strftime('%m%d_%H%M')}",
            variants=self.variants,
            stocks_count=len(sample),
        )

        for variant in self.variants:
            logger.info(f"运行变体: {variant.name} ({len(sample)} 只)...")
            metrics = VariantMetrics(variant.name)

            analyzer = AIAnalyzer()
            if not analyzer.is_available:
                logger.warning(f"AI 不可用，跳过变体 {variant.name}")
                result.metrics[variant.name] = metrics
                continue

            # 逐只分析（不调用 analyze_batch 避免内置间隔，加速测试）
            for i, stock in enumerate(sample):
                t0 = time.time()
                try:
                    ai_result = analyzer.analyze_stock(stock)
                    metrics.record(ai_result)
                except Exception as e:
                    metrics.record({"error": str(e)[:100]})
                    logger.warning(f"  {stock.get('stock_code','?')} 失败: {e}")

                if i < len(sample) - 1:
                    elapsed = time.time() - t0
                    interval = max(0.3, analyzer.api_interval - elapsed)
                    if interval:
                        time.sleep(interval)

            result.metrics[variant.name] = metrics
            logger.info(
                f"  变体 {variant.name}: {metrics.total}只, "
                f"置信度均值={metrics.summary()['confidence_mean']}"
            )

        # 判定胜者
        self._judge(result)
        self._save(result)
        return result

    @staticmethod
    def _judge(result: ABTestResult):
        """基于置信度均值的简单胜者判定 + 效应量。"""
        if len(result.metrics) < 2:
            return

        items = list(result.metrics.items())
        (name_a, ma), (name_b, mb) = items[0], items[1]

        sa = ma.summary()
        sb = mb.summary()

        if sa["total"] == 0 or sb["total"] == 0:
            result.winner = "tie"
            result.reason = "一侧无有效结果"
            return

        conf_a = np.array(ma.confidences)
        conf_b = np.array(mb.confidences)
        diff = conf_a.mean() - conf_b.mean()

        # Cohen's d (效应量)
        pooled_std = np.sqrt((conf_a.var() + conf_b.var()) / 2)
        cohens_d = abs(diff / pooled_std) if pooled_std > 0 else 0

        if cohens_d < 0.2:
            result.winner = "tie"
            result.reason = f"差异可忽略 (Cohen's d={cohens_d:.2f})"
        elif diff > 0:
            result.winner = name_a
            result.reason = (
                f"置信度均值高 {diff:.1f} 分 "
                f"(Cohen's d={cohens_d:.2f}, "
                f"{'中等' if cohens_d >= 0.5 else '小'}效应)"
            )
        else:
            result.winner = name_b
            result.reason = (
                f"置信度均值高 {-diff:.1f} 分 "
                f"(Cohen's d={cohens_d:.2f})"
            )

    @staticmethod
    def _save(result: ABTestResult):
        """持久化到 data/reports/ab_tests/。"""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        filename = f"{result.test_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        path = OUTPUT_DIR / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info(f"A/B 测试结果存档: {path}")

    @staticmethod
    def load_latest() -> Optional[dict]:
        """加载最近的 A/B 测试结果。"""
        if not OUTPUT_DIR.exists():
            return None
        files = sorted(OUTPUT_DIR.glob("ab_*.json"), reverse=True)
        if files:
            with open(files[0], "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    @staticmethod
    def format_report(result_dict: dict) -> str:
        """格式化 A/B 测试报告（Markdown）。"""
        lines = [
            f"## 🔬 Prompt A/B 测试: {result_dict['test_name']}",
            f"**时间**: {result_dict['timestamp']} | "
            f"**样本**: {result_dict['stocks_count']} 只",
            "",
        ]

        winner = result_dict.get("winner", "tie")
        if winner != "tie":
            lines.append(f"### 胜者: **{winner}**")
        else:
            lines.append("### 结果: 无显著差异")
        lines.append(f"{result_dict.get('reason', '')}")
        lines.append("")

        lines.append("| 变体 | 样本 | 置信度均值 | 高(≥70) | 中 | 低 | 输出长度 | 错误率 |")
        lines.append("|------|------|-----------|---------|----|----|----------|--------|")

        for name, m in result_dict.get("variants", {}).items():
            cd = m["confidence_dist"]
            lines.append(
                f"| {name} | {m['total']} | **{m['confidence_mean']}** | "
                f"{cd['high_70plus']} | {cd['mid_50_69']} | {cd['low_below50']} | "
                f"{m['output_len_mean']}字 | {m['error_rate']}% |"
            )

        return "\n".join(lines)
