"""本地大模型因子发现模块。

独立于选股流水线：输入研究想法 → 本地 LLM 产出候选表达式 → 白名单解析
→ 三段 Rank IC 评估 → JSONL 登记。是否进策略由人工复核，不自动接入。

快速使用::

    from factor_discovery import FactorGenerator, evaluate_proposals

    gen = FactorGenerator()
    result = gen.propose("短期涨幅过大后的反转", n=5)
    report = evaluate_proposals(result.proposals, n_stocks=120)
"""
from factor_discovery.evaluator import evaluate_proposals, load_universe
from factor_discovery.expression import ExpressionError, FactorExpression
from factor_discovery.generator import FactorGenerator
from factor_discovery.schema import FactorProposal, GenerationResult
from factor_discovery.store import FactorRegistry
from factor_discovery.text_factors import (
    AnnouncementExtractor,
    PanelFactor,
    build_text_panel,
    evaluate_text_panel,
    run_text_backtest,
)

__all__ = [
    "AnnouncementExtractor",
    "ExpressionError",
    "FactorExpression",
    "FactorGenerator",
    "FactorProposal",
    "FactorRegistry",
    "GenerationResult",
    "PanelFactor",
    "build_text_panel",
    "evaluate_proposals",
    "evaluate_text_panel",
    "load_universe",
    "run_text_backtest",
]
