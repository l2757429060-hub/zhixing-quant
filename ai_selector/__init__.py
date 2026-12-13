"""
AI 选股分析模块

在传统 B1 完美图形匹配的基础上，调用 DeepSeek V4 Pro 大模型
对入选股票进行"第二意见"分析，提供 AI 置信度评分、风险评估
和关键观察点。

使用方式:
    python ai_selector/run_ai_analysis.py --max-stocks 50
    python ai_selector/run_ai_analysis.py --max-stocks 50 --top-n 5
"""
