"""真实 DeepSeek AI 审核 — 验证解析器和返回格式"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')

from ai_selector.deepseek_client import get_client
from ai_selector.ai_prompt_builder import SYSTEM_PROMPT

# 构建一个典型候选
candidate = {
    "code": "688799", "name": "华纳药厂", "strategy": "BowlReboundStrategy",
    "category": "bowl_center", "close": 45.2, "J": 12.5,
    "reasons": ["回落碗中", "前期缩量", "J值低位", "K金叉确认", "趋势上行"],
}

# 模拟 AIReviewStage._build_review_prompt 的输出
prompt = f"""审核股票: {candidate['code']} {candidate['name']}
策略来源: {candidate['strategy']}
信号类型: {candidate['category']}
价格: {candidate['close']}
J值: {candidate['J']}
策略理由: {', '.join(candidate.get('reasons', []))}
总市值: 62亿
信号评分: composite=68.5

请评估该信号质量，输出 JSON:
{{"confidence": 0-100, "veto": false, "boost": false, "reason": "一句话"}}"""

print("=" * 60)
print("发送 AI 审核请求...")
print("=" * 60)

client = get_client()
response = client.chat(SYSTEM_PROMPT, prompt, temperature=0.3, max_tokens=400)

print(f"\n原始返回:\n{response}\n")

# 用 pipeline 的解析器
from pipeline.stages import AIReviewStage
parsed = AIReviewStage._parse_review_response(response)
print(f"解析结果: {parsed}")

# 再测一个负面案例
print("\n" + "=" * 60)
print("测试2: 负面案例（高J值追高）")
print("=" * 60)

bad_candidate = {
    "code": "600519", "name": "贵州茅台", "strategy": "BowlReboundStrategy",
    "category": "near_short_trend", "close": 1820.0, "J": 95.3,
    "reasons": ["靠近短期趋势线", "趋势偏弱"],
}

prompt2 = f"""审核股票: {bad_candidate['code']} {bad_candidate['name']}
策略来源: {bad_candidate['strategy']}
信号类型: {bad_candidate['category']}
价格: {bad_candidate['close']}
J值: {bad_candidate['J']}
策略理由: {', '.join(bad_candidate.get('reasons', []))}
总市值: 22500亿

请评估该信号质量，输出 JSON:
{{"confidence": 0-100, "veto": false, "boost": false, "reason": "一句话"}}"""

response2 = client.chat(SYSTEM_PROMPT, prompt2, temperature=0.3, max_tokens=400)
print(f"原始返回:\n{response2}\n")
parsed2 = AIReviewStage._parse_review_response(response2)
print(f"解析结果: {parsed2}")

# 测第三个 — 中等案例
print("\n" + "=" * 60)
print("测试3: 中等案例")
print("=" * 60)

mid_candidate = {
    "code": "000547", "name": "航天发展", "strategy": "BowlReboundStrategy",
    "category": "bowl_center", "close": 18.6, "J": 25.1,
    "reasons": ["回落碗中", "量能平稳", "J值低位", "趋势上行"],
}

prompt3 = f"""审核股票: {mid_candidate['code']} {mid_candidate['name']}
策略来源: {mid_candidate['strategy']}
信号类型: {mid_candidate['category']}
价格: {mid_candidate['close']}
J值: {mid_candidate['J']}
策略理由: {', '.join(mid_candidate.get('reasons', []))}
总市值: 185亿

请评估该信号质量，输出 JSON:
{{"confidence": 0-100, "veto": false, "boost": false, "reason": "一句话"}}"""

response3 = client.chat(SYSTEM_PROMPT, prompt3, temperature=0.3, max_tokens=400)
print(f"原始返回:\n{response3}\n")
parsed3 = AIReviewStage._parse_review_response(response3)
print(f"解析结果: {parsed3}")
