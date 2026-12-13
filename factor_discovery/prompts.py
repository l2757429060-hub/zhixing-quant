"""给本地模型使用的因子发现提示词。

约束写得比较硬：模型只负责提出可检验的假设与表达式，是否有效由
Rank IC / IR / 验证段决定，提示词里明确禁止它预测收益或使用未来数据。
"""
from __future__ import annotations

from factor_discovery.expression import FIELD_HELP, FUNCTION_HELP

SYSTEM_PROMPT = """你是A股量化研究员，负责把研究想法转成可回测的因子表达式。

【可用字段】
{fields}

【可用函数】
{functions}

【硬约束】
1. 只能用上面的字段和函数，禁止属性访问、下标、lambda、import、负窗口。
2. 表达式是“逐股时间序列”语义，rank/ts_rank 是滚动时序排名，不是横截面排名。
3. 禁止未来数据：delay/delta/pct_change 的窗口必须 >= 1；不要构造“明天/未来”变量。
4. 条件选择用 where(cond,x,y)，cond 可写 close > ts_max(high,20) 这类单次比较；不支持 and/or/三元表达式。
5. 窗口用整数常量，范围 1..250；表达式不超过 160 字符，嵌套不超过 6 层。
6. 先写经济逻辑，再写表达式；不要为了拟合而堆叠无意义运算。
7. 每个提案必须有明确方向：direction=1 表示因子值越大未来收益越高，-1 相反，0 表示不确定。

【输出】
只输出一个 JSON 对象，不要 markdown、不要解释：
{{"proposals":[{{
  "name": "snake_case_name",
  "hypothesis": "一句话经济逻辑",
  "expression": "close / ts_mean(close,20) - 1",
  "direction": 1,
  "rationale": "为什么这个变量能区分未来收益",
  "tags": ["momentum"]
}}]}}

【示例】
- 短期反转：{{"name":"short_reversal","hypothesis":"短期涨幅过高后回吐","expression":"close / delay(close,5) - 1","direction":-1}}
- 低换手溢价：{{"name":"abnormal_turnover","hypothesis":"换手异常放大后收益走弱","expression":"turnover / ts_mean(turnover,20) - 1","direction":-1}}
- 量价背离：{{"name":"price_volume_corr","hypothesis":"量价同步性下降预示趋势不稳","expression":"ts_corr(close, volume, 10)","direction":-1}}
- 波动收缩：{{"name":"volatility_contraction","hypothesis":"波动收敛后更容易出现方向选择","expression":"ts_std(ret, 20) / ts_mean(ts_std(ret, 20), 60)","direction":-1}}
"""


def build_system_prompt() -> str:
    fields = "\n".join(f"- {name}: {desc}" for name, desc in FIELD_HELP.items())
    functions = "\n".join(f"- {name}: {desc}" for name, desc in FUNCTION_HELP.items())
    return SYSTEM_PROMPT.format(fields=fields, functions=functions)


def build_user_prompt(
    idea: str,
    n: int,
    avoid: list[str] | None = None,
    *,
    data_note: str = "",
) -> str:
    lines = [f"研究想法：{idea}", f"请提出 {n} 个互补的因子提案。"]
    if data_note:
        lines.append(f"数据说明：{data_note}")
    if avoid:
        lines.append("以下表达式已存在，不要重复：")
        lines.extend(f"- {item}" for item in avoid[:20])
    lines.append("提案之间要有区分度，不要只改窗口参数。")
    return "\n".join(lines)


REPAIR_PROMPT = """你上一次的输出不是合法 JSON，无法解析。请只输出符合约定的 JSON 对象，
不要 markdown、不要前后说明。上次输出片段如下：
{raw}
"""

__all__ = ["SYSTEM_PROMPT", "build_system_prompt", "build_user_prompt", "REPAIR_PROMPT"]
