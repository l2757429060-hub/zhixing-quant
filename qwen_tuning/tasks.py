"""四个专用任务的提示词、输出 schema 与校验器。

任务共用一个小模型适配器，通过 system prompt 中的 ``[TASK:xxx]`` 区分。
校验只做结构与取值范围检查，不替代下游业务校验。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


COMMON_RULES = """你是“知行量化”A 股研究系统的专用助手。
只依据用户提供的材料和规则回答；材料不足时明确说不知道，不要编造行情、公告、财务数字或新闻。
只输出一个 JSON 对象，不要 Markdown、不要解释、不要代码围栏。"""


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    title: str
    system_prompt: str
    validator: Callable[[Any], list[str]]
    description: str


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_kb_qa(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["根节点必须是对象"]
    answer = obj.get("answer")
    sources = obj.get("sources")
    if not isinstance(answer, str) or not answer.strip():
        errors.append("answer 必须是非空字符串")
    if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
        errors.append("sources 必须是字符串数组")
    return errors


def validate_announcement(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["根节点必须是对象"]
    required = ("event_type", "direction", "strength", "confidence",
                "amount_yuan", "ratio_pct", "horizon_days", "summary")
    for key in required:
        if key not in obj:
            errors.append(f"缺少字段 {key}")
    if not isinstance(obj.get("event_type"), str) or not obj.get("event_type", "").strip():
        errors.append("event_type 必须是非空字符串")
    elif obj["event_type"] not in {
        "buyback", "shareholder_increase", "shareholder_decrease",
        "earnings_forecast", "major_contract", "dividend", "suspension", "other",
    }:
        errors.append("event_type 不在允许枚举内")
    if obj.get("direction") not in (-1, 0, 1):
        errors.append("direction 必须是 -1/0/1")
    for key in ("strength", "confidence"):
        if not _is_number(obj.get(key)) or not 0 <= float(obj[key]) <= 1:
            errors.append(f"{key} 必须是 0~1 的数字")
    for key in ("amount_yuan", "ratio_pct"):
        if obj.get(key) is not None and not _is_number(obj[key]):
            errors.append(f"{key} 必须是数字或 null")
    # horizon 规范 2026-12-07（q-457）：原来只许整数，与「没提到填 null」自相矛盾，
    # 老师只能按事件类型套默认档，实测 505 条里 93.3% 在原文找不到。现在允许 null，
    # 但「套档推断」必须自己标 horizon_derived=true，不许把默认数冒充抽取结果。
    horizon = obj.get("horizon_days")
    derived = obj.get("horizon_derived", False)
    if horizon is not None and (
        isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 120
    ):
        errors.append("horizon_days 必须是 1~120 的整数或 null")
    if not isinstance(derived, bool):
        errors.append("horizon_derived 必须是布尔值")
    elif derived and horizon is None:
        errors.append("horizon_days 为 null 时 horizon_derived 不能为 true")
    summary = obj.get("summary")
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 60:
        errors.append("summary 必须是 1~60 字字符串")
    return errors


def validate_ai_review(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["根节点必须是对象"]
    confidence = obj.get("confidence")
    if not isinstance(confidence, int) or isinstance(confidence, bool) or not 0 <= confidence <= 100:
        errors.append("confidence 必须是 0~100 的整数")
    for key in ("veto", "boost"):
        if not isinstance(obj.get(key), bool):
            errors.append(f"{key} 必须是布尔值")
    reason = obj.get("reason")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 60:
        errors.append("reason 必须是 1~60 字字符串")
    if obj.get("veto") is True and obj.get("boost") is True:
        errors.append("veto 与 boost 不能同时为 true")
    return errors


def validate_factor_expr(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["根节点必须是对象"]
    for key in ("name", "hypothesis", "expression", "rationale"):
        value = obj.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{key} 必须是非空字符串")
    if obj.get("direction") not in (-1, 1):
        errors.append("direction 必须是 -1 或 1")
    expression = obj.get("expression")
    if isinstance(expression, str) and expression.strip():
        try:
            from factor_discovery.expression import FactorExpression
            FactorExpression(expression)
        except Exception as exc:  # noqa: BLE001 - 统一转成数据集校验错误
            errors.append(f"expression 未通过白名单校验: {exc}")
    return errors


_TASKS = {
    "kb_qa": TaskSpec(
        task_id="kb_qa",
        title="资料库问答",
        description="依据检索片段回答，附来源；资料没有就直说。",
        system_prompt=COMMON_RULES + """

[TASK:kb_qa]
输出格式：
{"answer": "100~300字中文回答", "sources": ["资料片段开头『来源：』后面的 文件名#章节名"]}
规则：
1. 只使用用户给出的“资料片段”，不要补充片段外的知识。
2. sources 必须**逐字抄写**片段开头『资料片段（来源：…）』里的 `文件名#章节名`；不要自己起名，
   不要写“资料片段”“资料说明”这类泛指，也不要把片段里没出现过的文件名当来源。
3. 片段没写到的问题，回答“资料中没有直接说明”，sources 给空数组；不要为了凑字数扩写套话。
4. 不要给出投资建议或涨跌预测。
5. answer 是单个 JSON 字符串：不要再套 Markdown 代码围栏，字符串内部不能出现真实换行，需要分行就用中文句号连接。""",
        validator=validate_kb_qa,
    ),
    "announcement_extract": TaskSpec(
        task_id="announcement_extract",
        title="公告事件抽取",
        description="把回购、减持、业绩、分红等公告抽成固定事件字段。",
        system_prompt=COMMON_RULES + """

[TASK:announcement_extract]
输出格式：
{"event_type": "buyback|shareholder_increase|shareholder_decrease|earnings_forecast|major_contract|dividend|suspension|other",
 "direction": -1|0|1, "strength": 0~1, "confidence": 0~1,
 "amount_yuan": 数字或null, "ratio_pct": 数字或null,
 "horizon_days": 1~120 的整数或null, "horizon_derived": true|false,
 "summary": "30字以内中文"}
规则：
1. direction=1 偏多，-1 偏空，0 中性或无法判断。
2. strength 表示事件力度，confidence 表示抽取把握；不确定就给低 confidence。
3. 金额统一换算成元；比例统一用百分数数值，例如 2% 写 2.0。
4. 公告没有提到的字段填 null，不要猜测。
5. horizon_days 只写公告原文能查到的期限：“6个月内”“未来30个交易日”按原文数字折成天并落在 1~120，
   此时 horizon_derived=false；原文没写期限就填 null、horizon_derived=false，不要按事件类型套默认数。
6. 确实要按事件类型估档（回购/分红 30~60，减持/业绩 20~30，重大合同 60~90，停牌 5~10）才能填整数，
   并把 horizon_derived 置 true：这个数标的是推断，不是从公告里抽出来的事实。
7. 不许写 0、字符串或超过 120；horizon_days=null 时 horizon_derived 必须为 false。""",
        validator=validate_announcement,
    ),
    "ai_review": TaskSpec(
        task_id="ai_review",
        title="信号复核",
        description="只根据候选数据复核信号质量，不预测涨跌。",
        system_prompt=COMMON_RULES + """

[TASK:ai_review]
输出格式：
{"confidence": 0~100 的整数, "veto": true|false, "boost": true|false, "reason": "30字以内中文"}
规则：
1. 明显追高、无量、逻辑不成立、风险收益差 → veto=true。
2. 结构清晰、有承接、信号共振 → boost=true。
3. 拿不准时 confidence=50，veto=false，boost=false。
4. 不预测涨跌，不编造消息，不给出买卖指令。""",
        validator=validate_ai_review,
    ),
    "factor_expr": TaskSpec(
        task_id="factor_expr",
        title="因子表达式",
        description="把研究想法转成白名单表达式，并说明经济含义。",
        system_prompt=COMMON_RULES + """

[TASK:factor_expr]
输出格式：
{"name": "英文短名", "hypothesis": "一句话假设",
 "expression": "白名单表达式", "direction": -1|1,
 "rationale": "50~150字经济含义与边界"}
规则：
1. 只能使用字段：open/high/low/close/volume/amount/turnover/market_cap/vwap/ret/amplitude。
2. 只能使用函数：abs/log/sign/sqrt/rank/ts_rank/delay/delta/pct_change/ts_mean/ts_sum/ts_std/ts_min/ts_max/zscore/ts_corr/max/min/where/greater/less。
3. 窗口参数必须是 1~250 的整数；不允许未来函数、属性访问、赋值、循环或任意代码。
4. 参数个数必须正确：zscore(x,n)、ts_corr(x,y,n)、ts_mean(x,n)、ts_std(x,n)、ts_max(x,n)、ts_min(x,n)、delay(x,n)、delta(x,n)、pct_change(x,n)、rank(x,n) 或 rank(x)。
5. 表达式是逐股时间序列语义；rank/ts_rank 是滚动时序排名，不是横截面排名。
6. 只输出一个 JSON 对象，不要数组，不要解释文字。
易错点（必须避免）：
- amplitude 是字段（当日振幅，等于 (high-low)/close），不是函数；要写成 ts_mean(amplitude,5) 或 ts_std(amplitude,5)，不能写 amplitude(close,5)。
- direction 只能是 1 或 -1，不能写 0；看多填 1，看空填 -1。
- 常数绝对值不能超过 1000；除零保护用 +0.01 这种小数，不要写 1000000。
- turnover 本身是百分数（5 表示 5%），直接用或做比值即可，不要再除大数把它压成常数。
- 表达式求值后必须随个股/日期变化，不能是一条常量。
示例（仅示意语法）：{"name":"rev20","hypothesis":"20日超跌反转","expression":"-pct_change(close,20)","direction":1,"rationale":"过去20日跌幅越大，未来反弹概率越高"}""",
        validator=validate_factor_expr,
    ),
}


def validate_output(task_id: str, obj: Any) -> list[str]:
    """返回错误列表；空列表表示通过。未知任务抛 KeyError。"""
    if task_id not in _TASKS:
        raise KeyError(f"未知任务: {task_id}")
    return _TASKS[task_id].validator(obj)


def _escape_ctrl_in_strings(text: str) -> str:
    """把 JSON 字符串字面量里的裸换行/制表符转义。

    小模型写长答案时经常在字符串里直接换行（尤其是贴代码段），
    这类输出 JSON.parse 一定失败，但只坏在转义上，修一下就能救回来。
    """
    out: list[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_str = True
    return "".join(out)


def parse_json_object(text: str) -> Any:
    """从模型输出中提取 JSON；兼容围栏、前后说明和字符串内裸换行。"""
    clean = (text or "").strip()
    if not clean:
        raise ValueError("输出为空")
    candidates = [clean]
    if "```" in clean:
        parts = clean.split("```")
        for part in parts:
            body = part.strip()
            if body.startswith("json"):
                body = body[4:].strip()
            if body.startswith("{"):
                candidates.insert(0, body)
    for candidate in candidates:
        for attempt in (candidate, _escape_ctrl_in_strings(candidate)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                start = attempt.find("{")
                if start >= 0:
                    try:
                        obj, _ = json.JSONDecoder().raw_decode(attempt[start:])
                        return obj
                    except json.JSONDecodeError:
                        pass
    raise ValueError(f"不是合法 JSON：{clean[:200]}")


TASK_IDS = tuple(_TASKS)
TASKS = _TASKS

__all__ = [
    "TASK_IDS",
    "TASKS",
    "TaskSpec",
    "parse_json_object",
    "validate_output",
    "validate_ai_review",
    "validate_announcement",
    "validate_factor_expr",
    "validate_kb_qa",
]
