"""量化系统共享核心：意图路由、选股执行、状态摘要、统一消息账本。

网页网关（gateway.py）和微信机器人（cmd_bot.py）都只调这里，
保证两个入口的判断、执行、文案完全一致。
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
# 无论用 `python webui\gateway.py` 还是 `python -m webui.gateway` 启动，
# 都把项目根放进 sys.path，保证 utils.* / knowledge_base 可导入。
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_PY = PROJECT / ".venv" / "Scripts" / "python.exe"
API_KEY_FILE = PROJECT / "ai_selector" / "api_key.txt"
REPORT_DIR = PROJECT / "data" / "reports" / "selections"
HISTORY_FILE = PROJECT / "data" / "webui" / "history.jsonl"

DEEPSEEK_CHAT = "https://api.deepseek.com/v1/chat/completions"
ROUTER_MODEL = os.environ.get("WEB_ROUTER_MODEL", "deepseek-flash")

PIPELINE_LOCK = threading.Lock()

HELP_TEXT = (
    "可用指令：\n"
    "选股 / 今天有什么票 —— 跑一次全市场选股（约 4-5 分钟），结果直接回给你\n"
    "状态 —— 最近一次选股摘要\n"
    "训练 / 训练到哪了 —— Qwen 分时自训练的最新轮次、通过率、产出因子\n"
    "资料库问题 —— 如「缩量回踩是什么」「威科夫 spring 怎么理解」，用本地资料库回答\n"
    "其他内容不触发动作"
)

# 训练状态问句：要在 status 之前判断，"训练状态"这类说法里也带“状态”
TRAIN_MARKERS = (
    "训练", "自训练", "训练进度", "训练到哪", "训练状态", "训到", "第几轮",
    "教师", "学生模型", "qwen训练", "qwen 训练", "微调进度", "train_status",
)

# 资料库问句：只在这些“知识型”标记出现时接管；明确选股/状态指令不抢
KNOWLEDGE_MARKERS = (
    "资料库", "知识库", "书里", "战法", "威科夫", "筹码分布", "反心理",
    "缩量回踩", "白线", "0AMV", "碗口", "量价关系", "B1", "spring",
)
SELECTION_MARKERS = ("选股", "跑一轮", "跑一下", "筛一下", "有什么票", "来一轮", "来一波")


def is_knowledge_query(text: str) -> bool:
    norm = (text or "").replace(" ", "").lower()
    if not norm:
        return False
    if any(marker in norm for marker in SELECTION_MARKERS):
        return False
    if norm in {"状态", "结果", "上次结果", "跑完了吗"}:
        return False
    return any(marker.lower() in norm for marker in KNOWLEDGE_MARKERS)


def answer_knowledge(text: str) -> str:
    """资料库问答；本地模型/索引异常时返回可读提示，不把堆栈甩给用户。"""
    try:
        from knowledge_base import answer_question

        result = answer_question(text)
    except Exception as exc:
        return f"资料库暂时查不了（{type(exc).__name__}）。先确认本地模型已启动（8081 端口），再试一次。"
    reply = (result.answer or "").strip()
    if result.sources and "来源" not in reply:
        reply += "\n来源：" + "；".join(result.sources[:3])
    return reply or "资料库里没有找到相关内容。"

def is_train_query(text: str) -> bool:
    norm = (text or "").replace(" ", "").lower()
    if not norm:
        return False
    # 健身/体能这类“训练”不是模型训练，别抢走闲聊
    if any(word in norm for word in ("健身", "锻炼", "体能", "跑步", "肌肉", "力量训练")):
        return False
    return any(marker.replace(" ", "").lower() in norm for marker in TRAIN_MARKERS)


# ── 训练控制指令（暂停 / 继续 / 改参数）──────────────────────────
# 注意：这一组必须在 is_train_query 之前判断，否则“暂停训练”会被当成进度查询吞掉。

TRAIN_COMMAND_MARKERS = (
    "暂停训练", "训练先停", "别练了", "先别练", "继续训练", "恢复训练", "接着练",
    "训练学习率", "学习率", "lr", "训练轮数", "轮数", "epochs", "grad_accum",
    "梯度累积", "samples", "每轮采样", "采样条数", "min_gain", "最小增益", "训练参数",
)

_PAUSE_WORDS = ("暂停训练", "训练暂停", "训练先停", "先停训练", "别练了", "先别练", "停下训练")
_RESUME_WORDS = ("继续训练", "训练继续", "恢复训练", "接着训练", "训练接着跑", "恢复学习")

_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_CN_DIGIT = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}

_FIELD_KEYWORDS = (
    ("lr", ("学习率", "lr", "learningrate")),
    ("epochs", ("训练轮数", "轮数", "epochs")),
    ("grad_accum", ("grad_accum", "梯度累积", "累积步数")),
    ("samples", ("samples", "每轮采样", "采样条数", "采样数")),
    ("min_gain", ("min_gain", "最小增益", "晋升增益")),
)


def _cn_fraction(text: str) -> float | None:
    """万分之五 / 万分之3 这类中文比例；覆盖不了就返回 None。"""
    m = re.search(r"万分之([零一二三四五六七八九两\d])", text)
    if not m:
        return None
    tok = m.group(1)
    if tok.isdigit():
        return int(tok) / 10000
    digit = _CN_DIGIT.get(tok)
    return None if digit is None else digit / 10000


def _extract_number(norm: str, keyword: str) -> float | None:
    idx = norm.find(keyword)
    if idx < 0:
        return None
    tail = norm[idx + len(keyword):]
    m = _NUM_RE.search(tail)
    if m:
        return float(m.group(0))
    return _cn_fraction(norm)


def parse_train_command(text: str) -> dict | None:
    """解析训练控制指令为 ``{updates, reason}``；解析不出来返回 None。

    updates 可带 ``{"action": "pause"|"resume"}``，或 epochs/lr/grad_accum/
    min_gain/samples。字段范围校验留给 train_control.apply，这里只做提取。
    """
    norm = re.sub(r"\s+", "", (text or "").lower())
    if not norm:
        return None

    if any(w in norm for w in _PAUSE_WORDS):
        return {"updates": {"action": "pause"}, "reason": text}
    if any(w in norm for w in _RESUME_WORDS):
        return {"updates": {"action": "resume"}, "reason": text}

    updates: dict[str, object] = {}
    for field, keywords in _FIELD_KEYWORDS:
        for kw in keywords:
            if kw in norm:
                value = _extract_number(norm, kw)
                if value is not None:
                    updates[field] = value
                break
    if not updates:
        return None
    return {"updates": updates, "reason": text}


def is_train_command(text: str) -> bool:
    """是不是训练控制指令（暂停/继续/改参数）；判断必须先于 is_train_query。"""
    if parse_train_command(text) is not None:
        return True
    norm = re.sub(r"\s+", "", (text or "").lower())
    return any(marker in norm for marker in TRAIN_COMMAND_MARKERS)


ROUTER_SYSTEM = """你是 A 股量化选股系统的指令路由器。用户只发很短的话，你判断他想让系统做什么。

可选 action（只能选一个）：
- run_selection：要跑一次全市场选股（如"选股""跑一下""来一轮""今天有什么票""帮我筛一下"）
- status：想看最近一次选股结果或状态（如"上次结果""跑完了吗""状态"）
- train_status：想看 Qwen 自训练跑到哪了、训练成果、产出了哪些因子（如"训练到哪了""训练进度""第几轮了""训练出什么因子"）
- train_pause：让训练先停下（如"暂停训练""别练了""训练先停"）
- train_resume：恢复训练（如"继续训练""恢复训练"）
- train_config：修改训练参数（如"学习率改成5e-5""epochs 设成 3""grad_accum 改 8""samples 改 20""min_gain 改 0.05"）
- train_control：上面暂停/继续/改参数这类训练控制动作的统称
- knowledge：问资料库里的战法/概念/术语（如"缩量回踩是什么""威科夫 spring 怎么理解"）
- help：问系统能干什么、怎么用
- ignore：闲聊、问行情分析、与选股无关

只输出一行 JSON，不要解释、不要代码块：
{"action":"run_selection"}
"""


# ── 凭据与路由 ──────────────────────────────────────

def load_api_key() -> str:
    if API_KEY_FILE.exists():
        for line in API_KEY_FILE.read_text("utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                return line
    return os.environ.get("DEEPSEEK_API_KEY", "")


def _fallback_route(text: str) -> dict:
    norm = text.replace(" ", "").lower()
    if is_train_command(text):
        return {"action": "train_control"}
    if is_train_query(text):
        return {"action": "train_status"}
    if any(k in norm for k in ("选股", "跑", "筛", "有什么票", "来一轮")):
        return {"action": "run_selection"}
    if "状态" in norm or "结果" in norm:
        return {"action": "status"}
    if is_knowledge_query(text):
        return {"action": "knowledge"}
    if norm in {"帮助", "help", "菜单", "?", "？"}:
        return {"action": "help"}
    return {"action": "ignore"}


def ai_route(text: str, last_run: str = "") -> dict:
    key = load_api_key()
    if not key:
        action = _fallback_route(text)
        logger.event("webui.route", source="fallback", reason="no_api_key",
                     action=action.get("action"), text=text[:80])
        return action

    for budget in (600, 1200):
        payload = {
            "model": ROUTER_MODEL,
            "messages": [
                {"role": "system", "content": ROUTER_SYSTEM},
                {"role": "user", "content": f"最近一次选股时间: {last_run or '无'}\n用户消息: {text}"},
            ],
            "temperature": 0,
            "max_tokens": budget,
            "stream": False,
        }
        req = urllib.request.Request(
            DEEPSEEK_CHAT,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = (body["choices"][0]["message"].get("content") or "").strip()
            if not content:
                continue
            m = re.search(r"\{.*\}", content, re.S)
            if not m:
                continue
            action = str(json.loads(m.group(0)).get("action", "")).strip()
            if action in {"run_selection", "status", "train_status", "train_control",
                          "train_pause", "train_resume", "train_config",
                          "knowledge", "help", "ignore"}:
                logger.event("webui.route", source="model", action=action,
                             budget=budget, model=ROUTER_MODEL, text=text[:80])
                return {"action": action}
        except Exception as exc:
            logger.event("webui.route_error", level=logging.DEBUG, budget=budget,
                         error=f"{type(exc).__name__}: {exc}")
            continue
    action = _fallback_route(text)
    logger.event("webui.route", source="fallback", reason="model_unavailable",
                 action=action.get("action"), text=text[:80])
    return action


# ── 对话大脑（微信侧）────────────────────────────────

CHAT_HISTORY_FILE = PROJECT / "data" / "webui" / "chat_history.json"

ROUTE_PERSONA = (
    "你在判断用户想让 A 股量化系统做什么，只选一个动作，不要写回答正文。\n"
    "1. 明确要选股/要票/跑一轮/筛一下 → 调用 run_selection。\n"
    "2. 问上次结果/跑完了吗/最近选的什么 → 调用 get_status。\n"
    "3. 暂停/继续训练或改训练参数 → 调用 set_train_control；查看训练控制参数 → get_train_control。\n"
    "4. 其他一律不调用工具，直接结束。"
)

CHAT_PERSONA = (
    "你是「小量」，A股量化选股系统的微信助手，也能正常聊天。\n"
    "你手上的真实能力：联网搜索、打开网页读内容、跑一轮全市场A股选股（约 4-5 分钟）、查最近一次选股结果。\n"
    "回答要求：中文纯文本、口语化、说人话，200 字以内，不要 Markdown 表格和标题，也不要用 ** 加粗。\n"
    "涉及行情、新闻、政策、公司消息时先联网搜索或读链接，按搜到的内容回答，并带上数据日期。"
    "搜到了多少说多少；没搜到、结果太旧或没触发搜索，就直说这次没查到，不要编造点位、价格、涨跌幅。"
    "引用具体数字时必须说明是哪天的数据；如果搜到的报道没有明确日期，就不要给具体点位，只说消息面。\n"
    "今天是 {today}。"
)

STALE_CLAIM = re.compile(r"(没有搜索|没接搜索|没搜索|只有两个工具|就两个工具|没行情接口|查不了新闻)")

TOOLS = [
    {"type": "function", "function": {
        "name": "run_selection",
        "description": "跑一次全市场A股选股，约4-5分钟，结果推送到微信",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "get_status",
        "description": "查询最近一次选股的时间、候选数量和每个策略的只数",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "get_train_status",
        "description": "查询 Qwen 分时自训练的最新进展：轮次、通过率、耗时、每轮产出的因子和评测结果",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "set_train_control",
        "description": "暂停/继续训练，或修改训练控制参数（学习率 lr、训练轮数 epochs、梯度累积 grad_accum、每轮采样 samples、最小增益 min_gain）",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["pause", "resume"]},
            "key": {"type": "string", "enum": ["lr", "epochs", "grad_accum", "samples", "min_gain"]},
            "value": {"type": "number"},
        }},
    }},
    {"type": "function", "function": {
        "name": "get_train_control",
        "description": "查看当前训练控制参数（是否暂停、lr、轮数、累积、采样、增益门槛）和最近的控制决策",
        "parameters": {"type": "object", "properties": {}},
    }},
]

WEB_TOOLS = [
    {"type": "deepseek_web_search"},
    {"type": "deepseek_read_url"},
]


def _load_chat_history() -> dict:
    if CHAT_HISTORY_FILE.exists():
        try:
            return json.loads(CHAT_HISTORY_FILE.read_text("utf-8"))
        except Exception:
            pass
    return {}


def _save_chat_history(data: dict) -> None:
    try:
        CHAT_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        CHAT_HISTORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
    except Exception:
        pass


def _post_chat(key: str, body: dict, timeout: int = 90) -> dict:
    req = urllib.request.Request(
        DEEPSEEK_CHAT,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _route(key: str, text: str, hist: list) -> tuple[str, str]:
    """第一步：只判断动作，不负责回答。"""
    body = {
        "model": ROUTER_MODEL,
        "messages": [{"role": "system", "content": ROUTE_PERSONA},
                     *hist, {"role": "user", "content": text}],
        "tools": TOOLS,
        "tool_choice": "auto",
        "max_tokens": 300,
        "temperature": 0.2,
    }
    data = _post_chat(key, body, timeout=40)
    msg = data["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    if calls:
        return calls[0].get("function", {}).get("name", ""), ""
    return "chat", (msg.get("content") or "").strip()


def _answer(key: str, text: str, hist: list) -> tuple[str, list[str]]:
    """第二步：带联网工具真正回答（搜索/读链接/安全审核都由服务端做）。

    返回 (回复正文, 来源标题列表)。来源只在服务端真的搜过时才有。
    """
    body = {
        "model": ROUTER_MODEL,
        "messages": [{"role": "system",
                      "content": CHAT_PERSONA.format(today=datetime.now().strftime("%Y-%m-%d"))},
                     *hist, {"role": "user", "content": text}],
        "tools": WEB_TOOLS,
        "safety_check": {"level": "high"},
        "max_tokens": 800,
    }
    data = _post_chat(key, body)
    choice = data["choices"][0]
    if choice.get("finish_reason") == "content_filter":
        return "这个话题我这边不方便接，换一个问吧。", []
    reply = (choice.get("message", {}).get("content") or "").strip()
    reply = re.sub(r"\*\*(.+?)\*\*", r"\1", reply)
    tool_search = (data.get("usage", {}).get("server_tool_use") or {}).get("tool_search") or 0

    sources: list[str] = []
    for ann in choice.get("message", {}).get("annotations") or []:
        title = ((ann or {}).get("url_citation") or {}).get("title") or ""
        title = title.strip()
        if title and title not in sources:
            sources.append(title)

    if tool_search and used_index_words(reply):
        reply += "\n\n（数据来自联网搜索，可能不是实时行情，具体以行情软件为准）"
    if len(reply) > 600:
        reply = reply[:600].rstrip() + "…"
    logger.event("webui.answer", finish_reason=choice.get("finish_reason"),
                 tool_search=tool_search, sources=len(sources),
                 reply_chars=len(reply), model=ROUTER_MODEL)
    return reply, sources[:3]


def used_index_words(text: str) -> bool:
    return bool(re.search(r"(沪指|指数|大盘|点位|涨|跌)", text) and re.search(r"\d", text))


def _clean_history(hist: list) -> list:
    """丢掉旧版本留下的“我没有搜索能力”这类错误自我描述，避免越聊越错。"""
    keep = []
    for m in hist:
        if m.get("role") == "assistant" and STALE_CLAIM.search(m.get("content") or ""):
            continue
        keep.append(m)
    return keep[-8:]


def converse(text: str, source: str = "wechat") -> dict:
    """让模型自己判断：聊天 / 选股 / 查状态 / 资料库问答。返回 {action, reply}。"""
    started = time.perf_counter()
    try:
        result = _converse(text, source)
    except Exception as exc:
        logger.event("webui.converse", level=logging.ERROR, source=source,
                     error=f"{type(exc).__name__}: {exc}", exc_info=True)
        raise
    logger.event("webui.converse", source=source, action=result.get("action"),
                 reply_chars=len(result.get("reply") or ""),
                 duration_ms=round((time.perf_counter() - started) * 1000, 1),
                 text=text[:80])
    return result


def _converse(text: str, source: str = "wechat") -> dict:
    # 控制指令优先于进度查询：先接住“暂停训练 / 改 lr”这类写操作
    if is_train_command(text):
        return build_train_control(text, source)

    if is_train_query(text):
        return {"action": "train_status", "reply": build_train_status()}

    if is_knowledge_query(text):
        reply = answer_knowledge(text)
        all_hist = _load_chat_history()
        hist = _clean_history(all_hist.get(source, []))
        hist = (hist + [{"role": "user", "content": text},
                        {"role": "assistant", "content": reply}])[-10:]
        all_hist[source] = hist
        _save_chat_history(all_hist)
        return {"action": "knowledge", "reply": reply}

    key = load_api_key()
    if not key:
        action = _fallback_route(text)["action"]
        if action == "train_control":
            return build_train_control(text, source)
        canned = {"run_selection": "收到，开始跑。", "status": build_status(),
                  "train_status": build_train_status(),
                  "help": HELP_TEXT, "ignore": "暂时没法回答。"}
        return {"action": action, "reply": canned.get(action, "暂时没法回答。")}

    all_hist = _load_chat_history()
    hist = _clean_history(all_hist.get(source, []))

    try:
        name, _ = _route(key, text, hist)
    except Exception as exc:
        return {"action": "chat", "reply": f"大脑暂时连不上（{type(exc).__name__}），稍后再发一次。"}

    if name == "run_selection":
        action, reply = "run_selection", "收到，开始跑全市场选股（约 4-5 分钟）。跑完结果直接回你。"
    elif name == "get_status":
        action, reply = "status", build_status()
    elif name == "get_train_status":
        action, reply = "train_status", build_train_status()
    elif name == "set_train_control":
        ctrl = build_train_control(text, source)
        action, reply = "train_control", ctrl["reply"]
    elif name == "get_train_control":
        action, reply = "train_control", build_train_control_status()
    else:
        action = "chat"
        try:
            reply, sources = _answer(key, text, hist)
        except Exception:
            reply, sources = "刚卡了一下，再发一次我试试。", []
        if not reply:
            reply, sources = "刚卡了一下，再发一次我试试。", []
        if sources:
            reply += "\n来源：" + "；".join(sources)
        elif STALE_CLAIM.search(reply):
            # 旧话术残留：按用户问的是“能力”还是“具体消息”分别回，别硬编结果
            if re.search(r"(搜索|联网|接口|能查|查得到|能搜)", text):
                reply = "有，联网搜索和读链接都接着。你把要查的关键词、股票名或新闻链接发我，我直接查。"
            else:
                reply = "这次没查成（联网搜索没返回结果）。你把关键词、股票名或新闻链接发我，我再试一次。"

    hist = (hist + [{"role": "user", "content": text},
                    {"role": "assistant", "content": reply or "(执行中)"}])[-10:]
    all_hist[source] = hist
    _save_chat_history(all_hist)
    return {"action": action, "reply": reply}


# ── 报告摘要 ────────────────────────────────────────

def latest_report() -> Path | None:
    reports = sorted(REPORT_DIR.glob("*/report.md"))
    return reports[-1] if reports else None


def build_status() -> str:
    latest = latest_report()
    if not latest:
        return "还没跑过选股，发「选股」跑一轮。"
    text = latest.read_text("utf-8")
    lines = [f"最近一次选股：{latest.parent.name[:15].replace('_', ' ')}"]
    cand = next((ln.strip() for ln in text.splitlines() if ln.startswith("候选股票")), "")
    if cand:
        lines.append(cand)
    for m in re.finditer(r"^## (\w+): (\d+) 只", text, re.M):
        lines.append(f"· {m.group(1).replace('Strategy', '')}：{m.group(2)} 只")
    amv = next((ln.strip() for ln in text.splitlines() if ln.startswith("原版0AMV")), "")
    if amv:
        lines.append(amv)
    return "\n".join(lines)


def build_train_status() -> str:
    """训练进展：给微信/网页 chatbot 的短文本，走 qwen_tuning.train_report。"""
    try:
        from qwen_tuning.train_report import build_train_text

        text = build_train_text(rounds_back=3, factors_back=4)
    except Exception as exc:  # noqa: BLE001
        logger.event("webui.train_status_error", level=logging.WARNING,
                     error=f"{type(exc).__name__}: {exc}")
        return f"训练看板暂时读不到（{type(exc).__name__}）。确认项目在 {PROJECT.name} 下、自训练跑过一轮再试。"
    return text.strip()


def _latest_round_no() -> int | None:
    """当前 run 已跑到第几轮（读 rounds.jsonl 行数）；读不到返回 None。"""
    try:
        from qwen_tuning import train_control

        run_dir = train_control.resolve_run_dir(None)
        rounds_file = run_dir / "rounds.jsonl"
        if rounds_file.exists():
            with rounds_file.open("r", encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())
    except Exception:  # noqa: BLE001
        return None
    return None


def _control_receipt(updates: dict, changed: dict, control: dict) -> str:
    """按动作类型拼口语化回执；范围/合法性错误已在 apply 阶段抛出。"""
    if updates.get("action") == "pause":
        round_no = control.get("round") or _latest_round_no()
        round_txt = f"，当前跑到第 {round_no} 轮" if round_no else ""
        return f"已暂停训练{round_txt}，改完下一轮生效。"
    if updates.get("action") == "resume":
        return "已继续。"
    if changed:
        parts = [f"{k} {v['from']} → {v['to']}" for k, v in changed.items()]
        return "已更新：" + "；".join(parts) + "。下一轮生效，当前轮照旧跑完。"
    return "控制参数没变化，保持原样。"


def build_train_control(text: str, source: str = "wechat") -> dict:
    """写训练控制：调 train_control.apply，回执口语化并附当前控制摘要。"""
    parsed = parse_train_command(text)
    by = f"wechat:{source}" if source else "wechat:unknown"
    if not parsed:
        return {"action": "train_control",
                "reply": "没听懂这条训练指令，换个说法试试，比如「暂停训练」「学习率改成 5e-5」。"}
    try:
        from qwen_tuning import train_control

        result = train_control.apply(parsed["updates"], by=by, reason=text)
    except ValueError as exc:
        logger.event("webui.train_control", level=logging.WARNING, by=by,
                     ok=False, error=f"ValueError: {exc}")
        return {"action": "train_control", "reply": f"参数不合法：{exc}"}

    control = result["control"]
    changed = result["changed"]
    receipt = _control_receipt(parsed["updates"], changed, control)
    summary = re.sub(r"^训练控制：", "", train_control.summary_text(control))
    receipt += "\n当前控制：" + summary.replace("\n", "；")
    logger.event("webui.train_control", by=by, ok=True, changed=sorted(changed.keys()))
    return {"action": "train_control", "reply": receipt,
            "control": control, "changed": changed}


def build_train_control_status() -> str:
    """get_train_control：当前控制摘要 + 最近 2 条决策。"""
    from qwen_tuning import train_control

    state = train_control.load()
    lines = [train_control.summary_text(state)]
    decisions = train_control.read_decisions(limit=2)
    if decisions:
        lines.append("最近决策：")
        for d in decisions:
            lines.append("· " + str(d.get("reason") or d.get("at") or ""))
    return "\n".join(lines)


def build_result_text() -> str:
    latest = latest_report()
    if not latest:
        return "跑完了，但没找到报告文件。"
    text = latest.read_text("utf-8")
    rel = latest.parent.relative_to(PROJECT)
    out = [f"📊 选股完成 · {latest.parent.name[:15].replace('_', ' ')}", ""]
    cand = next((ln.strip() for ln in text.splitlines() if ln.startswith("候选股票")), "")
    if cand:
        out.append(cand.replace(": ", "："))
    counts = {}
    for m in re.finditer(r"^## (\w+): (\d+) 只", text, re.M):
        counts[m.group(1)] = int(m.group(2))
        out.append(f"· {m.group(1).replace('Strategy', '')}：{m.group(2)} 只")

    top = []
    grabbing = False
    for ln in text.splitlines():
        if ln.startswith("## 协同评分"):
            grabbing = True
            continue
        if grabbing:
            if ln.startswith("## ") or ln.startswith("===="):
                break
            if ln.strip():
                top.append(ln.strip())
    if top:
        out += ["", "协同评分 Top："] + top[:5]

    amv = next((ln.strip() for ln in text.splitlines() if ln.startswith("原版0AMV")), "")
    if amv:
        out += ["", amv]

    sel = latest.parent / "selection.json"
    if sel.exists():
        try:
            data = json.loads(sel.read_text("utf-8"))
            hints = data.get("ai_suggestions", {}).get("param_hints", [])
            out.append(f"AI 审核：{'全部否决' if not data.get('matched') else '见报告'}，参数建议 {len(hints)} 条")
        except Exception:
            pass

    if any(v == 0 for v in counts.values()):
        out += ["", "注：0 只是该策略当日无信号，不是数据缺失。"]

    out += ["", f"报告：{rel}\\report.md", "⚠️ 仅供研究参考，不构成投资建议。"]
    return "\n".join(out)


# ── 选股执行 ────────────────────────────────────────

def run_pipeline() -> tuple[int, str, float]:
    started = time.time()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    logger.event("webui.pipeline", status="start", exe=str(PROJECT_PY))
    proc = subprocess.run(
        [str(PROJECT_PY), "main.py", "run"],
        cwd=str(PROJECT),
        capture_output=True,
        timeout=1800,
        env=env,
    )
    out = ((proc.stdout or b"") + (proc.stderr or b"")).decode("utf-8", "replace")
    tail = "\n".join(out.strip().splitlines()[-6:])
    duration = time.time() - started
    logger.event("webui.pipeline", status="done" if proc.returncode == 0 else "failed",
                 returncode=proc.returncode, duration_s=round(duration, 1),
                 output_lines=len(out.splitlines()),
                 tail=tail[-300:])
    return proc.returncode, tail, duration


# ── 统一消息账本 ────────────────────────────────────

def log_event(source: str, user_text: str, action: str, reply: str) -> None:
    """source: web / wechat；落一行 JSONL，网页的 /history 页读取。"""
    entry = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "user": user_text[:200],
        "action": action,
        "reply": reply[:500],
    }
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.event("webui.history_write", level=logging.WARNING,
                     error=f"{type(exc).__name__}: {exc}")
    logger.event("webui.message", source=source, action=action,
                 user_chars=len(user_text or ""), reply_chars=len(reply or ""))


def read_history(limit: int = 100) -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    lines = HISTORY_FILE.read_text("utf-8", errors="replace").splitlines()[-limit:]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return list(reversed(out))
