"""kb_qa 种子语料重建：把「一句话资料 + 编来源」换成「真文档片段 + 真来源」（q-458）。

背景（`reports/distill_gap_quality_2026.md` §四、§八）：旧 kb_qa 种子只有一句话资料，
系统提示却要求 100~300 字回答，实测 85.9% 的 sources 没法在资料里定位、75.4% 的回答
带「资料中没有…」——这一列等于在教模型编来源。

做法：种子不再手写资料，而是**从仓库真文档里切**——每条给出 `文件#章节` 与 ≥150 字的
原文片段（空白折叠后仍是原文的连续子串，可逐字回溯）。回答只写片段说到的内容。

用法：
    python research/kb_qa_seed_builder.py build    # 重写 qwen_tuning/seeds.jsonl 的 kb_qa 段
    python research/kb_qa_seed_builder.py check    # 只审计，不写盘；不达标 rc=1
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / "qwen_tuning" / "seeds.jsonl"
MIN_SNIPPET = 150
MAX_SNIPPET = 420
MIN_ANSWER, MAX_ANSWER = 100, 300

# 每条 = 一个真实章节 + 一个能用该片段回答的问题 + 只用片段内容写成的回答。
# 修改条目时先跑 check：片段长度、逐字回溯、来源可定位三项都会被重新核。
ENTRIES: list[dict[str, str]] = [
    {
        "file": "docs/特调模型路线.md",
        "section": "7. 决策权划分",
        "question": "这套系统里哪些事 agent 可以自主做，哪些必须由用户决定？",
        "answer": "agent 自主的是：数据清洗、去重、切分脚本；评测探针与指标实现；给定网格内的超参（lr、epochs、grad_accum）；蒸馏数据生成与配比（回放集不低于 15%）；adapter 的保存、回滚与实验目录管理。必须用户决定的是：修改第 2 节的目标函数或达标线；宣布模型可用并把 adapter 推到线上默认；删除历史 adapter 或训练数据；放弃这条线。",
    },
    {
        "file": "docs/使用手册.md",
        "section": "6.2 离场规则",
        "question": "带 reference_v1 标记的持仓有哪些离场信号，各在哪一层执行？",
        "answer": "结构止损跌破 b1_stop_price、双线破位（收盘跌破多空线或白线连续两日破位）、放量阴线派发确认、浮盈达阈值减半，这四类走 reference_exit；止盈（涨幅≥15%）、止损（跌幅≥4%）、到期（持仓满 10 个交易日）属于引擎通用规则。带 b1_rule_version=reference_v1 的持仓走结构离场，其他持仓走通用 execution_policy 与配置参数，独立模拟账户尚未同步结构离场。",
    },
    {
        "file": "docs/B1_交易逻辑手册.md",
        "section": "2026-09-06 现行规则 reference_v1（优先于下方历史记录）",
        "question": "普通 B1 的硬门禁包含哪些条件，工程化时有哪些口径限制？",
        "answer": "硬门禁为：N 型高低点抬高、当前缩量回踩、知行多空线上行、短期线高于多空线、收盘保持多空线上并位于碗口或双线附近、J≤12、DIF>0 且 DIF>DEA、此前 M 日有放量阳线，优化版共用同一门禁，近期最大量阴线会被剔除。手册明确资料存在不同阶段与战法口径，数值化属于工程假设，不能称为原作者完整公式；盘中放量确认、超级 B1、主观浪型分类与题材判断均未自动实现。",
    },
    {
        "file": "docs/原版0AMV择时接入.md",
        "section": "选股前置流程（2026-09-05）",
        "question": "run_selection 的前置流程里 0AMV 起什么作用？",
        "answer": "流程是先调用行情源 daily_update，再执行 DataQualityChecker，校验通过后读取最新原版 0AMV。0AMV 只作 B1 的入场门禁：空头区间阻断 B1 匹配与 B1 结果，BrickChart、B2 等独立策略仍可继续，B1-only 调用安全返回空结果；状态写入 ctx.stats 的 data_update、data_quality、market_regime 与 amv_timing。区间沿用单日收盘涨幅≥4% 转多头、跌幅>2.3% 转空头，其余延续原状态，缓存过期或被锁定时不放行。",
    },
    {
        "file": "docs/系统架构.md",
        "section": "4. 0AMV：选股与回测的作用范围不同",
        "question": "0AMV 在选股与回测里的作用范围有什么不同？",
        "answer": "选股侧走 pipeline/amv_gate.py，只过滤 B1 结果，混合运行时保留非 B1 策略，原版数据失败时禁止 B1 新增入场；回测侧由 OriginalAmvEngine 约束该引擎实例的全部策略，关闭区间后清排单并标记持仓离场。开关状态由相邻收盘涨幅≥4% 开启、跌幅>2.3% 关闭、区间内维持。回测关闭区间后仍遵守停牌、涨跌停、T+1 等可成交约束，不保证立即卖出，公式反推也不是当前门禁的自动替代源。",
    },
    {
        "file": "docs/因子发现模块.md",
        "section": "1. 解决什么问题",
        "question": "因子从研究想法到登记簿要经过哪几步，模型负责哪一段？",
        "answer": "流程是：本地 LLM 产出 JSON 提案（假设、表达式、方向），白名单 AST 解析拒绝未来函数、属性访问与任意代码，再逐股时序求值，训练段定方向、验证段确认、测试段只报告，最后进 JSONL 登记簿。模型只负责想，不负责信；表达式必须通过 factor_discovery/expression.py 的白名单校验，未通过的直接丢弃并记录原因。",
    },
    {
        "file": "docs/特调模型路线.md",
        "section": "1. 定位：它是什么，不是什么",
        "question": "本地特调模型在这套系统里的定位是什么？",
        "answer": "它是格式机器、抽取机器与成本替代件，不是因子发现器，也不是 alpha 来源。依据是数据：45 轮自训练、31 轮可比、0 晋升、22 轮与基准同分，综合分衡量的只是表达式写得像不像样，与样本外收益没有因果关系。因子发现的瓶颈在 point-in-time 数据、成本滑点、容量与样本外验证，这四件事模型都使不上力。",
    },
    {
        "file": "docs/特调模型路线.md",
        "section": "3. 数据政策",
        "question": "训练的数据政策有哪些硬性约束？",
        "answer": "四条：一是三切分 train/val/sealed，sealed 只在月度揭封时使用，训练、调参、选模型期间任何人（包括 agent）都读不到；二是混入 15–20% 原始 instruct 数据做回放，防止 4B 遗忘通用指令跟随，第 43 轮混 22 条就掉到 0.6417；三是离线蒸馏一次性生成 2000–5000 条教师样本并记 sha256，学生只在这个静态集上训；四是每两周批量训一次，不再每轮训。",
    },
    {
        "file": "docs/特调模型路线.md",
        "section": "2. 目标函数（2026-12-05 由用户批准替换）",
        "question": "综合分的新定位是什么，替换后的三项指标与达标线是多少？",
        "answer": "综合分不再作为目标，只作没退化的哨兵。新三项是：JSON 合法率，要求输出能被 json.loads 且字段齐全，达标线≥99%，基线 1.000；工具调用成功率，要求 tool_calls 结构合法且工具返回 ok=true，达标线≥95%，基线 1.000；抽取 F1，公告与财报字段级，达标线≥0.90，基线 0.645。基线样本量只有 4~6，仅用于训前训后同口径对比，不当作普适结论。",
    },
    {
        "file": "docs/训练监督与网页看板.md",
        "section": "5. 训练报告存档",
        "question": "每轮训练报告由什么生成，包含哪些内容？",
        "answer": "train_archive.py 从 rounds.jsonl、eval_round_NN.json 和 run 目录生成每轮 Markdown。内容包括开始时间、耗时、老师样本数；综合分、基准分、差值、是否晋升；格式合格率、JSON 合法率、因子 schema、内容质量、可求值、非恒定、覆盖率、新结构率、质量均值；本轮因子表（名称、方向、质量、结构、表达式）；失败样例；当前控制参数、该轮监督决策与工具调用次数。",
    },
    {
        "file": "docs/训练监督与网页看板.md",
        "section": "3. 训练控制参数",
        "question": "control.json 各字段的默认值、范围与生效规则是什么？",
        "answer": "默认值与范围：paused=false（true/false，暂停后当前轮结束等待）、epochs=2（1–8）、lr=1e-4（1e-6–1e-3）、grad_accum=4（1–32）、min_gain=0.02（0–0.5，晋升所需高于基准的最小综合分）、samples=12（4–64）。只允许这些字段，未知字段直接拒绝；数值越界钳制到边界，epochs、grad_accum、samples 转整数。写入用临时文件加 os.replace 原子替换，每轮开始时读一次，修改在下一轮生效。",
    },
    {
        "file": "docs/本地大模型接入.md",
        "section": "5. 已接入的调用方",
        "question": "目前哪些模块接了本地大模型，各自的确定性约束是什么？",
        "answer": "五个接入点：因子发现 factor_discovery 把研究想法转成表达式提案，靠白名单 AST 与三段 IC 门禁；文本因子 text_factors.py 抽公告与研报事件字段，靠 JSON schema 清洗、衰减分数与 IC 门禁；资料库问答 knowledge_base 依据检索片段归纳，靠 BM25 检索、强制来源与 SQLite 缓存；AI 复核旁路 local_review_client.py 只复核 Top 3–5 信号，串行、默认关闭、失败跳过；自训练研究员 tool_loop.py 每轮尝试查行情与因子历史。",
    },
    {
        "file": "docs/通达信MCP与工具调用.md",
        "section": "3. 工具白名单",
        "question": "老师可用的工具白名单有哪些，调用受什么约束？",
        "answer": "agent_tools.TOOL_SPECS 只暴露 8 个工具：本地的 validate_factor、factor_history、training_status，以及 MCP 的 tdx_quote、tdx_kline、tdx_finance、tdx_index_quote、tdx_turnover。约束是股票代码用 sh600519 或 sz000001 格式并自动归一化；调用限流 12 次每 60 秒，单次默认超时 30 秒；execute() 统一返回 ok、data 或 error、ms，不抛异常。",
    },
    {
        "file": "docs/验证与数据门禁.md",
        "section": "2026-09-04 第二轮整改：成交与研究验证",
        "question": "成交与研究验证这一轮整改了哪七项？",
        "answer": "七项分别是：回测收盘只排单，次日开盘成交后才进账户；模拟盘 B1 破线必须真实平仓，离场数量只计成功成交；买入日不能卖出，全平、半仓、B2、低波红利、到期与风控都过共同可成交性门禁；开盘决策只读上一完成日线指标并双边计滑点；Alpha IC 改为逐日横截面 Spearman，标签终点不跨段；模拟账户原子替换保存并保留上一有效版本；佣金统一最低 5 元，印花税按成交日自动分 1‰ 与 0.5‰。",
    },
    {
        "file": "docs/使用手册.md",
        "section": "九、常见问题",
        "question": "选股返回 0 结果、或回测结果和自己跑的不一致时该怎么排查？",
        "answer": "选股返回 0：先执行 main.py init 下载数据再 run；若返回的是阻断原因而不是空结果，就看门禁提示，多半是数据新鲜度不足或原版 0AMV 缓存缺失。回测对不上：先确认入口，engine_factory 默认 stop_loss=-0.04，ai_selector/ai_backtest.py 默认 -0.05；再确认股票池时点、是否含停牌涨跌停约束、是否用了当日收盘前不可得的数据。文档里旧的 Sharpe +1.90 已失效，只作历史记录。",
    },
    {
        "file": "docs/使用手册.md",
        "section": "八、目录结构",
        "question": "仓库关键目录各自负责什么？",
        "answer": "config 放配置，config.yaml 被 gitignore；strategy 放策略代码、B1 参考规则与案例匹配；backtest 是事件引擎、工厂与 0AMV 回测包装；pipeline 是前置门禁、八阶段流水线与 B1 观察账本；data_sources 是多源数据门面；ai_selector 管 AI 分析、新闻、归档与本地复核适配；factor_discovery 管因子提案与表达式校验；knowledge_base 是资料库问答；webui 是对话式选股网关；swarm 并行回测；simulation 独立模拟账户；utils 放指标、校验、执行规则与研究日记。",
    },
    {
        "file": "docs/策略研究日记.md",
        "section": "策略研究日记",
        "question": "研究日记什么时候写、记了哪些东西、哪些不算？",
        "answer": "每次调用 BacktestEngine.run 自动创建一条记录，OriginalAmvEngine 继承该行为，保存在 reports/research_journal/ 下每轮一个 JSON。记录含开始与结束时间、运行状态、策略参数、引擎成本与风控配置、样本代码与 OHLCV 指纹、核心源码指纹、0AMV 状态指纹、评估区间、收益回撤成交统计、数据拒绝信息与研究局限；结束时原子更新为 completed、skipped、failed 或 interrupted，残留 running 视为没有完成记录。数据加载在 run 前失败、外部自建回测器、纯代码编辑与未执行的想法都不会自动成为日记。",
    },
    {
        "file": "docs/系统架构.md",
        "section": "7. 已核实的接入缺口",
        "question": "已核实的接入缺口有哪些？",
        "answer": "九条：选股 0AMV 只过滤 B1 而 OriginalAmvEngine 约束全部持仓；B1 事件回测与独立模拟账户的结构离场尚未统一；前置抽样门禁与全库历史审计是两层证据；离场默认值双来源已收敛但研究脚本显式传参仍会覆盖；本地模型吞吐是硬约束，8GB 卡跑 35B-A3B Q3 约 19 tok/s；文本因子事件覆盖受输入量限制；知识库检索只是中文二元组 BM25，同义改写会漏检；Web 与微信问答依赖本地服务在线；core 契约层已收拢八组接缝但部分脚本仍直连。",
    },
]


def _norm(text: str) -> str:
    """折叠空白：让切片在原文里按「连续子串」比对时不受换行/缩进影响。"""
    return re.sub(r"\s+", " ", text).strip()


def section_text(file: str, section: str) -> str:
    """取某个 md 章节的原文（按标题精确匹配，到下一个标题为止）。"""
    path = (ROOT / file).resolve()
    if ROOT not in path.parents:
        raise ValueError(f"来源必须在仓库内: {file}")
    try:
        raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except OSError as exc:
        raise ValueError(f"文件不存在: {file}") from exc
    pattern = re.compile(r"(?m)^#{1,4}\s+" + re.escape(section) + r"\s*$")
    match = pattern.search(raw)
    if not match:
        raise ValueError(f"章节不存在: {file}#{section}")
    rest = raw[match.end():]
    nxt = re.search(r"(?m)^#{1,4}\s+", rest)
    return (rest[: nxt.start()] if nxt else rest).strip()


def snippet_from(body: str, min_len: int = MIN_SNIPPET, max_len: int = MAX_SNIPPET) -> str:
    """从章节正文切一段 ≥min_len 的原文：折叠空白后按句号收口，保证是原文连续子串。"""
    flat = _norm(body)
    if len(flat) < min_len:
        raise ValueError(f"章节太短（{len(flat)}字）")
    window = flat[:max_len]
    cut = max(window.rfind("。"), window.rfind("；"), window.rfind("！"))
    if cut + 1 >= min_len:
        window = window[: cut + 1]
    else:
        window = flat[:max_len]
    if len(window) < min_len:
        raise ValueError("切不出足够长的片段")
    return window


def build_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for entry in ENTRIES:
        source = f"{entry['file']}#{entry['section']}"
        snippet = snippet_from(section_text(entry["file"], entry["section"]))
        user = f"资料片段（来源：{source}）\n{snippet}\n问题：{entry['question']}"
        assistant = json.dumps(
            {"answer": entry["answer"], "sources": [source]}, ensure_ascii=False
        )
        records.append({"task": "kb_qa", "user": user, "assistant": assistant})
    return records


def audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """逐条核：片段长度、是否原文连续子串、sources 能否在资料里定位、回答长度。"""
    detail: list[dict[str, Any]] = []
    for row in rows:
        if row.get("task") != "kb_qa":
            continue
        user = row.get("user", "")
        # 来源里本身带「（…）」（章节名常带括号），所以用贪婪行尾收口，别用 [^）]
        match = re.search(r"^资料片段（来源：(?P<src>.+)）\n(?P<snippet>.*?)\n问题：", user, re.S)
        problems: list[str] = []
        src, snippet = "", ""
        if not match:
            problems.append("缺少『资料片段（来源：…）』头")
        else:
            src, snippet = match.group("src"), match.group("snippet")
            try:
                body = section_text(*src.split("#", 1))
                in_body = _norm(snippet) in _norm(body)
            except ValueError as exc:
                in_body = False
                problems.append(str(exc))
            if len(snippet) < MIN_SNIPPET:
                problems.append(f"片段仅 {len(snippet)} 字")
            if not in_body:
                problems.append("片段不是原文连续子串")
        try:
            obj = json.loads(row.get("assistant", "{}"))
        except json.JSONDecodeError:
            obj, problems = {}, problems + ["assistant 不是合法 JSON"]
        sources = obj.get("sources") or []
        if not sources:
            problems.append("sources 为空")
        # 只看资料本体（表头之后）：否则「资料片段」这种泛指词能在表头里自我定位
        material = user.split("\n", 1)[1] if "\n" in user else ""
        for item in sources:
            # 可定位 = 与表头声明的 文件#章节 一致、或退到文件名级、或确实出现在资料本体里；
            # 「资料片段」这类泛指词三条都不占，正是旧种子的病。
            if not (item == src or item == src.split("#", 1)[0] or item in material):
                problems.append(f"来源无法定位: {item}")
        answer = obj.get("answer") or ""
        if not MIN_ANSWER <= len(answer) <= MAX_ANSWER:
            problems.append(f"回答 {len(answer)} 字不在 {MIN_ANSWER}~{MAX_ANSWER}")
        detail.append(
            {"source": src, "snippet_len": len(snippet), "answer_len": len(answer),
             "locatable": not problems, "problems": problems}
        )
    total = len(detail)
    locatable = sum(1 for d in detail if d["locatable"])
    return {
        "total": total,
        "locatable": locatable,
        "ratio": (locatable / total) if total else 0.0,
        "min_snippet": min((d["snippet_len"] for d in detail), default=0),
        "detail": detail,
    }


def read_seeds() -> list[dict[str, Any]]:
    return [json.loads(line) for line in SEEDS.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_seeds(records: list[dict[str, Any]]) -> int:
    """就近替换：kb_qa 行按原位置逐条换掉，其他任务的顺序与内容一字不动。"""
    rows = read_seeds()
    slots = [i for i, row in enumerate(rows) if row.get("task") == "kb_qa"]
    if len(slots) != len(records):
        raise ValueError(f"kb_qa 槽位 {len(slots)} 条与新记录 {len(records)} 条对不上，先人工确认")
    for slot, record in zip(slots, records):
        rows[slot] = record
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    SEEDS.write_text(text, encoding="utf-8")
    return len(records)


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "check"
    if cmd == "build":
        records = build_records()
        stats = audit(records)
        if stats["ratio"] < 0.8:
            print(f"REFUSE: 新记录可定位率 {stats['ratio']:.1%} < 80%")
            return 1
        changed = write_seeds(records)
        print(f"BUILD 写入 {changed} 条 kb_qa；可定位 {stats['locatable']}/{stats['total']}，"
              f"最短片段 {stats['min_snippet']} 字")
        return 0
    if cmd == "check":
        stats = audit(read_seeds())
        print(f"CHECK kb_qa {stats['total']} 条：来源可定位 {stats['locatable']} "
              f"({stats['ratio']:.1%})，最短片段 {stats['min_snippet']} 字")
        for item in stats["detail"]:
            if not item["locatable"]:
                print(f"  ✗ {item['source'] or '(无来源)'} -> {'；'.join(item['problems'])}")
        ok = stats["ratio"] >= 0.8 and stats["min_snippet"] >= MIN_SNIPPET
        return 0 if ok else 1
    print(f"未知命令: {cmd}（可用 build / check）")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
