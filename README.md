# 知行量化 · zhixing-quant

[![PyPI](https://img.shields.io/badge/PyPI-zhixing--quant-3775A9)](https://pypi.org/project/zhixing-quant/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A股量化选股与策略研究系统。**仅供研究与学习，不构成任何投资建议，不承诺任何收益。**

A股量化选股与策略研究系统，提供多源行情、共享技术指标、策略筛选、原版0AMV择时、事件回测、AI辅助分析及研究归档。

> 开源版本：2026-12-13，从私有开发仓库导出代码与文档快照（不含内部运维日志、行情数据与第三方参考资料）。功能基线 2026-12-08。代码基线 v3.31（含独立样本外评测），文档同步 2026-12-08。当前定位为研究与模拟观察平台，部分入口尚未统一；实现边界见下文。历史收益和案例相似度不构成策略有效性证明。

## 系统架构

![知行量化系统架构](docs/system-architecture.png)

读法：**中间一条是每天跑的主线，上面是入口，下面是它依赖的数据，右侧是产物，最底下一层是日志怎么追。**

- **① 入口层**：`main.py`（CLI：`init` / `run`）、`daily_pipeline.py`（盘后一键：更新→选股→模拟→通知）、`webui/gateway.py`（网页与对话入口，127.0.0.1:8090）最终都收敛到 `run_selection()`。
- **② 编排与门禁**：`prepare_selection` 先增量更新日线，再过 `DataQualityChecker` 与 0AMV 择时，最后按原版数据决定 B1 是否允许出手。任一环失败直接阻断整轮选股，不带着脏数据往下跑。
- **③ 流水线（八阶段）**：DataLoad → Indicator → Strategy → Pattern → Signal → AIReview → Score → Output。单阶段异常只写进 errors 并继续，所以"流水线跑完"不等于"每个阶段都成功"。
- **④ 数据层**：`DataContext` 是选股侧的统一供数门面；`TdxFetcher / AkshareFetcher` 负责增量抓取与失败回退，`CSVManager` 落盘为 `data/<前缀>/<代码>.csv`（唯一落盘格式）；`SharedIndicators` 复用指标缓存；0AMV 原始缓存与 B1 案例库是两路独立数据。
- **⑤ 产物与旁路**：选股报告（JSON + Markdown）、按时间戳归档的 `selections/`、B1 前向观察账本、钉钉/微信通知、独立模拟账户、事件回测引擎；跨智能体检查点属辅助路径，不是选股必经环节。
- **⑥ 可观测性**：`utils/logger.py` 三通道（app.log / events.jsonl / 控制台）用 `run_id` 串起主进程与子进程，`utils/run_report.py` 按 run 汇总阶段耗时、模型调用、门禁结果与错误。

图由 `scripts/draw_architecture.py` 生成，改动结构后重跑即可：`python scripts/draw_architecture.py`。更细的调用顺序、门禁判定与各层实现边界见[系统架构文档](docs/系统架构.md)。

## 文档导航

- [文档索引](docs/README.md)：全部文档的范围、维护时机与最近核对状态。
- [系统架构](docs/系统架构.md)：模块关系、八阶段流水线、评测层与接入缺口。
- [训练监督与网页看板](docs/训练监督与网页看板.md)：control.json、supervisor、报告存档、8091 看板与训练指令。
- [通达信 MCP 与工具调用](docs/通达信MCP与工具调用.md)：tdx-mcp 安装、8 个工具、native/XML/JSON 三级降级。
- [接口契约](docs/接口契约.md)：核心契约、看板 API 与训练控制文件格式。
- [使用手册](docs/使用手册.md)：安装、CLI、配置、回测、样本外评测与常见问题。
- [样本外评测](docs/样本外评测.md)：`oos_eval/` 的七条口径、基准对比与结论判定。
- [日志与事件流](docs/日志与事件流.md)：三通道日志、`run_id` 与 `run_report`。
- [验证与数据门禁](docs/验证与数据门禁.md)：环境、交易日历和数据检查。
- [因子发现模块](docs/因子发现模块.md)：表达式语法、IC 门禁、文本因子与回测接入。
- [因子侧链与独立适配层](docs/因子侧链与独立适配层.md)：只读挂载、因子池与组合回测。
- [本地大模型接入](docs/本地大模型接入.md)：运行时、实测性能与配置。
- [策略研究日记](docs/策略研究日记.md)：每轮研究自动留痕与查看方法。
- [B1 交易逻辑](docs/B1_交易逻辑手册.md)：`reference_v1` 规则及量化假设。
- [原版 0AMV 择时接入](docs/原版0AMV择时接入.md)：数据来源与择时规则。
- [跨智能体接续](docs/跨智能体接续.md)：检查点与修改记录。
- [特调模型路线](docs/特调模型路线.md)：4B QLoRA 的目标函数、数据政策与发布门禁。
- 版本日志与失效预案手册未随开源快照提供（`reports/incident_playbook_*.md`）；智能体变更日志由 hook 生成在 `reports/agent_change_log.md`（运行时文件，不入库）。

## 当前能力

- **数据层**：本地行情CSV、多源行情与资讯服务、共享指标计算及归档复用。
- **选股层**：双均线、B1、砖型图、B2单针补票、低波红利；B1优化版保留兼容入口，与普通B1共用硬条件。
- **择时层**：读取指南针原版0AMV缓存，以相邻收盘变化维护允许交易区间。
- **研究层**：事件回测、参数扫描、walk-forward、0AMV对照实验和自动研究日记。
- **评测层**：独立 `oos_eval/`，月度换仓、次日开盘成交、含成本与退市股，对比等权全市场并给出超额 t 值；只用标准库，不依赖项目 `.venv`。
- **运维层**：三通道事件流与 `run_id` 串联、`run_report` 汇总/逐阶段对比、F-01～F-24 失效预案。
- **辅助层**：四维案例匹配、可选AI审核、新闻匹配后读取政策正文、报告与通知。
- **模拟层**：独立模拟账户与待执行委托；不等同于真实券商交易。
- **训练层**：Qwen 4B 领域特调、35B 老师分时蒸馏、8091 看板、训练控制/监督、每轮报告存档；研究用途，不自动改核心策略。

## 快速开始

以下命令在项目根目录的PowerShell运行。项目通过[.python-version](.python-version)指定Python 3.14.4，所有项目命令使用本地 `.venv`。

### 0. 从 PyPI 安装（可选）

已发布为 [zhixing-quant](https://pypi.org/project/zhixing-quant/) 3.31.0：

```powershell
python -m venv .venv
.\.venv\Scripts\pip install zhixing-quant
.\.venv\Scripts\zhixing-quant --help
```

包内声明了完整运行依赖（pandas、akshare、scipy、Flask 等 68 项固定版本），首次安装体积较大；只做研究复现时仍建议用下面的源码方式。

### 1. 准备环境

已有可用环境可跳过创建步骤。首次安装可使用已安装的Python 3.14：

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python main.py --help
```

其他环境恢复方法见[验证与数据门禁](docs/验证与数据门禁.md)。主配置由[config/config.yaml.template](config/config.yaml.template)复制为 `config/config.yaml`（本机文件被 `.gitignore` 排除），策略参数为[config/strategy_params.yaml](config/strategy_params.yaml)。

AI及钉钉凭据参考[.env.example](.env.example)，通过对应运行环境配置。通知可按配置启用，执行完整流程前应检查通知设置。

### 2. 初始化与选股

```powershell
# 首次抓取：会写入本地行情，已有数据不必重复初始化
.\.venv\Scripts\python main.py init

# 完整流程：数据更新、选股及配置启用的通知
.\.venv\Scripts\python main.py run

# 限制扫描规模
.\.venv\Scripts\python main.py run --max-stocks 500

# 启用B1案例相似度匹配
.\.venv\Scripts\python main.py run --b1-match --lookback-days 25 --min-similarity 60
```

当前CLI支持 `init`、`run`，没有独立的 `update`、`select`、`schedule` 或 `web` 子命令；Web入口为独立的 `webui/gateway.py`。分类参数为 `all`、`bowl_center`、`near_duokong`、`near_short_trend`；`--max-stocks` 是处理数量限制，不是随机研究样本。

选股公共入口先更新数据，再检查数据质量和原版0AMV。数据门禁失败会返回阻断原因。原版缓存采集失败时B1禁止新增信号，公式反推不会自动替代原版数据。

### 3. 回测与自动日记

先生成只读历史数据审计，再从合格股票池运行分段对照实验。审计只写诊断报告，不清洗原始行情。

```powershell
.\.venv\Scripts\python scripts/audit_research_universe.py --output reports/data_quality/research_universe_audit.json

# 依赖有效的指南针原版0AMV缓存；每个市场前缀最多取125只
.\.venv\Scripts\python scripts/backtest_b1_amv_frozen_folds.py --audit-report reports/data_quality/research_universe_audit.json --per-prefix 125 --folds 2024-01-02:2024-12-31,2025-01-01:2025-12-31 --output reports/b1_research.json

# 查看最近20轮研究
.\.venv\Scripts\python -m utils.research_journal --limit 20
```

每次调用 `BacktestEngine.run` 都自动记录开始、完成、失败或跳过状态，并保存策略参数、样本及核心代码指纹、成本配置和回测摘要。原版0AMV回测及复用该引擎的参数研究同样覆盖。

日记保存在 `reports/research_journal/`（运行时目录，不入库），每轮独立原子JSON，支持并发写入。查看 `summary` 不会重复记账。加载/预计算在 `run` 前失败、独立外部回测器和纯代码编辑不在其自动记录范围；历史实验不会补造日记。

### 4. Web与AI

```powershell
# 对话式选股网关（默认127.0.0.1:8090，浏览器与微信共用）
.\.venv\Scripts\python webui\gateway.py

# 查看AI分析入口可用参数
.\.venv\Scripts\python ai_selector/run_ai_analysis.py --help
```

Web启动后访问本机8090端口；网页对话输入“选股”会启动 `main.py run` 子进程，与微信入口共享同一把锁。AI分析依赖对应服务配置；失败与成功分析应分别看待。

自训练看板是独立入口，默认 `http://127.0.0.1:8091`（不是 8090），需要密码登录。它展示原有策略 B1 分折、ML 链路参考、候选因子样本内/外、Qwen 每轮综合分、侧链因子、训练控制台、报告存档和因子组合实验室；页面按概览/训练成果/干预训练/报告存档/运行日志分标签。启动与接口见[训练监督与网页看板](docs/训练监督与网页看板.md)。

```powershell
# 一次拉起 8091 看板、8090 网关和 Cloudflare 隧道
powershell -NoProfile -ExecutionPolicy Bypass -File qwen_tuning\start_dashboard.ps1
```

网页或微信输入“训练到哪了”查进度；输入“暂停训练 / 继续训练 / 学习率改成 5e-5”干预训练。控制只写 `control.json`，下一轮生效；如果主循环还是旧进程则不会生效，需重启并由日志确认 `control applied`。

本地大模型接入为独立模块 `utils/llm_client.py`，本地 llama.cpp 与 DeepSeek 共用同一接口。启动本地服务后可用 `python utils\llm_client.py --ping` 自检，配置、性能与扩展方式见[本地大模型接入](docs/本地大模型接入.md)。

资料库已接入本地模型：`knowledge_base/` 索引 `docs`（开源版不含第三方参考资料，可自行放入 `ai_selector/references/`），按中文二元组 BM25 检索后交给本地模型归纳，回答带来源。命令行：

```powershell
.\.venv\Scripts\python -m knowledge_base index
.\.venv\Scripts\python -m knowledge_base ask "缩量回踩是什么"
```

网页/微信里问“缩量回踩是什么”“威科夫 spring 怎么理解”会自动走资料库，不触发选股。

### 5. 因子发现

`factor_discovery/` 用本地模型把研究想法转成可校验的因子表达式，再走训练/验证/测试三段 Rank IC 门禁，结果写入独立登记簿；合格因子可手动送进回测引擎，不自动进入选股流水线。

```powershell
# 生成 + 评估 + 落库
.\.venv\Scripts\python -m factor_discovery run --idea "量价背离与换手异常" --n 5 --stocks 120

# 查看登记簿
.\.venv\Scripts\python -m factor_discovery list

# 合格因子接入回测引擎
.\.venv\Scripts\python -m factor_discovery backtest --name turnover_spike_decay

# 公告/研报文本事件 → 因子 → IC 评估 + 回测
.\.venv\Scripts\python -m factor_discovery text-extract --file data\announcements.jsonl
.\.venv\Scripts\python -m factor_discovery text-backtest --events data\reports\factor_discovery\text_events.jsonl
```

表达式只允许白名单字段与函数，未来函数、属性访问和任意代码会在解析阶段被拒绝。文本因子只把 LLM 抽取出的事件字段转成衰减分数，仍走同一套 IC 门禁与回测。完整语法、门禁口径与限制见[因子发现模块](docs/因子发现模块.md)。

### 6. PyTorch 因子模型

`ml_factor/` 是独立的深度学习研究模块，用横截面量价特征预测未来 20 日收益排序；不接入选股主环境，不自动下单。

```powershell
# 独立环境（CPU 版；CUDA 版见 ml_factor/README.md）
.\.venv\Scripts\python.exe -m venv .venv-torch
.\.venv-torch\Scripts\python.exe -m pip install -r requirements-torch.txt

# 训练 + 测试段 Rank IC
.\.venv-torch\Scripts\python.exe -m ml_factor train --stocks 120 --epochs 20 --device cpu

# 最新交易日打分
.\.venv-torch\Scripts\python.exe -m ml_factor predict --checkpoint data\models\ml_factor\factor_mlp_<ts>.pt

# 用模型分数走现有组合回测（月度换仓、次日开盘成交）
.\.venv-torch\Scripts\python.exe -m ml_factor backtest --checkpoint data\models\ml_factor\factor_mlp_<ts>.pt --stocks 120 --start 2024-01-01 --end 2025-12-31 --top 20
```

模型输出 `data/models/ml_factor/*.pt`、`data/reports/ml_factor/train_*.json` 和 `backtest_*.json`；120 只股票只用于链路验证，不能据此判断模型有效。当前 120 股票样本 2024–2025 回测为总收益 27.94%、年化 13.05%、最大回撤 -23.95%、Sharpe 0.79，存在幸存者偏差，不作为策略结论。详见[ml_factor/README](ml_factor/README.md)。

### 7. Qwen 4B 领域特调

`qwen_tuning/` 用 Qwen3.5-4B 做 4-bit QLoRA，把四个高频文本任务收敛到固定 JSON：

- `kb_qa`：资料库问答，输出 `answer` + `sources`；
- `announcement_extract`：公告事件抽取，输出事件类型、方向、强度、金额等字段；
- `ai_review`：候选复核，输出置信度、否决/加分和理由；
- `factor_expr`：研究想法转白名单因子表达式。

```powershell
# 独立环境，不污染 .venv / .venv-torch
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.train_lora --dry-run
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.train_lora --smoke --model D:\Models\Qwen3.5-4B
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.train_lora --model D:\Models\Qwen3.5-4B --epochs 2

# 评估 JSON 合法率与 schema 通过率
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.evaluate --model D:\Models\Qwen3.5-4B `
  --adapter data\models\qwen_tuning\qwen35_4b_lora --out data\reports\qwen_tuning\eval.json
```

训练只保存 LoRA 适配器到 `data/models/qwen_tuning/qwen35_4b_lora/`，不改基座、不自动进入选股流水线。任务路由在 `config/config.yaml` 的 `llm.tasks.<task>`，默认指向独立 8082 端口；显式传 `task` 才会走特调模型，现有调用方不受影响。详见[qwen_tuning/README](qwen_tuning/README.md)。

自训练链路（35B 老师 / 4B 学生）已经接入控制、监督与报告：

- `control.json`：`paused / epochs / lr / grad_accum / min_gain / samples`；每轮开始读取，下一轮生效；
- `supervisor.py`：冻结加档、退化降档、持平微调、晋升复位、暴跌熔断；决策写 `decisions.jsonl`；
- `train_archive.py`：每轮 Markdown 报告，支持 `--backfill`、`--print`、`--list`；
- `strategy_progress.py`：把原策略 B1、ML 链路参考、候选因子和 Qwen 轮次放在同一条进度线上。

截至 2026-12-05 19:10：已完成 45 轮，**可比口径晋升 0 轮**（前 14 轮是旧评测口径、没有 `baseline_score`，其 `promoted` 字段不计入；有基准评分的 31 轮为 0 晋升）；最高综合分 0.9042，基准 0.9042，其中 22 轮与基准同分。第 43 轮 0.6417 于 18:21:16 触发熔断，18:23:07 人工降档恢复（`lr=5e-5`、`epochs=1`），18:26:16 与 18:31:16 又对同一第 43 轮重复熔断（监督缺陷，未修），18:31 人工确认解除（v19 `paused=false`）；第 44 轮 928 秒、第 45 轮 965.8 秒，均为 0.9042、未晋升。**19:09 起停止 24 小时连跑**：`control.json` v20 `paused=true`，watchdog、supervisor、训练循环与老师 `llama-server` 全部停止，显存从 3923MiB 降到 86MiB；训练改为夜间窗口（计划任务 `AStock-Qwen-NightTrain`，每日 02:00，最多 8 轮，`--until 04:00`）。第 45 轮首次拿到 4 条真实 `tool_calls` 且全部成功，但分数未变。这些是研究进度，不是策略收益。

策略调优进度的口径必须分清：原策略 B1 冻结规则三折年化为 -6.85% / -5.90% / -7.28%，全为负；ML 链路 2024–2025 年化的 13.05% 只验证链路、不作策略结论；候选因子样本内 top5 年化 19.62%，但 2026 样本外 top5 为 -1.96%，未通过。不要把三者混成一个“收益率”。

### 8. 通宵因子挖掘与组合回测

`overnight/optimize.py` 用特调 Qwen 循环生成因子表达式，经过训练/验证/测试三段 IC 门禁，合格或接近合格的因子自动跑组合回测，并把结果写回因子登记簿。每轮都落盘，可断点、可审计。

```powershell
# 先启动 8082 服务
.\scripts\start_qwen35_lora.ps1

# 前台跑；默认到次日 07:30
.\.venv\Scripts\python.exe -m overnight.optimize --until 07:30 --max-iterations 1500

# 后台跑（推荐过夜）
.\scripts\start_overnight.ps1
```

输出在 `data/reports/overnight/run_<时间>/`：`trials.jsonl` 每轮明细、`summary.md` 聚合报告、`state.json` 断点状态。通过门禁的因子才会挂完整回测；研究性回测只用于观察，不进入实盘路径。

因子侧链独立运行在 `sidechain/`，只读挂载，不改 `strategy/`。截至 2026-12-05 18:05：侧链跑到第 26 轮，已挂载 20 个因子，第 25 轮晋升 2 个；这些是样本内回测，不是实盘收益。详见[因子侧链与独立适配层](docs/因子侧链与独立适配层.md)。

## 训练与工具线的当前边界

- Qwen 自训练目前是“格式越来越稳、分数仍卡在基准”：45 轮 0 晋升，第 41 轮 0.8692、第 42 轮 0.8917、第 43 轮 0.6417、第 44/45 轮 0.9042，均未过 0.9042+0.02 的门槛；31 轮可比样本里有 22 轮恰好等于基准，评测集已经饱和，继续连跑的边际收益接近零，因此已把训练压到夜间窗口。
- 监督模块已在真实轮次执行，但同一第 43 轮被重复熔断三次；watchdog 一天重启 6 次并把 `paused` 语义丢掉。这两个缺陷未修，当前夜间窗口选择不挂 watchdog/supervisor，用有界参数人工可预期地跑。
- 通达信 MCP 已装好并实测 `tdx_quote` 返回真实行情；第 43 轮 `mode=json calls=0 degraded=True`、第 44 轮 `mode=native calls=0 degraded=False`，**第 45 轮首次出现 4 条真实 `tool_calls`（factor_history / tdx_quote / tdx_kline / validate_factor 全部成功）**，但分数仍是 0.9042——工具能取到数据，不等于数据进了有效因子。
- 训练报告、控制台、进度面板已上 8091；公网隧道能否访问取决于本机网络与 Cloudflare 状态，不以文档宣称代替实测。

## 样本外评测

`oos_eval/` 与 `backtest/engine.py` 分开回答两个问题：前者看“相对等权全市场有没有超额”，后者看“单笔交易赚不赚”。评测采用月末信号、次月首个交易日开盘成交、整手、含佣金/印花税/滑点，并把退市股在存续期内纳入股票池。命令：

```powershell
# 自检：合成数据，不需要真实行情
.\.venv\Scripts\python -m oos_eval selftest

# 数据体检 + 正式评测（示例区间）
.\.venv\Scripts\python -m oos_eval check --data data --names data\stock_names.json
.\.venv\Scripts\python -m oos_eval run --data data --names data\stock_names.json --start 2025-01-01 --end 2026-11-30 --factor momentum:20 --top 20 --out reports\oos
```

完整口径、股票池剔除规则与报告读法见[样本外评测](docs/样本外评测.md)。它是决策门禁，不是新的选股入口，也不修改 `strategy/`、`pipeline/` 或回测撮合逻辑。

## 选股与策略规则

公共流水线的实际顺序为：

```text
数据更新 → 数据门禁 → 原版0AMV判区间
    → DataLoad → Indicator → Strategy → Pattern
    → Signal → AIReview（可选）→ Score → Output
    → 输出前B1择时复核 → 报告、选股归档、观察账本
```

普通B1（reference_v1）检查N型高低点抬高、当前缩量回踩、双线支撑与趋势、J≤12、MACD零上红柱，以及此前放量阳线。默认M=20、N=3，具体以策略实现和配置为准，不能称为已验证最优参数。

B1输出为回踩候选。事件回测次日开盘跌破信号前低时撤单；带版本标记的持仓采用结构离场和盈利减半。N型拐点与缩量比例含工程假设，盘中放量确认、超级B1及主观浪型分类未完整实现。

案例匹配包含趋势结构、量能、价格形态、KDJ四个维度；相似度不是胜率，也不是所有B1原始输出的强制过滤条件。

## 0AMV范围与执行边界

- 数据源：`D:\Compass\WavMain\ANALYSE\Data\ChinaStk\Z_SK\day.vdat`（Z_SK0AMV 日线，28 字节/根）。
  收盘后由 `scripts/sync_compass_0amv.py` 解析成 `data/compass/0AMV_daily.csv`，`utils/amv_timing.py` 优先读这份稳定快照。
- 同步时机：选股开始时自动尝试一次；另有计划任务 `CompassAMVSync` 在 20:30/21:30/22:30/23:30 各试一次。
  `WavMain.exe` 运行时会独占该文件，必须先退出指南针，同步才会成功。
- 相邻收盘涨幅≥4%时开启，跌幅>2.3%时关闭，其余时间维持状态。
- **选股流程**：门禁主要过滤B1；混合策略运行时非B1仍可继续。
- **OriginalAmvEngine回测**：择时约束该引擎实例中的全部策略及持仓，不能混同选股范围。
- 收盘信号在后续开盘尝试成交，遵守T+1、停牌、涨跌停与交易成本约束；不能保证止损即刻成交。
- 模拟账户的独立执行器尚未同步B1 reference_v1结构离场；前向观察账本也不是成交确认。

## 项目结构

```text
main.py / selector.py       CLI与选股兼容入口
daily_pipeline.py          盘后编排（含独立模拟账户流程）
webui/                      对话式选股网关（浏览器/微信共用）
config/                    配置、策略参数、交易日历
data_sources/              DataContext及行情、资讯等数据服务
pipeline/                  前置门禁、八阶段选股、B1观察账本
strategy/                  策略、B1参考规则、案例匹配与研究工具
factor_discovery/          本地模型因子提案、表达式校验与IC登记
knowledge_base/            资料库检索与本地模型问答
qwen_tuning/               Qwen3.5-4B LoRA 特调、自训练、监督、看板与工具调用
  self_train_loop.py       35B 老师 / 4B 学生分时蒸馏
  train_control.py         control.json 唯一读写入口
  supervisor.py            冻结加档、退化降档、熔断
  train_archive.py         每轮 Markdown 报告
  strategy_progress.py     原策略 B1 × 模型调优进度
  combo_lab.py             因子组合实验室（看板拖拽组合回测）
  agent_tools.py / mcp_client.py / tool_loop.py  工具线与通达信 MCP
  web_dashboard.py/html    8091 看板
ml_factor/                 独立 PyTorch 因子/收益预测研究
sidechain/                 因子侧链：发现→组合→回测→归档→qwen4 调优
backtest/                  事件引擎、工厂、原版0AMV回测包装
oos_eval/                  独立样本外评测（标准库、月度换仓、含退市股）
simulation/                独立模拟账户和执行器
ai_selector/               AI分析、参考资料、新闻与归档
swarm/                     并行参数研究
orchestration/             跨智能体检查点
utils/                     指标、数据校验、执行规则、研究日记、日志与运行观测
scripts/ / diagnostics/    数据采集、审计与研究入口
tests/                     单元和集成回归
docs/                      架构、策略及使用说明
data/                      行情CSV、共享指标与选股归档
reports/                   研究日记、审计、实验结果和变更记录
logs/                      运行日志
```

## 验证与维护

数据新鲜度抽样通过，不等于全库历史质量通过。复用归档前需核验来源、日期与字段，研究需说明股票池时点、数据质量及是否为独立样本外验证。最新状态应查看实际审计报告，README不固定宣称数据已全部合格。

运行出问题先看事件流，而不是翻控制台历史：

```powershell
# 最近5次运行：阶段耗时、模型调用与 token、数据门禁结论、错误明细
.\.venv\Scripts\python -m utils.run_report

# 只看最近一次，或指定 run_id / 事件文件
.\.venv\Scripts\python -m utils.run_report --last 1
.\.venv\Scripts\python -m utils.run_report --run-id selection-20261204-213012-a1b2c3 --json

# 与上一次运行逐阶段对比（同屏至少两次运行才生效）
.\.venv\Scripts\python -m utils.run_report --last 2 --compare
```

事件来自 `logs/events.jsonl`（三通道日志与 `run_id` 串联，见 `utils/logger.py`）；汇总只读本地文件。离场参数默认值统一由 `backtest/engine_factory.py` 的 `DEFAULTS` 提供，`ai_selector/ai_backtest.py` 直接引用，不再各自维护一份。运行失败、数据缺失或通知异常的处置步骤见失效预案手册（`reports/incident_playbook_*.md`，未随开源仓库提供）。

日记与回测相关回归示例：

```powershell
# 测试日记隔离，避免将测试交易混入研究记录
$env:RESEARCH_JOURNAL_DIR = 'reports/pytest_research_journal'
.\.venv\Scripts\python -m pytest tests/test_research_journal.py tests/test_backtest_engine.py tests/test_execution_invariants.py -q
Remove-Item Env:RESEARCH_JOURNAL_DIR
```

新增策略需继承BaseStrategy，实现指标与选股接口，并加入StrategyRegistry白名单或显式注册；仅新增文件不会自动加载。

修改前备份涉及文件，完成后补验证与变更记录。文件监听和跨智能体检查点辅助留痕，但不能替代实验记录或保证其他智能体自动继续运行。自动化应使用交易日历及收盘数据门禁；不能把普通周一至周五调度当作完整A股交易日规则。
## 项目结构说明

`data/`、`reports/`、`logs/` 为运行时目录，开源仓库不包含其中内容，首次运行由程序自行创建。

## 免责声明

本项目是个人量化研究工程，不是投资顾问服务，也不构成任何证券买卖建议。

- 历史回测、样本内指标、相似度评分均**不能证明未来收益**；仓库内不含任何收益承诺。
- A股存在涨跌停、停牌、T+1、印花税与滑点等约束，回测结果与实盘必然存在差距。
- 使用本项目进行实盘交易的全部风险与后果由使用者自行承担。
- 项目仍在演进，接口与文件格式可能变化，不保证向后兼容。
- 仓库不含任何第三方书籍、课程或付费内容的转录文本。

## 参与贡献

欢迎提交 Issue 与 Pull Request。提交前请：

1. 跑通 `pytest`（`pytest.ini` 已配置超时）；
2. 不提交行情数据、券商账户信息、API 密钥与本机路径；
3. 新增策略需继承 `BaseStrategy` 并显式注册，仅新增文件不会自动加载。

## 许可证

本项目采用 [MIT License](LICENSE) 发布。