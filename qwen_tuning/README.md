# Qwen 小模型领域特调

把 Qwen 小模型按四个任务做 LoRA 特调，再通过 `utils.llm_client` 的任务路由接入系统。独立于选股主流程，不修改核心策略，也不直接产生交易指令。模块同时包含 35B 老师/4B 学生的分时自训练、监督控制、8091 看板和通达信工具回路。

## 选型说明

- 官方 **Qwen4 目前只有 35B-A3B**（本地已部署的是 Q3_K_XL 量化版），没有官方 4B。
- 本模块的“4B”使用 **Qwen3.5-4B**（官方 Instruct 版本），是当前可本地 QLoRA 的最小档之一。
- 8GB RTX 2070 SUPER 只能跑 4B 的 4-bit QLoRA；35B 不做微调，继续用 llama.cpp 推理做难例兜底。

## 环境

单独建 `.venv-qwen`，不污染 `.venv` 和 `.venv-torch`：

```powershell
cd D:\Projects\a-share-quant-selector
py -3.14 -m venv .venv-qwen
.\.venv-qwen\Scripts\python.exe -m pip install --upgrade pip
.\.venv-qwen\Scripts\python.exe -m pip install torch==2.11.0+cu128 `
  --index-url https://download.pytorch.org/whl/cu128
.\.venv-qwen\Scripts\python.exe -m pip install -r requirements-qwen.txt
.\.venv-qwen\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

国内下载 torch 慢时，可把 `--index-url` 换成
`https://mirrors.aliyun.com/pytorch-wheels/cu128`，但包名仍是 `torch==2.11.0+cu128`。
实测 Windows + Python 3.14 + RTX 2070 SUPER 8GB 可用；`torch.cuda.is_available()` 必须为 `True`。

本机实测版本：torch 2.11.0+cu128、transformers 5.26.0、peft 0.22.0、bitsandbytes 0.50.2。
transformers 5.x 会自动尝试 `kernels-community/fla`，Windows 无 triton 时会报
`No module named 'triton'`；代码已显式传 `use_kernels=False`，走 PyTorch 参考实现（较慢但可训练）。

模型权重放在 `D:\Models\Qwen3.5-4B`，用 ModelScope 直链下载。仓库自带的
`qwen_tuning/parallel_download.py` 会分段并发、断点续传并校验总大小，避免单连接卡在 70% 后不动：

```powershell
.\.venv\Scripts\python.exe qwen_tuning\parallel_download.py `
  --base https://modelscope.cn/models/Qwen/Qwen3.5-4B/resolve/master `
  --out-dir D:\Models\Qwen3.5-4B `
  --files model.safetensors-00001-of-00002.safetensors model.safetensors-00002-of-00002.safetensors `
  --parts 8
```

下载后核对索引里的 `total_size` 与两个分片字节数之和是否一致，再开始训练。

## 数据

```powershell
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.build_dataset --max-kb 120
```

数据来源：

- `qwen_tuning/seeds.jsonl`：人工种子，四个任务各 8 条左右；
- `docs/*.md`、`README.md`、`ai_selector/references/*.md`：按章节生成资料库问答；
- `data/reports/factor_discovery/text_sample_events.jsonl`：真实公告抽取样本；
- `data/reports/factor_discovery/registry.jsonl`：历史因子提案。

输出 `data/qwen_tuning/train.jsonl`、`val.jsonl`、`stats.json`。当前约 154 条，`kb_qa` 占多数；这是起步集，不是最终训练规模。

## 语料自采与自蒸馏

`qwen_tuning/corpus_builder.py` 是离线语料管线：自采 → 规则转换 → 老师自蒸馏 → 写入混入池，下一轮训练自动被 `self_train_loop.py` 按 15% 上限轮转切片混入，不需要人工逐条筛。

### 三段流程

1. **抓取 `crawl`**：白名单源（东财公告、新浪滚动、巨潮公告、统计局、央行）只抓标题 + 摘要 + 链接 + 时间；超时 15s、重试 2 次、单域名间隔 ≥1s、UA 伪装。单源抓不到或被反爬只记录 error 并按源跳过，不让整批失败。落盘 `data/qwen_tuning/corpus/raw/<日期>.jsonl`，`hash` = 规范化标题 + URL 的 sha1 前 16 位，跨天去重。
2. **转换 `build`**：规则优先、不依赖模型。公告/研报类 → `announcement_extract`；财经概念/宏观类 → `kb_qa`。答案里的数字必须能追溯到原文片段，追溯不到直接丢弃；薄栏目名、非财经新闻不进训练集。追加写入 `data/qwen_tuning/corpus/train_mix.jsonl`，按 hash 去重，单文件上限 2000 行，超出按最早淘汰。每条带 `_origin`（source/url/hash）供审计；训练循环构造 messages 时只取 task/user/assistant，未知键不会进 prompt。
3. **蒸馏 `distill`**：先 GET `http://127.0.0.1:8081/health`；老师未启动属于正常路径，打印“老师未启动，本次跳过蒸馏”并返回已转换条数。在线时挑量价/资金/情绪/轮动相关条目，老师按 `factor_expr` 系统提示产出因子 JSON，经 `tasks.parse_json_object` + `validate_factor_expr` 校验、`scoring.structural_key` 结构去重后才写入；单次最多 10 条、总耗时 300s，超时/报错只记录，不重试风暴。

### CLI

```powershell
.\.venv\Scripts\python.exe -m qwen_tuning.corpus_builder --limit 30
.\.venv\Scripts\python.exe -m qwen_tuning.corpus_builder --limit 60 --distill 5
```

- `--limit`：单次抓取条数（默认 60，按源均分配额）；
- `--sources`：逗号分隔的源 id 白名单，默认全部启用源；
- `--days`：参与转换/去重的 raw 天数窗口（默认 7）；
- `--distill`：蒸馏条数上限（默认 0，不蒸馏）。

### 质量边界

- 混入池一行一个 JSON：`{"task": "kb_qa|announcement_extract|ai_review|factor_expr", "user": "...", "assistant": "..."}`。
- 历史教训：十几条样本就会过拟合，语料宁少勿脏；规则抽不到的字段写 null，不许编数字。
- 源稳定性：政府站点走 HTML 列表解析，新浪/东财接口字段可能随版本调整；抓取失败按源跳过，必要时在 `SOURCES` 里换源或禁用。

## 训练

```powershell
# 只检查数据，不加载模型
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.train_lora --dry-run `
  --model D:\Models\Qwen3.5-4B

# 少量样本、2 步冒烟
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.train_lora --smoke `
  --model D:\Models\Qwen3.5-4B

# 正式训练：1 张 8GB 卡，batch=1，梯度累积 8
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.train_lora `
  --model D:\Models\Qwen3.5-4B --epochs 2 --max-length 1024
```

适配器输出到 `data/models/qwen_tuning/qwen35_4b_lora/`。只保存 LoRA，不合并基座。

本机实测：2 步冒烟约 28 秒（约 13.8 秒/微步），显存占用约 7.9/8 GB；正式 139 条 × 2 epoch 约 36 个优化步、1 小时量级。若 OOM，把 `--max-length` 降到 768，或把 `--lora-r` 从 16 降到 8。

## 评估

```powershell
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.evaluate `
  --val data\qwen_tuning\val.jsonl `
  --model D:\Models\Qwen3.5-4B `
  --adapter data\models\qwen_tuning\qwen35_4b_lora `
  --out data\reports\qwen_tuning\eval.json
```

报告包含 JSON 合法率、schema 通过率、分任务通过率和失败样例。**先看 schema 通过率，再看回答质量**；JSON 合法不等于内容正确。

## 接入系统

在 `config/config.yaml`（本机 gitignored）增加任务路由，不动默认 `llm:` 配置：

```yaml
llm:
  tasks:
    kb_qa:
      provider: local
      base_url: "http://127.0.0.1:8082/v1"
      model: "qwen35-4b-lora"
      timeout: 300
    announcement_extract:
      provider: local
      base_url: "http://127.0.0.1:8082/v1"
      model: "qwen35-4b-lora"
    ai_review:
      provider: local
      base_url: "http://127.0.0.1:8082/v1"
      model: "qwen35-4b-lora"
    factor_expr:
      provider: local
      base_url: "http://127.0.0.1:8082/v1"
      model: "qwen35-4b-lora"
```

调用方式：

```python
from qwen_tuning.runtime import TaskQwen

qa = TaskQwen("kb_qa")
result = qa.ask("资料片段：……\n问题：缩量回踩是什么？")
print(result["answer"], result["sources"])

review = TaskQwen("ai_review")
print(review.ask("候选：000001，近5日涨18%，放量滞涨，跌破5日线"))
```

`LLMClient(task="ai_review")` 会优先读 `llm.tasks.ai_review`，没有该段时回退到原有 `llm.local`，因此现有调用方不配置就不会改变行为。

业务侧还有一个总开关 `qwen_tuning.enabled`（`config/config.yaml`，模板见 `config.yaml.template`）：

- `false`：所有现有调用保持原路径；
- `true`：资料库问答走 `TaskQwen("kb_qa")`，本地复核走 `ai_review`，公告抽取走 `announcement_extract`；
- `qwen_tuning.tasks` 可只放行部分任务，例如先只开 `announcement_extract`。

强制走某个任务也可以显式传 CLI 参数：

```powershell
# 公告抽取（需 8082 已启动）
.\.venv\Scripts\python.exe -m factor_discovery text-extract `
  --file data\announcements.jsonl --task announcement_extract

# 因子表达式（生成一个 JSON 因子，再走原有白名单与 IC 门禁）
.\.venv\Scripts\python.exe -m factor_discovery propose `
  --idea "换手率异常放大后未来收益衰减" --task factor_expr
```

## 本地服务

不需要先转 GGUF。`qwen_tuning/serve.py` 直接用 transformers 加载 4-bit 基座 + LoRA，
暴露 OpenAI 兼容的 `/v1/chat/completions`，端口 8082：

```powershell
.\scripts\start_qwen35_lora.ps1
# 或前台
.\.venv-qwen\Scripts\python.exe -m qwen_tuning.serve `
  --model D:\Models\Qwen3.5-4B `
  --adapter data\models\qwen_tuning\qwen35_4b_lora --port 8082
```

健康检查：`http://127.0.0.1:8082/health`。4B 4-bit 约占 4GB 显存，生成一条任务 JSON 约 5~15 秒。

如果需要给 llama.cpp 用，再走可选链路：`merge_lora.py` 合并 adapter 与基座，得到完整 HF 目录，
然后用 llama.cpp 对应版本的 `convert_hf_to_gguf.py` 转 GGUF。当前 Windows 本机没有完整转换脚本，
所以生产接入优先用上面的 transformers 服务。

## 自训练与监视

`self_train_loop.py` 做 35B 教师 / 4B 学生的分时蒸馏：教师出样本 → 停教师 → 学生从当前 best
adapter 续训 → 因子验证集评估 → 晋升或回滚。每轮会写 `run_*/heartbeat.json` 和 `loop.pid`。

`watchdog.py` 盯这个循环：进程没了、心跳超过 `--stall-timeout`（默认 900s）没更新、或连续三轮报错，
就杀掉残留进程树、释放 8081/8082，按原参数重新拉起。

```powershell
# 常驻监视（默认跑到次日 07:00）
.\.venv\Scripts\python.exe -m qwen_tuning.watchdog --until 07:00

# 只看一眼，异常时退出码 1，适合挂计划任务
.\.venv\Scripts\python.exe -m qwen_tuning.watchdog --once
```

状态：`data/reports/qwen_tuning/self_train/watchdog/status.json`；事件：同目录 `events.jsonl`。

### 训练控制

`train_control.py` 是 `control.json` 唯一读写入口，默认值：

```text
paused=false, epochs=2, lr=1e-4, grad_accum=4, min_gain=0.02, samples=12
```

范围：`epochs 1–8`、`lr 1e-6–1e-3`、`grad_accum 1–32`、`min_gain 0–0.5`、`samples 4–64`。
写入是临时文件 + 原子替换；每轮开始读一次，修改下一轮生效。每次变更写 `control_log.jsonl`。
命令行：

```powershell
.\.venv\Scripts\python.exe -m qwen_tuning.supervisor --pause
.\.venv\Scripts\python.exe -m qwen_tuning.supervisor --resume
.\.venv\Scripts\python.exe -m qwen_tuning.supervisor --set lr 5e-5 --set epochs 3
```

### 监督

`supervisor.py` 默认每 30 秒读一次轮次、分数、心跳和 adapter MD5：

- 最近 3 轮权重 MD5 完全相同且未晋升：`epochs+1`，否则 `grad_accum×2`；
- 连续两轮分数下降且累计 >0.05，或本轮低于基准 0.10：`lr` 减半，到底再 `epochs=1`；
- 最近两轮分差 ≤0.01 且都低于基准：`samples+4`；
- 最近一轮晋升：复位默认参数；
- 单轮低于基准 0.20，或连续两条 error：暂停。

决策写 `decisions.jsonl`；已暂停时只观察；同类动作 5 分钟内不重复。

```powershell
.\.venv\Scripts\python.exe -m qwen_tuning.supervisor --run-dir data\reports\qwen_tuning\self_train\run_20261205_0848 --interval 30
```

### 报告存档

`train_archive.py` 每轮生成 `reports/round_NN.md`，含分数、格式/质量、因子表、失败样例、控制参数、
监督决策和工具调用次数。支持：

```powershell
.\.venv\Scripts\python.exe -m qwen_tuning.train_archive --backfill 10
.\.venv\Scripts\python.exe -m qwen_tuning.train_archive --print 40
.\.venv\Scripts\python.exe -m qwen_tuning.train_archive --list
```

### 网页看板（8091，可干预）

```powershell
# 一次拉起 8091 看板、8090 网关和隧道
powershell -NoProfile -ExecutionPolicy Bypass -File qwen_tuning\start_dashboard.ps1

# 只前台起看板
.\.venv\Scripts\python.exe -m qwen_tuning.web_dashboard --host 127.0.0.1 --port 8091 --trust-proxy
```

注意：8090 是对话网关，8091 才是训练看板。首次使用先设置密码：

```powershell
.\.venv\Scripts\python.exe -m qwen_tuning.web_dashboard --set-password
```

启动脚本是幂等的：端口在听、或台账里的进程确实还是它，就只写一条 skip 事件不重复起。
判断“还是它”靠三样东西——台账 `data/logs/launcher_state.json` 里的 `pids` 与
`proc_idents`（pid + 起进程时记的启动时间），加上进程命令行里的
`qwen_tuning.web_dashboard` / `gateway.py` 标记。Windows 会复用 pid，重启后旧的 pid
可能已经属于记事本之类无关进程；这种情况脚本记 `ignore_pid_reused`、清掉旧台账再起一份，
而不是误以为“看板已在跑”一直跳过。要确认某次启动到底为什么跳过，看
`data/logs/launcher_events.jsonl` 最后一轮的 `skip_listening` / `skip_pid_alive(verified)` /
`ignore_pid_reused`。

公网隧道配置为 `qwen.loadingvpn.cc.cd` 与 `qwen-dash.loadingvpn.cc.cd`，都反代到 8091；
是否可达取决于本机和 Cloudflare 状态。未登录访问会跳 `/login`，会话默认 12 小时。
页面每 2 秒刷新状态，30 秒刷新历史/侧链/进度，15 秒刷新控制/报告。

看板顶部有 5 个标签：概览、训练成果、干预训练、报告存档、运行日志。概览是“原有策略 × 模型调优进度”的结论、四张摘要卡和 Qwen 折线；B1/候选明细、每轮因子、侧链、因子组合实验室在训练成果；控制台可暂停/继续/改 `epochs/lr/grad_accum/min_gain/samples`；报告可点开 Markdown。组合实验室支持拖入/点选 2–6 个因子，按 `mean/mul/diff/gate` 合成并跑现成回测，同一时间只跑一个，240 秒超时。接口与字段见[训练监督与网页看板](../docs/训练监督与网页看板.md)。

### 策略调优进度口径

`strategy_progress.py` 只做聚合，不改策略：

- 原策略 B1：`reports/b1_original_amv_frozen_folds_20260905.json` 三折，年化 -6.85% / -5.90% / -7.28%，全为负；
- ML 链路参考：120 股 2024–2025 年化 13.05%，README 明确说不作策略结论；
- 候选因子：样本内 top5 年化 19.62%，2026 样本外 top5 -1.96%，未通过；
- Qwen：当前基准 0.9042，晋升门槛 +0.02。

### 当前状态（2026-12-05 19:10）

- 已完成 45 轮，**可比口径晋升 0 轮**；第 41 轮 0.8692、第 42 轮 0.8917、第 43 轮 0.6417、第 44 轮 0.9042、第 45 轮 0.9042（与基准同分，965.8 秒），均未过线。前 14 轮是旧评测口径（schema=1.0、无 `baseline_score`），`promoted` 字段不可比；有基准评分的 31 轮才是 0 晋升，最高 0.9042，其中 22 轮与基准同分。
- 第 43 轮在 18:21:16 触发暴跌熔断；18:23:07 人工降档恢复（`lr=5e-5`、`epochs=1`），18:26:16 与 18:31:16 又对同一第 43 轮重复熔断（监督缺陷，未修），18:31 人工确认解除（`control.json` v19 `paused=false`）；第 44、45 轮照常跑完并记录。
- `round_44.md` 自动钩子未生成，18:45 已用 `train_archive --backfill` 补出（3561B）。
- **算力调度已改（19:09）**：停止 24 小时连跑，`control.json` v20 置 `paused=true`，watchdog、supervisor、训练循环与老师 `llama-server` 全部停止，显存从 3923MiB 降到 86MiB、GPU 利用率 0%。改为夜间窗口：`scripts/night_train.ps1` + 计划任务 `AStock-Qwen-NightTrain` 每日 02:00 启动，最多 8 轮、`--until 04:00`，窗口外执行直接退出，窗口内不启动 watchdog/supervisor（前者会无视 `paused` 反复拉起，后者有重复熔断缺陷）。理由是 31 轮 0 晋升、22 轮同分，继续连跑的边际收益接近零，白天显存应留给样本外验证。
- 报告 40+ 轮可列可读；8091 三个接口已带 Cookie 实测。
- 本轮 105 项分组测试通过（含组合实验室 8 项）；全量 `pytest tests` 未跑完，不能宣称全量通过。
- 工具线：第 43 轮 `mode=json calls=0 degraded=True`，第 44 轮 `mode=native calls=0 degraded=False`；**第 45 轮首次出现真实 `tool_calls` 4 条**，`factor_history` / `tdx_quote` / `tdx_kline` / `validate_factor` 全部 `ok=true`，`native`、未降级。但该轮得分仍是 0.9042，说明“用上工具”没有转成“写得更好”，评分口径还分不出工具带来的差异。

## 边界

- 8GB 显存 + 4B 4-bit 只能小 batch；`max_length` 先控制在 1024，OOM 就降到 768。
- 当前数据量小、`kb_qa` 偏多，容易过拟合；正式训练前应补公告、复核、因子三类样本。
- 特调不能替代资料库检索：公告抽取和问答仍应带原文片段，避免模型编造。
- 评估集与训练集同源，指标只能看格式与基本行为，不能证明泛化。
- 不接实盘、不自动改策略参数；模型输出仍需现有门禁和人工复核。
- “0 晋升”是当前事实，不是训练失败就一定要调参：也可能是指标区分度、样本量或任务定义的问题。
- 工具线失败会自动降级；不能把 `degraded=true` 的轮次说成“老师用了真实数据”。
