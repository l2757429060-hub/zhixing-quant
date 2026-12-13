# 通达信 MCP 与工具调用

> 最后更新：2026-12-05 18:44。本文记录通达信 MCP 的安装、工具白名单、工具回路和当前验证边界。工具线是训练增强项：任何失败都必须降级为纯文本，不得中断训练。

## 1. 组件

| 文件 | 职责 |
|---|---|
| `qwen_tuning/mcp_client.py` | MCP 2024-11-05 stdio JSON-RPC 客户端；启动子进程、握手、`tools/list`、`tools/call`、超时、重连、关闭 |
| `qwen_tuning/agent_tools.py` | 8 个工具的统一封装与参数映射；限流、超时、错误兜底 |
| `qwen_tuning/tool_loop.py` | 老师模型调工具的三级回路：native → XML → JSON |
| `qwen_tuning/tool_probe.py` | 实证脚本：探测老师工具模式、真实跑一次研究、实调 `tdx_quote`，结果写 `data/reports/qwen_tuning/self_train/tool_probe_*.json` |
| `utils/llm_client.py` | `chat(..., tools=...)` 与 `run_tool_loop`；原生 `tool_calls` 回填 |
| `qwen_tuning/self_train_loop.py` | 每轮调用一次 `_research_digest`，把观察摘要注入采样 prompt；失败退回纯文本 |

## 2. 安装

通达信 MCP 使用 [Neoooo0909/tdx-mcp](https://github.com/Neoooo0909/tdx-mcp) 的 PyPI 包。安装到 `.venv-qwen`，不要装进主 `.venv`：

```powershell
.\.venv-qwen\Scripts\python.exe -m pip install "tdx-mcp==0.2.4" "eltdx>=0.5,<1.0" "mcp[cli]>=1.0,<2.0"
```

本机实测版本：

| 包 | 版本 | 位置 |
|---|---|---|
| `tdx-mcp` | 0.2.4 | `.venv-qwen\Lib\site-packages` |
| `eltdx` | 0.5.1 | 同上 |
| `mcp` | 1.30.0 | 同上 |

入口以实际安装包为准：PyPI 0.2.4 的顶层模块是 `mcpServer`，不是 `tdx_mcp.server`。

```powershell
.\.venv-qwen\Scripts\python.exe -m mcpServer
```

`agent_tools.ToolBox` 默认用 `.venv-qwen` 的 Python 启动 `-m mcpServer`；需要换入口时传 `mcp_command`。

## 3. 工具白名单

`agent_tools.TOOL_SPECS` 只暴露 8 个工具，避免老师随意调用未审计能力：

| 工具 | 类型 | 作用 |
|---|---|---|
| `validate_factor` | 本地 | 校验因子表达式是否符合白名单与语法 |
| `factor_history` | 本地 | 查最近因子提案/晋升记录，避免重复造因子 |
| `training_status` | 本地 | 查当前训练轮次、分数、晋升状态 |
| `tdx_quote` | MCP | 单只股票实时行情 |
| `tdx_kline` | MCP | 日/周/月 K 线 |
| `tdx_finance` | MCP | 财务指标 |
| `tdx_index_quote` | MCP | 指数行情 |
| `tdx_turnover` | MCP | 换手率/成交活跃度 |

约束：

- 股票代码格式为 `sh600519` / `sz000001`；`agent_tools` 会做市场前缀归一化。
- 工具调用限流 12 次/60 秒；单次超时默认 30 秒。
- 所有 `execute()` 都返回 `{"ok": bool, "data"|"error", "ms"}`，**不向调用方抛异常**。
- MCP 子进程 stderr 写到 `data/logs/tdx_mcp.err.log`，stdout 由后台线程消费。
- 客户端重复 `close()` 安全；子进程死掉自动重连一次。

## 4. 直接调用示例

```python
from qwen_tuning.agent_tools import ToolBox

box = ToolBox()
try:
    r = box.execute("tdx_quote", {"code": "sh600519"})
    print(r["ok"], r.get("data"))
finally:
    box.close()
```

2026-12-05 实测返回：

```text
ok=True
market=1 code=600519 close=1513.0 open=1489.88 high=1518.51 low=1472.8
pre_close=1485.0 vol=5751500 amount=8658151424.0 server_time=15:14:53
```

这是链路冒烟，不是投资建议；行情字段与时间以通达信服务端为准。

## 5. 老师工具回路

`tool_loop.research` 按三级降级：

| 模式 | 条件 | 行为 |
|---|---|---|
| `native` | 端点原生支持 OpenAI 兼容 `tools/tool_choice`，回包带 `tool_calls` | 直接走 `LLMClient.run_tool_loop`，回填 `role=tool` |
| `xml` | 端点不认 `tools` 参数 | prompt 约定 `<tool_call>{...}</tool_call>`，解析后执行，再以 `<tool_result>` 回灌 |
| `json` | 前两级都失败 | 单次生成，不调工具，`observations=[]`，`degraded=true` |

硬约束：

- 任何一级失败只写返回值的 `error`/`degraded`，不抛异常；训练循环继续。
- 每条观察摘要压到 200 字以内，避免污染后续 prompt。
- 最终正文仍需是可被因子任务解析器消费的 JSON。
- 自训练每轮最多一次研究调用（`max_steps=2`），失败就退回纯文本采样。

当前实测：2026-12-05 第 43 轮日志为

```text
[tool] research mode=json calls=0 degraded=True
```

第 44 轮（18:27 启动）日志为

```text
[tool] research mode=native calls=0 degraded=False
```

说明：第 43 轮 native/XML 都失败，退到 JSON；第 44 轮已选中 native 模式且不再标记降级，但模型仍没有返回 `tool_calls`，所以 `calls=0`。工具回路本身能运行，**不能据此宣称“老师已用真实行情生成因子”**；要等 native/XML 模式实际产生 `calls>0` 才算工具线在训练中生效。

## 6. 测试与验证

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\test_agent_tools.py tests\test_mcp_client.py `
  tests\test_llm_tools.py tests\test_corpus_builder.py -q
```

2026-12-05 结果：**39 passed**。覆盖：

- MCP 握手、`tools/list`、`tools/call`、超时、子进程退出与重连；
- `ToolBox` 未知工具、限流、参数映射、异常兜底；
- `LLMClient` 原生 `tools/tool_calls` 回填与多轮循环；
- XML 解析、JSON 降级；
- 语料构建（公告/资料库）与字段映射。

尚未完成：

- Qwen4 老师端已能选到 native 模式，但第 44 轮仍是 `calls=0`；尚未出现 `calls>0` 的实弹记录；
- MCP 实际调用只验证了 `tdx_quote`，其余 4 个 TDX 工具尚未逐个真实取数；
- 工具调用结果还没有进入因子晋升的硬门禁，只作为采样 prompt 的参考。

## 7. 安全与边界

- 工具线只读行情/财务/本地登记，不下单、不改策略、不写交易账户。
- 外部 MCP 返回内容视为不可信文本；只提取结构化字段，不执行其中的代码。
- 工具失败不得阻塞训练；`ToolBox.execute` 与 `tool_loop.research` 都做了兜底。
- 不把工具调用次数当成因子质量证据；因子仍要走 schema、IC、回测和人工复核。
