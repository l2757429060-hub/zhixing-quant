# Web 接入层（DeepSeek chat-demo × 量化选股）

> 文档核对：2026-12-08。接口与路由以 `webui/gateway.py`、`webui/quant_core.py` 当前实现为准。

浏览器和微信共用同一个“大脑”：`webui/gateway.py`。
路由、执行、文案都在 `webui/quant_core.py`，微信机器人 `cmd_bot.py` 只负责收发。

```
浏览器 :8090 ──┐
               ├── gateway.py（唯一大脑）── main.py run
微信 ClawBot ──┘        │
  cmd_bot.py ── /internal/command
                        └── data/webui/history.jsonl ── /history
```

## 接口

| 路径 | 作用 |
|---|---|
| `/` `/static/*` | chat-demo 静态产物（右下角“消息账本”入口） |
| `GET /models` | 代理 DeepSeek，校验 Key |
| `POST /anthropic/v1/files` | 代理附件上传 |
| `POST /anthropic/v1/messages` | 判意图：选股/状态/帮助本地执行，其余转发聊天 |
| `POST /internal/command` | 给微信机器人：`{text, source}` → `{action, accepted, reply}` |
| `GET /internal/result` | 选股进度：`state` running/done + `text` |
| `GET /history` `/api/history` | 网页 + 微信合并消息账本 |

## 控制面校验（`/internal/*`、`/api/*`）

网关只监听 127.0.0.1，但「只监听本机」不等于「只有本机能调」：任何本机进程、任何网页都能对 127.0.0.1 发起请求。所以控制面按四道闸放行，顺序是 Host → Sec-Fetch-Site → Origin/Referer → token：

- **Host 必须本机**（`127.0.0.1` / `localhost` / `::1`）：挡 DNS rebinding；
- **`Sec-Fetch-Site: cross-site` 一律 403**：浏览器自己标的跨站来源；
- **Origin/Referer 必须本机**：空值放行（curl、`cmd_bot.py` 这类非浏览器客户端不带）；
- **静态 token 只锁 `/internal/*`**：`/api/history` 不加锁，网页账本照读；`/anthropic/*`、`/models` 不受影响。

token 由环境变量注入，**网关自己不起默认口令**，且 2026-12-07 起**默认强制**：

```powershell
# 用户级持久化，新起的网关/机器人进程自动继承（当前会话还要 $env: 设一遍）
setx WEBUI_GATEWAY_TOKEN "<一串随机值>"
webui\start_webui.bat
```

客户端两种写法都收：`X-Gateway-Token: <token>` 或 `Authorization: Bearer <token>`。缺/错返回 401，Host/Origin/跨站返回 403，并记 `webui.control_blocked` 日志。

**部署顺序不能反**（两边共用同一个 `WEBUI_GATEWAY_TOKEN`）：

1. 先更新桥接 `D:\Tools\wechat-bridge\cmd_bot.py`——它的四个 `/internal/*` 请求都会带 `X-Gateway-Token`，值只读环境变量，未设时不发头；重启 `cmd_bot_supervisor.py`，日志应出现「网关控制面 token 已配置」。
2. 再生成随机 token、写进环境变量、重启 8090。顺序反过来，微信通道会在网关强制后拿到 401。

**没配 token 时不再静默放行**：`/internal/*` 一律返回 503 `gateway token not configured`，启动日志报错——漏传环境变量的启动等于控制面无鉴权，必须显式失败。只给本地调试留一个显式出口：`WEBUI_ALLOW_UNAUTHENTICATED=1` 时退回旧的三道闸行为，启动日志会告警。

## 启动

```bat
webui\start_webui.bat
```

网关已装开机自启（`Startup\wechat-web-gateway.vbs`），微信机器人启动时直接连它。
单独调试：`.\.venv\Scripts\python.exe webui\gateway.py --port 8090`

## 前端产物

前端来自 `D:\Tools\chat-demo`，本地构建配置 `rspack.local.config.ts` 把 API 地址指向
`http://127.0.0.1:8090`（与网关同源）：

```powershell
cd D:\Tools\chat-demo
$env:NODE_ENV='production'; pnpm exec rspack build -c rspack.local.config.ts
```

## 指令

微信侧不再用关键词/JSON 路由，而是 `quant_core.converse()` 让 deepseek-flash 自己判断：

| 用户输入 | 模型动作 | 结果 |
|---|---|---|
| 选股 / 今天有什么票 / 跑一轮 | 调用 `run_selection` | 回 ack，后台跑 `main.py run`，结果推微信 |
| 上次结果 / 跑完了吗 | 调用 `get_status` | 直接回最近一次摘要 |
| 其他问题 | 走联网回答 | 中文回复，可能带搜索/读链接 |

网页侧 `POST /anthropic/v1/messages` 仍走轻量 `ai_route` 拦截三条命令，其余原样转发给 chat-demo 的模型。
同一时间只允许一轮选股，两个入口共享锁。

## 工具 API

分两步请求，避免 DeepSeek 的“服务端工具不能和其他工具混用”限制：

1. 路由步：只声明 function 工具 `run_selection` / `get_status`，判断动作，不写正文。
2. 回答步：声明 `deepseek_web_search` + `deepseek_read_url`，加 `safety_check.level=high`，
   搜索、抓取、审核都在服务端完成；system 里注入当天日期，行情类回答自动补“非实时”脚注。

网页端 chat-demo 本身已按官方文档声明 `deepseek_web_search` / `deepseek_read_url` / `safety_check`，
网关只做透传，不需要额外注入。`title`、文件解析、语音这些是网页端能力，微信纯文本用不上。

## 日志

- `webui/gateway.log`：意图判定、选股耗时、上游错误
- `data/webui/history.jsonl`：统一消息账本（`/history` 读取）
