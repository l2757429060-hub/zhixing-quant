# 值班调度 SOP（每小时一次）

这不是脚本巡检——`ops/patrol.py` 每 3 小时跑一次，管的是机器层面。这份 SOP 管的是
**统筹**：看一眼整个盘子在不在转，缺的补上，错的拨回来，坏的报出来。

## 0. 先站对地方

执行环境必须是 `client:582478:2987790058932232`（D 盘仓库所在）。若当前是 `vm`，
先 `manage_environment switch` 回来，再动任何命令。

## 1. 三分钟采集（固定顺序，别换）

```powershell
cd D:\Projects\a-share-quant-selector
.\.venv\Scripts\python.exe ops\patrol.py          # 自带修复：复活/催醒/补货/回收死槽
.\.venv\Scripts\python.exe ops\dispatcher.py --status
.\.venv\Scripts\python.exe ops\board.py list
```

`patrol` 退出码：0 正常｜1 有动作已处理｜2 需人看。

## 2. 判定

### 🔴 要人（写清楚、推微信、给兜底建议）

- `patrol` 连续两次 rc=2 且原因是同一件事
- 在跑任务 `claimed_at` 超过 2 小时没动静（可能是卡死；**不自动 release**，先看它 note 里写到哪一步）
- 台账出现当日 `backfill≠0` 的记录（当日 backfill 锁应该挡住；出现说明有人绕过入口直写）
- 今日预算耗尽，但还有未跑的硬时点任务（22:30 前瞻、04:10 蒸馏）
- 出现「两个来源写同一份真源」的迹象（比如两个脚本同时写同一天的台账）

### 🟠 直接修（不用问，修完记一行）

- 派工器死 → patrol 已复活；确认 pid 变了、心跳是新的
- 槽位没满且有可干 → patrol 已催醒；**10 分钟后回看**，还空就手动 `ops\.dispatcher_wake` 再 touch 一次
- 可干 0 且一堆 defer 到几小时后 → 拆准备件：写核对脚本、造坏样本、拿历史数据干跑，
  验收口径定死「原任务到点后只需跑一条命令」
- 僵尸 git 写锁（>900s 且持有 pid 不在）→ 删 `ops\.git_write.lock`
- 同一 task id 多条 → 保留最早一条，其余 `queue.py drop`

### 🟡 只记录，不动手

- 可干为 0 但 defer 到 4 小时外的 pending ≥ 6 条 —— 供给堆在晚上
- 今日完成里 P5 占比 > 30% —— 在刷边角料
- 任务耗时 P90 > 30 分钟 —— 有长任务在占槽

### 🟢 正常

一行结论 + journal，不做任何动作。

### 逐 tick 决策归口（用户 2026-12-07 要求，每轮必做）

用户原话：「每次运维统计每个 tick 需要我做决定的事，以及需要你自动帮我做决策的事」。
所以每轮都要把在跑/排队的活分两堆摆出来，不许混着报：

```powershell
.\.venv\Scripts\python.exe ops\tick_triage.py            # 人读
.\.venv\Scripts\python.exe ops\tick_triage.py --json     # 机器读
```

- **A 需你拍板**：碰 `strategy/` 生产代码、生产参数、实盘、花钱、删历史数据，
  文案里写明「等拍板 / 需人看 / 请示 / 待定」，或 backlog `status=blocked`。
  报问题 + 选项 + 代价，**不替用户选**。
- **A 类的固定前置动作（2026-12-07 用户新规）**：能跑数的先做 A/B 对照并审计
  （同窗口、同股票池、同策略，只变一个口径），
  **一方明显更优时先报告用户，由用户定夺，不自动改默认值**。
  实验开关只加不翻：`sizing_base` / `fuse_mode` 默认保持原口径，
  证据不足就继续挂 blocked，不许「先改了再说」。
- **B 我自动拍**：运维改进、测试、文档、报告、研究、补位、排期、口径修正。
  依据是用户给的授权「运维改进类改动无需事前确认，直接自动落地」；
  报「决定了什么 + 依据 + 实测结果」，不问「要不要做」。
- 归口结果已并进 `patrol.py` 的渲染（`拍板 需你 n｜我自动 m` + 逐条 ▲），
  值班回复照抄这一段，别自己重新归类。

## 3. 时点表（每次都要扫一眼，错过比槽位空更严重）

| 时点 | 该发生什么 | 判据 |
|---|---|---|
| 09:25 前 | 开盘前预检 | `reports/forward_preflight_2026-12-08.md` 一类文件今天更新过 |
| 15:05 后 | 收盘后管线 | `data/reports/selections/` 有今天的归档；gate 日志有当日行 |
| 22:30 后 | 前瞻链落盘 | `forward_ledger_daily.py stats` 今天有 `backfill=0` 的记录 |
| 02:00 后 | 夜训 | `data/reports/qwen_tuning/self_train/` 有新轮次目录 |
| 04:10 后 | 蒸馏窗口 | `data/logs/distill_window.log` 尾部有今天的「本次新增 N 条，累计 M/2000」 |

时点过了却没动静 = 事故，优先级高于「槽位没满」。

## 4. 动作边界（硬线，越了就是事故）

- 不改 `strategy/` 生产代码；实验只进 `strategy_lab/`
- 不改生产参数、不删历史数据、不碰实盘
- 不 `git checkout` / `git clean` 清未提交改动
- 提交前 `python ops\gitlock.py acquire --wait 300 --by m-main`，完事 `release`
- 碰 `reports/decisions_log.md` 前先 `git grep <关键行> HEAD`，它常被别的 tick 一并提交带走

## 5. 留痕

每小时一条：

```powershell
.\.venv\Scripts\python.exe ops\journal.py log --action patrol_hourly --detail "<时间｜槽位 n/8｜可干 n｜今日完成 n｜结论>"
```

异常另写 `reports/decisions_log.md`，带时间、判据、做了什么。

## 6. 输出规格

- 🟢：一行 —— `07:05 槽位 8/8｜可干 6｜今日完成 247｜OK`
- 🟠：修了什么 + 修完的实测状态（别只报动作，要报结果）
- 🔴：是什么 + 我做了什么兜底 + 需要用户做什么
- 每天 **22:00 那条**额外给「今日小结」：完成数 / 唤起数 / P5 占比 / 最慢任务 / 明日硬时点
