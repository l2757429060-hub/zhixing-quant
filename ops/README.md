# ops —— 持续优化回路

这份目录不是业务代码，是"让 agent 一直有事可做、且不会互相踩"的调度层。

> **2026-12-07 起协作先读 `ops/COLLAB.md`，再跑 `python ops/collab.py status`。**
> 设备、六车道、派工清单、单点审计与接手胶囊，从这一层统一读；不要再分别读
> `platform_hub`/`cli_router`/`dispatcher`/`round`/`worklog`/`swarm` 各猜一半。

## 为什么不是"更勤的定时任务"

定时任务只是唤醒手段，真正决定能否"一个接完下一个"的是三件事：

1. **有队列**：任务不靠人临时想，落成条目，做完打勾，随时可查。
2. **有互斥**：同一时刻只允许一个任务 in_progress，文件重叠的任务不发放，避免两个 agent 同时改一个文件。
3. **有补货**：队列空了要能从仓库现状自动生成新条目（缺报告、异常日志、事故未闭环），否则第二天就空了。

2026-12-06 补第四条：**有方向**。

实测发现前三条早就齐了——`AStock-Watchdog` 每 5 分钟跑一次 `refill`，`watchdog.log` 的 16 行里 12 行是 `+N`。可 40 条已完成里 13 条是"为 qwen_tuning/xxx 补单测"，26 条人工，1 条蒸馏，**没有一条缩短"这套系统到底赚不赚钱"的判决距离**。
也就是说：补货一直在发生，但灌进去的是最容易量产的那种活。加更多定时器只会放大这个问题。

所以供给侧拆成两层：

| 层 | 文件 | 回答的问题 | 产出特征 |
|---|---|---|---|
| 探测层 | `refill.py` 的 8 个探测器 | "哪里坏了" | 有限、会收敛，健康时 +0 |
| 目标层 | `backlog.json` + `plan.py` | "下一步该往哪走" | 按 tier 排序，做完一条少一条 |

`refill` 先跑探测器（救火优先占名额），再按 floor 从 backlog 补到 floor 条（默认 `max(3, 并行槽位数)`，q-204；槽位读 `ops/.dispatcher_slots.json`，读不到按 8）。两层各跑一次 `apply_candidates`，互不抢预算。

## 一次 tick 的标准流程（派工器/定时任务触发，一次 run 内连续作业）

```
python ops/handoff.py brief        # 开工前：上一位干了什么、卡在哪，别重复劳动
读 GOAL.md                        # 这条该不该做、先做哪条
python ops/queue.py stats          # 看有没有卡住的
python ops/queue.py due            # 今天还没跑的定时职责（daily/weekly/monthly/ledger/modeltrain）
python ops/queue.py next           # 拿优先级最高的可认领任务
python ops/queue.py claim --id q-XXX --by tick
# ……干活，跑测试，提交推送……
python ops/queue.py done --id q-XXX --note "改了什么、证据是什么"
python ops/queue.py refill         # 探测器 + backlog 一起补
读 GOAL.md                        # 收尾前：今天的算不算进展、下一条按 tier 挑
```

v2 起不再「一个 tick 只做一个」。定时任务最短间隔 1 小时，所以跑得勤不如跑得深：
**一次 run 内一个接一个做，直到队列空或用满 50 分钟**。并行按 `files` 独占切包，
`.git` 写操作收归单一 owner（并发 `git add` 会踩索引）。见 `AUTONOMY.md` §1.5。

`next` 返回 `EMPTY` 时，说明真的没活了：跑一次 `refill`，还是空就直接结束这次 tick，不要为了"看起来在忙"去改没必要的代码。

## 队列字段

| 字段 | 含义 |
|---|---|
| `priority` | 1 最高。1=故障/数据错误，2=可靠性，3=功能，4=整理 |
| `files` | 独占文件清单。与在跑任务重叠时不发放 |
| `accept` | 验收口径。写不出验收口径的任务不该进队列 |
| `status` | pending / in_progress / done / failed |
| `note` | 关闭时写清证据，不写"已优化"这种空话 |

## 待办池（`ops/backlog.json` + `ops/plan.py`）

backlog 是队列的上游，只放**有明确验收口径、且指向目标**的活。

四条 tier，小的永远排前面：`t1_evidence`（盈利证据链）→ `t2_alpha`（alpha 质量）→ `t3_model`（训练-晋升死锁）→ `t4_infra`（工程底座）。
tier 不是装饰：它决定了队列满员时谁先被灌进来，也决定了报表里"我们在忙什么"能不能对得上"系统赚不赚钱"。

```
python ops/plan.py stats            # 待办池分布（按 tier / 状态）
python ops/plan.py health [--floor N]  # 缓冲体检：可立即发放的条目够不够；LOW 时退出码 1
python ops/plan.py list [--all]     # 逐条看，queued 会标出对应队列 id
python ops/plan.py add --title "..." --goal t2_alpha --accept "..." [--files a.py]
python ops/plan.py fill [--floor N] [--max 8] [--dry-run]
python ops/plan.py sync             # 队列关闭状态回写 backlog
```

**缓冲线（2026-12-06 断供教训）**：池子常年保持 ≥floor 条「可立即发放」的 open 条目；
floor 默认 `max(3, 当前并行槽位数)`（2026-12-07 q-204，槽位读 `ops/.dispatcher_slots.json`，
读不到按 8），`health` 的 LOW 判定与 `fill` 的补货目标同源，不再一处 3 一处 8。
19:43 最后一条 tick 收工后池子 open=0、仅剩两条 defer 到明天，派工器正常，但连续 42 分钟
「可干 0 条」——断供比跑得慢更贵。tick 收尾必须跑 `plan.py health`，LOW 就从 GOAL §6 拆
带 accept 的待办补齐差额，再 `queue.py refill`。

**「可立即发放」现在也看队列自己的 `defer_until`（2026-12-07，q-171）**：只数 backlog 的
`not_before` 会把「已补进队列、但 defer 到今晚 22:35」的活算成 buffer。实测 01:58 时
`health` 报 `6/3 OK`，同一时刻 `queue.py next` 返回 `EMPTY`——假 OK 比 LOW 更贵，因为它让
「没活可干」看起来像「有 6 条在路上」。所以 `ready_queued` 要求：队列任务 `pending`、
backlog `not_before` 已到、**队列 `defer_until` 已到**（缺省视为可发）；未到点的会单独
打印成「defer 未到点 N 不计」。

自动补货不用额外定时任务：`AStock-Watchdog`（每 5 分钟）→ `queue.py refill` → 探测器 + `plan.plan_supply`。

**临时探针的口径（2026-12-07，q-442）**：排查时留在根目录的 `tmp_*.py` / `tmp_*.json|md|txt|log` /
`.q*_dump.py` 一律进 `.gitignore`（不再弄脏 `git status`），处置只有两条路：

- 值得复用的**转正**到 `scripts/` + `tests/`（例：journal 并发压测 → `scripts/journal_stress.py`，
  `python scripts/journal_stress.py` 默认 4 进程×400 行、新旧两臂对照，rc=2 表示新臂回归、rc=3 表示对照组没拉开差距）；
- 一次性结论已进报告的**移入** `automation_tmp/`（已忽略、移动可逆，不等于删除），并在任务 note 写清移动前后清单。

`_d_tmp_scripts` 同时改成幂等：`refill_key = tmp-scripts:<文件集合 sha1 前 8 位>`，同一集合 24h 内只补一次，
集合变化才算另一件事；冷却期按候选自带的 `cooldown_days` 走（缺省仍是全局 7 天）。
此前它只看「有没有 `tmp_*.py`」、验收又不许删文件，形成 q-225→q-439→q-448 的重复补货循环。

状态机：`open` →（进队列）`queued` →（队列 done）`done` / （队列 failed）回 `open` 并累加 `fails`；连续 3 次失败转 `blocked`，不再自动灌，等人工（AUTONOMY §4）。

两条护栏，防止待办池变成许愿池：

- `add` 拒绝没有 `--accept` 的条目——写不出验收口径就判定不了做完，不做。
- `plan_supply` 受 floor 约束（队列里可发放待办 ≥floor 就不补；floor 默认 `max(3, 并行槽位数)`），并且跳过 `files` 与在跑/在排任务冲突的条目。

## 硬规则

- 一个运行单元（同一 owner）做完再换；同一时刻同一批文件只归一个 owner，避免并发踩同一份文件。
- 认领后 90 分钟没关闭会被自动回收为 pending（`stale+1`），避免卡死队列。
  **2026-12-07 起先探认领者**：`claim` 记 `holder_pid`（从 `.dispatcher_slots.json`
  按 `--by tick:q-162` 取 tick 宿主 pid），90 分钟线上还活着就延租到 120 分钟
  （记 `lease_renewed`），进程已退出才回收；没有 pid 的旧记录按 120 分钟硬线。
  `python ops/queue.py reclaim --dry-run` 可先看「谁会被回收、谁该延租、pid 是否存活」。
- `failed` 不是终点：同一任务连续失败 3 次，写进 `reports/incidents.md` 并停止重试。
- 所有改动受 `AUTONOMY.md` 授权模型约束；请示区（花钱/实盘/删历史数据/改 `strategy/`/改红线）不许进队列自动执行，只能由人决定。
- 队列文件 `ops/queue.json` 只由本脚本读写，不要手工编辑。
- **云端同步是收工判据**（`ROUND_PROTOCOL.md` §13）：本地有、云端没有 = 未完成。`commit` 不算完，`push` 才算完；推送失败必须进 `data/outbox/push/` 重试，**不许用「远端 blob 一致 / push_guard 没报错」冒充提交历史同步**（2026-12-07 实测 `HEAD...origin/main` = 464/468，464 个提交只在单机，就是被这个假象盖住的）。
- **数据按「丢了能不能重来」分层，不按大小拍脑袋**（§13.2）：L0 凭证（`data/decisions/`、`data/rounds/`、`reports/`、`artifacts/`）必进 git；L1 证据周归档；L2 可再生产只入清单；L3 不可再生必须进云端归档。`ops/data_manifest.json` 是唯一事实源，进 git 的是清单不是 24.3 GB 数据本身。新增 `.gitignore` 白名单必须走台账。
- **克隆可跑是常备能力，不是一次性验收**（§13.5/§13.7）：每周 `scripts/clone_drill.py` 在临时目录真克隆→`bootstrap.ps1`→核心单测→`plan.py status`，任一步失败即 `CLONE BROKEN`，优先级高于任何研究任务。新增硬编码绝对路径、依赖仓库外状态（`.venv`/`D:\Tools\*`/计划任务）、把必要文件留在 gitignore 里，都算对可克隆性的回归。

## 常备检查脚本

| 脚本 | 时机 | 作用 |
|---|---|---|
| `preflight_night.py` | 02:00 窗口**开跑前** | 任务/脚本/双环境依赖/模型路径/控制面/显存/磁盘，把会让窗口静默空转的条件前置拦下。不加载模型。退出码 0 全过 / 1 有阻断 / 2 仅告警 |
| `check_night.py` | 04:10 窗口**跑完后** | 轮数是否超限、是否 04:10 前退出、`paused` 是否写回 true；只认 02:00~04:10 启动的 run |
| `check_reports.py` | 任意 | 报告目录编号连续性、重号、0 字节 |
| `distill_window.ps1` | 每日 04:10（计划任务 `AStock-Distill-Window`，150 分钟上限） | 起 35B 老师 → 有界蒸馏 → 停老师；02:00–04:10 或训练进程仍在跑时拒绝起跑（exit 3）；每次落 `data/logs/distill_window_runs.jsonl` 记 done_before/after/added |
| `jobs/night_train.py` | 计划任务 `AStock-Qwen-NightTrain` 每天 02:00（经 `scripts/night_train.ps1` shim 进入） | 夜间窗口的判断与控制全在这里：窗口判定、`--if-due`、模式选择（周一 12 轮 / 其余 8 轮）、预检、`model_load_gate`、解除/恢复暂停、有界训练、收尾哨兵。`--dry-run` 只打印动作清单，`--validate` 是原 `-Validate` 语义 |
| `watchdog.py` | 每 5 分钟（计划任务 `AStock-Watchdog`） | 机械巡检：8091 掉线自动拉起、跑一次 `refill` 补货、算蒸馏停滞小时数、写 `data/logs/system_health.json`；每小时最多一次 `push_guard --status`，本地 HEAD tree 与远端 main tree 不一致就写 `push.state=diverge / warn=true`（只报，不自动 push、不自动 revert）。不调 LLM、不碰 GPU；判断类工作（改代码/跑测试/定结论）仍归 agent |
| `commit_scale.py` | 每次提交前（或 pre-commit 钩子） | AUTONOMY §4.1 提交规模的唯一口径：按类目判业务/支撑/生成物上限，超限 rc=3 要求拆批；`audit` 可盘点历史越线，`install-hook` 把它装成 `.git/hooks/pre-commit` |
| `decisions.py` | 每次要写 `reports/decisions_log.md` 时 | 只追加写入口：时间戳取系统时钟（`--at` 晚于系统时钟 2 分钟直接拒写，`--transcribed` 标转录）、文件锁串行化并发追加、末行缺换行先补；历史行一个字节都不改 |
| `sync_guard.py` | 每次提交后 + watchdog 每 30 分钟轻量 | §13.0 三判据（C1 提交历史 / C2 工作树净空 / C3 数据可寻址）分级输出；`push` 失败进 `data/outbox/push/`、`retry` 每 15 分钟重试、24h 未成功升级。退出码 0 达标 / 1 可自愈 / 2 需人工 |
| `data_guard.py` | 每日 + 每周归档 | `scan` 生成 `ops/data_manifest.json`（L0-L3 分层 + sha256 + irreplaceable + backup_ref）；`verify` 查漂移与未归档；`archive` 打 L1 周包并把不可再生小样本上云 |
| `scripts/clone_drill.py` | 每周一次 | §13.7 克隆体检：临时目录真克隆 → `bootstrap.ps1` → 核心单测 → `plan.py status`，落 `data/probe/clone_drill_<ts>/` + 结论 `CLONE OK\|BROKEN`；失败记 `EVT=clone_broken` 并标红 |
| `scripts/forward_outage_replay.py` | 数据源断档 / 台账幂等回归时 | 落盘器三档 + 真机回放；`--ledger-out DIR` 读真 CSV/归档、台账写 DIR/mirror（生产台账 sha 不变）；`--repeat N` 对**同一个镜像**连跑 N 次 `record`，断言第 1 次 `written`、第 2..N 次 `already_present`、临时台账仍 1 行、hash verify 仍通过。演练口径见 `reports/ledger_idempotency_drill.md` |

`scripts/night_train.ps1` 现在只是 shim：把六个 switch 翻译成 `python -m ops.jobs.night_train` 的参数并透传退出码。想复跑窗口逻辑（含 WSL/Linux），直接调 Python 模块即可，不必再读 PowerShell。`ops/preflight_night.py` 已同步改成检查该模块里的闸门顺序与 `.venv-qwen`，不再靠正则匹配 ps1。

## 两段频率（2026-12-06 起，cron 已删除）

两条 agent 定时任务（:25 / :55）原先绑在云电脑上，那台机器没有本仓库，唤起了也干不了活，2026-12-06 已删除。现在只有两段：

| 频率 | 谁 | 干什么 |
|---|---|---|
| 5 分钟 | Windows 计划任务 `AStock-Watchdog` | 探端口→掉线拉起、补队列、算蒸馏停滞、写健康快照（无 LLM） |
| 常驻（60 秒轮询） | `ops/dispatcher.py --loop` | 空闲且有可干就唤起一次 tick，同步等它跑完再接下一轮 |

## 与 AUTONOMY.md 的关系

`AUTONOMY.md` 定义"能做什么、不能做什么"，本目录定义"接下来做什么、现在轮到谁"。
两者冲突时以 `AUTONOMY.md` 为准。

## 派工器（`ops/dispatcher.py`）：让「空闲」自己变成「开工」

两条 cron 只能按整点/半点唤起 agent，粒度 30 分钟，且与队列真实状态无关（2026-12-06 已删除）。
派工器把「有没有活」「有没有人在干」变成可轮询的状态，空闲就起一次 tick：

```
python ops/dispatcher.py --status           # 在跑谁、可干几条、今天唤起几次
python ops/dispatcher.py --once --dry-run   # 只打印判断，不动手
python ops/dispatcher.py --once             # 判断一次并按判断执行
python ops/dispatcher.py --loop             # 常驻，默认 60 秒看一次
```

判断表（`decide()` 是纯函数，单测覆盖）：在跑 → `wait`；空闲且有可干 → `launch`；
空闲且无待办 → 先 `refill`，补完仍空 → `idle`；只有被 `defer_until` 挡着的待办不唤起；
两次唤起间隔 ≥`--min-interval`（默认 600 秒），每天预算自适应：可干 0 条时 24 次、≥6 条时 48 次
（线性伸缩，`ops/orchestrator.daily_budget`）；写死次数仍可用 `--max-per-day N`。

三条护栏：只「唤起」不「认领」（认领仍走 `ops/.queue.lock`，派工器不参与争锁）；
`ASTOCK_DISPATCHED=1` 的子会话不许再起常驻派工器（防套娃）；
建 `ops/.dispatcher_off` 即停，删掉即恢复。

**踩过的坑**：不关子进程 stdin 时 `doubao -p` 会当成交互会话等键盘，0 CPU 卡十几分钟不报错。
`do_launch` 固定 `stdin=DEVNULL`，并由 `test_launch_closes_stdin_and_marks_child` 守。
### 复活（`--revive`）：派工器死了不用人管

`ops/watchdog.py` 每 5 分钟跑一次，发现心跳没了就调 `dispatcher.revive()` 把常驻进程重新拉起来
（`pythonw` 后台起，无控制台、不弹黑窗）。重启机器也一样：watchdog 是计划任务，开机后自己会把它复活。

```
python ops/dispatcher.py --revive     # 手动复活一次（幂等，活着就什么都不做）
```

四条不复活：`ops/.dispatcher_off` 在（人主动关的）、进程还真活着、刚试过（600 秒冷却）、
今天已失败 5 次（再拉就是进程风暴，停手等人工）。

存活判定看锁文件里的 **pid 是否真在**，不只看 mtime：进程刚崩时锁文件还很"新"，只看时间会把复活挡在门外。
Windows 上用 `OpenProcess + GetExitCodeProcess` 查询，**绝不用 `os.kill(pid, 0)`**——那在 Windows 上是
`TerminateProcess`，等于把进程杀了。`data/logs/system_health.json` 因此多一段 `dispatcher`。

### 额度熔断（`quota breaker`，q-287）：余额耗尽时自己停下来

余额打完时，派工器会一直起 tick、每个 tick 又秒退，日志里只剩一堆 `quota / 402`——钱烧成空转，
一行活都没干。2026-12-07 用户点名要这条，判据写在 `ops/dispatcher.py`：

- **判定**：一路 tick **rc 非 0** 且日志尾部命中额度关键词（`insufficient_quota`、`quota exceeded`、
  `402 Payment Required`、`余额不足`、`额度已用尽` 等，口径在 `QUOTA_REGEXES`）。rc=0 的自述不算——
  某份报告正文写着「余额不足」不能把整个派工器关掉。
- **连击**：`state["quota"]["streak"]` 连续 2 次（`QUOTA_STREAK_LIMIT`）就写 `ops/.dispatcher_off`，
  文件首行带 `quota_breaker` 标记；中间任一路正常退出即清零。多槽在槽位收口回调里判，单槽在 `cycle` 里判。
- **留痕**：`data/logs/journal.jsonl` 一条 warn + `reports/decisions_log.md` 一行（证据/影响/回滚都写）。
- **停派**：开关出现后派工器退出，`revive` 见开关就让路，watchdog 不会把它再拉起来。
- **看状态**：`python ops/dispatcher.py --status` 打印「停机开关=有（额度熔断）」+ 连击数 / 最后一路 / 恢复办法。
- **恢复**：充值或换额度后**删掉 `ops/.dispatcher_off`**，再 `python ops/dispatcher.py --revive`
  （watchdog 下一轮也会自己复活）。人工 `stop` 的开关同理，删掉即恢复。

### 交接存档（`ops/handoff.py`）：下一位先读上一位

自动唤醒是无人值守的，最怕「上一位干了什么」只活在上一轮的上下文里：下一轮从零开始，重复劳动、
或者接着一个已经被推翻的方案往下做。派工器在**起/停两个时点自动**往 `data/logs/handoff.jsonl`
追加一条（`event=start|finish`），不指望 tick 自己记得写字据。

```
python ops/handoff.py brief          # 开工第一件事：上一位干了什么、卡在哪、下一件该接什么
python ops/handoff.py list --n 10    # 最近 10 条起停记录
python ops/handoff.py brief --json   # 给程序读的结构化版本
```

简报不另造事实，来源现取：上一位的窗口/rc/日志、窗口内 `git log` 提交、队列里
`closed_at` 落在窗口内的任务、`reports/decisions_log.md` 末两条 + 当前队列快照。

2026-12-07（q-394）加了两段，专治「8 路并行时只看见上一位」：

- **在跑每一路**：`.dispatcher_slots.json` + `queue.json` 的 `in_progress` + 黑板
  三处按任务号合并，列 task / 正在改的文件（多来源取并集）/ 起跑时间 / 来源。
  槽位账目再被写成 `[]`（q-392）也不会把在跑的活报成 0 路；字段缺失写「文件未知」
  「起跑时间未知」，不拿「查不到」冒充「没有」。槽位数与队列对不上时直接标「别信 slots 计数」。
- **最近 30 分钟 journal**：`data/logs/journal.jsonl` 里窗口内的事件总数、按 action 分布、
  `error`/`warn` 明细（最多 12 条）。上一位留下的坑不用再翻 200MB 日志找。

### 多槽统筹（`ops/orchestrator.py` + `--max-parallel`）

单路串行时，「一天能推进多少」被单轮时长钉死：一轮 8–13 分钟，24 次也只有几小时。多槽把并发打开：

```
python ops/orchestrator.py --dry-run              # 只算：这轮能派几件、各自为什么
python ops/dispatcher.py --loop --max-parallel 8  # 默认按 CPU 折半（16 核→8）；设 1 退回单路同步模式
```

`plan()` 是纯函数（单测覆盖）：空槽 = `max_parallel − 在跑`；候选按 `(priority, created_at)`；
**同 `files` 自动避让**（与 `queue.pick()` 共用一套语义）。
**冷却只约束「0 在跑」的空转**：只要还有别的 worker 在跑，空出来的槽就是有人收工了，
立刻补位——不再等 600 秒（2026-12-06 用户报的「一个停了没有后续接着」就是这个）。
感知延迟也不再是体检周期：**2 秒一次轻探活**（只查 pid 存活，不读队列不写盘）+ tick
收工时点一下 `ops/.dispatcher_wake`（`queue.py done/fail/release` 自动点），
派工器看见就立刻跑一轮完整体检。完整体检本身 10 秒一次，负责读队列、算计划、写状态。
日预算不是写死的：`daily_budget()` 按「可干条数」在 48→128 之间线性伸缩（≥12 条打满），
有活才涨、没活不空转；`--max-per-day N` 可重新写死。
槽位持久化在 `ops/.dispatcher_slots.json`，派工器重启后按 pid 探活回收，并给崩掉的那一路补写 `finish`。

**2026-12-06 实测缺口：多槽现在是假的。** 18:25 那轮 `--max-parallel 2` 同时起了 q-061 与 q-062
（pid 37872 / 27824），q-061 在 20:26:27 认领成功，第二路 `queue.py claim --id q-062` 直接返回
`BUSY q-061`（退出码 3）——`cmd_claim` 只要队列里有**任何** `in_progress` 就拒绝，不看 `files` 是否相交。
于是第二路白烧一次日预算、白占一个槽位，而「一次只跑一条」的约束其实一条都不少。

现在 `orchestrator.plan()` 认这条约束（`CLAIM_SERIAL`）：默认已刷新为 **False**，即满槽派工。

2026-12-06 22:32 踩过的坑：q-061 旧认领在 22:31:12 超时回收后队列 `in_progress=0`，
同一轮 `plan()` 算出 2 个空槽、一次起了 q-067 / q-061 两路，第二路 `claim` 仍然 `BUSY rc=3`
——那时 `claim` 只挡「已在跑」，挡不住「同轮起两路」。

**当晚把两块地基补上，才把 flag 翻成 False：**

1. `queue.claim` 改成 `_conflict()` 按 `files` 判冲突：两边都声明了 files 且不重叠才放行；
   任一方 files 为空视为「独占」，按串行处理。没声明就不赌。
2. `ops/gitlock.py` 跨进程 git 写锁：`acquire` 拿 `ops/.git_write.lock`、`release` 放。
   两个 tick 同时 `git commit` 会撞 `.git/index.lock`，同时推送会互相覆盖——所以
   **add / commit / 推送必须包在锁里**，`TICK_PROMPT` 与 `REVIEW_PROMPT` 都写死了这条。
   锁跨命令持有（拿锁的那个进程会先退出），归属按 acquire 时写下的 `--by`；僵尸/异常判定
   见下方「协作契约」章节。

   2026-12-06 实测（`reports/gitlock_contend_2026.md`）：8 路同时抢锁、每路持 1s，
   等待 P50 4.02s / P95 6.67s / 最大 7.02s，撞锁 28 次，总耗时 8.17s（严格串行）；
   真实持锁 48 次里最大 98s。僵尸锁回收 1.2ms，与阈值取值无关。
   等锁超过 60s 会打印现持有者与已持有时长（`status` 也显示），卡住时先看是谁；
   压测/单测用 `ASTOCK_GITLOCK_PATH` 注入临时锁，**不要拿真实锁做实验**。

   **两档阈值（2026-12-07，q-330）**：原先只有一条 900s 僵尸线，长持有期间没人知道——
   当日 pid 4580 持锁 21 分钟，两路 `acquire --wait 600` 全程干等。现在改成：
   `WARN_AT=300s` 只打 `WARN` + journal `gitlock_warn`（**不抢锁**，可能是正常 push）；
   `STALE=600s` 强制回收并 journal `gitlock_reclaim`，回收后当前 `acquire` 立即拿到锁。
   600s 对实测最长正常持锁 98s 仍有 6 倍余量，且 push 超时 480s 仍低于 540s 安全线
   （`test_push_guard` 断言 `PUSH_TIMEOUT < STALE - 60`）。
   人已确认持锁异常、等不到 600s 时用 `python ops/gitlock.py reclaim --by <tick>` 手动回收。
   pid 复用（epoch 不符）同样吃 300s 宽限（q-503）：宽限内只告警不抢，详见下方「撞锁 / 死锁怎么看」。

   **同号双跑告警（q-599）**：`acquire --by q-0xx` 撞上的锁如果 owner 也是 `q-0xx`，那不是
   别人在提交，而是本路忘了 release（或同号两个进程并跑）——排队等满 `--wait` 是假等待，
   锁不会被别人放。现在一撞上就打 `WARN 同号双跑…`（带 owner/pid/已持有秒数/处置建议）并
   journal `gitlock_same_owner`，**只报不抢**（阈值与回收口径不动）；`status --json` 的
   `same_owner` 字段供看板/巡检区分「自己锁死自己」与「别人在提交」。

出问题就把 `CLAIM_SERIAL` 翻回 `True`——单认领永远是最安全的兜底。
`--max-parallel > 1` 现在才真正兑现；并行只并行「不碰同一批文件」的活，`.git` 写仍串行。

**并发提交必须按路径（2026-12-07，q-182）**：`git add` 写的是**共享索引**，别的 tick 再跑一条
裸 `git commit` 会把你暂存的条目一起带走——实测 q-185 的提交吞了 q-182 的整个产物（4 个文件，含报告）。
所以提交一律 `git commit -m "<msg>" -- <本路 files>`，不碰索引里的其他条目；
判规模用 `python ops/commit_scale.py check --paths <本路 files>`——`check --staged` 在多路并发时
统计的是整张索引，会把别人未提交的活算到你头上（实测本路 4 文件 822 行被报成 7 文件 1774 行而拦死）。

#### 协作契约（认领协议 v2 + 提交隔离，可执行清单）

> 新来的协作方只读这一节就够：拿锁顺序、认领退出码、为什么禁止隐式回落、探针落哪、
> 三类告警怎么处置，都在这里，不靠口头传承。下面每一条都是操作纪律，对应脚本里有强制闸口；
> 一键自检见文末第 10 节。

**1. 什么时候拿锁**
- 任何 `git add` / `git commit` / 推送之前，先 `python ops/gitlock.py acquire --wait 120 --by <本线任务号>`；
  拿不到就按 `--wait` 让位转去做不依赖 git 写的活，不要无限干等。
- 锁是**跨命令持有**：拿锁的 acquire 子进程写完记录就退出，真正持锁的是同一路 tick 的后续命令；
  放锁由同一路的下一句命令代放。归属只认 `--by`，不认 pid（pid 会换，`--by` 不会）。
- `release --by <同一个任务号>` 只放自己的锁；非持锁者代放会被拒（rc=2），别用 release 绕过归属，
  确认真僵死走 `reclaim --by`（留痕）。

**2. 提交必须用显式 pathspec，优先走隔离入口**
- 推荐统一入口（内部用独立临时索引完成 add + commit）：
  ```
  python ops/tick_commit.py commit --paths a.py b.py -m "..." [--push] [--dry-run]
  # 带队列对照时：commit --id q-XXX --paths a.py b.py -m "..."
  ```
- 老流程照旧允许，但提交命令必须带 `-- <本路 files>` 显式 pathspec；**禁止**裸 `git commit` 把
  共享索引里的全部条目一起带走。
- 不带 `--id` 的自由入口只做非空、去重校验；带 `--id` 时 `--paths` 必须是队列 `files` 的子集，
  多一条 rc=3 不写仓库。

**3. 独立临时索引为什么是结构性隔离**
- 隔离入口给本路起一个私有临时目录与临时 `GIT_INDEX_FILE`：先 `read-tree HEAD` 装 HEAD 树，
  核对条目数与 `ls-tree -r HEAD` 相等（不等即判索引被污染、拒提交），再按 pathspec `add`，
  然后 `write-tree` → `commit-tree -p <parent>` → `update-ref HEAD`，用完即清临时目录。
- 全程**不碰共享 `.git/index`**：别路已暂存的条目、别路的 staged 删除，都留在共享索引里，
  物理上不可能被本路提交带走；提交前后共享索引字节不变（有测试守这条）。
- 临时索引路径先删后建、绝不播种/复用已有内容；若解析后等于共享索引路径，直接拒。

**4. 撞锁 / 死锁怎么看**
- 只读体检：`python ops/gitlock.py status [--by <本线任务号>]`。输出持有者 pid、进程创建 epoch、
  已持有时长、归属与「是否本线」标记、近 10 次等待时长、累计撞锁次数与最近一次结果。
- 诊断五态（`free` 除外，与 `status --json` 的 `state` 同源）：
  | 状态 | 含义 | 处置 |
  |---|---|---|
  | `healthy` | pid 存活、epoch 一致、未到回收线 | 正常持有，别抢 |
  | `stale` | 持锁 > STALE(600s) | 下一路 acquire 自动回收，写 journal `gitlock_reclaim` |
  | `pid_reused` | pid 存活但 epoch 不符，**且持锁 ≥ WARN_AT(300s)**（旧进程已死、pid 被新进程复用） | 下一路 acquire 自动回收，写 journal `gitlock_reclaim` |
  | `pid_reused_young` | pid 存活但 epoch 不符，持锁还在 WARN_AT(300s) **宽限期内** | **只告警不抢**；持满 300s 转 `pid_reused`，或越 STALE 由下一路回收 |
  | `pid_missing` | pid 不在进程表 | **仅告警/诊断，不单独自动回收**；等 STALE 超时或人确认后 `reclaim --by` |
- pid 缺失之所以不自动抢：本锁跨命令持有，且 Windows 进程枚举/权限探测存在误判；单凭「探测不到 pid」
  抢锁会把正常锁误杀、多路撞车。**自动回收只认「超 STALE」与「pid 复用且持锁 ≥ WARN_AT(300s)」两类**；
  pid 缺失、以及宽限期内的 pid 复用，都只报不抢（`reclaimable` 字段也只对前两类为真）。
- pid 复用为什么也要 300s 宽限（q-503）：epoch 探测在权限不足/兼容性差的环境里会取不到值。
  若 acquire 把「取不到」写成 `0.000`，读侧就会把 0 当成真实 epoch、一比就「不符」，
  把别人正常持有的锁当僵尸抢掉——这是本锁最贵的错误。现在 acquire **取不到就不写 epoch 列**，
  读侧把 epoch `0`/缺失一律当**未知**（不当「epoch 不符」），这种情况连 `pid_reused` 都不会判。
- 探测不到进程信息（非 Windows / 接口异常）时保守回落：只按时间阈值判，不凭 pid 猜。

**5. 认领协议 v2（claim / next / release / relinquish / finish / refill / add）**

*5.1 参数统一*
- 所有改状态的子命令接受 `--by <actor>`，别名 `--actor`；两者同时给以 `--by` 为准。
  署名写本路任务号（如 `tick:q-070`），不许留空让日志变成无主事件。

*5.2 退出码表（对外固定口径，字段/退出码不许改）*

| rc | 名称 | 输出前缀 | 含义 | 失败后处置 |
|---|---|---|---|---|
| 0 | 成功 | `CLAIMED` / `ALREADY` / `RELEASED` / `RELINQUISHED` / `FINISH` | 认领 / 幂等重认 / 让出 / 收口成功 | — |
| 2 | 参数非法 | `BAD_ARG` / `BAD_TIME` 等 | 缺参、时间格式非法、路径越界 | 改参数重试；**不许顺手换一条活** |
| 4 | NOT_FOUND | `NOT_FOUND <id>` | 任务号不存在 | 只报失败；要换活必须显式 `--fallback` |
| 5 | TAKEN_BY:\<actor\> | `TAKEN_BY:<actor>` | 已被他人持有（含派定额度被占） | 别抢；回去认领派给你的那条 |
| 6 | NOT_CLAIMABLE:\<reason\> | `NOT_CLAIMABLE:<reason>` | 文件冲突 / 时点未到 / 黑板撞车 / 已关闭 / 非在跑 | 按 reason 换一条或满足前提 |
| 7 | 并发已满（保留码） | `REFUSE: 并发已满 n/cap` | 容量闸拒绝 | 等在跑收工；**此码不触发回落** |

`reason` 常见取值：`file_conflict` / `not_yet` / `board_clash` / `closed:<status>` /
`not_in_progress` / `reserved_by_other`。

*5.3 禁止隐式回落（v2 唯一改变旧行为的地方）*
- `claim --id X --by A` 失败**只报失败**，绝不自动去拿别的活。失败后自己再跑一条 `next` 换活，
  属于违规的静默回落。
- 事故原型（2026-12-07 自检 agent）：`claim --id q-selftest2` 得 `NOT_FOUND` rc=4 后，自行 `next`
  拿到真实任务 q-465；当时 `next` 不吃 `--by`，回落无痕——槽位、看板、租约全挂在另一条活上，
  复核与回收都对不上人。隐式回落把「归属」从命令行上的明确决定，变成 agent 的临场补救，事后无法审计。

*5.4 `--fallback` 的正确用法*
- 只有「这条拿不到就换下一条」是**写进命令行的明确意图**时，才允许带 `--fallback`；
  回落命中必须打印 `FALLBACK_CLAIMED: <id>`，并在 journal 记 `EVT=fallback`，主认领失败原因进 `reason`。
- 并发已满（rc=7）不回落——再换一条照样满。
- 不带 `--fallback` 时不回落是**默认正确行为**：没活就收工，不许撑场。

*5.5 dry-run / 探针只读口径*
- `next --by A --dry-run`：只读选活，不回收、不占用、不写队列；候选与理由打到 stdout。
- `claim --dry-run`：只回显 `WOULD_CLAIM <id>` 或拒绝理由，不写占用、不写队列、不留痕。
- 探针/演练/单测必须经环境变量注入临时库：`AQS_QUEUE_PATH`（队列副本）、`AQS_SLOTS_PATH`
  （槽位副本）、`ASTOCK_JOURNAL_PATH`（临时日志）；**禁止拿生产 `ops/queue.json` 当靶子**。

*5.6 归属留痕：journal 五字段*
- 每次状态变更追加一行：
  `EVT=<claim|claim_fail|fallback|release|relinquish|finish> by=<actor> id=<task> rc=<n> at=<iso>`
  （可附 `reason=<短原因>`）。`claim_fail` 必须带 rc 与短原因，禁止只记一行 failed。
- 五字段缺一即归属缺失（见第 7 节告警三）。

*5.7 兼容口径*
- 新参数一律可选，缺省等同旧行为；唯一允许改变旧行为的地方是：**隐式回落必须显式化**。

**6. 探针目录纪律**
- 探针/自检/一次性排查产物一律落 `data/probe/`（已 gitignore）；`data/logs/` 只放运行时日志与
  机器 journal，**探针禁止往这里写**（事故：`probe_write.txt` / `probe_edit.txt` 被灌进 `data/logs/`）。
- 自检脚本跑完应清理自己在 `data/probe/` 下的临时文件；临时队列/槽位/journal 副本放系统临时目录，
  跑完即删，不留在仓库里。

**7. 三类告警：含义与处置**

| 告警 | 含义 | 处置 |
|---|---|---|
| **越权**（越界提交） | 本路提交相对 HEAD 的改动超出声明的 `--paths`；或改动落到 `strategy/`、生产参数、实盘、历史数据、计划任务 | 多出任何一条（含删除）不建提交；提交后再核一次文件集合 ⊆ `--paths`，越界即撤销本次提交并 rc≠0；复核 tick 记 FAIL |
| **静默回落** | claim 失败后未带 `--fallback` 却拿到了别的活：journal 无 `claim_fail`/`fallback` 事件却出现新 claim；或槽位/看板/租约归属对不上 | 停手核对槽位与黑板，归还错领任务；按「白干」记 collab 指标；定位是哪条路径绕过了显式回落，补闸口 |
| **归属缺失** | 状态变更 journal 行缺 `by`/`id`/`rc`/`at` 任一字段；或写锁记录 owner 与 journal 归属对不上（`lock_drift` RED） | 先不 acquire/release 放锁；跑 `lock_drift.py` 取证；能补就补留痕，补不上按事故登记；pid 缺失类在宽限期内只报不抢 |

- 被扫走告警：本路想提交的文件在 HEAD 已是当前内容、上次提交号不是自己 → 打
  `WARN: 你的 <path> 在 HEAD 已是当前内容（上次提交 <sha>）…可能已被他人提交带走`，归属/留痕需人工核对。
  这对应 2026-12-07 B2 线两个文件被并发提交 `66f4e18` 扫入 HEAD 的事故形态。

**8. 推送撞限流：记积压，不重试**
- `--push` 只在写锁内调用 API 推送脚本；token 取 `GH_TOKEN` 优先、`git credential` 兜底，
  只注入子进程 env，不打印不落盘。
- 推送撞限流（GitHub 403 secondary rate limit）/ 死代理 / 挂起：记进积压，**不自动重试**；
  下次 tick 再推，不要在本轮反复刷。

**9. 与 `push_guard.py` / `commit_scale.py` / `tick_commit.py` 的边界**
- `commit_scale.py`：提交规模闸门，只判「本批路径是否超类目行数/文件数上限」，`check --paths` 传
  显式清单；它不碰锁、不建提交。
- `push_guard.py`：只判推送通道是否成功（成功判据 `update ref: 200`），带 `--push-timeout`；
  它不做路径校验、不碰索引。
- `tick_commit.py` 是编排层，顺序钉死：拿锁 → `commit_scale check --paths` → 隔离索引提交 →
  （可选）`push_guard`/API 推送 → 放锁。三者职责不互相替代：scale 管规模、push_guard 管通道、
  tick_commit 管隔离与编排。

**10. 锁归属漂移怎么查（`ops/lock_drift.py`，2026-12-07，q-516）**
- 每轮开工自动跑：`python ops/handoff.py brief` 已经顺带调一次，简报「## 写锁」一行给出
  `锁现状｜journal 最近归属｜结论`；RED 时再加一行提示「先看细节，别急着 acquire/release 把别人的提交放走」。
- 单独查：`python ops/lock_drift.py [--json] [--lock <path> --journal <path>]`，
  退出码 0 一致 / 1 证据缺口（WARN）/ 2 归属漂移（RED）。
- 判据是**按「同 pid + 同刻（±120s）」对齐**锁记录与 journal 的 `gitlock` / `gitunlock` / `gitlock_reclaim`，
  不是取「最后一条事件」：12:11:40~12:12:30 有一批压测把 `actor=tick`、每 1~2 秒换 pid 的 acquire/reclaim
  写进了生产 journal（20 条里 11 acquire / 4 reclaim），按最后一条比对会把正常锁误报成漂移。
- RED 两种：`owner_mismatch`（锁记录 owner=A、journal 同进程 acquire 的归属=B）、
  `residual_after_release`（journal 已记录释放/回收、锁文件却还在）；WARN 四种（`journal_dangling` /
  `no_journal_evidence` / `pid_mismatch` / `evidence_out_of_window`）见 `reports/lock_drift_2026.md`。
- 只读：不删锁、不代放；确认真僵死仍走 `gitlock.py reclaim --by`（留痕）。

**11. 一键冒烟自检**
- 一条命令跑完全链路：`.venv\Scripts\python.exe scripts\collab_selfcheck.py`。
- 七项：沙箱非破坏、NOT_FOUND 不偷活、dry-run 只读、TAKEN_BY 拒绝、`--fallback` 显式回落留痕、
  探针目录隔离、journal 五字段完整性。逐项输出 `PASS` / `FAIL` / `SKIP(未实现)`；
  总结论 rc=0（无 FAIL）/ 1（有 FAIL）。`SKIP` 表示对应 v2 能力尚未在 `queue.py` 落地，
  落地后重跑即转全 PASS，不蒙混成 PASS。

没声明 `files` 的任务按独占处理，`plan()` 同轮**最多只选一条**：以前 `set() & busy` 是空集，
一轮能把好几条独占任务都选上，它们 claim 时互相 `BUSY`，等于白起几路（2026-12-07 修）。

**先认领自己那条（2026-12-07，q-183）**：派工器只负责「派」，认领仍是 tick 自己做；提示词
（`dispatcher.identity_prompt`）现在把顺序钉死——`claim --id <本路任务号>` 是第一步，
claim 非 0 时**不允许自行 `next` 换活**（隐式回落已在协议 v2 禁止，见上方 5.3）；只有命令行显式带 `--fallback` 时才回落，且只做当场给的那条；
两样都没有就收工，不许撑场。同时 `multi_loop` 每次完整体检会比对「槽位登记的任务号」与
「`claimed_by=tick:<任务号>` 的在跑条目」，对不上就在 `journal.jsonl` 写一行
`slot_task_mismatch`（每槽位一次，不刷屏）——2026-12-07 02:02~02:06 三路互抢
（q-175 被 tick:q-176 认领、q-177 被 tick:q-169、q-183 被 tick:q-168）就是这么暴露出来的。
提示词与这段逻辑都活在常驻进程内存里，**改完要等派工器下一轮重启才生效**。

### 共享黑板（`ops/board.py`）：8 路并行时互相看得见

8 路之后 `handoff.py brief` 的「上一位干了什么」不够用了——上一位有七个。一个 tick 冷启动时
最想知道的是另外几路此刻各自在改哪些文件、做到哪一步。队列管**状态与认领**，黑板管**实时意图**：

```
python ops/board.py list                                   # 现在几路、各改什么、进度一句话
python ops/board.py check --files ops/queue.py,tests/x.py  # 我要动这些，撞不撞（rc=1 撞了）
python ops/board.py step --task q-079 --note "改完冲突判定，跑测试"
```

写入点不靠 agent 自觉：`queue.py claim` 自动 `join`（带任务的 files，`--files` 可覆盖成更细的），
`done/fail/release` 自动 `leave`；`brief` 会把黑板的活跃清单直接印进交接简报。
`claim` 成功后还会打印一行「同跑：q-104=reports/x.md｜q-107=ops/watchdog.py…」——
派工器的提示词是进程启动时读进内存的，改提示词得重启才生效（正在跑的 tick 还用旧版）；
把协作提醒挂在 claim 的输出上，不依赖重启就能传到下一路。
黑板丢了不影响派工——冲突判定仍以 `queue.json` 为准，黑板只是可读视图；顺手会按队列状态
摘掉已收工的幽灵条目（队列读不到时保守不动，避免误摘）。
黑板空着而队列里已有在跑任务时，`list` 会按队列补建一次（兼容改造前认领的几路）。

### 每日复核 tick（`ops/review.py`）：睡前把当天的账翻一遍

开发 tick 的验收是「测试绿 + 提交推送」，但「提交里写的事是不是真的」没人核对，
攒几天 decisions_log 就会变成自我表扬墙。复核 tick 只读，不改业务代码：

```
python ops/review.py packet          # 生成 reports/reviews/packet_YYYY-MM-DD.md（事实 + 自动预判）
python ops/review.py status          # 今天复核过没有、上次判定
python ops/review.py due             # 22 点后且当天未复核 → 退出码 0
python ops/review.py mark --result PASS --note "…"   # 复核完记账（ops/.review_state.json）
```

补货自动接入：22:00 后 `queue.py refill` 的 `_d_daily_review` 会补一条 `review: true` 的
priority 1 任务；派工器看到该标记就发 `REVIEW_PROMPT`（只读审计口径），单槽模式也会识别。
复核 agent 产出 `reports/reviews/review_YYYY-MM-DD.md`：开头 PASS/FAIL，每条 commit 一小节
（结论 + 证据），最后「需要人看的一件事」。

自动规则只抓三类硬信号：碰生产 `strategy/` → FAIL；单 commit >300 行或 >3 文件 → WARN；
工作区脏 / 当天 decisions_log 无记录 / 当天 0 commit → WARN。业务真伪（声称的功能有没有实现、
数字对不对）仍由复核 agent 逐条看 diff 与报告。一天 commit 过多时，表格最多列 80 条、
逐条核对展开最新 20 条，越线条目不受上限限制。

### 审计 → 执行：`review.py enroll`（2026-12-06 起）

复核只写报告的话，循环在最后一公里断掉：问题写得越准，越没人去登记。`enroll` 把这段接上：

```
python ops/review.py enroll             # 读报告 + 自动规则 → 去重写台账，FAIL/人工项直接进队列
python ops/review.py enroll --dry-run   # 只打印
python ops/review.py enroll --no-queue  # 只写台账，不推队列
```

两个来源：

1. **自动规则**（`findings_detail`）：每条带稳定 key——`redline:<sha>`、`scale:<sha>`、`dirty`、
   `no-commit`、`no-decisions`。key 跨天稳定，同一个问题只登记一次（`ops/.review_findings.json`
   记 days/count/backlog）。WARN 要连续出现 **2 天**才占工位，否则一天十几条超规模会把池子淹掉。
2. **报告末尾的 ```enroll 块**（复核者手写，`key|标题|可验收口径|目类|优先级`）。
   key 写 `@b-030` 表示「台账里已有这条」，只关联不新建。

登记之后：`FAIL` 与手写项**直接进 `ops/queue.json`**（派工器下一轮就派人干），WARN 只在
`ops/backlog.json` 排队等 `plan.py fill` 供给。整条链路不需要人盯：

```
refill 补复核任务 → 复核 tick 写报告 + enroll 块 → review.py enroll 登记并推队列
→ 派工器派开发 tick → 做完 queue.py done → 明天的复核核对这条做完没有
```

`REVIEW_PROMPT` 已在收尾顺序里钉死 `review.py enroll`，复核 agent 不需要记这条。

### 统一工作日志（`ops/journal.py`）：谁、什么时候、干了什么

并发之后，「那会儿到底是谁在改 `ops/queue.py`」必须能查。人写的 `decisions_log.md` 顶不住——
两个 tick 同时写，秒级时间戳会乱序，而且全凭 agent 自觉。所以另起一条机器日志
`data/logs/journal.jsonl`（append-only，一行一个事件）：

```
{ts, actor, task, action, target, detail, pid, host}
```

**由必经路径自动写，不依赖 agent 记性**：`queue.py`（claim/done/fail/progress/add）、
`push_guard.py`（每次推送成功/失败 + sha）、`gitlock.py`（拿放写锁）、`review.py`（mark/enroll）、
`dispatcher.py`（每次唤起 tick，并给子进程注入 `ASTOCK_ACTOR=tick:<任务号>`，所以 tick 里的
commit 全自动署名）。

**署名两条腿**：环境变量在 Windows 的 CLI → PowerShell 链路里会被清洗（实测 tick 里的
`ASTOCK_ACTOR` 读不到），所以派工器还会在提示词最前面写明身份，要求 tick 自报
`queue.py done --by q-070` / `journal.py log --actor tick:q-070`。环境变量能通就用，不通也丢不了。

```
python ops/journal.py tail --n 20                    # 最近发生了什么
python ops/journal.py since --at 2026-12-06T22:00    # 事故复盘：那段时间谁在动
python ops/journal.py stats --date 2026-12-06        # 今天每个人各干了多少、干了哪几类
python ops/journal.py log --action decision --detail "为什么这么改"
```

分工：`journal.jsonl` 给机器查**事实**，`reports/decisions_log.md` 给人写**判断**。两者不互相替代。
写日志失败只打印一行警告，绝不抛异常——留痕重要，但不能把正在干活的 tick 带崩。