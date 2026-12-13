# 轮次制槽位协议 v1（ROUND_PROTOCOL）

> 冻结日期 2026-12-07。本文件是**唯一格式源**：`ops/round.py`、`ops/dispatcher.py`、`ops/queue.py`、`ops/plan.py` 的实现必须与本文件一致；实现与本文冲突时以本文为准，先改本文再改代码。

## 1. 要解决的问题

用户要求：8 路槽位不再「谁先到谁上」，改为**带车道的轮次制**——
1. 主推研究，其次运维，**留 1 路专门负责统筹调度供给**；
2. 统筹那 1 路必须等本轮其他槽位结束工作后，**记录交接**再进入下一轮；
3. 下一轮的运维槽位**先读上一位的交接记录和工作成果**再开工，由此形成循环。

## 2. 车道（lane）与配额

任务新字段 `lane`，取值 `research | ops | orchestrate`，缺省 `research`。

配额落在 `ops/slot_policy.json`（运行时可改，改完下一次 tick 生效）：

```json
{
  "version": 2,
  "max_parallel": 8,
  "lanes": { "orchestrate": 1, "research": 3, "ops": 2, "data": 0, "audit": 0, "docs": 0 },
  "elastic": 1,
  "orchestrate_hold_timeout_s": 3600,
  "round_max_duration_s": 3600,
  "round_close_timeout_s": 7200,
  "require_goal_review": true
}
```

**配额是「3 必保 + 1 弹性」，不是六份硬配额**（v2 调整，理由见下）：

| 类别 | 中文名 | 固定配额 | 说明 |
|---|---|---|---|
| `orchestrate` | 统筹 | 1（恒为 1） | 不可被任何车道借用 |
| `research` | 研究 | 3（必保） | 主推；必保额不足时可吃弹性路 |
| `ops` | 运维 | 2（必保） | 其次；必保额不足时可吃弹性路 |
| `data` | 数据 | 0 | 不设固定额，只能吃弹性路 |
| `audit` | 审计 | 0 | 同上 |
| `docs` | 文档 | 0 | 同上 |
| **弹性路** | — | **1** | 谁缺谁用，优先级 `research > ops > data > audit > docs` |

为什么要弹性路：8 个槽位硬分 6 份，平均每类 1.3 路，且「研究可借、其他不可反向借」，实际会长期出现「某车道空着、研究也补不上、槽位白瞎」。v1 的六份硬配额在 2026-12-07 实测就撞到这个死结（ops 两条都在跑长任务时，研究侧 3 条做完了也占不到那 2 路）。

**分类与配额分离**：`lane` 六分类保留，用于**命名、统计、审计、供给拆解归口**；配额只分「必保 + 弹性」。弹性路每轮归谁，由统筹在 `handoff.supply_plan[].elastic_to` 里指定（缺省 `research`），派工器每轮读它。

六条车道（用户要求多分类，别只分研究与运维）：

| lane | 中文名 | 默认配额 | 装什么 | 典型产物 |
|---|---|---|---|---|
| `orchestrate` | 统筹 | 1 | 轮次调度、供给分配、交接、目标自审 | `data/rounds/round-NNN/handoff.json` |
| `research` | 研究 | 3 | 策略/因子/择时/组合/回测/实验（`strategy_lab/`） | 研究报告、回测输出 |
| `ops` | 运维 | 2 | 派工器/守护/巡检/预案/自愈/推送通道/锁与提交 | 脚本 + 单测 + 运维报告 |
| `data` | 数据 | 1 | 行情/复权/数据管道/数据完整性/口径对账 | 数据校验器、对账表 |
| `audit` | 审计 | 1 | 台账、证据核对、越权检测、决策留痕、成果复核 | 审计报告、台账条目 |
| `docs` | 文档 | 0 | 手册、契约、README、对外说明（默认 0，靠 `supply_plan` 临时给额） | runbook、契约文档 |

配额合计 8，`research` 最大（主推），`ops` 次之；`docs` 默认 0 是因为文档类边际收益低于前五类，需要时由统筹在 `supply_plan` 里显式给 1 路。

**归类规则（`lane` 字段缺失时的回填口径，按顺序匹配，先中者胜）**：
1. 含 `strategy`、`backtest`、`factor`、`timing`、`portfolio`、`回测`、`因子`、`择时`、`组合`、`超额`、`仓位` → `research`
2. 含 `dispatcher`、`watchdog`、`guard`、`incident`、`patrol`、`slot`、`lease`、`drain`、`push_guard`、`gitlock`、`派工`、`槽位`、`巡检`、`预案`、`自愈`、`守护`、`推送` → `ops`
3. 含 `quantdb`、`dataset`、`etl`、`复权`、`行情`、`数据`、`对账`、`口径`、`parquet`、`csv` → `data`
4. 含 `ledger`、`audit`、`台账`、`审计`、`证据`、`越权`、`复核`、`留痕` → `audit`
5. 含 `README`、`playbook`、`contract`、`手册`、`契约`、`文档`、`说明` → `docs`
6. 其余 → `research`（主推兜底）

归类是**兜底**，不是判决：`plan.py add --lane` 显式给了就以显式为准；回填只处理历史条目，且必须落一次 `EVT=lane_backfill total=<n> by_lane={...}` 留痕，便于复核误判。误判纠正用 `ops/queue.py lane-set --id q-xxx --lane ops` 单条改，改一条记一条。

**统筹保留席例外**：`orchestrate` 那 1 路只收真正的统筹任务（`role=coordinator`，或标题含“统筹/coordinator/开轮/轮次/调度权/供给分配/round protocol”）。`handoff`、`round.py` 工具修复、交接文档、普通“协调/编排”类任务都不占统筹；即使误写 `lane=orchestrate`，`apply-lanes` 会改判，派工前 `lane_open` 也会拒绝。`handoff/交接` 不再作为推断统筹的关键词。

硬不变量（实现必须断言，违反即拒绝启动并报错）：
- `orchestrate` 恒为 1，不得为 0，不得被调整掉；
- `sum(lanes) + elastic = max_parallel`（v2 改为等式，配额必须吃满，不许留空额）；
- `research` 是主推车道，`research + elastic >= ops`；
- **orchestrate 配额不得被任何其他车道借用**；弹性路对除 orchestrate 之外所有车道开放，按优先级 `research > ops > data > audit > docs` 分配；
- 弹性路一轮内只归一条车道，不许中途换手；换手只能等下一轮 `supply_plan`。

### 2.1 调度权（`dispatch_authority = coordinator`）

统筹车道**不只是管运维**：除它自己那 1 路之外，**其余全部车道（research / ops / 以及将来新增的任何车道）都听它调**。研究是「主推」指的是默认配额最大、优先吃满，不等于不受调度。

「听调度」的实现必须是硬机制，不是口号：**第 N+1 轮各车道的实际配额，取自第 N 轮统筹写下的 `handoff.supply_plan[].count`**（见 §4）。回落的两种情形要分开记，不许笼统都算 fallback：

| 情形 | 判据 | 留痕 | 配额来源 |
|---|---|---|---|
| 首轮引导 | `latest_handoff.json` **不存在**（第一轮，本来就没有上一轮） | `EVT=round_bootstrap round=1` | `slot_policy.json` 默认值 |
| 回落 | 交接文件**存在但校验失败**（结构坏、配额非法、轮号回退） | `EVT=round_policy_fallback round=<n> reason=<...>` | `slot_policy.json` 默认值 |

首轮记 `round_bootstrap` 而不是 `round_policy_fallback`——fallback 的语义是「本该继承却没继承上」，首轮没有可继承的对象，混在一起会让盘查时分不清是真故障还是正常起步。

车道集合可扩展：`lane` 字段允许出现 `slot_policy.json` 的 `lanes` 里没有声明的新值，此时按 `other` 处理（计入 `sum` 校验，默认配额 0），统筹可在 `supply_plan` 里为新车道分配配额。

**车道命名（会话窗口名，用户要求一眼能看出是哪条线）**：派生 tick 的首行固定为

```
【{车道} {task}｜{title}】你是这一路的自动 tick（派工器 pid {pid} 唤起）。
```

车道中文映射固定：`orchestrate→统筹`、`research→研究`、`ops→运维`、`data→数据`、`audit→审计`、`docs→文档`、其它或缺失→`其他`（缺失时按 `research` 处理并显示「研究」）。标题按 28 字截断、`【】｜` 替换为 `-`、空白压平；无标题时只写 `【{车道} {task}】`，不许出现空的 `｜`。**首行之后的开工指令（claim-first、禁止隐式回落等）一个字都不许改**。

## 3. 轮次（round）

- 状态目录：`data/rounds/round-<NNN>/`，`NNN` 三位零填充、单调递增；指针文件 `data/rounds/current.json`。
- `round-<NNN>/round.json`：

```json
{
  "schema": 1,
  "round": 3,
  "opened_at": "2026-12-07T17:10:00",
  "closed_at": null,
  "status": "open",
  "coordinator_task": "q-640",
  "tasks": ["q-641", "q-642"],
  "converged_at": null,
  "overrun": false
}
```

- **开轮**：`ops\round.py open`。自动带上 `--coordinator <task_id>` 与 `--tasks <id,id,...>`；未给 tasks 时，把本轮开启后派出的非 orchestrate 任务自动纳入（dispatcher 每次 launch 时向 current round 追加）。
- **收敛判据（v2 加软边界）**：本轮除 `coordinator_task` 外的任务**全部进入终态**（`done`/`failed`/`dropped`）→ 立即收敛；**或**本轮已开 `round_max_duration_s`（默认 3600）→ 也收敛，但走**跨轮承接**：未完成任务标 `carry_over=true` 原样进入下一轮 `tasks[]`（状态不动、租约不动、不重派），记 `EVT=round_carry_over round=<n> carried=<ids>`。
  - 为什么必须有软边界：实测只要有一条长任务（今天 q-483 类，40 分钟量级）在跑，严格「全部终态」会让本轮永不收敛，统筹那 1 路整轮空转、下一轮迟迟不开，7 路跑完就晾着。
  - 硬上限仍是 `round_close_timeout_s`（7200）：到点强制 `closing`+`overrun`，连承接都来不及的任务记 `carry_over=true` 且 `overrun=true` 双标。
- 收敛后 `status=converged`，`converged_at` 落时间戳；**此时统筹槽位才允许写交接并收工**。
- `ops/round.py close` 只做收敛/超时判定并落 `converged`（或超时的 `closing`），**不直接进 `closed`**；`closed` 只在交接成功落盘后由 `handoff` 写入——这与「收敛才许写交接、交接成功才算收工」一致。
- 超时未收敛：`status=closing`、`overrun=true`，允许开下一轮，同时在 `data/logs/journal.jsonl` 记 `EVT=round_overrun round=<n>`，不许静默。

## 4. 交接（handoff）

统筹槽位在收敛后**必须**落一份交接，两个落点同一份内容：
- `data/rounds/round-<NNN>/handoff.json`
- `data/rounds/latest_handoff.json`（原子写；`round` 号更大才覆盖，防回退）

五段结构（与 `ops/handoff.py line` 的五段式口径对齐）：

```json
{
  "schema": 1,
  "round": 3,
  "closed_at": "2026-12-07T18:20:00",
  "done": [
    { "task": "q-641", "title": "...", "artifact": "reports/xxx.md", "accept": "验收判据原文" }
  ],
  "unfinished": [
    { "task": "q-642", "title": "...", "reason": "为什么没完", "next": "下一轮怎么接" }
  ],
  "artifacts": ["reports/xxx.md", "ops/yyy.py"],
  "risks": ["下一轮必须先处理的风险，一条一句"],
  "supply_plan": [
    { "lane": "research", "count": 5, "source": "GOAL §6 / decisions_log d-00x" }
  ],  "next_round_ops": [
    { "task": "q-650", "title": "...", "why": "承接上一轮哪条成果", "must_read": ["data/rounds/round-003/handoff.json"] }
  ],
  "next_round_goal_review": {
    "task": "q-651",
    "title": "复核系统目标：本轮成果是否真的推进了主目标",
    "goal_ref": "docs/GOAL.md#§主目标",
    "checks": ["本轮 done 里哪几条直接推进主目标", "有没有偏离主目标的空地", "上一轮 risks 是否被消解"],
    "must_read": ["docs/GOAL.md", "data/rounds/round-003/handoff.json"]
  },
  "metrics": { "completed": 5, "failed": 1, "duration_min": 70 }
}
```

- `supply_plan[]` 是**下一轮的生效配额**（见 §2.1）：`count` 之和必须 <= `max_parallel - 1`（统筹自己占 1 路，不计入），且 `research` 的 `count` 必须是最大的一项，否则校验失败报 `SUPPLY_PLAN_INVALID`（rc=2）。统筹想让某条车道本轮让位，就在 `supply_plan` 里把它的 `count` 写 0，并在 `risks` 里写明原因。
- `done[].artifact` 与 `artifacts[]` 必须是**真路径且文件存在**，写交接时校验，不存在则拒绝写入并报 `HANDOFF_ARTIFACT_MISSING: <path>`。

### 4.1 复核系统目标是收工前置条件（硬约束）

用户明确要求：**统筹在结束本轮工作之前，必须已经安排下一轮的「复核系统目标」任务**，否则不允许收工。

- `handoff.next_round_goal_review` 是**必填段**，缺失即 rc=2 `HANDOFF_SCHEMA_INVALID: next_round_goal_review`。
- 写交接时必须**回查 `ops/queue.json` 验证该任务真实存在**：`task` 指向的条目必须存在、`status` 为 `pending`（或已 `refill` 进队列）、`lane` 为 `research` 或 `ops`，且允许带 `not_before`；不满足即 rc=6 `GOAL_REVIEW_TASK_MISSING: <task_id>`，交接不落盘。
- 该任务必须能追溯到主目标：`goal_ref` 指向真实存在的目标文档（`docs/GOAL.md` 或同等路径，缺失即 rc=3），`checks[]` 至少 3 条、每条都必须是可判真假的问题，不许写「检查是否有问题」这类空话。
- 下一轮 `open` 时，`round.json` 记 `goal_review_task=<task_id>`；`status` 必须显示该字段，便于盘查「本轮是否安排了目标复核」。
- 若某一轮确实不需要复核（极少见），只能由人工把 `slot_policy.json` 的 `require_goal_review` 置 false 绕过，且每次绕过记 `EVT=goal_review_waived round=<n> by=<who>`，不许 agent 自行绕过。

### 4.2 统筹必须自审本轮成果并当场调优（不可只做转交）

用户明确要求：**统筹槽位同时负责审计这一轮的成果是否离目标更近了，如果没有，要及时调优。**

`handoff.goal_audit` 为**必填段**：

```json
"goal_audit": {
  "verdict": "closer",
  "evidence": [
    "q-641 产出 stale_lease_audit，F-01 从「完全无感知」变为「可点名」，主判据①供给口径仍一致",
    "本轮 5 条 done 里 3 条直接推进主目标，2 条为准备件"
  ],
  "distance_delta": "主目标三判据：①一致 通过 ②空槽必填 未取到新窗口 ③饥荒 已实战 1 次（22:35 前）",
  "tuning": [
    { "action": "把下一轮 ops 配额从 2 降到 1、research 从 5 提到 6", "why": "本轮 ops 两条都是只读审计，边际收益低于研究线", "effect_expected": "研究吞吐 +1 路，审计转周频" }
  ]
}
```

校验规则（缺一不落盘）：
- `verdict` 只能是 `closer | flat | farther`，其它值 rc=2；
- `evidence[]` 至少 2 条，每条必须点名**具体任务 id + 具体产物/指标**，不许写「整体进展良好」这类空话；
- **`verdict != closer` 时 `tuning[]` 不得为空**，否则 rc=9 `GOAL_AUDIT_UNTUNED`——**没变近就必须当场调，不许一键转交下一轮**；
- `tuning[].action` 与 `why` 必填，`effect_expected` 建议填但可空；调优幅度若触及 A 类红线（改生产参数/默认、实盘真钱、删改历史、花钱、碰 `strategy/` 生产代码），**不许自行执行**，只能写进 `tuning[]` 并同时落 `ops/decision_ledger.py` 的 A 类待决条目，由人拍板；
- 调优必须在 `supply_plan[]` 上可验证落地：凡涉及配额调整的 `tuning`，必须用**结构化字段**声明 `tuning[].lane_changes: {"<lane>": <count>}`，并与 `supply_plan[]` 逐车道比对一致；对不上即视为空调优（rc=9）。不采用解析中文文本的方式——对「降到/提到/路」这类表述太脆，机器判不了就是没有约束力。

与 §4.1 的分工：**§4.2 是统筹自审（本轮内闭环，自己判、自己调）；§4.1 是外部复核（下一轮独立再核，防止自证）**。两者都要有，缺一个就变成「自己说自己好」或「发现问题但当场不处理」。
- 交接写入成功后，统筹任务才可 `finish`；`finish` 前若 `latest_handoff.json` 的 `round` 不等于本轮号，记 `EVT=round_handoff_missing round=<n>`。

## 5. 下一轮如何消费交接（闭环关键）

`ops\round.py open` 读 `data/rounds/latest_handoff.json`，并把承接关系注入本轮：
1. **生效配额**：按 `handoff.supply_plan[]` 覆盖 `slot_policy.json` 的默认车道配额（校验失败或文件缺失才回落，并记 `round_policy_fallback`）；
2. 新增任务的 `note` 前缀写 `handoff=round-<NNN>;`；
3. 派发时环境变量注入 `AQS_ROUND=<n>`、`AQS_HANDOFF=<绝对路径>`；
4. **除统筹车道外，本轮所有车道（research / ops / 其他）开工时都必须先读交接**，这是验收条件之一；其中 `ops` 车道额外要求**至少引用一条** `risks` 或 `unfinished` 的处置，并在回传里写出引用的是哪一条。研究车道若承接了 `unfinished[]` 的延续项，同样要写明承接关系；未承接的条目必须在 `next_round_ops[]` 里被点名，不许无人认领地漂着。
5. **每轮必须有一条「复核系统目标」任务**（§4.1）：它读 `goal_ref` 指的目标文档 + 本轮交接，逐条回答 `checks[]`，并给出「本轮成果是否真的推进主目标、有没有偏离」的结论；结论写回本轮 `round.json` 的 `goal_review_result` 字段，作为下一轮统筹判断的依据。这条任务的产物是下一轮交接的输入，循环因此自证。

## 6. 防死锁

| 故障 | 判据 | 处置 |
|---|---|---|
| 统筹槽位卡死 | `orchestrate` 车道 in_progress 超过 `orchestrate_hold_timeout_s` | watchdog 报 `ROUND_COORDINATOR_STUCK`，允许强收本轮（标 `overrun`），不得静默 |
| 轮次不收敛 | 超 `round_close_timeout_s` | 标 `closing` + `overrun`，允许开新轮，记 journal |
| 交接缺失 | 统筹 finish 时 `latest_handoff.round != 本轮` | 记 `round_handoff_missing`，并让该轮在 `board.py status` 里标红 |
| 交接回退 | 写入的 round 号 <= 现有 | 拒绝覆盖，报 `HANDOFF_ROUND_REGRESSION` |
| 目标复核缺口 | 交接缺 `next_round_goal_review` 或该任务在队列里查不到 | 拒绝收工，报 `GOAL_REVIEW_TASK_MISSING`，本轮 `status` 停在 `converged` 不许进 `closed` |
| 未变近但不调优 | `goal_audit.verdict != closer` 且 `tuning[]` 为空 | 拒绝收工，报 `GOAL_AUDIT_UNTUNED`，本轮不进 `closed` |

## 7. 禁止事项

- 不许为凑满槽位派无验收标准的条目（配额是上限，不是指标）；
- 不许改 `strategy/`、生产参数、实盘数据、历史数据；
- 不许新建 Windows 计划任务（复用现有 AStock-* 五个）；
- 不许为了「轮次好看」提前把任务标 done。

## 8. CLI 契约
```
ops\round.py open   [--coordinator q-xxx] [--tasks q-a,q-b] [--note "..."]
ops\round.py close  [--reason text]                  # 收敛后收本轮
ops\round.py handoff --from-json <path>              # 校验五段+产物存在性后写入两处
ops\round.py status [--json]                          # 本轮号/状态/任务终态计数/是否 overrun
ops\round.py latest [--json]                          # 最近一份交接
ops\plan.py add ... --lane research|ops|orchestrate
ops\queue.py stats                                    # 增列 lane 分布
ops\dispatcher.py --status                            # 增列车道占用 n/配额
```

退出码：`0` 成功；`2` 参数/结构校验失败；`3` 产物缺失；`4` 轮次回退；`5` 状态不允许（如未收敛就要写交接）；`6` 下一轮「复核系统目标」任务缺失或不合格；`9` 本轮未离目标更近却没有给出调优（`GOAL_AUDIT_UNTUNED`）。

## 9. 收尾与统一启动（轮次边界）

用户要求：**一轮完成后先熄火，再统一启动**。不许边跑边换血（2026-12-07 15:44 与 16:36 两次换血，一次卡在 1/8 十五分钟、一次空转 drain 十五分钟，都是缺这套流程造成的）。

### 9.0 何时才走这一节（v2 收窄，避免每轮白丢产能）

**熄火 + 统一启动是「发布动作」，不是每轮动作。** 轮次边界默认**热切换**：只靠 `round.py` 的交接衔接，派工器不停。

只有满足以下任一条件才走 §9：
1. 有代码需要生效：工作区或 HEAD 的关键模块（`dispatcher.py`/`queue.py`/`plan.py`/`orchestrator.py`/`proc.py`/`round.py`/`cycle.py`/`submit.py`）mtime 晚于当前派工器进程启动时间；
2. 运行态脏到无法热修：槽位账与队列 `in_progress` 差 >0 且 `reconcile` 连续 2 轮无法收口；
3. 人工明确要求（如今天用户要求「这轮完成后熄火统一启动」）。

为什么不每轮都做：实测一次 drain 上限 900s，2026-12-07 16:36 那次因槽位账永远不收敛，白等 15 分钟只能超时退出；把它做成每轮动作等于每轮白丢十几分钟产能。

### 9.1 熄火（stop）顺序，一步都不许跳
1. 写停止信号 `ops\.dispatcher.stop`（用 `json.dumps` 无 BOM，内容 `{"at":..., "pid": <当前派工器 pid>}`），**不直接 kill**；
2. 等在跑任务自然收口，上限 `drain_timeout_s`（默认 900）；
3. 超时仍未收口的：任务标 `interrupted`（**不删记录、不改历史**），`queue.py` 侧按既有 `release/relinquish` 口径归还，禁止留下 `pid=None` 的僵尸槽位；
4. 停派工器进程树（启动器 + 同树子进程，按父子链归根去重，同一棵树只算一个实例）；
5. 槽位账备份为 `ops\.dispatcher_slots.bak_<ts>.json` 后清空为 `[]`；
6. **熄火校验（缺一不可）**：dispatcher 进程数 = 0、tick 任务进程数 = 0、`.dispatcher_slots.json` 内容为 `[]`、`.dispatcher.stop` 已消费为 `.dispatcher.stopped.<ts>`。

### 9.2 统一启动（start）顺序
1. 先跑 9.1 的熄火校验；有残留直接 rc=7 `STILL_RUNNING: <pid 列表>`，不许带病启动；
2. 校验**单实例锁**可用：已有实例存活则 rc=8 `INSTANCE_EXISTS: <pid>`；
3. 校验车道配额合法性（§2 不变量），不合法 rc=2；
4. 带日志重定向启动（禁止「哑巴进程」）：`data\logs\dispatcher_<HHMMSS>.log` + `.err.log`；
5. 在 `start_timeout_s`（默认 120）内达到**各车道目标配额**，不是死等 8/8；达到即成功；
6. 写 `data/rounds/round-<NNN>/start.json`：`{pid, tree_pids, started_at, policy, slots, err_log_empty}`；
7. 未达配额：记 `EVT=start_degraded round=<n> want=<配额> got=<实际> missing_lanes=[...]`，**不重试、不强行补派**，把缺口如实报出。

### 9.4 进程枚举必须按仓库 root 隔离（血的教训）

2026-12-07 17:25 实测事故：`cycle.py` 首轮沙箱测试在加 root 隔离之前，用全机宽口径枚举进程，对**真实生产进程树**（13752→41540）执行了一次 `taskkill /T /F`。这次侥幸没杀到（生产在 17:20 已自然退出，命令落在其后），但性质是「沙箱测试差点杀掉生产」。

硬约束：
- 熄火/启动的进程枚举与杀树，**必须**同时满足「命令行包含目标 `--root` 的绝对路径」与「进程树根部在目标 root 内」两个条件，缺一不可；
- 任何沙箱演练（`--root` 指向临时目录）**不得**看见、更不得触碰本机其它实例；
- 单测必须有「外仓库进程不被计入」的反例。

### 9.5 三个语义写死（不留解释空间）

1. **`interrupted` 是附加标记，不是终态**：超时归还是 `status=pending` + `interrupted=true` + `interrupted_at`，下游不许把 `interrupted` 当 `done/failed` 参与完成率统计。
2. **`release-check=yes` 但不带 `--force` 时：拒绝启动**（rc=10 只做提示、`start` 须 `--force` 才放行），因为带着未生效的代码启动等于自欺；`--force` 必须在 `start.json` 记 `forced=true, forced_by=<who>, release_check=<原判定>`。
3. **`release-check` 条件②的计数落点**：`ops\.dispatcher_state.json` 增 `reconcile_fail_streak`（连续失败轮次，成功即清零），由 dispatcher 每轮写；缺该字段时按 0 处理但 `release-check` 输出必须标 `reconcile_streak_missing=true`，不许假装「没有脏态」。
4. **过期 pause 文件**：判过期即失效，但**不自动删除**；由 `cycle.py status` 显示「已于 until 过期」，并在下一次 `start` 时归档为 `.dispatcher.pause.expired.<ts>`，留痕 `EVT=pause_archived`。
- stop 对已停系统是空操作（rc=0，输出 `already_stopped`）；
- start 对已在跑系统 refused（rc=8），不许出现第二实例；
- 不许删 `ops/queue.json` 历史、不许删 `data/logs/journal.jsonl`、不许改 `strategy/`；
- 熄火期间**不得**改代码或改配额，统一启动后才生效（这正是「统一」的意义：所有改动在同一时刻一起生效）。

```
ops\cycle.py stop  [--drain-timeout 900] [--force-after-timeout]
ops\cycle.py start [--policy ops/slot_policy.json] [--wait 120]
ops\cycle.py status [--json]
```

## 10. 提交集中制（运维专属：所有代码入库统一由 ops 车道做）

用户要求：**提交代码的活统一交给运维**。理由来自 2026-12-07 的实测摩擦——各线自己 `git add` 时把别线未完成的 WIP 混进自己的提交（认领线被迫手工把 `queue.py` 还原到 HEAD 再逐处回填）、锁被别人接管后无法 release、每条线都要自己跑一遍 `push_guard` + 逐路径 blob 复核。

### 10.1 分工
- **研究 / 数据 / 审计 / 文档 / 统筹车道：一律不 commit、不 push、不碰 `gitlock`**。它们只把改动写进工作区，然后交一个「待提交包」。
- **`ops` 车道（提交工）：独占提交权**。按包序执行 `gitlock acquire → 逐路径 add → commit_scale check → commit（显式路径）→ push_guard → release`，并把结果回写包状态。

### 10.2 待提交包（`data/submit_queue/<pkg>.json`）

```json
{
  "schema": 1,
  "pkg": "20261207_1730_research_q483",
  "by": "research:q-483",
  "files": [
    { "path": "research/phase_grid.py", "sha256": "<提交前内容哈希>", "lines": 210 },
    { "path": "tests/test_phase_grid.py", "sha256": "...", "lines": 88 }
  ],
  "message": "feat(research): q-483 相位网 ...",
  "created_at": "2026-12-07T17:30:00",
  "status": "pending"
}
```

- `files[].sha256` 是**提出包时的内容哈希**，提交工在 add 前必须逐文件复核：内容变了 → 拒收 `STALE_PACKAGE: <path>`，并把包退回 `status=stale`（防「提出包之后别线又改了同一文件，混进去」）。
- `status` 流转：`pending → claimed(by=ops:pid) → committed(sha) | rejected(reason) | stale`。
- 一个包只许提交一次：`commit` 前检查 `status`，已 `committed` 的包再来一次直接 rc=0 `already_committed`（幂等键 = `pkg` 名）。

### 10.3 提交工的红线
- 只 `git add` 包里列出的**显式路径**，**禁止 `git add -A` / `git add .` / 目录**；
- 提交前 `commit_scale check` 不过就**不提交**，退回 `rejected(scale)`，由原线拆包；
- `push_guard` 之后按 tree/blob 复核包里每个文件，任一不一致 → 包标 `unverified` 并留痕，**不许强推、不许改写历史**；
- 提交工本身也遵守 `gitlock` 归属纪律：锁被他人接管就拒放、不代放、不 reclaim 活锁；
- 提交失败不许回滚别人的工作区改动（那是别人的活），只拒收该包。

**SLA 兜底（防单点卡死）**：包 `pending` 超过 `submit_sla_min`（默认 30 分钟）未处理 → 标 `urgent`（journal + 看板标红）；`urgent` 再超 `submit_urgent_min`（默认 20 分钟）→ 允许**原线直通**提交一次，记 `EVT=submit_bypass pkg=… by=… reason=sla_timeout`，下次提交工巡检时核对直通是否合规。理由：8 路并行、1 个提交工串行，它一卡所有成果都堆在工作区，谁都不敢动。

```
ops\submit.py post  --by <actor> --files a.py,b.py --message "..." [--lines-json ...]
ops\submit.py list  [--status pending|claimed|committed|rejected|stale]
ops\submit.py work  [--max 3]        # 提交工主循环：取包→复核→提交→推送→回写
ops\submit.py show  <pkg>
ops\submit.py retract <pkg> --reason "..."
```

退出码：`0` 成功；`2` 包结构非法；`3` 文件不存在；`7` `STALE_PACKAGE`；`8` 规模闸门不过 `SCALE_REJECTED`；`9` 推送未复核 `PUSH_UNVERIFIED`。

## 11. 人工暂停与故障要能分开（`pause` 标记）

**问题**：用户让「先别分活」时，`在跑=0 / 可干=10`，watchdog 的 `THROUGHPUT_COLLAPSE`（有货却 ≥5 分钟不派）会把这次**人为暂停**当事故报警，甚至自动拉起——直接违背人工意图。

`ops\.dispatcher.pause`（JSON，无 BOM）：

```json
{ "at": "2026-12-07T17:15:02", "by": "operator", "reason": "用户要求先别分活，等统一启动", "until": "2026-12-07T19:00:00" }
```

规则：
1. **存在未过期的 pause** → watchdog/patrol 的吞吐类判据（`THROUGHPUT_COLLAPSE`、空槽超时、饥荒）一律跳过，记 `EVT=patrol_paused at=<...> by=<...>`，**不许报警、不许自动拉起**；非吞吐类判据（进程死、磁盘满、队列损坏）仍然照报。
2. **存在未过期的 pause** → guard 的「发现没实例就拉起」必须拒绝，记 `EVT=guard_skip_paused`；这是防「自动救活」违背人工暂停。
3. `until` 到点自动失效（不删文件，判过期），并在失效后第一轮巡检记 `EVT=pause_expired`。
4. 人工恢复：删掉文件或 `ops\cycle.py start` 时显式 `--clear-pause`；`start` 在 pause 未过期且未带该参数时返回 rc=5 `PAUSED`。
5. 不许 agent 自己写 pause 文件（除用户明确要求），也不许 agent 自己删——只能由人操作，写责留痕 `by`。

原因很简单：**「没活」和「不让干活」是两件事**，分不清就会互相打架——今天 17:15 之后就是这种状态。

## 12. 编辑权：同一文件同一时刻只许一条线写
2026-12-07 实测两次真实损失，都出自「编辑撞车」，不是提交撞车：

1. **无声明即独占**：`files=[]` 的幽灵线（q-483）让 `board.py conflicts()` 把每条 claim 判 `BUSY`，q-451 连 `--fallback` 都拿不到活；同源问题还造成 16:03→16:18 卡在 1/8 十五分钟。
2. **同文件双写覆盖**：17:10~17:17 两路同时改 `ops/queue.py`（同症状、同 `UNDECLARED_PARALLEL_MAX` 思路），后写者把先写者的改动顶掉两次，被迫把已写进 `tests/test_queue.py` 的 4 条用例退回 HEAD。

规则：

- **开工第一步**必须 `ops\board.py check --files <你这一轮真的要动的文件>`，rc=1 就是撞了，**换活，不许硬上**；
- **claim 时 `--files` 必填真实路径**（`ops/queue.py` 的 `files_at_claim` 记下来备审）；确实还不知道要动哪些文件的，先只读调研、等看清了再 claim，不许用空声明占坑；
- 同一文件同一时刻**只许一条线写**；绕不过去的（如两路都要改 `queue.py`）必须由统筹在 `supply_plan` 里排序成先后两轮，不许并行；
- 冲突检测的新口径：`conflicts()` 默认只看**真实路径重叠**，`strict_undeclared=True` 只留给诊断/演练，不许回流成生产默认；
- 违反者（没 check 就写、或覆盖了别人的改动）记 `EVT=edit_collision files=<...> by=<...> loser=<...>`，并在本轮交接的 `risks[]` 里点名，不许悄悄抹掉。

### 12.1 统筹必须读全轮工作经历并查互斥（§4.2 的输入，不是新仪式）

用户要求：**统筹要读取这一轮全部的工作经历，看有没有互斥现象，有的话由统筹改调度。**

「全部工作经历」= 本轮窗口 `[round.opened_at, now]` 内的：
1. `data/logs/journal.jsonl` 全部 `EVT=` 行（`claim | claim_fail | fallback | release | relinquish | finish | edit_collision | board_clash | warn`）；
2. `ops\board.py live`（谁在干什么、占用哪些文件、越权/归属告警）；
3. `ops\dispatcher.py --status` 与 `ops\plan.py consistency`（槽位/供给口径）；
4. `ops\queue.json` 本轮任务快照（`files`、`claimed_by`、`claimed_pid`、`status` 变化）；
5. `git log --oneline` 本轮区间（同一文件被不同 `by` 提交）。

**互斥的六种类型（判据写死，不许主观）**：

| 类型 | 判据 |
|---|---|
| `file_overlap` | 两条在跑任务的 `files` 有交集，或 journal 出现同文件被两个不同 `by` 写入 |
| `claim_race` | 同一 task id 出现两次认领成功，或 `claim_fail` 后紧跟 `fallback` 且原任务被他人完成 |
| `slot_drift` | `slots` 条数 ≠ 队列 `in_progress` 条数（连续 2 个采样点） |
| `double_launch` | 同一 id 在 dispatcher 日志出现两次 `launch｜` |
| `resource_share` | 两路并写同一日志文件/同一端口/同一 lock（如两条线同时抢 `ops\.git_write.lock`） |
| `module_coupling` | `files` 不相交但改的是同一模块的强耦合文件（如 `dispatcher.py` 与 `orchestrator.py` 同时改），标 `suspect` 让人工确认 |

统筹的处置只能是**调度层面**的，且必须落到 `handoff.supply_plan` 或 `next_round_ops`：
- 把冲突的两条排序成先后两轮（不许并行）；
- 把共享文件抽成一条独立任务，串行执行；
- 调整车道配额（通过 `supply_plan[].count` / `elastic_to`）；
- 把一条标 `carry_over=true` 推到下一轮。

**交接必填段**（与 §4.1、§4.2 并列，缺一不落盘）：

```json
"conflict_audit": {
  "verdict": "found",
  "evidence_file": "data/rounds/round-004/conflicts.json",
  "conflicts": [
    { "kind": "file_overlap", "files": ["ops/queue.py"], "parties": ["tick:q-645", "tick:q-640"], "severity": "high", "window": "17:10~17:17" }
  ],
  "scheduling_changes": [
    { "action": "q-645 与 q-647 改为先后两轮", "why": "两者都要改 ops/queue.py", "effect_expected": "不再互相覆盖" }
  ]
}
```

校验：`verdict` 只能是 `clean | found`；`clean` 时 `conflicts` 必须为空数组；`found` 时 `scheduling_changes` **不得为空**，否则 rc=10 `CONFLICT_UNADJUSTED`（发现了互斥却不改调度，等于没查）；`evidence_file` 必须是真实存在的文件路径（rc=3）。

## 13. 云端同步铁律（防研究数据丢失 + 可克隆开箱即跑）

> 这一节的地位与 §10 同级：**不是建议，是收工判据**。仓库存在的目的之一是「研究资产不随单机磁盘一起消失」，所以「本地有、云端没有」在这个系统里一律视为**未完成**。

### 13.0 什么叫"同步完了"——三条可机器验证的判据

任何一条不满足，就是**未同步**，不许用「远端 blob 一致」「push_guard 没报错」之类的局部证据替代：

| 判据 | 命令 | 达标 |
|---|---|---|
| C1 提交历史同步 | `git rev-list --left-right --count HEAD...origin/main` | 本地领先数 = **0**；分叉期以「`backup/<date>` 远端 ref == 本地 HEAD」为等效达标 |
| C2 工作树净空 | `git status --porcelain` | 未跟踪 + 未提交 = **0**（显式垃圾清单除外，见 §13.2） |
| C3 数据可寻址 | `ops/data_guard.py verify` | manifest 中 `irreplaceable=true` 的文件 100% 能在云端归档里寻址 |

**今日事故就是 C1 的教训**：`push_guard` 返回 rc=4、按 blob 判「远端已有同样内容」，但 `HEAD...origin/main` 是 **464 / 468** ——464 个提交只存在于这台机器。内容碎片到了、**提交历史没到**，机器一坏就全没。

### 13.1 代码：commit 不算完，push 才算完

1. 提交集中制（§10）不变：只有 ops 提交工能 commit/push，其余车道交待提交包。
2. **每次 commit 后必须 push**，同一个动作内完成，不许「先攒一攒再一起推」。
3. **push 失败不许静默**：写 `data/outbox/push/<ts>_<sha>.json`（含 sha、分支、失败原因分类 `NETWORK_DOWN|AUTH|REJECTED|PROTECTED`），由 `ops/sync_guard.py retry` 每 15 分钟重试；超 24h 未成功 → 台账记 `urgent` 并升级给用户。
4. **分叉期口径**：不改写历史、不强推、不碰 main 的既有分叉。本地独有提交通过 `backup/<YYYY-MM-DD-HHmm>` 分支上云，用 `ls-remote` 校验远端 ref == 本地 HEAD 即判 C1 达标。
5. **网络口径**：直连优先；直连失败才临时注入 `-c http.https://github.com.proxy=http://127.0.0.1:7890`（一次性、不改持久配置）；代理也不通就记 `NETWORK_DOWN` 进 outbox，**禁止假装推送成功**。
6. 禁止：`git push --force`、`git push -f` 到 main、把 24GB `data/` 塞进 git、把密钥/token 写进仓库。

### 13.2 数据分层：24.3 GB 不可能也不应该全进 git

按「丢了能不能重来」分层，而不是按大小拍脑袋：

| 层 | 内容 | 处置 | 可再生 |
|---|---|---|---|
| **L0 凭证** | `data/decisions/**`（台账）、`data/rounds/**`（轮次交接）、`reports/**`、`artifacts/**` | **进 git**，随提交推送 | 否 |
| **L1 证据** | `data/logs/journal.jsonl`、`data/probe/**` | 每周压缩归档进 git（`.tar.gz`），原件保留在工作区 | 否 |
| **L2 原始数据** | 行情/财务/缓存等 `data/` 大目录 | **不进 git**，只进 manifest；云端走网盘/归档；必须能由 `scripts/` 里的刷新脚本重下 | 是 |
| **L3 不可再生大件** | 训练产物、一次性实验结果、录制 | **必须**网盘归档，manifest 标 `irreplaceable=true`；未归档即 C3 FAIL | 否 |

`data/` 整体仍在 `.gitignore` 里；只有 `data/decisions/`、`data/rounds/` 两个白名单目录被放行。**新增白名单必须走台账，不许直接改 `.gitignore` 绕过。**

### 13.3 清单（manifest）而不是数据进 git

- 唯一事实源：`ops/data_manifest.json`，由 `ops/data_guard.py scan` 生成。
- 每条字段：`path / size / sha256 / tier(L0-L3) / irreplaceable / source(可再生时填刷新脚本) / backup_ref(云端归档地址)`。
- 进 git 的是**清单**，不是数据本身。清单能让「云端副本是否完整」变成可校验问题。
- manifest 自身变更随 L0 一起提交推送。

### 13.4 巡检：同步状态必须每天被问一次

- `ops/sync_guard.py check`：算 C1/C2/C3 三判据 + 分层覆盖率，输出 `SYNC OK|DRIFT|BEHIND|UNBACKED`。
- `watchdog` 每 30 分钟跑轻量版（只算 C1 的领先数 + `git status` 未跟踪数），**领先数 > 0 连续两轮**即记 `EVT=cloud_drift` 并触发 `sync_guard retry`。
- 每日 distill/日报里固定带一行同步状态，缺这行视为日报不完整。

### 13.5 克隆开箱即跑（C1/C2 达标后的验收动作）

新机器 `git clone` 之后必须能起来，判据：

1. `scripts/bootstrap.ps1` 一条命令：建 `.venv`、装依赖、生成 `ops/paths.local.json`、`ops/queue.json` 若缺失则由模板初始化。
2. **硬编码路径全部配置化**：至少覆盖 `dispatcher.py` 的 `TICK_PROMPT` 工作目录、`decision_digest.py` 的微信目录、`preflight_night.py` 的 llama 脚本、`check_ps1_encoding.py` 的默认扫描路径、`push_guard.py` 的 CLI 路径。运行时读 `ops/paths.json`（入 git 的默认值）+ `ops/paths.local.json`（本地覆盖，不入 git）。
3. **代码与状态分离**：`queue.json`/`.dispatcher_state.json`/`.dispatcher_slots.json` 是运行态。克隆后若检测到 `in_progress` 但对应 pid 不存在，一律降级为 `pending` 并记 `EVT=clone_reset`；不继承任何租约。
4. 验收：全新目录 clone → `bootstrap.ps1` → 核心单测绿 → `plan.py status` 能出结论。**没跑过这条链路就不算可克隆。**

### 13.6 红线（做了就是违纪）

1. 为「看起来同步了」而 force push / 改写历史。
2. 用「blob 一致」冒充提交历史同步（见 §13.0 C1）。
3. 把 `data/` 大件提交进 git 撑爆仓库。
4. 密钥、token、cookie 入仓库（含 `.gitignore` 白名单绕过）。
5. 克隆后沿用上游 `in_progress` 僵尸租约直接开工。

### 13.7 克隆体检：可克隆不是一次性验收，是每周要过的关

§13.5 只证明「今天这一刻能克隆跑起来」。代码一改、依赖一加、又多一条硬编码绝对路径，这个能力就会悄悄退化，而且**退化时不会有任何报错**——直到真出事那天才发现 clone 出来跑不动。所以把它变成常备检查：

1. **`scripts/clone_drill.py`（每周一次）**：在临时目录做一次真克隆 → 跑 `scripts/bootstrap.ps1` → 跑核心单测（`test_round/test_cycle/test_incident/test_sync_guard/test_data_guard`）→ 跑 `ops/plan.py status` → 清理。产出结构化结果 `data/probe/clone_drill_<ts>/`（每步 rc、耗时、失败原文摘要）+ 一行结论 `CLONE OK|BROKEN`。
2. **判定**：任一步失败即 `CLONE BROKEN`，记 `EVT=clone_broken step=<step>`，日报里标红，并作为**当轮最高优先级修复项**（它比任何研究任务都优先：跑不起来的仓库等于零）。
3. **回归红线**：任何新增「硬编码绝对路径 / 依赖仓库外状态（`.venv`、`D:\Tools\*`、计划任务）/ 把必要文件放在 gitignore 里」的提交，都视为对可克隆性的回归。`sync_guard check` 的 C2 之外，克隆体检是第二道防线。
4. **体检必须真克隆，不许用「在本仓库原地跑测试」冒充**：原地跑永远能过，因为它拥有本机所有仓库外状态，正好掩盖了缺陷。
5. 网络不可用时允许**本地路径克隆**（`git clone <仓库路径> <临时目录>`），这不影响判据效力——它验证的是「仓库内容是否自足」，不是「远端是否可达」（远端可达性归 §13.1 C1 管）。

### 13.8 第二副本：Gitee 镜像与它的配额边界（别拿大件去撞墙）

**为什么要有第二副本**：单一远端 + 单一账号 = 单点。GitHub 账号被封、仓库被锁、或（今天这样）网络连不上，都会让「云端」瞬间失效。所以加 Gitee 做镜像。

**但 Gitee 的额度完全是另一个量级，先看数再设计**（官方帮助中心 https://help.gitee.com/account/usage-quota ，2026-12 核对）：

| 项 | Gitee 社区版（免费） | GitHub 免费 |
|---|---|---|
| 单仓库 Git 容量 | **500 MB** | 无明确硬限 |
| 单文件 | **50 MB** | 100 MB |
| 账号名下总容量 | **5 GB** | 无明确硬限 |
| 发行版附件 | 单文件 ≤100 MB，**单仓合计 1 GB** | 无 |
| Git LFS | **无**（付费套餐才 1 GB） | 1 GB |

**由此定死的分配**：

1. **Gitee 仓库只承载代码 + L0 凭证 + L1 归档**，且必须满足仓库 `.git` 体积 < 400 MB（留 100 MB 余量）。推前预检 `git count-objects -vH` 的 `size-pack`。
2. **单文件 < 50 MB 是硬线**：任何超过 50 MB 的文件一律不许进 Gitee 仓库。`sync_guard` 推 Gitee 前必须做这项检查，超限直接 `GITEE_QUOTA_REJECTED` 退出码 2。
3. **L2 可再生产（行情/财务/缓存）不上任何远端**，`backup_ref=null` 是正确状态；判定失败只针对 `irreplaceable=true` 且 `backup_ref=null`。
4. **L3 不可再生大件走 Gitee 发行版附件**：按 **≤100 MB 分卷**（`l3_<YYYY-Www>_partNN.tar.gz` + `MANIFEST.txt` + `sha256sum.txt`），**单仓附件合计 ≤1 GB**。超 1 GB 的部分**必须另找存储**（对象存储/网盘），并在台账记一条待决，不许偷偷塞进 git 或硬推。
5. **配额类失败不做无意义重试**：`GITEE_QUOTA` / `GITEE_AUTH` 直接标 `needs_human=true`，说明要人做什么（清历史 / 换存储 / 升级套餐 / 补令牌）。重试一万次也不会变。
6. **凭据纪律**：Gitee token 只从 `ops/paths.local.json` 或环境变量读，**绝不入库、绝不写日志明文**（日志里打码为前 4 位 + `***`）。
7. **C1 判据仍以 GitHub 为准**（`origin/main` 或与之等 ref 的 `backup/*`）；Gitee 是第二副本，它的落后不改变 C1 结论，但要单独报 `GITEE_BEHIND`。

**一句话总结**：Gitee 是「代码与凭证的第二份」，不是「24 GB 数据的仓库」。指望它顶替对象存储，只会在第一次推送时被 500 MB 的墙撞回来。

### 13.9 大件主通道：百度网盘（会员），以及与它的接口现实

**定位**：L3 不可再生大件与 L1 大归档的**主通道**（用户有会员，空间不是约束）。Gitee 附件降为次要通道，只放 ≤1 GB 的最关键件。

**接口现实（必须先认清，否则设计出来的东西跑不通）**：本机接入的是百度网盘 MCP，其上传能力只有两种——
- `file_upload_by_content`：传**文本内容**（适合 `MANIFEST.txt` / `sha256sum.txt` 这类小文件）
- `file_upload_by_url`：**从 URL 拉取**文件上传
- **没有「上传本地文件路径」的能力，也没有删除/下载能力**

因此归档必须分两段，且中间状态要显式：

1. **准备段（离线可完成，必须真跑）**：把 L3 + `irreplaceable=true` 条目打成 `baidu_l3_<YYYY-Www>_partNN.tar.gz`，**每卷 ≤2 GB**（兼容非会员上限），同时产出 `MANIFEST.txt`（卷内文件、原路径、size、sha256）与 `sha256sum.txt`，落 `data/archive/baidu_staging/<YYYY-Www>/`。
2. **上传段**：小文本走 `file_upload_by_content`；分卷走 `file_upload_by_url`。**当前没有公网 URL 时，就停在「已就绪待上传」并输出 `BAIDU_UPLOAD_NEEDS_URL` + 本地路径清单**，退出码 2。禁止伪造 `backup_ref`。
3. **回读段**：上传后必须用 `file_list` + `file_meta` 拿到真实路径/文件 ID，并比对 `size` 一致，才允许把 `backup_ref` 写入 manifest 且标 `verified=true`。

**写操作边界**：只允许在网盘 `\知行量化\` 目录下建目录与上传本归档产物；**不许**移动、重命名、覆盖既有文件，**不许**创建分享链接（除非回读校验无其他手段且事先报备）。所有写操作前先 `get_quota` + `user_info` 确认登录态与剩余空间，把返回值当证据而非假设。

**为什么不用它做增量代码同步**：它没有版本历史、没有 blob 校验、删除不可逆。代码与 L0 凭证仍归 git（GitHub 主 + Gitee 镜像），网盘只管「不会再生成第二次」的大件。

#### 13.9.1 上传后端：`baidupan-cli`（已解决「MCP 不能传本地文件」的缺口）

MCP 只能按 URL 拉取，传不了本地大文件；改用命令行工具补这个缺口：

- 工具：`baidupan-cli`（https://github.com/yuexiangliang/baidupan-cli ，实际仓库 `yuexiaoliang/baidupan-cli`，MIT，npm 包 `baidupan-cli`），已全局安装。
- 能力：`upload <本地> <远端> -c <并发>` 直接传本地文件/目录、自动分块、支持秒传；`list --json` 可解析；token 自动刷新。
- 凭据位置：`%USERPROFILE%\.baidupan-cli\config.json`，**只落本地、不入仓库、不进日志**；授权脚本 `scripts/baidu_auth.ps1` 交互式输入 App Key / Secret Key，并把该文件权限收紧为仅当前用户。
- 归档流程：分卷 ≤2 GB + `MANIFEST.txt` + `sha256sum.txt` → `upload … -c 5`（经 `ops/proc.py` 无窗起进程，日志落 `data/archive/baidu_staging/`）→ `list --json` 回读 size 逐卷比对，全部相等才写 `backup_ref` 并标 `verified=true`。
- 失败口径：`BAIDU_AUTH_MISSING` 不重试、不伪造，直接要求用户运行授权脚本；`BAIDU_VERIFY_FAILED` 保持 `backup_ref=null`。
- 单测：上传命令必须可注入（`--uploader-cmd`），用假 uploader 覆盖成功 / rc≠0 / size 不符 / 授权缺失 / 中文远端路径，**单测不许真连网盘**。

#### 13.9.2 实证通道：MCP `file_upload_by_url` + 隔离临时隧道（推荐，无需任何密钥）

2026-12-07 实测跑通并回读校验，作为**主通道**；`baidupan-cli` 降为备选（它要 App Key + OAuth，反而更麻烦）。

**链路（每次一个文件，随用随关）**：
1. 待传文件单独放一个只含它的暂存目录；
2. `python -m http.server <port> --bind 127.0.0.1 --directory <暂存目录>`（经 `ops/proc.py` 无窗起）；
3. `cloudflared --config <仅含注释的空 yml> tunnel --url http://127.0.0.1:<port> --no-autoupdate`，从 stderr 提取 `https://[a-z0-9-]+\.trycloudflare\.com`；
4. `file_upload_by_url(url, filename, dir)`，**`dir` 必须 urlencode**；
5. `file_list(dir)` 回读，`size` 与本地一致才写 `backup_ref`（取返回 `path`）+ `verified=true`；
6. **立即关** cloudflared 与 http.server，确认端口关闭。**公网暴露必须随用随关。**

**已踩的坑（务必写进实现）**：
- 本机 `~/.cloudflared/` 存在命名隧道凭证，直接 `tunnel --url` 会**复用命名隧道**，给出一个没有公网主机名的域名，访问恒 404。必须用 `--config <空yml>` 强制 quick tunnel。
- `make_dir` 的 `path` 与 `file_list` 的 `dir` 都要 urlencode（中文目录名）。
- 关隧道时按命令行匹配**自己的空 yml 名**，别误杀用户既有的 `fileport`、`qwen-dashboard` 命名隧道。

**实证记录**：本地 115702 字节 → 上传 `errno=0`、`size=115702`、`path=/知行量化/_probe/aqs_ledger_20261207_180628.jsonl`；`file_list` 回读 size 一致；收尾后 18765 端口关闭、临时隧道进程消失。

## 13.10 百度网盘「同步空间」使用规则（双向同步，必须设边界）

用户曾把 `D:\Projects` 设成网盘自动同步目录（客户端 2026-12-07 18:33 起生效，12 个进程在跑）。**该设置已被收窄为单一独立目录** `D:\知行量化备份\`（见 13.10.3 / 13.10.4）——因为同步整个 `D:\Projects` 等于把 40.24 GB / 108,083 个文件（含 `.git`、`.venv`、28 GB 可再生产缓存）整体上传。同步空间这个机制本身很省事：写本地目录就等于上云，还带历史版本。但**双向同步 + 大型代码仓库 = 四个必炸的点**，所以必须设边界。

### 13.10.1 实测体量（2026-12-07）

| 路径 | 体积 | 文件数 | 是否该同步 |
|---|---|---|---|
| `D:\Projects` 全部 | **40.24 GB** | **108,083** | 否 |
| `a-share-quant-selector` | 38.25 GB | 105,392 | 否 |
| └ `data/` | **28.16 GB** | 32,974 | 只同步凭证类，不进缓存 |
| └ `.venv/` | 0.43 GB | **12,909** | **绝对不同步**（虚拟环境，换机不可复用） |
| └ `.git/` | 0.03 GB | 1,250 | **绝对不同步**（见下） |

### 13.10.2 四条硬约束

1. **禁同步 `.git/`**：客户端在 git 写对象/索引的过程中做快照，云端那份会是**半截仓库**。本地不会坏，但将来"从云端恢复"会得到一个损坏的 git 目录，这比没有备份更糟（会让人误以为有备份）。
2. **禁同步 `.venv/`、`__pycache__/`、`node_modules/`**：一万多个文件、几百 MB 的纯垃圾，白白拖慢同步并占用云端配额。
3. **`data/` 只同步凭证类**（`data/decisions/`、`data/rounds/`、`reports/`、`artifacts/`、周归档包），行情/财务等可再生产缓存**不同步**（占 28.16 GB 的绝大多数，丢了能重下）。
4. **同步目录内只增不删**：双向同步会把本地删除传到云端。归档目录里的文件禁止被自动化删除；确需清理走人工，并先在云端确认。

### 13.10.3 约定落盘目录

- 网盘同步根（客户端落盘）：`D:\知行量化备份\`
- **本系统唯一允许写入的归档目录**：`D:\知行量化备份\`
  - `weekly/` —— 周归档包 `l1_<YYYY-Www>.tar.gz` 与 `l3_<YYYY-Www>_partNN.tar.gz`
  - `ledger/` —— 决策台账、轮次交接的只读副本
  - `MANIFEST.txt` / `sha256sum.txt` —— 每批归档的清单与校验和
- 除该目录外，`D:\Projects` 下**不得**新增自动写入口。

### 13.10.4 客户端必须做的设置（只能人工在 GUI 完成）

**不再让同步空间覆盖 `D:\Projects`**（那会把 40 GB / 108,083 个文件、含 `.git` 与 `.venv` 一起传）。改为：同步空间只指向独立目录 `D:\知行量化备份\`。

- 客户端 → 同步空间 → 关闭/移除原来的 `D:\Projects` 映射（或在「选择性同步」里取消 `a-share-quant-selector`、`compass_sniff`、`_ci_fix_wt` 全部勾选）；
- 新增同步目录 `D:\知行量化备份\`（目录已建好，含 `weekly/`、`ledger/`、`audit/` 与 `README.md`）；
- 设置完成后的判据：客户端传输队列里**不再出现 `.venv` 或 `.git` 路径**，且 `知行量化备份` 下的文件能正常同步（可放一个 1 KB 测试文件验证双向）。

### 13.10.5 与 §13.9 的关系

「同步空间」可用时，**它是首选通道**（零凭据、有历史版本、增量）；`MCP + 隧道`退为兜底（同步客户端异常时用），`baidupan-cli` 再退一层。无论走哪条，`data_manifest.json` 的 `backup_ref` 都必须指向**云端可寻址的真实路径**，不许写"已同步"这种无法验证的话；校验仍以 size/sha256 比对为准。
