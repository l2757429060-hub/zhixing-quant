# ops/agent_collab.md — 智能体协作：最高优先级优化轨道

> 2026-12-07 用户拍板：**「把智能体协作先列为最高等级去持续优化」**。
> 从今天起，协作面的缺陷默认 P0/P1，压过研究报告类的 P2/P3；任何新任务先问一句
> 「它提升下面六个指标里的哪一个」，答不出来就不该占槽位。

## 1. 为什么它排第一

8 路并行的产出 ≈ 单路质量 × 并行度 × **有效工时率**。当前瓶颈不在策略研究，而在协作损耗：

| 2026-12-07 实测 | 现象 | 代价 |
|---|---|---|
| 槽位账目 | `.dispatcher_slots.json` 被写成 `[]`，队列实有 4 条 in_progress、4 个 tick 活着 | 派工器以为 0 路→继续派（超并发）或虚占（不补位） |
| 供给断档 | 12 条 pending 全 defer，09:45–17:35 真空 6.5h | 8 槽空转半天，白烧值班时间 |
| 白干 | `slot_task_mismatch｜派出 q-390，实际认领 无`（认领延迟 30–60s） | 一路 tick 起来没活，烧一次日预算 |
| 口径不一致 | 可干判定只认 `defer_until`、不认 `not_before` | 每轮白开一次 run，`--status` 与实派不符 |
| 交接丢失 | 上一路的坑只写在对话里，下一路重踩（类名 `TradingEngine`、here-string 转义） | 同样的错一天犯两次 |

这些都不是「策略问题」，却是让策略研究变慢的直接原因。研究可以慢一天，派工器空转一天就是 8×24 路时的净损失。

## 2. 六个指标（唯一验收口径）

1. **槽位准确率** = `|slots ∩ queue.in_progress| / max(len(queue.in_progress),1)`，目标 100%，低于 80% 记事故。
2. **有效工时率** = 有 claim 的 tick 分钟 / 全部 tick 分钟，目标 ≥ 90%。
3. **日供断时长** = 「可干=0 且 槽位<并发上限」的累计分钟，目标 ≤ 30 min/日（夜间批跑不计）。
4. **冲突白干** = `board check` 撞车后放弃的次数 + `slot_task_mismatch` 次数，目标 0。
5. **日吞吐** = `queue.py stats` 的 done 增量，目标 ≥ 40 条/日（当前基线 366 累计）。
6. **复燃率** = 同一 bug 重开任务次数（q-332 可干口径、q-392 槽位账目都是复燃），目标 0 —— 修就修到有单测。

> **口径对账（q-451）**：以上六项是**判定标准**，不在下文改动；但「文档公式」与「实现算法」的实际分叉
> （吞吐数 done 行而非 queue stats、复燃两套实现、白干含 claim_refused 等 9 条）已逐项登记在
> `reports/collab_metrics_reconcile_2026.md`，复算脚本 `scripts/collab_metrics_reconcile.py`。
> 引用任一读数时必须带偏差码；登记表腐烂（出现未登记差异/文档被改）脚本直接 rc=3。

## 2.5 统一入口（2026-12-07 起）

协作不再分别读 `platform_hub`/`cli_router`/`dispatcher`/`round`/`worklog`/`swarm` 六份状态。
先跑 `python ops/collab.py status`，它一屏给出：

- 设备在线/离线与能力（`write/shell/git`）；
- 六车道占用/配额/空位，以及当前统筹任务；
- 在跑任务、待办数、完成数；
- `python ops/collab.py assign --limit 4` 会给这一轮最多 4 路：第 1 路优先统筹，
  研究至少 1 路，运维按配额；每条都带 `python ops/worklog.py capsule <task>`；
- `python ops/collab.py audit` 会把跨设备单点（只有 1 台在线）与壳能力单点列为 critical。

规则：**统筹必须有在跑的统筹任务**，不是给队列条目打 `lane=orchestrate` 就算；
`round.py status` 无进行中轮次时，`audit` 仍会报 `coordinator_absent`（除非有统筹任务）。
详见 `ops/COLLAB.md`。

## 3. 当前优化队列（按优先级）

| 任务 | 内容 | 状态 |
|---|---|---|
| q-392 | 槽位存活判定：cmd 或其子 node 任一活着即算活；reap 前二次确认 + journal | 进行中（2026-12-07） |
| q-393 | `ops/collab_health.py`：从 journal.jsonl + queue.json + slots 算上面 6 个指标，出一页 `reports/collab_health.md` | 待办 |
| q-394 | `handoff brief` 增补「每路正在改的文件 + 槽位实况 + 最近 30 分钟 journal 摘要」 | 待办 |
| q-395 | claim 前自动 `board check`：撞车就换一条，把「白干」挡在唤起之前 | 待办 |
| q-396 | 供断预警：`patrol` 发现「可干<2 且 6 小时内有空窗」就自动拆一条准备件进队列 | 待办 |

新任务进 backlog 时 `goal` 一律写 `t4_infra`、`priority` 写 0 或 1；不再往这条轨道塞「再写一份分析」的活。

## 3.5 槽位配额（防止协作把研究挤下线）

协作是**优化顺序**第一，不是**用槽**第一。8 路并行的固定配额：

| 线路 | 槽位 | 说明 |
|---|---|---|
| 研究 / 证据（t1、t2） | 保底 4 路 | 前瞻链、因子、成本、归因；可干研究 <2 条时先补研究再补协作 |
| 协作 / 基础设施（t4） | 最多 3 路 | 槽位账目、handoff、白干治理 |
| 运维 / 值班 | 1 路 | patrol、看门狗、推送 |

超配额时协作任务排队等槽，不许把研究挤下线（2026-12-07 用户：研究也要进行）。

## 4. 节奏

- **每 tick**：开工读 `handoff brief` + `worklog capsule <task>`，claim 时写清 files；每完成一个可验证步骤写 `worklog checkpoint`；收工写 done 的证据 + `decisions_log` 一行。
- **每轮派工前**：`python ops/swarm.py audit`，critical（通道单点/接手缺口）先处置；`swarm.py manifest` 给出本轮安全最大子智能体数，不按 8 硬填。
- **每小时**：`patrol` 读一次槽位/可干/白干；低于指标就在 journal 记 `collab_warn`。
- **每周一**：`collab_health.py` 出周报，六个指标各一行结论；连续两周不达标的指标升级成专门任务。

## 5. 红线（与全系统一致）

- 不动 `strategy/`（策略冻结）；协作优化只碰 `ops/`、`tests/`、`reports/`。
- 不加定时器（用户明确拒绝）；复用现有 `AStock-Watchdog`（5 分钟）与 `patrol`（每小时）。
- 不为「填满槽位」灌低价值活：空槽可以等，白干不行。
- 任何协作修复必须带单测，否则视为没修（复燃率的来源就是「改了没测」）。
