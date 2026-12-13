# ops/SWARM_PROTOCOL.md — 跨平台多智能体接手协议 v1

> 目标只有一句：**任何一个 agent（doubao / dsh / qwen / 未来新平台）读完一份胶囊，就能接着上一位继续干，不靠厂商会话、不靠某一个人。**
> 本协议只碰 `ops/`、`tests/`、`reports/`，不改 `strategy/`、不启第二个派工器、不建定时任务。
>
> **2026-12-07 起统一入口：`python ops/collab.py status|assign|audit|handoff`。**
> 设备、车道、派工、审计、胶囊都从这一层读；本文件与 `ops/COLLAB.md` 冲突时，以 `ops/COLLAB.md` 为准。

## 1. 四层结构

| 层 | 文件 | 作用 | 失效时的表现 |
|---|---|---|---|
| 入口层 | `ops/collab.py` + `ops/collab_devices.json` | 设备/车道/派工/审计/胶囊的唯一快照 | 换设备后不知道谁能接、能开几路 |
| 任务层 | `data/worklog/<task>.json` | 接手胶囊：目标/验收/基线/已完成/测试证据/下一步 | 换平台后从头再来 |
| 调度层 | `ops/swarm.py` | 安全最大并发、文件/车道/通道约束、单点审计 | 8 路空转或 429 雪崩 |
| 轮次层 | `data/rounds/latest_handoff.json` | 上一轮统筹的交接与下一轮配额 | 下一轮无目标、无人负责 |

三层都只读仓库里的**,**不读任何厂商会话。平台只是「谁来执行」的通道，不是事实源。

## 2. 接手胶囊（Agent Capsule）

### 2.1 必填字段

```json
{
  "task": "q-xxx",
  "title": "一句话标题",
  "goal": "这条任务到底要什么（可判真假）",
  "accept": ["验收条件 1", "验收条件 2"],
  "base_commit": "8e16441",
  "state": {
    "status": "in_progress|blocked|done",
    "phase": "recon|implement|test|review|handoff",
    "next_actions": ["下一棒第一步", "第二步"],
    "files": ["ops/xxx.py"],
    "artifacts": ["reports/xxx.md"],
    "tests": [{"cmd": "pytest tests/xxx.py -q", "rc": 0, "tail": "6 passed"}],
    "blockers": []
  }
}
```

`accept` 不允许写「优化一下」；`next_actions` 至少一条；`tests` 必须是真实命令 + 真实 rc，没有就写「无」，不许编。

### 2.2 开工/收工动作

```bash
# 开工：先读胶囊（派工器会把它自动拼在提示词最前面）
python ops/worklog.py capsule q-xxx

# 没有账：先开账（accept 写验收口径）
python ops/worklog.py open q-xxx --title "..." --goal "..." --accept "..."

# 每完成一个可验证步骤：写检查点（没有 --next 会被拒绝）
python ops/worklog.py checkpoint q-xxx --phase implement \
  --did "写完 swarm 容量算法" --next "补单测" --test "pytest -q|0|6 passed"

# 收工：写总结并关闭
python ops/worklog.py close q-xxx --summary "..." --status done
```

任何 agent 换手时，`cli_router.py` 会先尝试注入 `capsule`，注入失败才退回旧 `brief`；注入失败不拦派活，但会在日志里留痕。

## 3. 安全最大并发（不是「把 8 个槽填满」）

`ops/swarm.py capacity` 取四个约束的交集：

```
total_cap = min(policy.max_parallel, dispatcher.max_parallel, rate_guard.cap)
headroom  = total_cap - 在跑数
free_slots = min(
  headroom,
  可派车道空位合计,           # slot_policy.json + 上一轮 supply_plan；orchestrate 留给统筹
  独立候选数                   # 文件不重叠、无声明任务 ≤2
)
safe_width = 在跑数 + free_slots
```

`capacity` 同时输出 `safe_width`（总在跑上限）与 `free_slots`（现在还能补几路）。**在跑 2、限流闸 2 时 safe_width=2、free_slots=0**，再派就是超发——这是 2026-12-07 22:55 实测踩到的边界。`dispatcher.max_parallel` 也参与计算：policy 改成 8 但派工器仍跑 2，算法不会假装能派 8。

- **车道**：当前 `orchestrate 1 / research 3 / ops 2 / data|audit|docs 0 + elastic 1`，合计 7，离 `max_parallel=8` 还差 1 个未命名槽；要真正开满 8 路，应把 research 提到 4（`sum(lanes)+elastic=8`），而不是让第 8 路无车道归属。elastic 按 `research→ops→data→audit→docs` 补位。
- **文件**：两条任务的 `files` 有交集就不许同轮；未声明 files 的并发最多 2 条。
- **通道**：`platform_hub.matrix_rows()` 的健康通道数、日额度、冷却；只有 1 条健康通道时审计直接报 `critical`。
- **限流**：`.dispatcher_state.json` 的 `quota_probe=rate_limited`（2 小时内）或 `rate_backoff.until` 未结束 → 并发压到当前 `max_parallel`（通常 2）。

命令：

```bash
python ops/swarm.py capacity --json     # 现在安全几路、为什么不是 8
python ops/swarm.py plan --json         # 这一轮最多派哪些活、每条被挡的原因
python ops/swarm.py audit              # bus-factor 审计，critical 时 rc=2
python ops/swarm.py manifest --out data/logs/swarm_manifest.json
```

`manifest` 的每一路都带 `capsule_cmd` 与 `checkpoint_cmd`，派工器/人可以直接照着起。

## 4. 不在一棵树上吊死

`swarm.py audit` 检查六类单点：

| 单点 | 判据 | 处置 |
|---|---|---|
| 通道 | 健康通道 ≤1，或最大通道占日额度 ≥60% | 恢复第二通道（换号/解除暂停/装 codebuddy）；否则压并发到 1-2 |
| 统筹 | `data/rounds/current.json` 无进行中轮次 | 开轮 `round.py open`，或每小时跑 audit 由任一 agent 接管 |
| 文件 | 单文件被 ≥30% 待办引用 | 拆文件/拆目录，或合并同文件任务 |
| owner | 一个 owner 持有 ≥一半在跑任务 | 按文件边界拆给不同 owner，owner 只协调 |
| 接手 | 在跑任务缺 `goal/accept/next_actions` | 立即补 checkpoint；未补齐前不许开新路 |
| 交接 | 有轮次目录但无 `latest_handoff.json` | 补写交接，或确认未开轮 |

退出码：`0` 无 critical；`2` 有 critical（通道单点、接手缺口）。巡检应把它当硬闸，不是提示。

## 5. 最大子智能体攻坚（fan-out）

当需要一次开多路时，按下面顺序，不允许「先开 8 路再想办法」：

1. `python ops/swarm.py audit`：有 critical 先处置（尤其通道与接手缺口）；
2. `python ops/swarm.py manifest --out data/logs/swarm_manifest.json`：拿到本轮 `max_agents`；
3. 每个 worker 只拿一条 task + 自己的 capsule，不共享厂商会话；
4. 文件有重叠的 worker **不许同轮**；需要同文件协作时，用 `git worktree` 各开分支，最后由一个 integrator 合并；
5. 每个 worker 完成一个步骤就 checkpoint；换手时下一位先读 capsule，再 `git status` 核对，不重做已完成项；
6. 所有 worker 收工后跑 `python ops/swarm.py audit`，确认没有新增接手缺口，才允许下一轮。

`max_agents` 是**安全上限**，不是 KPI；空槽可以等，白干和 429 不行。

## 6. 验收

```bash
python -m pytest tests/test_worklog.py tests/test_swarm.py -q
python ops/swarm.py audit          # 允许 warn，critical 必须为 0 才算可发布
```

新增协作逻辑必须带单测；没有测试的「优化」视为没做。
