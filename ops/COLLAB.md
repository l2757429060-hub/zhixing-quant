# ops/COLLAB.md — 跨设备多智能体协同（统一入口 v1）

> 一句话：**设备、车道、派工、审计、接手胶囊，全部从 `ops/collab.py` 读；不要再分别读六个脚本各猜一半。**
> 本模块只碰 `ops/`、`tests/`、`reports/`，不改 `strategy/`、不启第二个派工器、不建定时任务。

## 1. 为什么收口

此前协作逻辑分散在 `platform_hub.py`（通道）、`cli_router.py`（一次调用/换平台）、
`dispatcher.py`（唤醒/槽位/租约）、`round.py`（轮次/交接）、`worklog.py`（胶囊）、
`swarm.py`（并发/单点）六个文件。结果是：

- `safe_width` 只在审计里出现，真实派发仍按队列硬跑；
- 车道靠人肉打 `lane` 标签，没有统筹任务也能显示“统筹 1/1”；
- 换设备后不知道哪台有仓库、哪台能跑 shell；
- 每个脚本各存一份设备/能力/配额真值。

`ops/collab.py` 是**唯一入口**：它不替代底层实现，只把六份真值读成一份快照，
并按“车道 → 文件 → 设备”给出这一轮最多能开几路、每路在哪台机器、下一棒读哪条胶囊。

## 2. 命令

```bash
# 一屏：设备在线/离线、四车道占用/配额、在跑任务、统筹是谁
python ops/collab.py status

# 安全并发：policy ∩ 限流闸 ∩ 车道空位 ∩ 独立候选
python ops/collab.py capacity

# 车道占用/空位；缺统筹会红
python ops/collab.py lanes

# 设备注册表（在线判定：本地必须仓库真实存在；远程只认显式 status）
python ops/collab.py devices

# 这一轮最多 N 路：车道 → 文件冲突 → 设备能力；不改队列、不启进程
python ops/collab.py assign --limit 4

# 单点审计：通道/统筹/文件热点/owner/接手/跨设备/壳能力
python ops/collab.py audit

# 任意平台都能读的接手胶囊（委托 worklog）
python ops/collab.py handoff q-680

# 每路的设备、车道、capsule、checkpoint、同步命令
python ops/collab.py manifest --limit 4

# 只把缺失的 lane 写回队列（不覆盖显式 lane；原子替换 queue.json）
python ops/collab.py apply-lanes

# 导入副本「可接手」三步门槛：基线 head / 胶囊 HEAD / pytest 子集；缺哪项就 rc=1 点名
python ops/collab.py verify --root data/collab/inbox/<bundle_id>/repo
```

`assign/manifest` 是**只读**的：它给出 `selected`、`holds`、`lane_gaps`，
真正派工仍由唯一派工器执行；`apply-lanes` 是唯一会写队列的命令。

## 3. 设备注册表

`ops/collab_devices.json`：

```json
{
  "id": "desktop",
  "name": "DESKTOP-XXXXXXX",
  "os": "windows",
  "root": "D:\\Projects\\a-share-quant-selector",
  "transport": "local",
  "capabilities": ["write", "shell", "git"],
  "max_parallel": 4,
  "lanes": ["orchestrate", "research", "ops", "data", "audit", "docs"],
  "status": "online",
  "note": "主力机；派工器与仓都在本机"
}
```

字段规则：

- `root`：该设备上的仓库绝对路径；本地设备 `Path(root).exists()` 为假即判离线。
- `transport`：`local|ssh|remote`；非本地不探活，只认 `status`，避免“配置写了就算在线”。
- `capabilities`：`write|shell|git`；代码任务要求 `write+shell`（与 `cli_router._task_need` 同口径），
  只有 `write` 的平台不能承接 `.py/.ps1` 任务。
- `lanes`：该设备允许接的车道；空表示不限制。
- `max_parallel`：该设备本地并发上限；`assign` 只做展示，真正槽位仍由 dispatcher 管。

新增设备的最小流程：

1. 在目标设备 `git clone` 本仓库，跑 `python -m pytest tests/test_collab.py tests/test_worklog.py -q`；
2. 在 `collab_devices.json` 补一行，`status` 先写 `offline`；
3. 验证 `python ops/collab.py devices` 显示在线、`capacity` 能看到它；
4. 再把 `status` 改 `online`，并在 `agent_collab.md` 记录切换时间。

## 4. 车道

固定六条：`orchestrate/research/ops/data/audit/docs`。配额在 `ops/slot_policy.json`。
`infer_lane` 的规则：

1. 显式 `lane` 在六条内 → 直接用；但显式 `orchestrate` 仍要过统筹资格校验，非统筹任务会被改判（见下）；
2. 统筹任务（`role=coordinator` 或标题含“统筹/coordinator/开轮/轮次/调度权/供给分配/round protocol”）→ `orchestrate`；
3. 含“研究/回测/A/B/因子/alpha/证据/实验” → `research`；
4. 含“文档/README/说明” → `docs`；含“数据/清洗/行情” → `data`；含“审计/复核/对账” → `audit`；
5. 文件是 `.py/.ps1/.sh/.bat/.ipynb` 或在 `tests/scripts/ops/` 下 → `ops`；
6. 都没有 → `research`（与 ROUND_PROTOCOL 的默认一致）。

**统筹保留席**：`orchestrate` 那 1 路只收真正的统筹任务，`handoff`/`round.py` 工具修复、交接文档、普通“协调”类任务一律不占；`handoff/交接` 不再作为推断统筹的关键词。非统筹任务即使误写 `lane=orchestrate`，`apply-lanes` 会改判，派工前 `lane_open` 也会拒绝。

**统筹不是标签**：`orchestrate` 必须有一个在跑的统筹任务（2026-12-07 夜：`q-678` 已跑完四车道统筹，
当前 `q-680` 占统筹位，`q-682` 已排队接力），
它的职责是读 `handoff` + `audit`、给研究和运维派工、写 `data/rounds/round-003/coordinator.md`。
`audit` 只有看到在跑统筹任务时才不报 `coordinator_absent`。

## 5. 派工顺序与安全并发

`assign` 的顺序是固定的：

1. `orchestrate` 先选；没有候选就报 `lane_gaps=["orchestrate"]`，不拿研究顶；
2. `research` 按 priority/created_at 选，最多填满配额；
3. `ops` → `data` → `audit` → `docs`；
4. 每个候选都要过三关：文件不与在跑/已选冲突、设备在线、设备能力覆盖 `task_need`；
5. 任一条被挡都写进 `holds`，带原因，不静默丢。

安全并发仍以 `swarm.capacity` 的 `safe_width` 为准：`policy_max ∩ 限流闸 ∩ 车道空位 ∩ 独立候选`。
`assign` 的 `cap` 不能超过 `max_parallel - 在跑`，也不能超过六条车道空位之和。

### 5.1 协调席只调度不抢活

`orchestrate` 是**保留席**，不是“高级执行位”。派工器给统筹 tick 的提示词原文在
`ops/dispatcher.py::COORDINATOR_PROMPT`，边界以它为准：

- **只做全局调度与收口**：看六车道占用/空位、消文件冲突、补下一轮供给、写轮次交接；
  不写业务代码、不跑回测、不替研究/运维/数据/审计/文档车道交付。
- **只写两处**：本任务登记的 `reports/` 统筹报告与 `data/rounds/<当前轮>/coordinator.md`；
  不改 `strategy/`、不改别人的脚本、不擅自 kill 在跑进程、不改别人任务状态。
- **不占保留席做普通活**：普通运维/研究/文档任务即使误标 `lane=orchestrate`，也要按
  `is_coordinator_task` 改回原车道；统筹槽同时只留一个真统筹（见 §4「统筹保留席」）。
- **不越权扩容**：不启动第二个 dispatcher、不创建/修改定时任务、不宣称盈利。

判断口径：统筹 tick 的产出应是“报告 + coordinator.md + 补给建议”，而不是一串业务代码。
发现自己在改业务文件，就是抢了别的车道的活，停下并写进报告。

### 5.2 空派租约 120 秒释放

`ops/orchestrator.py::FAST_FAIL_LEASE_SEC = 120` 管的是“派出去、对方还没 claim”的窗口。
完整规则分两层：

- `LEASE_SEC = 600` 是正常租约：刚派出去的任务在窗口内不会再派第二次，防 q-102 那种
  “第一路 claim 失败秒退 → 槽位回收 → 下一轮又派”的重复派工循环。
- `FAST_FAIL_LEASE_SEC = 120` 是快速失败下限：只有**进程还活着**（在 `slot_tasks` 或
  `in_progress` 里）才继续按 600 秒保护；两者都没有且已过 120 秒，说明上一路很可能在
  启动/认领前就退了（CLI 限流、启动崩溃），此时允许重新派，不能把空派锁满 10 分钟。

2026-12-08 07:16 实测：q-882 派工即撞 `710022004`（Too many requests），assigned 租约
一直挂到 07:26，真统筹反而迟迟派不出去——这就是把“限流秒退”误当“活着”的代价。
排查口径：看 `ops/.dispatcher_state.json` 的 `assigned`/`slot_tasks` 与队列 `in_progress`；
**槽位能证明进程活着，assigned 时间戳只能证明“派过”**，两者都没有时以 120 秒为准。

## 6. 跨设备接手

任何 agent 换设备/换平台，只做三步：

```bash
python ops/collab.py status
python ops/collab.py handoff q-xxx
python ops/worklog.py checkpoint q-xxx --phase implement --did "..." --next "..."
```

同步只走 git，不走厂商会话：

```bash
git -C <root> fetch origin
git -C <root> status --short
git -C <root> log --oneline HEAD..origin/main
```

不要 `git pull --rebase` 直接覆盖：本仓库长期 `origin/main` 落后/领先同时存在（12-07 实测
`468 behind / 579 ahead`），先看 diff 再决定 merge/cherry-pick。

### 6.1 没有共同 remote / 没有共享盘时：可搬运快照

`ops/collab_transport.py` 把「代码子集 + 队列 + 车道策略 + worklog + 当前 round +
胶囊」打成一个自包含 zip；任何文件传输（U 盘、聊天附件、对象存储、HTTP URL）
都能搬。导入只解到 `data/collab/inbox/<bundle_id>/repo`，不覆盖现场 queue。

```bash
# 源设备：导出（默认带运行中任务；也可 --tasks q-682,q-681）
python ops/collab.py export --tasks q-682,q-681 \
  --out data/collab/export/cross_device_bundle.zip

# 接收设备：先验 sha256 再解；接收方自动注册为 online（只改 inbox 副本）
python ops/collab.py import --source <本地路径或 https URL> \
  --device-id vm --device-name 云主机

cd data/collab/inbox/<bundle_id>/repo
python ops/collab.py devices      # vm 在线
python ops/collab.py status       # 同一份队列/车道/round
python ops/collab.py handoff q-682
python ops/collab.py verify --root .   # 三条全绿 rc=0 才算「这台能接手」；缺基线/缺测试会点名
```

本机仓首次验证时 `.collab_baseline.json` 还不存在（它由 bundle 导入写入），
可真仓跑一次 `python ops/collab.py verify --root . --write-baseline` 落一份 git HEAD 基线快照；
之后 `verify` 只读，三项任一不绿即 rc=1 并打印缺哪项。

2026-12-07 实测（Windows `DESKTOP-XXXXXXX` → Linux 云主机）：

- 导出 427,373 字节；云主机 `curl` 下载后 `collab_transport.py inspect` 校验通过；
- 云主机导入 `bundle-20261207T234845`，`ops/collab.py devices` 显示 `vm 在线`；
- 同一份 `handoff q-682` 在云主机可读，且云主机 `worklog.py checkpoint q-682` 成功；
- 回传 `vm_receipt.zip`（2,027 字节）到 Windows，确认双向可搬运；
- 云主机用统一 `ops/collab.py import` 二次导入 `/tmp/vm_import_cli` 也成功，接收方不需要记
  `collab_transport.py` 的私有命令；
- Windows `ops/collab.py status` 的 `peers` 能列出这份外部快照（receipt 级可见，不等于
  `vm` 实时在线）。

2026-12-08 v5 复验（全新根，不覆盖旧副本）：

- 导出 `cross_device_bundle_v5.zip` 452,708 字节、head `cac60f4`；云主机下载 sha256 一致；
- 导入 `/home/user/vm/astock_v5/data/collab/inbox/bundle-20261208T011351/repo`；
- `python3 ops/collab.py verify --root . --task q-711` 三项全 PASS、`19 passed`、rc=0，
  胶囊 HEAD 显示 `cac60f4（来源 collab_baseline）`，不再是「未知」；
- 回传 `vm_receipt_v5.zip`（977 字节）落在 `data/collab/receipts/`。

限制：bundle 是**只读快照**，不是 git 远端。接收方合并 queue 前先 diff；真正提交仍要在
接收方仓库初始化 git 或从同一 remote fetch，避免把 zip 当版本库。

## 7. 单点审计

`collab audit` 在 `swarm.audit` 的六类之上补两类跨设备判据：

- `device_single_point`（critical）：在线设备 ≤1，换设备/换厂商后没人接；
- `device_shell_gap`（critical）：在线设备没有一台声明 `shell`，代码任务无法验证。

已有判据仍保留：`channel_single_point`、`channel_load_concentration`、
`shell_capability_gap`、`coordinator_absent`、`file_hotspot`、`owner_concentration`、
`resume_gap`、`handoff_single_point`。

`audit` 退出码：`critical` → 2；`warn/ok` → 0。CI/夜间脚本可据此阻断发布。

## 8. 当前已知限制（诚实清单）

- `vm` 云主机尚未部署本仓库，`collab_devices.json` 标 `offline`；跨设备当前只有一台真在线，
  所以 `audit` 会持续报 `device_single_point` critical，直到第二台跑通 pytest。
- `dispatcher.py --status` 仍显示“并发上限 8 路（默认 8）”，而运行 state 是 `max_parallel=4`；
  这是旧显示 bug，以 `collab status` 的 `policy_max` 与 `ops/.dispatcher_state.json` 为准。
- `assign` 不启动进程、不写队列；真正的租约/心跳仍由唯一 dispatcher 负责。
- `apply-lanes` 直接原子替换 `queue.json`，没有跨进程锁；只在 dispatcher 停机窗口或人工确认时用。
- `safe_width` 已进 `assign/capacity`，但 dispatcher 的 `spawn_tick` 仍按槽位派；下一步是把
  `assign.selected` 作为派工白名单接进 `dispatcher`，而不是再算一套。

## 9. 验收

```bash
python -m pytest tests/test_collab.py tests/test_collab_transport.py \
  tests/test_worklog.py tests/test_swarm.py -q
python ops/collab.py status
python ops/collab.py lanes
python ops/collab.py assign --limit 4
python ops/collab.py audit
python ops/collab.py verify --root .
```

要求：上述测试全绿；`status` 的 `lane` 里 `orchestrate` 有在跑任务；
`assign` 在有空位时至少给出 1 统筹 + 1 研究；`audit` 不再报 `device_single_point`
（desktop+vm 均 online）；`verify` 三项全 PASS 且 rc=0。任何一项缺失都必须写进报告，
不能隐藏。
