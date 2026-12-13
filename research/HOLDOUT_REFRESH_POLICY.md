# Holdout 面板刷新与重封策略（q-011）

> 适用范围：`data/holdout/panel/**`（密封区间输入，回测/评估方可读）与
> `data/holdout/sealed/**`（结果与指标，仅月度揭封/封存进程可读）。
> 配套代码：`research/holdout.py`；本文件规则与代码函数一一对应，不是散文约定。

## 1. 隔离红线（先于一切刷新动作）

- 评估/训练路径**只读 `panel/`**，不得读取 `sealed/` 内历史结果数值；
  `sealed/` 的访问由 `HOLDOUT_REVEAL=1` 环境变量护栏（`_require_reveal_access`）控制。
- 密封区间、股票池、成本假设属 **C 级 / §1.3 请示区**，agent 不得自行更改；
  代码内冻结为常量 `HOLDOUT_INTERVAL`、`EVAL_TOP_N`、`COMMISSION_RATE` 等。
- 刷新与重封过程不起 GPU 作业、不加载模型。

## 2. 面板重建触发条件

`plan_panel_refresh(*, base=None, raw_repaired=False)` 比对当前面板指纹
（`panel_fingerprint`：panel CSV 与 `interval.json` 的 sha256、股票数、行数、区间、built_at）
与最近一次封存记录里登记的面板指纹，输出 `triggers`：

| 触发条件 | 含义 | 判定来源 |
|---|---|---|
| `panel_missing` | 面板 CSV 或 `interval.json` 缺失/不可读 | 文件系统实读 |
| `panel_drift` | 当前面板哈希 ≠ 最近封存记录登记的面板指纹（面板被重建过、或行情修复后未重封） | 指纹比对 |
| `raw_repaired` | 上游个股行情修复/补数完成（由操作者显式传入 `raw_repaired=True`） | 外部输入 |

`refresh_required = bool(triggers)`。无触发时不得重建面板、不得重封。

### 2.1 重建流程（触发后）

1. `build_panel()`：从现有个股 CSV 快照密封区间行情到 `panel/`，只读复用现有 loader，
   不改任何 loader；写完回写 `panel/interval.json`（股票数、行数、区间、built_at）。
2. `panel_fingerprint()` 对新面板重新计算 sha256 与计数。
3. 重封时把新面板指纹写进封存 payload 的 `meta.panel_fingerprint`，使后续
   `panel_drift` 比对有据可依。

## 3. 旧 sealed 结果处置规则

**总原则：既有 sealed 产物一律保留，不覆盖、不删除；哈希留痕可追溯。**

1. **已揭封产物不可变**：`reveal()` 成功后 `mark_revealed()` 把条目登记为
   `revealed=true`、`revealed_at` 时间戳；此后 `seal_result()` 对同名产物直接抛
   `PermissionError`，禁止覆盖。
2. **未揭封产物默认也不覆盖**：同名产物已存在且未揭封时，`seal_result()` 默认抛
   `PermissionError`；只有显式 `allow_replace=True`（仅限替换占位基线这一场景）才放行。
3. **占位基线一次性替换 + 先归档**：放行替换前，`_archive_existing()` 把旧产物字节与
   sha256 复制到 `sealed/archive/<旧 sealed_at 时间戳>/<artifact>`，并在 manifest 的
   `archived_entries` 登记：`artifact / sha256 / size_bytes / sealed_at / archived_at /
   reason / archived_path`。归档条目与原条目都不删除。
4. **版本化重封**：面板刷新后若需重新封存，新建版本化产物（如 `result_<month>_v2.json`），
   旧版本继续留在 `sealed/` 与 manifest 中；不得在原文件上改数值。
5. **孤儿文件校验**：`verify_sealed()` 校验 manifest 哈希一致性；`archive/` 子目录
   不参与孤儿文件判定，其余未登记文件报问题。

### 3.1 目录与 manifest 留痕结构

```
data/holdout/
├── panel/
│   ├── panel_2020.csv          # 密封区间行情（评估方可读）
│   └── interval.json           # 区间/股票数/行数/built_at
└── sealed/
    ├── manifest.json           # 条目 + archived_entries 留痕
    ├── result_2026-12.json      # 当前封存产物
    └── archive/
        └── <sealed_at>/         # 被替换产物的归档副本
            └── result_2026-12.json
```

manifest 条目字段：`artifact / kind / sha256 / size_bytes / sealed_at / note / source /
revealed / revealed_at`；`archived_entries` 见 §3.3。

## 4. 哈希留痕与可追溯性

- 每个封存产物落盘前计算 sha256（`_sha256_bytes`），与字节数、时间戳一起登记 manifest。
- `verify_sealed()` 重新读取产物字节复算哈希，与 manifest 登记值比对；不一致即报
  “哈希不一致”。
- 归档副本保留旧 sha256；任何一次替换都能从 `archived_entries` 回溯到被替换前的
  产物指纹与封存时间。

## 5. 可执行入口

| 动作 | 函数 | CLI |
|---|---|---|
| 读面板 + 评估（只读 panel/） | `evaluate_holdout()` | `python -m research.holdout --evaluate` |
| 面板指纹 | `panel_fingerprint()` | — |
| 跑评估并封存 | `run_and_seal(month=..., allow_replace=...)` | —（在代码/测试中调用） |
| 刷新/重封计划 | `plan_panel_refresh(raw_repaired=...)` | `python -m research.holdout --refresh-plan` |
| 揭封并登记 revealed | `reveal(month=...)` → `mark_revealed()` | `python -m research.holdout --reveal --month YYYY-MM` |
| 完整性校验 | `verify_sealed(sealed_dir)` | — |

## 6. 不可自行决定的事项（§1.3 请示区）

- 改动密封区间起止、股票池口径、佣金/滑点/容量成本假设；
- 把 `sealed/` 历史结果数值用于训练、调参或反向优化；
- 删除归档副本或清理 manifest 历史条目。
