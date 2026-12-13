# 上市日台账 `data/pit_universe.json` 最小 schema 与校验器（q-719）

**一句话**：本机没有上市日台账，32 只短历史里 29 只新股无法判断；本文把台账「最小长什么样、
怎么校验、unknown 时绝不判断档」定死，并给出补数据来源与一条可复现的验收命令。

## 1. 为什么需要它

- q-715（`reports/daily_csv_short_history_2026-12-08.md`）：全池 5192 个日线 CSV 中 32 个不足 100 行。
  其中 000004 / 000016 有退市清单的上市日，000048 有 9/5 eligible 反证，属真断档；
  其余 29 只疑似 2026 下半年新股，**本机无上市日数据源，不能判档**。
- `scripts/oos_validate.py`（q-064）已把 `data/pit_universe.json` 定为可选回填文件，
  PIT 时点池的上市/退市/ST 三个维度都从这里取；缺表时它退回「用本地首根 K 线推上市日」，
  这会把「抓取断档」误当「刚上市」，正是 q-715 要避免的前视。

所以本任务先做**schema + 校验器**，不为凑数写任何一条没有出处的上市日。

## 2. schema（v1，2026-12-08）

文件：`data/pit_universe.json`，UTF-8，顶层是扁平对象，**键为 6 位代码**：

```json
{
  "000004": {
    "listing_date": "1990-12-01",
    "source": "szse_delist_list",
    "fetched_at": "2026-12-08T01:40:00+08:00",
    "delisting_date": "2026-07-14",
    "st_ranges": [["2020-01-01", null]],
    "st_current": false
  },
  "_meta": {"coverage": {"note": "仅退市清单，369 只", "as_of": "2026-12-08"}}
}
```

| 字段 | 必填 | 口径 |
|---|---|---|
| `listing_date` | 是（可为 `null`） | `YYYY-MM-DD`；`null` = **明确未知**，不是「没有」；未知时校验器只输出 unknown |
| `source` | 是 | 非空出处，如 `szse_delist_list` / `sse_new_listing` / `akshare:stock_individual_info_em` |
| `fetched_at` | 是 | ISO 日期或时间，记录这条数据何时取得 |
| `delisting_date` | 否 | 同上；早于 `listing_date` 判坏行 |
| `st_ranges` / `st_current` | 否 | 透传给 `oos_validate`，本校验器只查格式 |
| `_meta` | 否 | 注释/覆盖范围；校验器跳过，`oos_validate` 会把它当一条不存在的 code，无害 |

**覆盖范围**：台账只对出现过的 code 负责。没出现的 code 一律 unknown，
**禁止用首根 K 线反推上市日**——首根只是「本机行情从哪天开始」，不是上市日。

### 与 `oos_validate` 的兼容性（重要）

- 扁平「code → 记录」结构就是 `oos_validate.load_universe_records` 直接读的形状（单测已盖）。
- **不要只写一小撮 code 就落盘 `data/pit_universe.json`**：文件一旦存在，`oos_validate`
  就不再走「本地行情推上市日」的兜底，未覆盖的 5000+ 只全部变成「上市日未知」。
  要么等覆盖到全池，要么明确接受这个口径变化并在报告里写清。

## 3. 校验规则与两态

脚本：`scripts/listing_date_ledger.py`

1. **台账缺陷**（rc=2，结果照出但不通过）：缺表、JSON 坏、顶层不是对象、非法 code、
   记录不是对象、缺 `source` / `fetched_at`、`listing_date` 非 ISO、未来日期（> as_of）、
   早于 1990-01-01、退市日早于上市日、`st_ranges` 格式坏。
2. **两态**（对每只短历史票）：
   - `known`：台账有有效上市日，才允许判档
     - 首根距上市日 ≤ 12 个自然日 → `new_listing_partial`（新股部分历史）
     - > 12 天 → `data_gap`（上市已久，行情被截断）
     - 首根早于上市日 → `bar_before_listing`（行情或台账必有一错，不静默归档）
   - `unknown`：缺表 / 无记录 / 记录有缺陷 / `listing_date` 为 `null`
     → **`bucket` 恒为 `null`，理由写明「不判断档」**，既不说断档也不说新股。
3. 短历史口径：行数 `< 100`（与 q-715 的 1-99 行桶一致），自动扫 `data/{00,30,60,68}/*.csv`；
   也可用 `--codes` 只核对指定代码。

退出码：`0` 台账无缺陷；`2` 台账缺表/坏行/未来日期；`1` 行情读不了。

## 4. 补数据来源

| 来源 | 覆盖 | 状态 |
|---|---|---|
| `data/pit_finance/members.csv` | 369 只退市股，含 `listing_date`/`delisting_date` | 已有，可作引导（`--bootstrap-members`） |
| akshare `stock_individual_info_em` | 在市 + 新股 | 2026-12-08 网络不可达（RemoteDisconnected） |
| 交易所新股发行/上市公告（巨潮、上交所、深交所） | 2025-2026 新股 | 需逐只抓取，建议按代码批量落盘并记 `source`/`fetched_at` |
| 交易所退市清单 | 退市股 | 已在 `members.csv` |

推荐流程：先把 29 只疑新股逐只补进台账（哪怕只补 2025 年后的），再跑第 5 节命令；
unknown 降到 0 之前，**任何报告都不得把这 29 只写成「新股」或「断档」**。

## 5. 验收命令

```bash
# 用现有退市清单引导跑一遍（本机当前可跑，32 只：known 2 / unknown 30，rc=0）
python scripts/listing_date_ledger.py --bootstrap-members \
  --report reports/listing_date_ledger_2026-12-08.md \
  --json-out reports/listing_date_ledger_2026-12-08.json

# 台账缺失场景（应 rc=2 且 32 只全部 unknown、bucket 全空）
python scripts/listing_date_ledger.py

# 只核对指定代码
python scripts/listing_date_ledger.py --bootstrap-members --codes 688827,301569,000048

# 单测（17 个：缺表/坏行/未来日期/新股/断档/null 未知/CSV 引导/oos 兼容）
python -m pytest tests/test_listing_date_ledger.py -q
```

## 6. 2026-12-08 实测结论

- `members.csv` 引导：台账 369 只、0 缺陷；32 只短历史 → **known 2（000004/000016，均 `data_gap`）、
  unknown 30**（含 000048 与 29 只疑新股）；rc=0。
- 默认 `data/pit_universe.json` 缺表：32 只全部 unknown、bucket 全空，rc=2——
  这正是「unknown 绝不判断档」的行为证据。
- 尚未补 29 只新股的上市日；本任务只交付 schema + 校验器 + 文档，不改 `strategy/`、
  不写 `data/pit_universe.json`（避免让 `oos_validate` 失去本地兜底）。
