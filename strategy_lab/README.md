# strategy_lab — 策略实验副本

> 2026-12-06 用户授权：「策略是可以不改但是你可备份策略在备份的策略上进行修改」。
> 生产 `strategy/` 仍然冻结；本目录是它的只读快照与实验区。

## 目录

| 路径 | 含义 |
| --- | --- |
| `v1/` | `strategy/` 的快照（由 `ops/strategy_lab.py snapshot` 生成），**基线，不许手改** |
| `v1/SNAPSHOT.json` | 源 commit + 逐文件 sha256，证明副本对应哪一版生产代码 |
| `<exp_id>/` | 单个实验副本（`python ops/strategy_lab.py new e01_xxx` 生成），改只改这里 |

副本里的 import 已从 `strategy.x` 改写为 `strategy_lab.<副本名>.x`，可以直接
`import strategy_lab.v1.strategy_registry`，不依赖生产包。

## 规则（红线）

1. **生产 `strategy/` 一个字节都不改**；`ops/strategy_lab.py verify` 不为空就说明有人动过，先查清再继续。
2. **v1 是基线，不覆盖、不手改**。要实验就 `new` 一份，实验之间互不影响。
3. **生产代码不许 import `strategy_lab`**（`tests/test_strategy_lab.py` 钉住），避免实验代码悄悄生效。
4. **先复现再改**：任何实验必须先在副本上复现生产基线（名单/分数/换手逐位一致，差 0.0），
   否则实验结论无效，先查副本是否忠实。
5. **结论口径**：只写样本内方向与代价（换手、回撤、超额变化），不写收益预期；
   报告里 `promotion_allowed` 一律 false。
6. **晋升**：把 lab 的改动搬回 `strategy/` 不是一步到位，按 `AUTONOMY.md §1.3.1` 四级走：
   `lab → observing（≥60 交易日，成本后超额 >0）→ sidechain（并行出票 ≥120 日）→ production（累计 ≥250 日 + 用户批准）`。
   用 `python ops/promotion.py advance` 登记，数字必须能追溯到报告；任一阶段发现未来函数/口径漂移立即 `reset` 回 lab。

## 命令

```
python ops/strategy_lab.py snapshot            # 生成 v1（已存在会拒绝）
python ops/strategy_lab.py verify              # 核对 v1 与 strategy/ 是否逐文件一致
python ops/strategy_lab.py new e01_slow_turn   # 从 v1 fork 实验副本
python ops/strategy_lab.py list                # 看现有副本
python ops/promotion.py status                 # 看每个实验走到哪一级
python ops/promotion.py advance e01_slow_turn --to observing --evidence reports/...md --days 60 --excess 1.2
python strategy_lab/parity.py                  # L0 对账：副本 vs 生产，名单/分数/换手逐期比
python strategy_lab/sidechain_runner.py gate --exp <exp>   # L2 闸门：阶段/证据/picks.py 出票入口
python strategy_lab/sidechain_runner.py once --exp <exp> --date <交易日>  # 当日出票并与基线对账
python strategy_lab/sidechain_runner.py baseline --dates 5  # 生产基线连跑 N 期，作对账参照
```

`parity.py` 是第 4 条规则的执行者：同一份日线、同一个股票池、同一套指标，
只把包名从 `strategy.` 换成 `strategy_lab.v1.`，跑 20 期月频，逐期比 top30 名单、
合成分（阈值 1e-12）与双边换手（差必须 0.0）。结果落
`reports/strategy_lab/baseline_parity_2026.md`。PASS 之前不要谈任何实验结论。
