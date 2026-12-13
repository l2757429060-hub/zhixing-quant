# 已迁移

本目录的分析模块已按 `AUTONOMY.md` §4.1 的类目规则迁到支撑代码区：

- `scripts/turnover_decomp.py`（分解 + 反事实 + 出报告）
- `scripts/fetch_turnover_reference.py`（抓行业/市值/PE/PB 快照）
- `tests/test_turnover_decomp.py`
- `data/turnover_decomp_reference.json`（300 只参考数据快照）

结论仍在 `reports/turnover_decomp_2026.md`。保留本目录只是为了不让队列条目
（q-081「独占文件 strategy_lab/turnover_decomp/」）指向一个不存在的路径。
