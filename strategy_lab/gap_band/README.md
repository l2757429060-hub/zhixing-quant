# gap_band（q-131）

分数变化阈值带（只在挑战者分数高出 gap 时才换仓）的实现按 `AUTONOMY.md §4.1` 归在支撑代码区：

- `scripts/gap_band.py` + `tests/test_gap_band.py`（10 例）——**报告的唯一生成者**
- 结论：`reports/gap_band_2026.md` / `.json`（重跑命令就是 `python scripts/gap_band.py`）

本目录里的 `eval_gap.py` / `test_gap_band.py` 是同一任务被重复派工时的另一路实现，
保留作**独立交叉验证**：两条独立代码路径得到的三档换手降幅都是 2.3% / 5.1% / 11.9%，
数字对得上。裁决：报告以 `scripts/gap_band.py` 版本为准（含静态对照组与加宽扫描），
`eval_gap.py` 不再单独出报告，也不要两边同时改同一结论。
