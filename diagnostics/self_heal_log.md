# 闭环自愈日志 — 2026-05-14

## Cycle 0 — 初始状态
- **pytest 状态**: 已升级 pytest（解决 Python 3.14 兼容性），可正常收集 250 个测试
- **stdout 编码**: 已修复 9 处 `io.TextIOWrapper` → `sys.stdout.reconfigure`

## Cycle 1 — 首次全量运行
- **结果**: 248 passed, 2 failed
- **失败 1**: `test_consensus.py::test_single_strategy_single_stock`
  - 根因: `consensus.py:184` copy-paste 错误
  - `_get_macd_status()` 在 `MACD_DIF` 列名分支中错误地读取了 `"DIF"` 而非 `"MACD_DIF"`
  - 症状: 返回 `"unknown"` 而非 `"dif_positive"`
- **失败 2**: `test_consensus.py::test_macd_veto_penalty`
  - 同上根因: DIF 为负时也返回 `"unknown"`，导致正负两个测试用例得分相同
- **修复**: `strategy/consensus.py:184` — `df.iloc[0]["DIF"]` → `df.iloc[0]["MACD_DIF"]`

## Cycle 2 — 重跑验证
- **结果**: 250 passed, 0 failed ✅
- **耗时**: 34.78s
- **状态**: 全部通过，闭环结束

## 修复汇总

| 文件 | 问题 | 修复 |
|------|------|------|
| `strategy/consensus.py:184` | copy-paste bug: `MACD_DIF` 列读了 `"DIF"` | 改为 `"MACD_DIF"` |
| 9 个文件 stdout | `io.TextIOWrapper` 过时模式 | 统一 `sys.stdout.reconfigure()` |
