# PyTorch 因子/收益预测模型

独立的深度学习训练模块，不接入选股主环境，也不直接下单。

## 定位

- 输入：当天横截面 rank 化后的量价特征（动量、波动、均线、量比、换手、振幅、市值、量价相关）。
- 标签：未来 20 日收益的横截面 rank。
- 模型：小型 MLP（LayerNorm + GELU + Dropout），输出一个标量分数。
- 评估：逐日 Rank IC、IR、分组收益；训练/验证/测试按时间切分。
- 用途：研究排序、因子组合、候选池打分；不自动改策略参数。

## 环境

单独环境，避免污染 `.venv`：

```powershell
cd D:\Projects\a-share-quant-selector
.\.venv\Scripts\python.exe -m venv .venv-torch
.\.venv-torch\Scripts\python.exe -m pip install --upgrade pip
.\.venv-torch\Scripts\python.exe -m pip install torch==2.11.0+cu128 `
  --index-url https://download.pytorch.org/whl/cu128 `
  --extra-index-url https://mirrors.ustc.edu.cn/pypi/simple/
.\.venv-torch\Scripts\python.exe -m pip install pandas numpy pyyaml requests
```

CPU 机器可把第一行换成 `torch==2.15.0`（默认 PyPI 有 cp314 轮子）。

## 训练

```powershell
.\.venv-torch\Scripts\python.exe -m ml_factor train --stocks 120 --epochs 30
```

默认三段：2021–2023 训练、2024 验证、2025 测试；标签未来 20 日。
输出：

- `data/models/ml_factor/factor_mlp_<ts>.pt`
- `data/reports/ml_factor/train_<ts>.json`

## 预测

```powershell
.\.venv-torch\Scripts\python.exe -m ml_factor predict `
  --checkpoint data\models\ml_factor\factor_mlp_<ts>.pt --stocks 120
```

输出最新交易日分数到 `data/reports/ml_factor/predict_<date>.csv`。

## 回测

```powershell
.\.venv-torch\Scripts\python.exe -m ml_factor backtest `
  --checkpoint data\models\ml_factor\factor_mlp_<ts>.pt `
  --stocks 120 --start 2024-01-01 --end 2025-12-31 --top 20
```

回测复用 `factor_discovery.factor_backtest`：月度换仓、次日开盘成交、成本与换手口径不变；模型只提供横截面分数。输出 `data/reports/ml_factor/backtest_<ts>.json`。

## 本机实测

- 环境：`torch 2.15.0+cpu`，`cuda_available=False`；GPU 为 RTX 2070 SUPER，CUDA 版 `2.11.0+cu128` 未安装。
- 样本：120 只股票、1212 个交易日、128684 行；训练/验证/测试 71792/27938/28954 行。
- 模型：验证 IC 0.1468、IR 0.79；测试 IC 0.1554、IR 0.985，测试 Top-Bottom 分组收益差 0.0275。
- 2024–2025 组合回测：总收益 27.94%、年化 13.05%、最大回撤 -23.95%、Sharpe 0.79、267 笔交易、换手均值 72.92%。
- 上述数字只说明链路可跑。120 只样本存在幸存者偏差，且模型可能学到股票身份特征，不能作为策略有效结论。

## 边界

- 特征只使用当日及历史；标签使用未来收益，训练/验证/测试严格按日期切分。
- 横截面 rank 归一化只解决尺度问题，不处理行业/市值中性；后续可在 dataset 层加行业中性。
- 120 只股票只用于链路验证，不能据此判断模型有效；全市场训练要重新评估样本、容量和过拟合。
- 当前不接 Web、不自动进 `pipeline`；需要人工复核后，才考虑把分数作为候选特征。
