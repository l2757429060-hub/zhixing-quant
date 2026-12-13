"""独立 PyTorch 因子/收益预测模型。

数据与训练分离：`dataset.py` 只依赖 pandas/numpy，`model.py/train.py`
依赖 PyTorch。主选股环境不导入本包，避免把 torch 装进 `.venv`。
"""
from ml_factor.dataset import (
    DEFAULT_FEATURES,
    PanelConfig,
    arrays_from_panel,
    build_feature_panel,
    split_panel,
)

__all__ = [
    "DEFAULT_FEATURES",
    "PanelConfig",
    "arrays_from_panel",
    "build_feature_panel",
    "split_panel",
]
