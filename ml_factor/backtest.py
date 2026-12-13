"""用训练好的 MLP 分数跑现有回测引擎。

模型只产生横截面排序分数，组合构建/交易成本/换仓卖出仍由现有
`factor_discovery.factor_backtest` 完成，避免另写一套回测口径。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from factor_discovery.factor_backtest import run_factor_backtest
from ml_factor.dataset import PanelConfig, arrays_from_panel, build_feature_panel
from ml_factor.train import _device, _load_checkpoint, _universe

REPORT_DIR = Path(__file__).resolve().parents[1] / "data" / "reports" / "ml_factor"


def run_model_backtest(
    checkpoint: str | Path,
    *,
    stocks: int = 120,
    start: str = "2024-01-01",
    end: str = "2025-12-31",
    top_n: int = 20,
    rebalance: str = "monthly",
    data_dir: str = "data",
    device: str = "auto",
) -> dict[str, Any]:
    torch_device = _device(device)
    model, ckpt = _load_checkpoint(checkpoint, torch_device)
    feature_cols = ckpt["feature_cols"]
    panel, _ = build_feature_panel(PanelConfig(
        codes=_universe(stocks),
        start=start,
        end=end,
        forward_days=20,
        min_cross_section=max(20, top_n),
        data_dir=data_dir,
        features=tuple(feature_cols),
        require_label=False,
    ))
    x, _ = arrays_from_panel(panel, feature_cols)
    with torch.no_grad():
        scores = model(torch.from_numpy(x).to(torch_device)).cpu().numpy()
    panel["factor"] = scores

    result = run_factor_backtest(
        name="mlp_score",
        panel=panel,
        direction=1,
        start=start,
        end=end,
        top_n=top_n,
        stocks=stocks,
        rebalance=rebalance,
        data_dir=data_dir,
        codes=_universe(stocks),
    )
    return result


def save_report(result: dict[str, Any]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = REPORT_DIR / f"backtest_{stamp}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8")
    return path


__all__ = ["run_model_backtest", "save_report"]
