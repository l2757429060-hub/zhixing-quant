"""因子/收益预测模型的数据面板。

只做确定性特征工程，不做标签泄漏：
- 特征只用当日及历史数据；
- 标签是未来 N 日收益；
- 每个交易日做横截面 rank 归一化，模型学的是“当天相对强弱”，
  不是绝对收益，降低不同市场阶段的尺度差异。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from utils.csv_manager import CSVManager

DEFAULT_FEATURES = (
    "ret_1", "ret_5", "ret_20", "ret_60",
    "vol_20", "ma_gap_5_20", "ma_gap_20_60", "price_ma20",
    "volume_ratio_5_20", "amount_ratio_5_20",
    "turnover_20", "amplitude_20", "log_mcap", "vp_corr_20",
)

@dataclass
class PanelConfig:
    codes: Sequence[str]
    start: str = "2021-01-01"
    end: str = "2025-12-31"
    forward_days: int = 20
    min_cross_section: int = 20
    data_dir: str = "data"
    features: tuple[str, ...] = DEFAULT_FEATURES
    names: dict[str, str] = field(default_factory=dict)
    require_label: bool = True

    def __post_init__(self):
        self.codes = [str(c).zfill(6) for c in self.codes]


def _safe_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns and col != "date":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _features_for_stock(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").drop_duplicates("date", keep="last")
    keep = ["date", "open", "high", "low", "close", "volume", "amount",
            "turnover", "market_cap"]
    df = _safe_numeric(df, keep)
    df = df[df["close"] > 0]
    close = df["close"]
    volume = df["volume"].replace(0, np.nan)
    amount = df["amount"].replace(0, np.nan)
    turnover = df["turnover"].replace(0, np.nan)
    mcap = df["market_cap"].where(df["market_cap"] > 0)

    ret1 = close.pct_change()
    df["ret_1"] = ret1
    df["ret_5"] = close.pct_change(5)
    df["ret_20"] = close.pct_change(20)
    df["ret_60"] = close.pct_change(60)
    df["vol_20"] = ret1.rolling(20).std()

    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    df["ma_gap_5_20"] = ma5 / ma20 - 1
    df["ma_gap_20_60"] = ma20 / ma60 - 1
    df["price_ma20"] = close / ma20 - 1

    df["volume_ratio_5_20"] = volume.rolling(5).mean() / volume.rolling(20).mean() - 1
    df["amount_ratio_5_20"] = amount.rolling(5).mean() / amount.rolling(20).mean() - 1
    df["turnover_20"] = turnover.rolling(20).mean()
    df["amplitude_20"] = ((df["high"] - df["low"]) / close.shift(1)).rolling(20).mean()
    df["log_mcap"] = np.log(mcap)
    df["vp_corr_20"] = ret1.rolling(20).corr(volume.pct_change())
    return df


def build_feature_panel(config: PanelConfig) -> tuple[pd.DataFrame, dict]:
    """返回 date/code/name/features/forward_ret/label 的长面板。"""
    start_ts, end_ts = pd.Timestamp(config.start), pd.Timestamp(config.end)
    if start_ts > end_ts:
        raise ValueError("start 晚于 end")
    if config.forward_days < 1:
        raise ValueError("forward_days 必须 >= 1")

    names = dict(config.names)
    names_path = Path(config.data_dir) / "stock_names.json"
    if not names and names_path.exists():
        names = json.loads(names_path.read_text(encoding="utf-8"))

    manager = CSVManager(config.data_dir)
    frames: list[pd.DataFrame] = []
    skipped: list[str] = []
    for code in sorted(set(config.codes)):
        raw = manager.read_stock(code)
        if raw is None or raw.empty or len(raw) < 80:
            skipped.append(code)
            continue
        feat = _features_for_stock(raw)
        if feat.empty:
            skipped.append(code)
            continue
        feat["forward_ret"] = feat["close"].shift(-config.forward_days) / feat["close"] - 1
        feat["code"] = code
        feat["name"] = names.get(code, "")
        # 先保留足够历史做特征，再裁到目标日期；标签在裁剪前算完
        feat = feat[(feat["date"] >= start_ts) & (feat["date"] <= end_ts)]
        if feat.empty:
            continue
        frames.append(feat[["date", "code", "name", "close", "volume", "forward_ret",
                            *config.features]])

    if not frames:
        raise ValueError(f"没有可用行情：{len(skipped)} 只被跳过")

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.replace([np.inf, -np.inf], np.nan)
    required = list(config.features) + (["forward_ret"] if config.require_label else [])
    panel = panel.dropna(subset=required)
    counts = panel.groupby("date")["code"].transform("size")
    panel = panel[counts >= config.min_cross_section].copy()
    if panel.empty:
        raise ValueError("横截面股票数不足，无法构建训练面板")

    # 横截面 rank 归一化：每个交易日独立，模型只学相对排序
    for col in config.features:
        panel[col] = panel.groupby("date")[col].rank(pct=True) - 0.5
    if config.require_label:
        panel["label"] = panel.groupby("date")["forward_ret"].rank(pct=True) - 0.5
    else:
        panel["label"] = 0.0
    panel = panel.sort_values(["date", "code"]).reset_index(drop=True)

    meta = {
        "start": config.start,
        "end": config.end,
        "forward_days": config.forward_days,
        "min_cross_section": config.min_cross_section,
        "features": list(config.features),
        "rows": len(panel),
        "dates": int(panel["date"].nunique()),
        "codes": int(panel["code"].nunique()),
        "skipped": skipped,
    }
    return panel, meta


def split_panel(
    panel: pd.DataFrame,
    train: tuple[str, str] = ("2021-01-01", "2023-12-31"),
    val: tuple[str, str] = ("2024-01-01", "2024-12-31"),
    test: tuple[str, str] = ("2025-01-01", "2025-12-31"),
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for label, (start, end) in (("train", train), ("val", val), ("test", test)):
        part = panel[(panel["date"] >= pd.Timestamp(start)) & (panel["date"] <= pd.Timestamp(end))]
        if part.empty:
            raise ValueError(f"{label} 区间没有样本：{start}~{end}")
        out[label] = part.reset_index(drop=True)
    return out


def arrays_from_panel(panel: pd.DataFrame, feature_cols: Sequence[str]):
    x = panel[list(feature_cols)].to_numpy(dtype=np.float32)
    y = panel["label"].to_numpy(dtype=np.float32)
    return x, y


__all__ = [
    "DEFAULT_FEATURES",
    "PanelConfig",
    "arrays_from_panel",
    "build_feature_panel",
    "split_panel",
]
