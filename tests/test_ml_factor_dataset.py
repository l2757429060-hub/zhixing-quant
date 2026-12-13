"""ml_factor 数据面板测试：不依赖 torch，主环境可跑。"""
import numpy as np
import pandas as pd

from ml_factor.dataset import PanelConfig, arrays_from_panel, build_feature_panel, split_panel


def _make_csv(path, seed):
    dates = pd.date_range("2021-01-01", periods=220, freq="B")
    rng = np.random.default_rng(seed)
    close = 10 + np.cumsum(rng.normal(0, 0.15, len(dates)))
    close = np.maximum(close, 1)
    frame = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": close * 0.99,
        "high": close * 1.02,
        "low": close * 0.98,
        "close": close,
        "volume": rng.integers(100_000, 1_000_000, len(dates)),
        "amount": rng.integers(10_000_000, 100_000_000, len(dates)),
        "turnover": rng.uniform(0.2, 2.0, len(dates)),
        "market_cap": rng.uniform(1e9, 1e10, len(dates)),
    })
    frame.to_csv(path, index=False)


def test_build_feature_panel_and_split(tmp_path):
    for i, code in enumerate(("000001", "000002")):
        sub = tmp_path / code[:2]
        sub.mkdir(parents=True, exist_ok=True)
        _make_csv(sub / f"{code}.csv", seed=i)
    config = PanelConfig(
        codes=["000001", "000002"], start="2021-03-01", end="2021-10-01",
        forward_days=20, min_cross_section=2, data_dir=str(tmp_path),
    )
    panel, meta = build_feature_panel(config)
    assert meta["rows"] > 20
    assert set(["date", "code", "name", "close", "volume", "forward_ret", "label"]).issubset(panel.columns)
    assert panel["label"].between(-0.5, 0.5).all()
    assert not panel.isna().any().any()

    splits = split_panel(panel, train=("2021-03-01", "2021-06-30"),
                         val=("2021-07-01", "2021-08-01"),
                         test=("2021-08-02", "2021-09-01"))
    for name in ("train", "val", "test"):
        assert not splits[name].empty
        x, y = arrays_from_panel(splits[name], config.features)
        assert x.dtype == np.float32
        assert y.dtype == np.float32
        assert x.shape[1] == len(config.features)
        assert x.shape[0] == y.shape[0]
