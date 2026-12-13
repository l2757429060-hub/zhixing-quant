"""独立 PyTorch 训练入口。

用法（在项目根目录，使用独立环境）::

    .\\.venv-torch\\Scripts\\python.exe -m ml_factor train --stocks 120 --epochs 30
    .\\.venv-torch\\Scripts\\python.exe -m ml_factor predict --checkpoint data\\models\\ml_factor\\best.pt

只训练横截面排序模型，不写策略参数、不连接券商。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_factor.dataset import PanelConfig, arrays_from_panel, build_feature_panel, split_panel
from ml_factor.metrics import quantile_returns, rank_ic
from ml_factor.model import FactorMLP

MODEL_DIR = PROJECT_ROOT / "data" / "models" / "ml_factor"
REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "ml_factor"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _loader(panel, feature_cols, batch_size: int, shuffle: bool) -> DataLoader:
    x, y = arrays_from_panel(panel, feature_cols)
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def _predict(model, loader, device) -> np.ndarray:
    out: list[np.ndarray] = []
    model.eval()
    for x, _ in loader:
        out.append(model(x.to(device)).detach().cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def _evaluate(model, panel, feature_cols, batch_size, device) -> dict:
    loader = _loader(panel, feature_cols, batch_size, shuffle=False)
    scores = _predict(model, loader, device)
    frame = panel[["date", "code", "forward_ret", "label"]].copy()
    frame["score"] = scores
    return {
        "rank_ic": rank_ic(frame),
        "quantiles": quantile_returns(frame),
        "mse": float(np.mean((scores - panel["label"].to_numpy(dtype=np.float32)) ** 2)),
    }


def train(args: argparse.Namespace) -> int:
    _seed_all(args.seed)
    device = _device(args.device)
    print(f"device={device} stocks={args.stocks}")

    config = PanelConfig(
        codes=_universe(args.stocks),
        start=args.start,
        end=args.end,
        forward_days=args.forward_days,
        min_cross_section=args.min_cross_section,
        data_dir=args.data_dir,
    )
    panel, meta = build_feature_panel(config)
    splits = split_panel(panel, train=args.train, val=args.val, test=args.test)
    feature_cols = list(config.features)
    print(f"panel rows={meta['rows']} dates={meta['dates']} codes={meta['codes']} "
          f"train/val/test={len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}")

    model = FactorMLP(len(feature_cols), hidden=tuple(args.hidden), dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    train_loader = _loader(splits["train"], feature_cols, args.batch_size, shuffle=True)

    best_ic = -1e9
    best_state = None
    best_epoch = 0
    patience_left = args.patience
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(x)
        train_loss = total_loss / max(len(splits["train"]), 1)
        val = _evaluate(model, splits["val"], feature_cols, args.batch_size, device)
        val_ic = val["rank_ic"]["mean_ic"]
        history.append({"epoch": epoch, "train_mse": round(train_loss, 5), "val": val})
        print(f"epoch {epoch:02d}/{args.epochs} train_mse={train_loss:.4f} "
              f"val_ic={val_ic:.4f} val_ir={val['rank_ic']['ir']:.2f}")

        if val_ic > best_ic:
            best_ic = val_ic
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"early stop at epoch {epoch}, best epoch {best_epoch}")
                break

    if best_state is None:
        raise RuntimeError("训练没有产生有效 checkpoint")
    model.load_state_dict(best_state)

    test = _evaluate(model, splits["test"], feature_cols, args.batch_size, device)
    final = {
        "config": {
            "stocks": args.stocks,
            "start": args.start,
            "end": args.end,
            "forward_days": args.forward_days,
            "hidden": list(args.hidden),
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "feature_cols": feature_cols,
        },
        "meta": meta,
        "best_epoch": best_epoch,
        "val": history[best_epoch - 1]["val"] if best_epoch else {},
        "test": test,
        "history": history,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint = MODEL_DIR / f"factor_mlp_{stamp}.pt"
    torch.save({"state_dict": best_state, "feature_cols": feature_cols,
                "input_dim": len(feature_cols), "config": final["config"]}, checkpoint)
    metrics_path = REPORT_DIR / f"train_{stamp}.json"
    metrics_path.write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"checkpoint={checkpoint}\nmetrics={metrics_path}")
    print(f"test_ic={test['rank_ic']['mean_ic']:.4f} test_ir={test['rank_ic']['ir']:.2f}")
    return 0


def _universe(n: int) -> list[str]:
    from factor_discovery.evaluator import load_universe
    return load_universe(n)


def _load_checkpoint(path: str | Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = FactorMLP(ckpt["input_dim"], hidden=tuple(ckpt["config"].get("hidden", (64, 32))),
                      dropout=ckpt["config"].get("dropout", 0.2)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict(args: argparse.Namespace) -> int:
    device = _device(args.device)
    model, ckpt = _load_checkpoint(args.checkpoint, device)
    feature_cols = ckpt["feature_cols"]
    start = args.start or (pd.Timestamp(args.end) - pd.Timedelta(days=args.lookback_days)).strftime("%Y-%m-%d")
    config = PanelConfig(codes=_universe(args.stocks), start=start, end=args.end,
                         forward_days=args.forward_days, min_cross_section=5,
                         data_dir=args.data_dir, features=tuple(feature_cols),
                         require_label=False)
    panel, _ = build_feature_panel(config)
    x, _ = arrays_from_panel(panel, feature_cols)
    with torch.no_grad():
        scores = model(torch.from_numpy(x).to(device)).cpu().numpy()
    panel["score"] = scores
    latest = panel[panel["date"] == panel["date"].max()].sort_values("score", ascending=False)
    out_dir = REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"predict_{latest['date'].iloc[0]:%Y%m%d}.csv"
    latest[["date", "code", "name", "close", "score"]].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"predictions={out} rows={len(latest)}")
    print(latest[["code", "name", "score"]].head(10).to_string(index=False))
    return 0


def backtest(args: argparse.Namespace) -> int:
    from ml_factor.backtest import run_model_backtest, save_report

    result = run_model_backtest(
        args.checkpoint,
        stocks=args.stocks,
        start=args.start,
        end=args.end,
        top_n=args.top,
        rebalance=args.rebalance,
        device=args.device,
    )
    summary = result.get("summary") or {}
    print(f"total={summary.get('total_return')} annual={summary.get('annual_return')} "
          f"max_dd={summary.get('max_drawdown')} sharpe={summary.get('sharpe_ratio')} "
          f"trades={summary.get('total_trades')}")
    report = save_report(result)
    print(f"report={report}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ml_factor", description="PyTorch 因子/收益预测模型")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train")
    train_p.add_argument("--stocks", type=int, default=120)
    train_p.add_argument("--start", default="2021-01-01")
    train_p.add_argument("--end", default="2025-12-31")
    train_p.add_argument("--forward-days", type=int, default=20)
    train_p.add_argument("--min-cross-section", type=int, default=20)
    train_p.add_argument("--epochs", type=int, default=30)
    train_p.add_argument("--patience", type=int, default=8)
    train_p.add_argument("--batch-size", type=int, default=4096)
    train_p.add_argument("--lr", type=float, default=1e-3)
    train_p.add_argument("--weight-decay", type=float, default=1e-4)
    train_p.add_argument("--dropout", type=float, default=0.2)
    train_p.add_argument("--hidden", type=int, nargs="+", default=[64, 32])
    train_p.add_argument("--seed", type=int, default=42)
    train_p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    train_p.add_argument("--data-dir", default="data")
    train_p.add_argument("--train", type=_span, default=("2021-01-01", "2023-12-31"))
    train_p.add_argument("--val", type=_span, default=("2024-01-01", "2024-12-31"))
    train_p.add_argument("--test", type=_span, default=("2025-01-01", "2025-12-31"))
    train_p.set_defaults(func=train)

    pred_p = sub.add_parser("predict")
    pred_p.add_argument("--checkpoint", required=True)
    pred_p.add_argument("--stocks", type=int, default=120)
    pred_p.add_argument("--start", default=None)
    pred_p.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    pred_p.add_argument("--lookback-days", type=int, default=180)
    pred_p.add_argument("--forward-days", type=int, default=20)
    pred_p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    pred_p.add_argument("--data-dir", default="data")
    pred_p.set_defaults(func=predict)

    bt_p = sub.add_parser("backtest")
    bt_p.add_argument("--checkpoint", required=True)
    bt_p.add_argument("--stocks", type=int, default=120)
    bt_p.add_argument("--start", default="2024-01-01")
    bt_p.add_argument("--end", default="2025-12-31")
    bt_p.add_argument("--top", type=int, default=20)
    bt_p.add_argument("--rebalance", choices=("monthly", "weekly"), default="monthly")
    bt_p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    bt_p.set_defaults(func=backtest)
    return parser


def _span(value: str) -> tuple[str, str]:
    parts = value.replace("~", ":").split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("区间格式 start:end")
    return parts[0], parts[1]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
