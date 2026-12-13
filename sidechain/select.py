"""侧链选股入口：只读 overlay.json，把晋升因子合成一个横截面打分，出当日候选。

设计约束：不碰 strategy/ 下任何原有策略文件，也不进 strategy_registry 的白名单；
这是一个独立的侧链入口，产物落 data/reports/sidechain/signals_YYYYMMDD.json。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from sidechain.registry import PROJECT_ROOT, SC_ROOT, Registry

SIGNAL_DIR = SC_ROOT / "signals"


def promoted_factors() -> list[dict[str, Any]]:
    reg = Registry()
    rows = [i for i in reg.promoted() if i.get("expression")]
    rows.sort(key=lambda i: -float((i.get("metrics") or {}).get("score") or 0))
    return rows


def build_composite(
    codes: list[str],
    *,
    start: str,
    end: str,
    data_dir: str = "data",
    factors: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """每个因子先做横截面百分位排名（带方向），再等权平均成综合分。"""
    from factor_discovery.factor_backtest import load_factor_panel

    items = factors if factors is not None else promoted_factors()
    if not items:
        raise ValueError("overlay 里没有已晋升因子，先跑 discover_loop")

    ranks: dict[str, pd.DataFrame] = {}
    for item in items:
        panel = load_factor_panel(item["expression"], codes, start, end, data_dir=data_dir)
        frame = panel.pivot_table(index="date", columns="code", values="factor", aggfunc="last")
        direction = 1 if int(item.get("direction") or 1) >= 0 else -1
        ranks[item["id"]] = frame.rank(axis=1, pct=True) * direction

    composite = pd.concat(ranks.values()).groupby(level=0).mean()
    composite = composite.sort_index()
    return composite, ranks


def pick(
    composite: pd.DataFrame,
    *,
    top_n: int = 20,
    min_cover: float = 0.6,
    coverage: pd.DataFrame | None = None,
    n_factors: int = 1,
) -> list[dict[str, Any]]:
    """取最新交易日，按综合分从高到低；覆盖率不足的票直接丢弃。"""
    latest = composite.index.max()
    row = composite.loc[latest].dropna()
    if coverage is not None and min_cover > 0 and n_factors > 0:
        need = min_cover * n_factors
        cov = coverage.loc[latest] if latest in coverage.index else None
        if cov is not None:
            row = row[[c for c in row.index if float(cov.get(c, 0)) >= need]]
    row = row.sort_values(ascending=False).head(top_n)
    names = {}
    names_path = PROJECT_ROOT / "data" / "stock_names.json"
    if names_path.exists():
        names = json.loads(names_path.read_text(encoding="utf-8"))
    out = []
    for rank, (code, score) in enumerate(row.items(), 1):
        out.append({
            "rank": rank,
            "code": str(code),
            "name": names.get(str(code), ""),
            "score": round(float(score), 4),
        })
    return out


def run(*, top_n: int = 20, stocks: int = 300, start: str | None = None,
        end: str | None = None, data_dir: str = "data") -> dict[str, Any]:
    from factor_discovery.factor_backtest import load_universe

    end = end or datetime.now().strftime("%Y-%m-%d")
    start = start or (pd.Timestamp(end) - pd.Timedelta(days=150)).strftime("%Y-%m-%d")
    codes = load_universe(stocks, data_dir)
    factors = promoted_factors()
    composite, ranks = build_composite(codes, start=start, end=end, data_dir=data_dir, factors=factors)
    coverage = pd.concat([r.notna() for r in ranks.values()]).groupby(level=0).sum()
    picks = pick(composite, top_n=top_n, coverage=coverage, n_factors=len(ranks))
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "as_of": str(composite.index.max().date()) if len(composite) else "",
        "window": {"start": start, "end": end},
        "universe": {"stocks": len(codes), "scored": int(composite.shape[1])},
        "factors": [
            {"id": i["id"], "name": i.get("name"), "expression": i["expression"],
             "direction": i.get("direction", 1),
             "score": (i.get("metrics") or {}).get("score")}
            for i in factors
        ],
        "candidates": picks,
        "note": "侧链只读 overlay；strategy/ 下原有策略实现未做任何修改",
    }
    SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    path = SIGNAL_DIR / f"signals_{payload['as_of'].replace('-', '') or 'latest'}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["path"] = str(path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="侧链选股：用已晋升因子出当日候选")
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--stocks", type=int, default=300)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args(argv)
    out = run(top_n=args.top_n, stocks=args.stocks, start=args.start, end=args.end)
    print(json.dumps({k: v for k, v in out.items() if k != "factors"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["run", "build_composite", "pick", "promoted_factors"]
