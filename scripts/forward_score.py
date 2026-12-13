#!/usr/bin/env python
"""把 forward ledger 的每日预测按真实行情算成收益记录（只读台账，只做 paper 观察）。

用法::

    python scripts/forward_score.py                 # 默认 5/10/20 日、单边 0.25%、剔除补录
    python scripts/forward_score.py --horizons 5,20 --include-backfill

输出：

* ``reports/forward_score_YYYY-MM.md`` —— 当月兑现月报（每次重算覆盖，可追溯由台账+行情决定）
* ``data/reports/forward_score/score_YYYYMMDD_HHMMSS.json`` —— 单次运行明细（追加式，不覆盖）

本脚本不写台账、不下单、不碰账户，只回答"这些预测按规则执行，行情给了什么结果"。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import ledger_path, list_corrupt_records  # noqa: E402
from pipeline.forward_score import (  # noqa: E402
    COST_ONE_SIDE,
    DEFAULT_HORIZONS,
    load_ledger,
    render_markdown,
    score_ledger,
)
from utils.csv_manager import CSVManager  # noqa: E402


def _codes_of(records) -> list[str]:
    codes = {
        str(item.get("code"))
        for record in records
        for item in ((record.get("predictions") or {}).get("consensus") or [])
        if item.get("code")
    }
    return sorted(codes)


def _load_bars(data_dir: Path, codes: list[str]) -> tuple[dict, list[str]]:
    mgr = CSVManager(str(data_dir))
    bars, missing = {}, []
    for code in codes:
        try:
            frame = mgr.read_stock(code)
        except Exception as exc:  # noqa: BLE001 — 单票读失败不能中断整本评分，但要留痕
            print(f"  read fail {code}: {type(exc).__name__}: {exc}")
            missing.append(code)
            continue
        if frame is None or frame.empty:
            missing.append(code)
            continue
        bars[code] = frame
    return bars, missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--horizons", default=",".join(str(h) for h in DEFAULT_HORIZONS))
    ap.add_argument("--cost-one-side", type=float, default=COST_ONE_SIDE)
    ap.add_argument("--include-backfill", action="store_true")
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)

    horizons = [int(x) for x in args.horizons.split(",") if x.strip()] or list(DEFAULT_HORIZONS)
    data_dir = Path(args.data_dir)
    path = ledger_path(data_dir)
    if not path.exists():
        print(f"NOT_FOUND ledger={path}")
        return 2

    records = load_ledger(str(path))
    corrupt = list_corrupt_records(data_dir)
    codes = _codes_of(records)
    bars, missing = _load_bars(data_dir, codes)

    result = score_ledger(
        records, bars, horizons=horizons,
        cost_one_side=args.cost_one_side, include_backfill=args.include_backfill,
    )
    result["ledger"] = str(path)
    result["missing_bars_codes"] = missing
    result["n_corrupt_records"] = len(corrupt)

    now = datetime.now()
    md_path = Path(args.out_md) if args.out_md else ROOT / "reports" / f"forward_score_{now:%Y-%m}.md"
    json_dir = data_dir / "reports" / "forward_score"
    json_path = Path(args.out_json) if args.out_json else json_dir / f"score_{now:%Y%m%d_%H%M%S}.json"

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(result), encoding="utf-8")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"ledger={path}")
    print(f"records={len(records)}｜codes={len(codes)}｜缺少行情={len(missing)}｜损坏行={len(corrupt)}")
    for horizon, block in sorted(result["by_horizon"].items()):
        print(
            f"  {horizon}日: 快照{block['n_snapshots']}天｜有已实现{block['n_with_realized']}天｜"
            f"已实现均值={block['realized_net_avg']}｜含mark均值={block['mark_net_avg']}"
        )
    print(f"md={md_path}")
    print(f"json={json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
