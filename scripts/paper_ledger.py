"""把 paper 组合候选落账，并用真实收盘价结算 5/20 日收益。

用法::

    .venv\\Scripts\\python.exe scripts\\paper_ledger.py            # 落账 + 结算
    .venv\\Scripts\\python.exe scripts\\paper_ledger.py --settle-only
    .venv\\Scripts\\python.exe scripts\\paper_ledger.py --picks reports/portfolio_picks_latest.json

设计要点：记录只增不改（同一 signal_date 幂等），到期的才结算，未到期一律 pending。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import paper_ledger as pl  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="paper 组合前瞻台账：落账 + 结算")
    parser.add_argument("--picks", default=str(pl.DEFAULT_PICKS))
    parser.add_argument("--ledger", default=str(pl.DEFAULT_LEDGER))
    parser.add_argument("--md-out", default=str(pl.DEFAULT_MD))
    parser.add_argument("--json-out", default=str(pl.DEFAULT_JSON))
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--settle-only", action="store_true", help="只结算，不读新候选")
    args = parser.parse_args(argv)

    ledger = pl.load_ledger(args.ledger)
    recorded = None
    picks_path = Path(args.picks)
    if not args.settle_only:
        if picks_path.exists():
            payload = json.loads(picks_path.read_text(encoding="utf-8"))
            rec, added = pl.record_signal(ledger, payload)
            recorded = (rec["signal_date"], added)
        else:
            print(f"没有候选文件 {picks_path}，跳过落账", flush=True)

    codes = sorted({str(p["code"]) for r in ledger["records"] for p in r.get("picks") or []})
    closes = pl.closes_for(codes, args.data_dir) if codes else None
    if closes is None or closes.empty:
        print("没有可用行情，只落账不结算", flush=True)
    else:
        pl.settle_all(ledger, closes)
        print(f"行情 {len(closes)} 个交易日（{closes.index[0].date()} ~ {closes.index[-1].date()}），"
              f"覆盖 {closes.shape[1]}/{len(codes)} 只", flush=True)

    pl.save_ledger(ledger, args.ledger)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(pl.render(ledger), encoding="utf-8")
    Path(args.json_out).write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if recorded:
        print(f"信号 {recorded[0]}：{'已落账' if recorded[1] else '已存在，未重复写入'}", flush=True)
    for rec in ledger["records"]:
        cells = []
        for key in ("5", "20"):
            item = (rec.get("settlements") or {}).get(key) or {}
            if item.get("status") == "settled":
                cells.append(f"{key}日 {item['gross_return']:+.2%}(净{item['net_return_est']:+.2%})"
                             f" 胜率{item['hit_rate']:.0%}")
            else:
                cells.append(f"{key}日 {item.get('status', '—')}")
        print(f"{rec['signal_date']}｜{len(rec.get('picks') or [])} 只｜" + "｜".join(cells), flush=True)
    print(f"写入 {args.ledger} / {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
