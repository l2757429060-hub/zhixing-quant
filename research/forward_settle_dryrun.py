"""research/forward_settle_dryrun.py — 结算链路预演（q-134）

为什么要有这份预演：`12-11` 是 paper 台账第一个 5 日兑现日，`12-31` 是第一个 20 日。
那之前所有「已实现收益」都是 0，结算路径从没在「样本真的到期」这条分支上跑过。
第一次发现 bug 不该是 12-11 当天——那时错的是一条已经写进 A 级证据链的数字。

做法：在 tmp 目录里造一份最小台账（一条当日落盘、predicted_at 合规的 forward 记录）
+ 一条行情，**显式把 --data-dir 指向 tmp**，调 `scripts/forward_score.main` 跑真结算路径，
再看 5 日观察期有没有真的出 `closed` 与 `realized_net_avg`。

不碰真实台账：`--out-md/--out-json` 也落 tmp；调用方负责在跑前跑后对
`data/reports/forward_ledger/daily_snapshots.json` 与 `data/reports/paper_ledger/paper_ledger.json`
做 sha256 对账（见 tests/test_forward_settle_dryrun.py）。

用法::

    .venv\\Scripts\\python.exe research/forward_settle_dryrun.py          # 一次性预演，打印摘要
    .venv\\Scripts\\python.exe research/forward_settle_dryrun.py --keep   # 保留 tmp 目录便于翻看
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRADE_DATE = "2026-12-01"
CODE = "600001"
BAR_COLUMNS = ("date", "open", "close")


def business_days(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def build_fixture(tmp_root: Path, trade_date: str = TRADE_DATE, code: str = CODE) -> Path:
    """造一份最小 data-dir：台账 1 条 forward + 行情覆盖 trade_date 前后各若干根。"""
    from pipeline.forward_ledger import _content_hash, _hash_body, ledger_path

    day = date.fromisoformat(trade_date)
    days = business_days(day - timedelta(days=20), day + timedelta(days=20))

    csv_dir = tmp_root / code[:2]
    csv_dir.mkdir(parents=True, exist_ok=True)
    lines = [",".join(BAR_COLUMNS)]
    for i, d in enumerate(days):
        close = round(10.0 + 0.1 * i, 4)
        lines.append(f"{d.isoformat()},{close:.4f},{close:.4f}")
    (csv_dir / f"{code}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    path = ledger_path(tmp_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "trade_date": trade_date,
        "predicted_at": f"{trade_date}T22:30:05+08:00",
        "backfill": 0,
        "run_id": "dryrun-20261201",
        "factor_snapshot_version": "dryrun-v1",
        "model_fingerprint": {"fingerprint": "dryrun"},
        "predictions": {"consensus": [{"code": code, "name": "预演票", "rank": 1}]},
        "source_archive": f"{trade_date}_215853_654238",
    }
    # 用台账自己的哈希口径封口，避免 fixture 一出生就被 list_corrupt_records 记成损坏行
    record["content_hash"] = _content_hash(_hash_body(record))
    path.write_text(json.dumps({"version": 1, "records": [record]}, ensure_ascii=False),
                    encoding="utf-8")
    return tmp_root


def settle(tmp_root: Path, horizons: str = "5,10,20") -> tuple[int, dict | None]:
    """在 tmp_root 上跑真结算路径，返回 (退出码, 解析后的 score json)。"""
    from scripts.forward_score import main as score_main

    out_dir = tmp_root / "_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = out_dir / "forward_score_dryrun.md", out_dir / "forward_score_dryrun.json"
    rc = score_main(["--data-dir", str(tmp_root), "--horizons", horizons,
                     "--out-md", str(md), "--out-json", str(js)])
    result = json.loads(js.read_text(encoding="utf-8")) if js.exists() else None
    return rc, result


def summarize(result: dict | None, horizons: str = "5,10,20") -> dict:
    """把 by_horizon 摘成一层（json 回读后键是字符串）。"""
    if not result:
        return {}
    out = {}
    for h in [x.strip() for x in horizons.split(",") if x.strip()]:
        block = (result.get("by_horizon") or {}).get(h) or {}
        out[h] = {
            "n_snapshots": block.get("n_snapshots", 0),
            "n_with_realized": block.get("n_with_realized", 0),
            "realized_net_avg": block.get("realized_net_avg"),
            "mark_net_avg": block.get("mark_net_avg"),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="结算链路预演（只碰 tmp）")
    ap.add_argument("--trade-date", default=TRADE_DATE)
    ap.add_argument("--horizons", default="5,10,20")
    ap.add_argument("--keep", action="store_true", help="保留 tmp 目录")
    args = ap.parse_args(argv)

    tmp_root = Path(tempfile.mkdtemp(prefix="forward_settle_dryrun_"))
    try:
        build_fixture(tmp_root, args.trade_date)
        rc, result = settle(tmp_root, args.horizons)
        summary = summarize(result, args.horizons)
        print(f"tmp={tmp_root}")
        print(f"score_rc={rc}")
        for h, block in summary.items():
            print(f"  {h}日: 快照={block['n_snapshots']}｜已实现={block['n_with_realized']}"
                  f"｜已实现均值={block['realized_net_avg']}｜含mark={block['mark_net_avg']}")
        ok = rc == 0 and any(b["n_with_realized"] > 0 for b in summary.values())
        print("结论：" + ("结算路径能出已实现数字" if ok else "5 日兑现没出数——12-11 会踩到，先修"))
        return 0 if ok else 1
    finally:
        if not args.keep:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
