# -*- coding: utf-8 -*-
"""
PIT 财务回填落库脚本 —— 把东财三表 + 巨潮更正公告 + 退市名单写入本地 PIT 财务库。

用法（仓库根目录）
==================
::

  # 锚点 + 确定性抽样（演示/验收用，请求量可控）
  .venv\\Scripts\\python.exe scripts\\backfill_pit_finance.py --universe sample --max-stocks 30

  # 指定股票清单
  .venv\\Scripts\\python.exe scripts\\backfill_pit_finance.py --universe codes --codes 600519 600518 600069

  # 全 A（请求量大；逐股抓取，建议分批/夜间跑）
  .venv\\Scripts\\python.exe scripts\\backfill_pit_finance.py --universe local

不做的事：不改 strategy/、ops/queue.py 等任何受保护文件；不执行写操作 git 命令。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data_sources.pit_finance_store import FinanceStore  # noqa: E402
from data_sources.finance_backfill import (  # noqa: E402
    EMFinanceSource, CninfoCorrectionSource, DelistSource,
)

ANCHORS = ["600519", "600518", "600069"]
NAMES_JSON = REPO_ROOT / "data" / "stock_names.json"


def load_universe() -> list[str]:
    if not NAMES_JSON.exists():
        return []
    data = json.loads(NAMES_JSON.read_text(encoding="utf-8"))
    return sorted(data.keys())


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PIT 财务回填落库")
    p.add_argument("--universe", choices=["local", "sample", "codes"],
                   default="sample")
    p.add_argument("--codes", nargs="*", default=[])
    p.add_argument("--max-stocks", type=int, default=30,
                   help="sample 模式最多抓取股票数（不含锚点）")
    p.add_argument("--store-dir", default="data/pit_finance")
    p.add_argument("--no-announcements", action="store_true",
                   help="不拉取巨潮更正公告")
    p.add_argument("--no-delist", action="store_true",
                   help="不拉取交易所退市名单")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    if args.universe == "codes":
        codes = sorted({c.zfill(6) for c in args.codes})
    else:
        universe = load_universe()
        if args.universe == "sample":
            codes = universe[: args.max_stocks]
        else:
            codes = universe
        # 锚点强制纳入（含已退市、不在本地名单的 600069）
        codes = sorted(set(codes) | set(ANCHORS))

    store = FinanceStore(REPO_ROOT / args.store_dir).load()
    em = EMFinanceSource()
    ann = CninfoCorrectionSource()
    delist = DelistSource()

    # 1) 财务事实（逐股，单股失败隔离）
    fact_count = 0
    for i, code in enumerate(codes, 1):
        facts = em.fetch_stock(code)
        if facts:
            store.upsert_facts(facts)
            fact_count += len(facts)
        print(f"[{i}/{len(codes)}] {code} facts={len(facts)}", flush=True)

    # 2) 更正公告（公告级 PIT 时间线）
    if not args.no_announcements:
        for i, code in enumerate(codes, 1):
            records = ann.fetch(code)
            for rec in records:
                store.upsert_announcement(rec)
            print(f"  ann {i}/{len(codes)} {code} corrections={len(records)}",
                  flush=True)

    # 3) 退市成员注册（退市保留，不删历史）
    if not args.no_delist:
        for member in delist.fetch():
            store.upsert_member(member)

    store.save()
    stats = store.coverage_stats()
    print("=" * 60)
    print("回填覆盖统计:")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
