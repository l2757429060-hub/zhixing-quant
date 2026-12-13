# -*- coding: utf-8 -*-
"""
PIT 历史财务回填脚本（q-007）—— 定期报告 + 披露日落库，接入 PITDataLayer 历史序列。

复用既有资产，不重造：
- ``data_sources.finance_backfill``：东财 F10 三表（带 NOTICE_DATE/UPDATE_DATE）、
  巨潮更正公告直连、交易所退市名单；
- ``data_sources.pit_finance_store.FinanceStore``：长表 CSV 落库 / 回读装配
  ``PITDataLayer``；落库事实 ``as_of_only=False``（历史 PIT 事实），与
  ``ingest_snapshot`` 产生的当前快照投影严格区分。

用法（仓库根目录，``.venv\\Scripts\\python.exe``）
=====================================================
::

  # 锚点 + 确定性抽样
  python scripts/pit_fundamentals_backfill.py --universe sample --max-stocks 10

  # 指定股票
  python scripts/pit_fundamentals_backfill.py --universe codes --codes 600519 600069

  # 全 A 分批（每批 500 只，第 0 批；重复跑第 1 批 …）
  python scripts/pit_fundamentals_backfill.py --universe local --batch-size 500 --batch-index 0

  # 只估算全量耗时，不抓取
  python scripts/pit_fundamentals_backfill.py --universe local --estimate

边界：不修改 ``strategy/``、``ops/`` 等受保护文件；不发起 git 写操作；不加载模型。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
    return sorted(str(k).zfill(6) for k in data.keys())


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PIT 历史财务回填")
    p.add_argument("--universe", choices=["local", "sample", "codes"], default="sample")
    p.add_argument("--codes", nargs="*", default=[])
    p.add_argument("--max-stocks", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=500,
                   help="全 A 分批大小（只）；0=不分批")
    p.add_argument("--batch-index", type=int, default=0,
                   help="取第几批（0 起），配合 --batch-size")
    p.add_argument("--store-dir", default="data/pit_finance")
    p.add_argument("--no-announcements", action="store_true")
    p.add_argument("--no-delist", action="store_true")
    p.add_argument("--estimate", action="store_true",
                   help="只输出股票数与分批/耗时估算，不抓取")
    return p.parse_args(argv)


def _split_batches(codes: list[str], size: int, index: int) -> list[str]:
    if not size or size <= 0:
        return codes
    batches = [codes[i:i + size] for i in range(0, len(codes), size)]
    if index < 0 or index >= len(batches):
        return []
    return batches[index]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    if args.universe == "codes":
        codes = sorted({c.zfill(6) for c in args.codes})
    else:
        universe = load_universe()
        if args.universe == "sample":
            universe = universe[: args.max_stocks]
        codes = sorted(set(universe) | set(ANCHORS))
        codes = _split_batches(codes, args.batch_size, args.batch_index)

    total_universe = len(load_universe()) or len(codes)
    print(f"待回填代码 {len(codes)} 只；本地名单全量 {total_universe} 只")

    if args.estimate:
        print("估算：逐股利润表+资产负债表分页抓取，单股约 12–18s（实测样本口径）；")
        print(f"全 A 约需 {total_universe * 15 / 60:.0f} 分钟，"
              f"建议 --batch-size 500 分批夜间跑；公告/退市名单为一次性拉取。")
        return 0

    store = FinanceStore(REPO_ROOT / args.store_dir).load()
    em = EMFinanceSource()
    ann = CninfoCorrectionSource()
    delist = DelistSource()

    elapsed: list[float] = []
    for i, code in enumerate(codes, 1):
        t0 = time.perf_counter()
        facts = em.fetch_stock(code)
        if facts:
            store.upsert_facts(facts)
        if not args.no_announcements:
            for rec in ann.fetch(code):
                store.upsert_announcement(rec)
        elapsed.append(time.perf_counter() - t0)
        print(f"[{i}/{len(codes)}] {code} facts={len(facts)} "
              f"({elapsed[-1]:.1f}s)", flush=True)

    if not args.no_delist:
        for member in delist.fetch():
            store.upsert_member(member)

    store.save()
    stats = store.coverage_stats()

    # 装配历史序列，做一次 as-of 冒烟查询（历史事实，排除快照投影）
    layer = store.load_layer()
    probe = layer.get_financial("600519", "parent_net_profit", "2025-04-03",
                                report_period="2024-12-31")
    print("=" * 60)
    print("覆盖统计:", json.dumps(stats, ensure_ascii=False))
    if elapsed:
        avg = sum(elapsed) / len(elapsed)
        print(f"单股平均 {avg:.1f}s；全 A 估算 {total_universe * avg / 60:.0f} 分钟")
    print(f"冒烟查询 600519 2024 年报归母 @2025-04-03: "
          f"{None if probe is None else probe.value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
