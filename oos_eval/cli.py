"""命令行入口。

    python -m oos_eval selftest
    python -m oos_eval universe --data D:\\Projects\\a-share-quant-selector\\data
    python -m oos_eval run --data ... --start 2025-01-01 --end 2026-11-30 --factor momentum:20
    python -m oos_eval random --data ... --start 2025-01-01 --end 2026-11-30 --runs 20
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path


def _ensure_utf8_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


def _build_universe(args):
    from .universe import UniverseConfig

    return UniverseConfig(
        min_listed_days=args.min_listed,
        min_price=args.min_price,
        min_avg_amount=args.min_amount,
        exclude_st=not args.keep_st,
    )


def _load(args):
    from .bars import load_market

    print(f"读取行情: {args.data}")
    market = load_market(args.data, progress=True)
    print(f"读取完成: {len(market)} 只股票")
    return market


def cmd_run(args) -> int:
    from .portfolio import CostModel
    from .report import build_verdict, write_report
    from .runner import evaluate
    from .universe import parse_bound

    market = _load(args)
    if not market:
        print("行情为空，停止。")
        return 2

    start = parse_bound(args.start)
    end = parse_bound(args.end)
    cost = CostModel(enabled=not args.no_cost)
    universe = _build_universe(args)

    payload = evaluate(
        market,
        start=start,
        end=end,
        factor_spec=args.factor,
        top_n=args.top,
        universe_config=universe,
        cost=cost,
        initial_cash=args.cash,
        names_path=args.names,
        index_code=args.index,
        data_dir=args.data,
    )
    payload["verdict"] = build_verdict(
        payload["strategy"], payload.get("comparison"), payload.get("benchmark_meta")
    )

    md_path, json_path = write_report(payload, args.out, stem=args.stem)
    print("")
    for line in payload["verdict"]:
        print("*", line)
    print("")
    print(f"年化收益: {payload['strategy']['年化收益']*100:.2f}%  "
          f"最大回撤: {payload['strategy']['最大回撤']*100:.2f}%  "
          f"Sharpe: {payload['strategy']['Sharpe']}")
    if payload.get("comparison"):
        print(f"年化超额: {payload['comparison']['年化超额']*100:.2f}%  "
              f"月度超额t值: {payload['comparison']['月度超额t值']}")
    print(f"报告: {md_path}")
    print(f"数据: {json_path}")
    return 0


def cmd_random(args) -> int:
    from .portfolio import CostModel
    from .runner import random_benchmark_distribution
    from .universe import parse_bound

    market = _load(args)
    if not market:
        return 2
    result = random_benchmark_distribution(
        market,
        start=parse_bound(args.start),
        end=parse_bound(args.end),
        top_n=args.top,
        runs=args.runs,
        universe_config=_build_universe(args),
        cost=CostModel(enabled=not args.no_cost),
        names_path=args.names,
        initial_cash=args.cash,
    )
    print(json_dumps(result))
    return 0


def cmd_universe(args) -> int:
    from .bars import trading_days
    from .universe import build_meta, eligible_codes, load_names, month_end_days, parse_bound

    market = _load(args)
    if not market:
        return 2
    names = load_names(args.names) if args.names else {}
    meta = build_meta(market, names)
    days = trading_days(market)
    start, end = parse_bound(args.start), parse_bound(args.end)
    months = [day for day in month_end_days(days) if start <= day <= end]
    config = _build_universe(args)

    print(f"{'月末':>10} {'初选数量':>8}")
    for day in months:
        print(f"{day:>10} {len(eligible_codes(market, meta, day, config)):>8}")
    return 0


def cmd_check(args) -> int:
    """数据体检：跑评测之前先确认这份行情能不能用。"""
    from .bars import trading_days
    from .universe import (
        build_meta,
        eligible_codes,
        load_names,
        month_end_days,
        parse_bound,
    )

    market = _load(args)
    if not market:
        return 2

    names = load_names(args.names) if args.names else {}
    meta = build_meta(market, names)
    days = trading_days(market)
    start, end = parse_bound(args.start), parse_bound(args.end)
    config = _build_universe(args)

    total_bars = sum(len(bars) for bars in market.values())
    zero_volume = sum(
        1 for bars in market.values() for value in bars.volume if value <= 0
    )
    inactive = [
        code for code, info in meta.items()
        if info.last_date < (days[-30] if len(days) > 30 else 0)
    ]

    print("")
    print(f"股票数        : {len(market)}")
    print(f"交易日        : {len(days)}  ({days[0]} ~ {days[-1]})")
    print(f"日线总数      : {total_bars:,}")
    print(f"零成交占比    : {zero_volume / total_bars * 100:.2f}%  (停牌/无成交)")
    print(f"区间末已无数据: {len(inactive)} 只  (退市或长期停牌，仍计入历史池)")

    months = [day for day in month_end_days(days) if start <= day <= end]
    if months:
        sizes = [len(eligible_codes(market, meta, day, config)) for day in months]
        print(f"可交易池      : 最小 {min(sizes)} / 中位 {sorted(sizes)[len(sizes)//2]} / 最大 {max(sizes)}"
              f"  ({len(months)} 个月末)")
        if min(sizes) < 100:
            print("  [警告] 某些月份池子不足 100 只，等权基准会很不稳定。")

    print("")
    print("自检建议:")
    print("  1. 确认行情是否为前复权价——除权日不复权会产生假跌，动量和反转因子都会失真。")
    print("  2. 确认池子里包含已退市股票的历史数据，否则存在幸存者偏差，收益会被系统性高估。")
    print("  3. 先跑 `python -m oos_eval selftest` 确认引擎本身没问题，再跑真实数据。")
    return 0


def cmd_selftest(args) -> int:
    from .selftest import run_selftest

    return run_selftest()


def json_dumps(payload) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oos_eval",
        description="A股样本外评测：月度换仓、次日开盘成交、含成本、对比等权全市场",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--data", required=True, help="行情目录（data/XX/code.csv）")
        p.add_argument("--start", default="2025-01-01", help="评测起点")
        p.add_argument("--end", default="2026-11-30", help="评测终点")
        p.add_argument("--top", type=int, default=20, help="持仓数量")
        p.add_argument("--cash", type=float, default=1_000_000.0, help="初始资金")
        p.add_argument("--names", default=None, help="stock_names.json 路径（识别ST）")
        p.add_argument("--min-listed", type=int, default=60, help="上市满多少交易日")
        p.add_argument("--min-price", type=float, default=2.0, help="最低股价")
        p.add_argument("--min-amount", type=float, default=5_000_000.0, help="近20日均成交额下限")
        p.add_argument("--keep-st", action="store_true", help="保留 ST（默认剔除）")
        p.add_argument("--no-cost", action="store_true", help="关闭交易成本")

    run_parser = sub.add_parser("run", help="跑一次评测并出报告")
    add_common(run_parser)
    run_parser.add_argument("--factor", default="momentum:20",
                            help="因子，如 momentum:20 / reversal:5 / lowvol:60 / size:20 / random:1")
    run_parser.add_argument("--out", default="reports/oos", help="报告输出目录")
    run_parser.add_argument("--stem", default=None, help="报告文件名后缀")
    run_parser.add_argument("--index", default="000300", help="本地指数代码，缺省 000300；none 表示跳过")
    run_parser.set_defaults(func=cmd_run)

    random_parser = sub.add_parser("random", help="随机选股的收益分布")
    add_common(random_parser)
    random_parser.add_argument("--runs", type=int, default=20)
    random_parser.set_defaults(func=cmd_random)

    universe_parser = sub.add_parser("universe", help="查看每月股票池大小")
    add_common(universe_parser)
    universe_parser.set_defaults(func=cmd_universe)

    check_parser = sub.add_parser("check", help="数据体检（跑评测前先确认行情可用）")
    add_common(check_parser)
    check_parser.set_defaults(func=cmd_check)

    selftest_parser = sub.add_parser("selftest", help="用合成数据自检")
    selftest_parser.set_defaults(func=cmd_selftest)

    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "index", None) and str(args.index).lower() == "none":
        args.index = None
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
