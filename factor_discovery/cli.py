"""factor_discovery 命令行入口。

示例：
    python -m factor_discovery propose --idea "短期反转" --n 5
    python -m factor_discovery run --idea "量价背离" --n 5 --stocks 120
    python -m factor_discovery evaluate --file candidates.json
    python -m factor_discovery list
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from factor_discovery.evaluator import (
    DEFAULT_FORWARD_DAYS,
    DEFAULT_MIN_IC,
    DEFAULT_STOCKS,
    DEFAULT_TEST,
    DEFAULT_TRAIN,
    DEFAULT_VAL,
    evaluate_proposals,
)
from factor_discovery.factor_backtest import (
    DEFAULT_END,
    DEFAULT_START,
    DEFAULT_TOP_N,
    run_factor_backtest,
)
from factor_discovery.generator import FactorGenerator
from factor_discovery.schema import FactorProposal
from factor_discovery.store import FactorRegistry
from factor_discovery.text_factors import (
    AnnouncementExtractor,
    load_events,
    run_text_backtest,
)
from utils.llm_client import LLMClient, LLMError

REPORT_DIR = Path("data/reports/factor_discovery")


def _build_client(args: argparse.Namespace) -> LLMClient:
    task = getattr(args, "task", None)
    if task:
        return LLMClient(task=task)
    return LLMClient(provider=args.provider, base_url=args.base_url, model=args.model)


def _span(value: str) -> tuple[str, str]:
    parts = value.replace("~", ":").split(":")
    if len(parts) != 2 or not all(parts):
        raise argparse.ArgumentTypeError("区间格式应为 start:end，例如 2021-01-01:2023-12-31")
    if parts[0] > parts[1]:
        raise argparse.ArgumentTypeError("区间起点不能晚于终点")
    return parts[0], parts[1]


def _load_proposals(path: Path) -> list[FactorProposal]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("proposals") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError("文件中没有 proposals")
    return [FactorProposal.from_dict(item) for item in items]


def _print_results(payload: dict[str, Any], limit: int | None = None) -> None:
    print(
        f"trials={payload.get('n_trials')} universe={payload.get('universe_size')} "
        f"z={payload.get('z_threshold')} forward={payload.get('forward_days')}d"
    )
    print(f"{'name':<24} {'train':>8} {'val':>8} {'test':>8} {'t':>6}  status")
    for item in payload.get("results", [])[: limit or None]:
        tr = item["train"]
        va = item["val"]
        te = item["test"]
        status = "PASS" if item.get("eligible") else "drop"
        print(
            f"{item['name'][:24]:<24} {tr['ic_adj']:>8.4f} {va['ic_adj']:>8.4f} "
            f"{te['ic_adj']:>8.4f} {tr['t_stat']:>6.2f}  {status}"
        )
        if not item.get("eligible"):
            print(f"  └ {item.get('reason')}")
        print(f"  └ {item['expression']}")


def _cmd_propose(args: argparse.Namespace) -> int:
    registry = FactorRegistry()
    avoid = list(args.avoid or []) + sorted(registry.expressions())
    generator = FactorGenerator(_build_client(args), max_tokens=args.max_tokens)
    result = generator.propose(args.idea, n=args.n, avoid=avoid)
    payload = result.to_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"已写入 {out}")
    else:
        print(text)
    return 0 if result.proposals else 1


def _cmd_run(args: argparse.Namespace) -> int:
    registry = FactorRegistry()
    avoid = list(args.avoid or []) + sorted(registry.expressions())
    generator = FactorGenerator(_build_client(args), max_tokens=args.max_tokens)
    generation = generator.propose(args.idea, n=args.n, avoid=avoid)
    if not generation.proposals:
        print("模型没有产出可解析的提案")
        for item in generation.rejected[:5]:
            print(f"  - {item['reason']}")
        return 1

    evaluation = evaluate_proposals(
        generation.proposals,
        n_stocks=args.stocks,
        forward_days=args.forward_days,
        train=args.train,
        val=args.val,
        test=args.test,
        min_ic=args.min_ic,
    )
    registry.save_batch(generation, evaluation)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = REPORT_DIR / f"discovery_{stamp}.json"
    report.write_text(
        json.dumps(
            {"generation": generation.to_dict(), "evaluation": evaluation},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"idea: {generation.idea}")
    print(f"model: {generation.provider}/{generation.model} {generation.elapsed_s:.1f}s")
    if generation.rejected:
        print(f"丢弃 {len(generation.rejected)} 个非法/重复提案")
    _print_results(evaluation)
    print(f"\n报告: {report}")
    print(f"登记簿: {registry.path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    proposals = _load_proposals(Path(args.file))
    payload = evaluate_proposals(
        proposals,
        n_stocks=args.stocks,
        forward_days=args.forward_days,
        train=args.train,
        val=args.val,
        test=args.test,
        min_ic=args.min_ic,
    )
    _print_results(payload)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n已写入 {out}")
    return 0


def _print_backtest(result: dict[str, Any]) -> None:
    summary = result.get("summary") or {}
    plan = result.get("plan") or {}
    print(
        f"period={result['period']['start']}~{result['period']['end']} "
        f"top={plan.get('top_n')} stocks={result['params']['stocks']} "
        f"rebalances={plan.get('rebalances')} turnover={plan.get('avg_turnover')}"
    )
    if summary.get("error"):
        print(f"  回测失败: {summary['error']}")
        return
    print(
        f"  total={summary.get('total_return')} annual={summary.get('annual_return')} "
        f"max_dd={summary.get('max_drawdown')} sharpe={summary.get('sharpe_ratio')}"
    )
    print(
        f"  trades={summary.get('total_trades')} win={summary.get('win_rate')} "
        f"risk_frozen={summary.get('risk_frozen')} open={summary.get('open_positions')}"
    )
    by_exit = summary.get("by_exit") or {}
    if by_exit:
        parts = [f"{k}:{v['count']}" for k, v in sorted(by_exit.items())]
        print(f"  exits: {', '.join(parts)}")


def _cmd_backtest(args: argparse.Namespace) -> int:
    registry = FactorRegistry()
    records = [
        record
        for record in registry.load()
        if (record.get("evaluation") or {}).get("eligible")
    ]
    if args.name:
        records = [
            record
            for record in records
            if (record.get("proposal") or {}).get("name") == args.name
            or record.get("record_id") == args.name
        ]
    if not records:
        print("登记簿里没有匹配的合格因子（eligible=true）")
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for record in records:
        proposal = record.get("proposal") or {}
        evaluation = record.get("evaluation") or {}
        name = proposal.get("name") or "factor"
        expression = proposal.get("formula") or proposal.get("expression")
        direction = int(evaluation.get("direction") or 1)
        if not expression:
            print(f"[跳过] {name} 缺少表达式")
            continue
        try:
            result = run_factor_backtest(
                name=name,
                expression=expression,
                direction=direction,
                start=args.start,
                end=args.end,
                top_n=args.top,
                stocks=args.stocks,
                rebalance=args.rebalance,
                min_cross_section=min(args.min_cross_section, args.stocks),
            )
        except Exception as exc:
            print(f"[失败] {name}: {exc}")
            continue

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = out_dir / f"backtest_{name}_{stamp}.json"
        payload = {**result, "record_id": record.get("record_id")}
        report.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        registry.attach_backtest(
            record.get("record_id", ""),
            {
                "summary": result["summary"],
                "period": result["period"],
                "params": result["params"],
                "plan": result["plan"],
                "report": str(report),
            },
        )
        print(f"\n[{name}] {expression}")
        _print_backtest(result)
        print(f"  报告: {report}")
        ok += 1
    return 0 if ok else 1


def _cmd_text_extract(args: argparse.Namespace) -> int:
    extractor = AnnouncementExtractor(_build_client(args), max_tokens=args.max_tokens)
    out = args.out or str(REPORT_DIR / "text_events.jsonl")
    events = extractor.extract_file(args.file, out=out, limit=args.limit)
    print(f"抽取 {len(events)} 条文本事件 -> {out}")
    return 0 if events else 1


def _cmd_text_backtest(args: argparse.Namespace) -> int:
    events = load_events(args.events)
    if not events:
        print("事件文件为空")
        return 1
    result = run_text_backtest(
        events,
        start=args.start,
        end=args.end,
        stocks=args.stocks,
        top_n=args.top,
        rebalance=args.rebalance,
        decay_days=args.decay,
    )
    evaluation = result["evaluation"]
    item = evaluation["results"][0]
    print(
        f"text factor train={item['train']['ic_adj']:.4f} "
        f"val={item['val']['ic_adj']:.4f} test={item['test']['ic_adj']:.4f} "
        f"{'PASS' if item['eligible'] else 'drop'}"
    )
    if not item["eligible"]:
        print(f"  └ {item['reason']}")
    _print_backtest(result["backtest"])

    out_dir = Path(args.out_dir) if args.out_dir else REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = out_dir / f"text_backtest_{stamp}.json"
    report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"  报告: {report}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    registry = FactorRegistry()
    records = registry.top(args.limit)
    if not records:
        print("登记簿为空")
        return 0
    print(f"{'name':<24} {'train':>8} {'val':>8} {'test':>8} {'bt_ret':>9}  flag")
    for record in records:
        proposal = record.get("proposal") or {}
        evaluation = record.get("evaluation") or {}
        tr = evaluation.get("train") or {}
        va = evaluation.get("val") or {}
        te = evaluation.get("test") or {}
        bt = (record.get("backtest") or {}).get("summary") or {}
        flag = "PASS" if evaluation.get("eligible") else "drop"
        print(
            f"{proposal.get('name', '')[:24]:<24} {tr.get('ic_adj', 0):>8.4f} "
            f"{va.get('ic_adj', 0):>8.4f} {te.get('ic_adj', 0):>8.4f} "
            f"{bt.get('total_return', '-'):>9}  {flag}"
        )
    return 0


def _add_llm_args(
    parser: argparse.ArgumentParser,
    *,
    allow_task: bool = False,
    task_choices: tuple[str, ...] | None = None,
) -> None:
    parser.add_argument("--provider", default=None, help="local / deepseek / openai")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    if allow_task:
        parser.add_argument("--task", default=None, choices=task_choices,
                            help="特调模型任务路由")
    parser.add_argument("--max-tokens", type=int, default=1200)


def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stocks", type=int, default=DEFAULT_STOCKS)
    parser.add_argument("--forward-days", type=int, default=DEFAULT_FORWARD_DAYS)
    parser.add_argument("--train", type=_span, default=DEFAULT_TRAIN)
    parser.add_argument("--val", type=_span, default=DEFAULT_VAL)
    parser.add_argument("--test", type=_span, default=DEFAULT_TEST)
    parser.add_argument("--min-ic", type=float, default=DEFAULT_MIN_IC)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m factor_discovery", description="本地模型因子发现")
    sub = parser.add_subparsers(dest="command", required=True)

    propose = sub.add_parser("propose", help="只生成提案，不评估")
    propose.add_argument("--idea", required=True)
    propose.add_argument("--n", type=int, default=5)
    propose.add_argument("--avoid", action="append", help="额外排除的表达式，可重复")
    propose.add_argument("--out", default=None)
    _add_llm_args(propose, allow_task=True, task_choices=("factor_expr",))
    propose.set_defaults(func=_cmd_propose)

    run = sub.add_parser("run", help="生成 + 评估 + 落库")
    run.add_argument("--idea", required=True)
    run.add_argument("--n", type=int, default=5)
    run.add_argument("--avoid", action="append")
    _add_llm_args(run, allow_task=True, task_choices=("factor_expr",))
    _add_eval_args(run)
    run.set_defaults(func=_cmd_run)

    evaluate = sub.add_parser("evaluate", help="评估已有提案文件")
    evaluate.add_argument("--file", required=True)
    evaluate.add_argument("--out", default=None)
    _add_eval_args(evaluate)
    evaluate.set_defaults(func=_cmd_evaluate)

    backtest = sub.add_parser("backtest", help="把合格因子接入回测引擎")
    backtest.add_argument("--name", default=None, help="因子名或 record_id；缺省跑全部合格因子")
    backtest.add_argument("--start", default=DEFAULT_START)
    backtest.add_argument("--end", default=DEFAULT_END)
    backtest.add_argument("--top", type=int, default=DEFAULT_TOP_N)
    backtest.add_argument("--stocks", type=int, default=DEFAULT_STOCKS)
    backtest.add_argument("--rebalance", choices=("monthly", "weekly"), default="monthly")
    backtest.add_argument("--min-cross-section", type=int, default=20)
    backtest.add_argument("--out-dir", default=None)
    backtest.set_defaults(func=_cmd_backtest)

    text_extract = sub.add_parser("text-extract", help="本地模型抽取公告事件")
    text_extract.add_argument("--file", required=True, help="JSONL: code/ann_date/title/text")
    text_extract.add_argument("--out", default=None)
    text_extract.add_argument("--limit", type=int, default=None)
    _add_llm_args(text_extract, allow_task=True, task_choices=("announcement_extract",))
    text_extract.set_defaults(func=_cmd_text_extract)

    text_backtest = sub.add_parser("text-backtest", help="文本事件因子 IC 评估 + 回测")
    text_backtest.add_argument("--events", required=True)
    text_backtest.add_argument("--start", default=DEFAULT_START)
    text_backtest.add_argument("--end", default=DEFAULT_END)
    text_backtest.add_argument("--top", type=int, default=DEFAULT_TOP_N)
    text_backtest.add_argument("--stocks", type=int, default=DEFAULT_STOCKS)
    text_backtest.add_argument("--rebalance", choices=("monthly", "weekly"), default="monthly")
    text_backtest.add_argument("--decay", type=int, default=20, help="事件分数衰减天数")
    text_backtest.add_argument("--out-dir", default=None)
    text_backtest.set_defaults(func=_cmd_text_backtest)

    listing = sub.add_parser("list", help="查看登记簿")
    listing.add_argument("--limit", type=int, default=10)
    listing.set_defaults(func=_cmd_list)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LLMError, ValueError) as exc:
        print(f"[失败] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130


__all__ = ["build_parser", "main"]
