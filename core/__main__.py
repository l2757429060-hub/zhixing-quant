"""python -m core — 契约层自检。

    python -m core list            # 全部组与实现
    python -m core list bars       # 只看某一组
    python -m core show bars tdx   # 单条详情
    python -m core plan            # 当前 config.yaml 会解析到哪些实现

只读本地代码与配置，不联网、不改数据、不启动模型。
"""
from __future__ import annotations

import argparse
import json
import sys

from core.contracts import CONTRACTS
from core.registry import UnknownProvider, groups
from core.services import DEFAULT_CONFIG_PATH, Services


def _cmd_list(args: argparse.Namespace) -> int:
    all_groups = groups()
    targets = [args.group] if args.group else list(all_groups)
    if args.group and args.group not in all_groups:
        print(f"没有这个组: {args.group}；已有: {', '.join(all_groups)}", file=sys.stderr)
        return 2

    for name in targets:
        reg = all_groups[name]
        contract = CONTRACTS.get(name)
        head = f"[{name}]"
        if reg.description:
            head += f" {reg.description}"
        print(head)
        if contract is not None:
            print(f"  契约: {contract.__name__}")
        for item in reg.describe():
            alias = f"  (别名: {', '.join(item['aliases'])})" if item["aliases"] else ""
            print(f"  - {item['name']}{alias}  ← {item['target']}")
            if item["description"]:
                print(f"    {item['description']}")
        print()
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    reg = groups().get(args.group)
    if reg is None:
        print(f"没有这个组: {args.group}", file=sys.stderr)
        return 2
    try:
        provider = reg.get(args.name)
    except UnknownProvider as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"组: {provider.group}")
    print(f"规范名: {provider.name}")
    print(f"目标: {provider.target}")
    print(f"延迟导入: {'是' if provider.is_lazy else '否'}")
    if provider.description:
        print(f"说明: {provider.description}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    try:
        svc = Services.from_config(args.config)
    except FileNotFoundError:
        print(f"配置文件不存在: {args.config}", file=sys.stderr)
        return 2
    plan = svc.plan()
    print(json.dumps(plan, ensure_ascii=False, indent=2))

    errors = []
    for group, name in (
        ("store", plan["store"]),
        ("bars", plan["bars"]),
        ("quotes", plan["quotes"]),
        ("signals", plan["signals"]),
        ("llm", plan["llm"]),
        ("notifier", plan["notifier"]),
        ("execution", plan["execution"]),
        ("archive", plan["archive"]),
    ):
        if not name:
            continue
        try:
            groups()[group].get(name)
        except UnknownProvider as exc:
            errors.append(str(exc))
    if errors:
        print("\n解析失败:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("\n全部实现均已注册。")
    return 0


def _cmd_params(args: argparse.Namespace) -> int:
    from core import params as P

    if args.diff:
        rows = P.divergences([args.name] if args.name else None)
        if not rows:
            print("没有发现同名键取值冲突。")
            return 0
        print(f"{'策略':<28} {'键':<14} {'引擎默认':>10} {'策略YAML':>10}")
        for row in rows:
            print(f"{row['strategy']:<28} {row['key']:<14} "
                  f"{row['default']:>10} {row['strategy_value']:>10}")
        return 0

    if args.name:
        print(json.dumps(P.resolved(args.name), ensure_ascii=False, indent=2, default=str))
        return 0

    names = P.strategy_names()
    if not names:
        print("config/strategy_params.yaml 里没有策略参数。")
        return 0
    print(f"共 {len(names)} 个策略；`python -m core params --name <策略>` 查看合并结果，"
          f"`--diff` 查看与引擎默认值的冲突。")
    for name in names:
        print(f"  - {name}  ({len(P.strategy_params(name))} 项)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m core",
        description="契约层自检：列出实现、查看解析结果",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="列出组与实现")
    p_list.add_argument("group", nargs="?", help="只列某一组")
    p_list.set_defaults(func=_cmd_list)

    p_show = sub.add_parser("show", help="查看单条实现")
    p_show.add_argument("group")
    p_show.add_argument("name")
    p_show.set_defaults(func=_cmd_show)

    p_plan = sub.add_parser("plan", help="按配置解析实现（不实例化）")
    p_plan.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    p_plan.set_defaults(func=_cmd_plan)

    p_params = sub.add_parser("params", help="查看策略参数合并结果与冲突")
    p_params.add_argument("--name", help="策略名，如 BowlReboundStrategy")
    p_params.add_argument("--diff", action="store_true", help="只列同名键取值冲突")
    p_params.set_defaults(func=_cmd_params)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
