"""三闸默认日期口径探针（只读）— q-666

回答一个问题：下面三条命令「不带 --date」时的默认日期，能不能自动串成同一天？

1. ``scripts/first_snapshot_gate.py``        ——「上海今天」
   `main()` 里 ``--date`` 缺省 = ``datetime.now(ZoneInfo("Asia/Shanghai")).date()``
   （见该文件 main 的 ``if target is None:`` 分支）。只看上海墙钟，不查交易日历，
   周六/周日/零点后都照实给「今天」。

2. ``scripts/check_forward_chain.py``        ——「最近已收盘交易日」
   缺省 = ``utils.trading_calendar.latest_completed_trading_day()``：
   上海时间，16:00 前把 candidate 退一天，再回退到最近的交易日。非交易日 / 零点后
   会跳回上一个交易日（周五）。

3. ``scripts/selection_vs_snapshot_diff.py`` ——「本地今天」
   ``--date`` 缺省 = ``datetime.now().astimezone().strftime("%Y-%m-%d")``：
   用**运行机器的本地时区**取今天，不是显式上海口径。机器时区不是 +08 时会跟着漂。

本脚本只「读口径、算默认值、比对」，不改上面三条脚本的任何默认行为。
用 ``--now`` 注入一个时刻（周五 18:00 / 周六 10:00 / 周一 00:30 之类），
分别求出三闸在该时刻会默认判到哪一天：三者一致 → rc=0；不一致 → rc=1 并列出分歧。

用法::

    python scripts/gate_default_date_probe.py                       # 真机当前时刻
    python scripts/gate_default_date_probe.py --now 2026-12-05T10:00+08:00
    python scripts/gate_default_date_probe.py --now 2026-12-07T00:30+08:00 --json
    python scripts/gate_default_date_probe.py --now 2026-12-05T10:00 --local-tz -05:00
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.trading_calendar import SHANGHAI, latest_completed_trading_day  # noqa: E402

GATE = "gate"                                    # 上海今天
CHAIN = "check_forward_chain"                    # 最近已收盘交易日
SELECTION = "selection_vs_snapshot_diff"         # 本地今天


def parse_local_tz(spec: str | None) -> tzinfo:
    """把 ``--local-tz`` 解析成 tzinfo。

    - 缺省（None）：运行机器的本地时区，正是 ``datetime.now().astimezone()`` 用的那个。
    - ``+08:00`` / ``-05:00``：固定偏移。
    - ``Asia/Shanghai`` 之类：走 zoneinfo。
    """
    if spec is None:
        return datetime.now().astimezone().tzinfo or timezone.utc
    if spec[:1] in "+-":
        sign = 1 if spec[0] == "+" else -1
        body = spec[1:]
        parts = body.split(":")
        hours = int(parts[0])
        minutes = int(parts[1]) if len(parts) > 1 else 0
        return timezone(sign * timedelta(hours=hours, minutes=minutes))
    from zoneinfo import ZoneInfo
    return ZoneInfo(spec)


def parse_now(value: str | None) -> datetime:
    """解析 ``--now``。缺省=真机上海当前时刻。

    不带时区偏移的注入值一律按 Asia/Shanghai 解释（本项目交易日口径就是上海），
    并在输出里标注「按 +08 解释」，避免把本机 UTC 机器当成另一种口径。
    """
    if value is None:
        return datetime.now(SHANGHAI)
    now = datetime.fromisoformat(value)
    if now.tzinfo is None:
        now = now.replace(tzinfo=SHANGHAI)
    return now


def resolve_defaults(now: datetime, local_tz: tzinfo | None = None) -> dict:
    """求出三闸在同一时刻各自的默认日期，并判三者是否一致。"""
    if now.tzinfo is None:
        now = now.replace(tzinfo=SHANGHAI)
    if local_tz is None:
        local_tz = parse_local_tz(None)

    sh = now.astimezone(SHANGHAI)
    gate_date = sh.date()                              # first_snapshot_gate：上海今天
    chain_date = latest_completed_trading_day(as_of=sh)  # check_forward_chain：唯一来源
    local_date = now.astimezone(local_tz).date()       # selection_vs_snapshot_diff：本地今天

    dates = {GATE: gate_date, CHAIN: chain_date, SELECTION: local_date}

    groups: dict[str, list[str]] = {}
    for name, day in dates.items():
        groups.setdefault(day.isoformat(), []).append(name)
    consistent = len(groups) == 1

    return {
        "now": now.astimezone(SHANGHAI).isoformat(),
        "local_tz": getattr(local_tz, "key", None) or local_tz.tzname(None) or str(local_tz),
        "local_utc_offset": _offset_str(now.astimezone(local_tz)),
        "dates": {name: day.isoformat() for name, day in dates.items()},
        "consistent": consistent,
        "groups": [{"date": d, "gates": g} for d, g in groups.items()],
    }


def _offset_str(dt: datetime) -> str:
    off = dt.utcoffset() or timedelta(0)
    total = int(off.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    return f"{sign}{total // 3600:02d}:{(total % 3600) // 60:02d}"


def render_human(result: dict) -> str:
    lines = []
    lines.append(f"now = {result['now']}")
    lines.append(f"本地时区 = {result['local_tz']} ({result['local_utc_offset']})")
    lines.append("")
    lines.append(f"gate（上海今天）                   = {result['dates'][GATE]}")
    lines.append(f"check_forward_chain（最近已收盘交易日） = {result['dates'][CHAIN]}")
    lines.append(f"selection_vs_snapshot_diff（本地今天） = {result['dates'][SELECTION]}")
    lines.append("")
    if result["consistent"]:
        day = result["groups"][0]["date"]
        lines.append(f"判定：CONSISTENT（rc=0）三闸默认同一交易日 {day}，可自动串联")
    else:
        lines.append("判定：DIVERGENT（rc=1）三闸各判一天，不能自动串联")
        parts = []
        for g in result["groups"]:
            parts.append(f"{g['date']} → {', '.join(g['gates'])}")
        lines.append("分歧：" + " ｜ ".join(parts))
    lines.append("")
    lines.append("（只读探针：未改动上面三条脚本的任何默认口径）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="三闸默认日期口径探针（只读，q-666）")
    ap.add_argument("--now", default=None,
                    help="注入当前时刻（ISO；无偏移则按 Asia/Shanghai 解释）。缺省=真机现在")
    ap.add_argument("--local-tz", default=None,
                    help="模拟 selection 那条「本地今天」用的机器时区：+08:00 / -05:00 / Asia/Shanghai；缺省=本机")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args(argv)

    try:
        now = parse_now(args.now)
        local_tz = parse_local_tz(args.local_tz)
        result = resolve_defaults(now, local_tz)
    except Exception as exc:  # 日历未覆盖年份等
        print(f"CANNOT_RUN {type(exc).__name__}: {exc}")
        return 2

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(render_human(result))
    return 0 if result["consistent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
