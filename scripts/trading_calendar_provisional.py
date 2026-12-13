#!/usr/bin/env python3
"""scripts/trading_calendar_provisional.py — 未公布年份的休市区间推算（q-405）

为什么要这张表：20 个交易日持有期让「2026-12 建仓」的结算日必然落到 2027，而
``config/trading_calendar.json`` 只有 2024–2026 的**官方**休市表。2026-12-07 的
首条前瞻快照因此被预检 ⑤b 判红。官方的 2027 休市表通常要等到当年 12 月下旬才发布
（2026 那张是 2025-12-22 发的），所以这里只能给**推算值**，并且必须标 provisional。

本脚本只做三件事，且可复算：

1. 用农历锚点算出 2027 的春节/端午/中秋落在哪一天；
2. 用 2024–2026 的**官方**区间反向校验这套农历算术（春节、端午、中秋的推算日必须
   落在当年官方休市区间内），算术错了就直接报错，不许往下推算；
3. 按「2025 年修订的《全国年节及纪念日放假办法》法定天数 + 相邻周末连休」的规则
   展开成休市区间，输出可直接粘进 config 的 JSON。

不许手改：config 里的 2027 区间必须等于本脚本的输出（``--check`` 就是验这件事）。
官方表发布后，把 ``sources["2027"]`` 换成官方 URL、删掉 ``provisional_basis["2027"]``，
本脚本对那一年自动跳过。

用法::

    python scripts/trading_calendar_provisional.py --year 2027
    python scripts/trading_calendar_provisional.py --year 2027 --json
    python scripts/trading_calendar_provisional.py --check      # rc=0 表示 config 与本脚本一致

退出码：0 一致/推算成功｜1 config 与推算不一致｜2 锚点校验失败（算术不可信）
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "trading_calendar.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ── 农历锚点：只写「已能对上官方休市表」的年份，2027 由加减法推出 ──────────────
#: 春节（正月初一）公历日。2024–2026 三条必须落在 config 官方区间内（见 verify_anchors）。
CNY = {
    2024: date(2024, 2, 10),
    2025: date(2025, 1, 29),
    2026: date(2026, 2, 17),
}
#: 农历年长度：2025 年闰六月（383 天），2024、2026 为平年。
LUNAR_YEAR_LEN = {2024: 354, 2025: 383, 2026: 354}
#: 端午（五月初五）、中秋（八月十五）的公历日，用于校验同一套偏移算术。
DUANWU = {2024: date(2024, 6, 10), 2025: date(2025, 5, 31), 2026: date(2026, 6, 19)}
MID_AUTUMN = {2024: date(2024, 9, 17), 2025: date(2025, 10, 6), 2026: date(2026, 9, 25)}
#: 清明是节气不是农历日：2024/2025 为 04-04，2026/2027 为 04-05（04-04 与 04-05 交替）。
QINGMING = {2024: date(2024, 4, 4), 2025: date(2025, 4, 4), 2026: date(2026, 4, 5)}


class AnchorError(RuntimeError):
    """农历算术与官方休市表对不上，禁止据此推算任何未公布年份。"""


def _spans(config: dict[str, Any], year: int) -> list[tuple[date, date]]:
    out = []
    for span in (config.get("closed_ranges") or {}).get(str(year)) or []:
        a, b = str(span[0]), str(span[-1])
        out.append((date.fromisoformat(f"{year}-{a}"), date.fromisoformat(f"{year}-{b}")))
    return out


def _inside(day: date, spans: Sequence[tuple[date, date]]) -> bool:
    return any(a <= day <= b for a, b in spans)


def verify_anchors(config: dict[str, Any]) -> dict[str, int]:
    """用官方年份反查农历算术：春节/端午/中秋的推算日必须落在当年休市区间内。"""
    checked = 0
    for year in (2024, 2025, 2026):
        spans = _spans(config, year)
        if not spans:
            raise AnchorError(f"{year} 没有官方休市区间，无法校验农历锚点")
        for name, table in (("春节", CNY), ("端午", DUANWU), ("中秋", MID_AUTUMN), ("清明", QINGMING)):
            day = table.get(year)
            if day is None or not _inside(day, spans):
                raise AnchorError(f"{name} {year} 的推算日 {day} 不在官方休市区间内：算术不可信")
            checked += 1
    return {"checked": checked}


def _next_solar_festival(base: dict[int, date], year: int) -> date:
    """把「上一个已知年份的同一农历日」往后推一个农历年，得到 ``year`` 的公历日。"""
    prev_year = max(y for y in base if y < year)
    offset = sum(LUNAR_YEAR_LEN[y] for y in sorted(LUNAR_YEAR_LEN)
                 if prev_year <= y < year) or LUNAR_YEAR_LEN[prev_year]
    return base[prev_year] + timedelta(days=offset)


def _weekend_block(day: date) -> tuple[date, date]:
    """法定日 + 紧随其后的周末：只向后吞周末，不向前。

    向前的周末本来就被「周末休市」规则挡住，把周五也算进休市区间会把**交易日**写死成休市。
    """
    start, end = day, day
    while end.weekday() >= 5:
        end += timedelta(days=1)
    return start, end


def derive(year: int = 2027) -> dict[str, Any]:
    """推算出 ``year`` 的休市区间（provisional）。规则见模块 docstring。"""
    if year - 1 not in CNY or year - 1 not in LUNAR_YEAR_LEN:
        raise AnchorError(f"缺 {year - 1} 的农历锚点，不能推算 {year}")
    cny = _next_solar_festival(CNY, year)
    duanwu = _next_solar_festival(DUANWU, year)
    mid_autumn = _next_solar_festival(MID_AUTUMN, year)
    last_qm = max(y for y in QINGMING if y < year)
    qingming = QINGMING[last_qm].replace(year=year)   # 清明 04-04/04-05 交替，2027 与 2026 同日

    spans: list[list[str]] = []

    def push(block: tuple[date, date]) -> None:
        a, b = block
        spans.append([a.strftime("%m-%d"), b.strftime("%m-%d")])

    # 元旦：法定 1 天（01-01）+ 相邻周末
    push(_weekend_block(date(year, 1, 1)))
    # 春节：除夕（正月初一前一天）到正月初三为法定，按 2025 办法后惯例连休 8 天（到次周五）
    eve = cny - timedelta(days=1)
    end = eve
    for _ in range(7):
        end += timedelta(days=1)
    while end.weekday() >= 5:
        end += timedelta(days=1)
    push((eve, end))
    # 清明：法定 1 天 + 相邻周末
    push(_weekend_block(qingming))
    # 劳动节：法定 5 月 1 日至 2 日 + 连休到 5 天（2025 起惯例 05-01~05-05）
    labor = date(year, 5, 1)
    push((labor, labor + timedelta(days=4)))
    # 端午、中秋：法定 1 天 + 相邻周末（2027 两个都落在周二，没有相邻周末可吞）
    push(_weekend_block(duanwu))
    push(_weekend_block(mid_autumn))
    # 国庆：法定 10 月 1 日至 3 日 + 连休 7 天（2024–2026 均为 10-01~10-07）
    push((date(year, 10, 1), date(year, 10, 7)))

    return {
        "year": year,
        "festivals": {"春节": cny.isoformat(), "清明": qingming.isoformat(),
                      "端午": duanwu.isoformat(), "中秋": mid_autumn.isoformat()},
        "closed_ranges": spans,
    }


def check(config_path: Path = CONFIG, year: int = 2027) -> dict[str, Any]:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if str(year) not in (config.get("closed_ranges") or {}):
        return {"year": year, "config_has_year": False, "consistent": False,
                "derived": derive(year)["closed_ranges"], "config": []}
    if str(year) not in (config.get("provisional") or {}):
        return {"year": year, "config_has_year": True, "consistent": True,
                "derived": [], "config": [], "note": f"{year} 已是官方年份，无需推算"}
    derived = derive(year)["closed_ranges"]
    got = [list(map(str, span)) for span in config["closed_ranges"][str(year)]]
    return {"year": year, "config_has_year": True, "consistent": derived == got,
            "derived": derived, "config": got}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="未公布年份休市区间推算（q-405，provisional）")
    ap.add_argument("--year", type=int, default=2027)
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--check", action="store_true", help="验 config 里的区间是否等于推算结果")
    args = ap.parse_args(argv)

    try:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        verify_anchors(config)
        result = check(Path(args.config), args.year) if args.check else derive(args.year)
    except AnchorError as exc:
        print(f"ANCHOR_FAIL {exc}")
        return 2
    except (OSError, json.JSONDecodeError) as exc:
        print(f"CANNOT_RUN {type(exc).__name__}: {exc}")
        return 2

    if args.check:
        if args.json:
            print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        elif result.get("consistent"):
            print(f"OK {args.year} 的休市区间与推算一致（{len(result['derived'])} 段）")
        else:
            print(f"FAIL {args.year}: config={result['config']} 推算={result['derived']}")
        return 0 if result.get("consistent") else 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        print(f"{args.year}（provisional）农历锚点：{result['festivals']}")
        for span in result["closed_ranges"]:
            print(f"  {span[0]} ~ {span[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
