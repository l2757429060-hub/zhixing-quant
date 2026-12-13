"""scripts/open_a_aging.py — 决策台账 A 类条目老化分布（q-452）

为什么要有这一页：A 类是「等你拍板」的条目，等得越久越像漏账——patrol 只在最久天数
超线时打一行红字，看不到分布，排期时也没法判断是「几十条都压着」还是「一条压很久」。
本脚本把两条口径分开统计，避免拿「未决」的分布去解释「已决」的拖延：

    在办（open_a）      status 未终结的 A 类，年龄 = 现在 − 提出时间（ts）
    已办（decided_a）   status=decided 的 A 类，等待 = 决定时间（decided_at）− 提出时间

分桶（天）：0–1 / 1–3 / 3–7 / 7–14 / 14+。年龄算到小时（1 位小数转天），桶边界左闭右开。
只读：不改台账、不写队列、不碰晋升判据。产物是 reports/ 下一份 markdown 周报。

用法::

    python scripts/open_a_aging.py                    # 写 reports/open_a_aging_<今天>.md
    python scripts/open_a_aging.py --dry-run           # 只打印表格
    python scripts/open_a_aging.py --as-of 2026-12-07T22:00:00+08:00   # 指定统计时点（复算）
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BUCKETS = ((0, 1, "0–1 天"), (1, 3, "1–3 天"), (3, 7, "3–7 天"),
           (7, 14, "7–14 天"), (14, None, "14 天以上"))
OPEN_STATES = ("open_a", "open")          # 未终结状态（口径与 decision_ledger 一致，宽收）
DECIDED_STATE = "decided"


def bucket_of(days: float) -> str:
    """天数 → 桶名；边界左闭右开（正好 1.0 天算「1–3 天」）。负数/未知单独一桶。"""
    if days < 0:
        return "未知（时间戳倒挂）"
    for lo, hi, label in BUCKETS:
        if days >= lo and (hi is None or days < hi):
            return label
    return BUCKETS[-1][2]


def parse_ts(value: str | None) -> datetime | None:
    """解析带时区/不带时区的 ISO 时间戳；解析失败返回 None（不让一条坏记录炸掉整页）。"""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def age_days(start: str | None, end: datetime) -> float | None:
    """年龄（天）。两端时区不一致时按「带时区的一侧」统一——缺时区按 +08:00。"""
    dt = parse_ts(start)
    if dt is None:
        return None
    if dt.tzinfo is None and end.tzinfo is not None:
        dt = dt.replace(tzinfo=end.tzinfo)
    if dt.tzinfo is not None and end.tzinfo is None:
        end = end.replace(tzinfo=dt.tzinfo)
    return (end - dt).total_seconds() / 86400.0


def classify(records: list[dict], as_of: datetime) -> tuple[list[dict], list[dict]]:
    """拆成 (在办, 已办) 两组，每条带 days 与 bucket；A 类以外一律不看。"""
    open_rows, done_rows = [], []
    for rec in records:
        if str(rec.get("cls") or "") != "A":
            continue
        status = str(rec.get("status") or "")
        if status in OPEN_STATES or not status:
            days = age_days(rec.get("ts"), as_of)
            if days is None:
                continue
            open_rows.append({"id": rec.get("id"), "title": rec.get("title"),
                              "ts": rec.get("ts"), "days": days, "bucket": bucket_of(days)})
        elif status == DECIDED_STATE:
            days = age_days(rec.get("ts"), parse_ts(rec.get("decided_at")) or as_of)
            if days is None:
                continue
            done_rows.append({"id": rec.get("id"), "title": rec.get("title"),
                              "ts": rec.get("ts"), "decided_at": rec.get("decided_at"),
                              "decided_by": rec.get("decided_by"),
                              "days": days, "bucket": bucket_of(days)})
    return open_rows, done_rows


def distribution(rows: list[dict]) -> list[tuple[str, int]]:
    """按桶顺序统计条数（含 0 的桶，看报告的人要知道「这里确实是空的」）。"""
    labels = [b[2] for b in BUCKETS] + ["未知（时间戳倒挂）"]
    counts = {label: 0 for label in labels}
    for row in rows:
        counts[row["bucket"]] = counts.get(row["bucket"], 0) + 1
    return [(label, counts.get(label, 0)) for label in labels]


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def render(open_rows: list[dict], done_rows: list[dict], as_of: datetime) -> str:
    """生成周报 markdown：两张分布表 + 最久的几条 + 口径说明（空表也要明说空在哪）。"""
    lines = [
        f"# 决策台账 A 类老化分布（as-of {as_of.isoformat(timespec='seconds')}）",
        "",
        "> 只读统计：不改台账、不改队列、不碰晋升判据。口径见文末。",
        "",
        f"## 1. 在办 A 类：{len(open_rows)} 条",
        "",
        "| 已等天数 | 条数 |", "| --- | --- |",
    ]
    for label, n in distribution(open_rows):
        lines.append(f"| {label} | {n} |")
    if open_rows:
        lines += ["", "最久的 5 条：", ""]
        for row in sorted(open_rows, key=lambda r: -r["days"])[:5]:
            lines.append(f"- d `{row['id']}` {row['days']:.1f} 天｜{str(row['title'])[:60]}")
    else:
        lines += ["", "**当前无未决 A 类**——patrol 的红行此刻应当为空；分布全 0 不是数据缺失，"
                       "是台账里确实没有未决项。"]
    lines += ["", f"## 2. 已办 A 类等待时长：{len(done_rows)} 条", "",
              "| 等待天数 | 条数 |", "| --- | --- |"]
    for label, n in distribution(done_rows):
        lines.append(f"| {label} | {n} |")
    med = median([r["days"] for r in done_rows])
    if med is not None:
        slow = [r for r in done_rows if r["days"] >= 3]
        lines += ["", f"- 中位等待 {med:.2f} 天（{med * 24:.1f} 小时）；"
                      f"≥3 天的 {len(slow)} 条"
                      + (f"：{'、'.join(str(r['id']) for r in slow[:8])}" if slow else "")]
    else:
        lines += ["", "无已办 A 类记录（还没到能算等待时长的阶段）。"]
    lines += ["", "## 口径", "",
              "- 在办：`status` 未终结的 A 类，天数 = 现在 − `ts`；本页同时把缺 `status` 的"
              "未终结 A 类计入在办（宁可多报，不可漏报）。",
              "- 已办：`status=decided` 的 A 类，天数 = `decided_at` − `ts`；"
              "`decided_at` 缺失时退回 as-of（会在明细里表现为该条的年龄）。",
              "- 桶边界左闭右开；负数（decided_at 早于 ts）单列「时间戳倒挂」，不当 0 天。",
              "- 统计时点默认跑脚本那一刻（带时区）；复算请显式 `--as-of`。", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="决策台账 A 类老化分布（只读周报）")
    ap.add_argument("--as-of", default="", help="统计时点 ISO 时间戳（默认现在，带时区）")
    ap.add_argument("--out", default="", help="输出 md 路径（默认 reports/open_a_aging_<日期>.md）")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写盘")
    args = ap.parse_args(argv)

    as_of = parse_ts(args.as_of) if args.as_of else datetime.now().astimezone()
    if as_of is None:
        print(f"BAD_AS_OF 解析不了 --as-of {args.as_of}", file=sys.stderr)
        return 1
    if as_of.tzinfo is None:
        as_of = as_of.astimezone()       # 缺时区就按本机时区，不让 naive/aware 相减炸掉
    from ops import decision_ledger as dl

    records = dl.load_records()
    open_rows, done_rows = classify(records, as_of)
    text = render(open_rows, done_rows, as_of)
    out = Path(args.out) if args.out else ROOT / "reports" / f"open_a_aging_{as_of:%Y-%m-%d}.md"
    if args.dry_run:
        print(text)
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"WRITTEN {out}｜在办 {len(open_rows)} 条 / 已办 {len(done_rows)} 条 / "
          f"台账 {len(records)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
