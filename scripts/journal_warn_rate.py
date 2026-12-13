"""脚本 scripts/journal_warn_rate.py（q-498 实测口径）：journal warn 噪声速率探针

用途：验收「15 分钟窗口 warn/error ≤ 20 条」与「journal 增长 ≤ 0.3MB/h」。
纯读 `data/logs/journal.jsonl`，不写任何文件。

    python scripts/journal_warn_rate.py                    # 最近 15 分钟
    python scripts/journal_warn_rate.py --minutes 30
    python scripts/journal_warn_rate.py --split-at 13:16   # 按时间点切前后两栏对比
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
BAD_ACTIONS = ("warn", "error")
WARN_BUDGET_15MIN = 20
GROWTH_BUDGET_MB_H = 0.3


def read_rows(path: Path = JOURNAL) -> list[dict]:
    rows: list[dict] = []
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    rows.append(item)
    except OSError:
        pass
    return rows


def parse_ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value)[:19])
    except ValueError:
        return None


def actor_family(actor: str) -> str:
    """与 ops/journal.py 同一口径：dispatcher:<pid> 归成 dispatcher。"""
    a = (actor or "").strip()
    head, sep, tail = a.partition(":")
    if sep and tail.isdigit() and head in ("dispatcher", "orchestrator"):
        return head
    return a or "?"


def detail_prefix(detail: str) -> str:
    text = (detail or "").strip()
    for sep in ("｜", "|", "：", ":"):
        text = text.split(sep, 1)[0]
    return text.strip()[:24]


def window_stats(rows: list[dict], start: datetime, end: datetime) -> dict:
    picked = []
    for r in rows:
        ts = parse_ts(r.get("ts", ""))
        if ts is None:
            continue
        if start <= ts < end:
            picked.append(r)
    bad = [r for r in picked if r.get("action") in BAD_ACTIONS]
    by_family = Counter(actor_family(r.get("actor", "")) for r in bad)
    by_class = Counter((actor_family(r.get("actor", "")), detail_prefix(r.get("detail", "")))
                       for r in bad)
    return {
        "rows": len(picked),
        "bad": len(bad),
        "by_family": by_family,
        "by_class": by_class,
        "minutes": max((end - start).total_seconds() / 60.0, 1e-9),
    }


def journal_growth_mb_per_h(rows: list[dict], minutes: float) -> float:
    """按窗口内行字的实际字节/分钟折算成 MB/h（比文件体积差更抗并发写）。"""
    if not rows or minutes <= 0:
        return 0.0
    nbytes = sum(len(json.dumps(r, ensure_ascii=False).encode("utf-8")) + 1 for r in rows)
    return nbytes / minutes * 60.0 / (1024 * 1024)


def report(minutes: float, split_at: str | None = None, path: Path = JOURNAL) -> list[str]:
    rows = read_rows(path)
    now = datetime.now().replace(microsecond=0)
    start = now - timedelta(minutes=minutes)
    lines = [f"journal 窗口：{start.isoformat()} → {now.isoformat()}（{minutes:.0f} 分钟）"]

    sections: list[tuple[str, datetime, datetime]] = [("全窗", start, now)]
    if split_at:
        cut = datetime.combine(now.date(), datetime.strptime(split_at, "%H:%M").time())
        if start < cut < now:
            sections = [("切入前", start, cut), ("切入后", cut, now)]

    verdicts: list[str] = []
    for name, s, e in sections:
        st = window_stats(rows, s, e)
        mins = (e - s).total_seconds() / 60.0
        bad_15 = st["bad"] / mins * 15.0
        growth = journal_growth_mb_per_h(
            [r for r in rows if (parse_ts(r.get("ts", "")) or datetime.min) >= s
             and (parse_ts(r.get("ts", "")) or datetime.min) < e], mins)
        lines.append(
            f"- {name} {mins:.0f} 分钟：总行 {st['rows']}｜warn/error {st['bad']} 条"
            f"（折 15 分钟 {bad_15:.1f}，预算 ≤{WARN_BUDGET_15MIN}）"
            f"｜增长 {growth:.3f} MB/h（预算 ≤{GROWTH_BUDGET_MB_H}）"
        )
        if st["by_family"]:
            lines.append("  按写源：" + "、".join(f"{k}={v}" for k, v in st["by_family"].most_common(6)))
        if st["by_class"]:
            lines.append("  噪声 TOP3：" + "；".join(
                f"{fam}／{cls}（{n}）" for (fam, cls), n in st["by_class"].most_common(3)))
        if name == "全窗":
            verdicts.append(bad_15 <= WARN_BUDGET_15MIN and growth <= GROWTH_BUDGET_MB_H)

    if verdicts:
        ok = "PASS" if verdicts[0] else "FAIL"
        lines.append(f"判定：{ok}（warn 15 分钟 ≤{WARN_BUDGET_15MIN} 且增长 ≤{GROWTH_BUDGET_MB_H} MB/h）")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal warn 噪声速率（q-498 验收口径）")
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--split-at", default=None, help="HH:MM，按该时刻切前后两栏对比")
    ap.add_argument("--path", default=str(JOURNAL))
    args = ap.parse_args(argv)
    out = report(args.minutes, args.split_at, Path(args.path))
    print("\n".join(out))
    return 0 if "PASS" in out[-1] else 1


if __name__ == "__main__":
    raise SystemExit(main())
