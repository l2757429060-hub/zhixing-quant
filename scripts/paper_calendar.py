"""paper 台账结算日历（q-252）：把「哪天该出数」从文字搬成一张按日聚合的表。

为什么要有这张表：paper 台账的 5/20 日兑现是**时间驱动**的（入场后第 5/20 根 bar），
日历不在代码里，只散在 `GOAL.md` 和 `reports/paper_settle_dryrun_2026.md` 的文字里。
结果是：GOAL 曾把首个 5 日节点记成 12-11（实际 12-14），到期那天看到 `pending` 会
被当成 bug 去动 `settle`。本脚本只做一件事：从台账里算出每票的入场日与两个节点，
按日聚合成「票数 / 名义金额 / 待结算项」，并与预演报告的两个节点对账。

口径（与 paper_settle_dryrun §四.3 完全一致，便于对账）：
- 入场 = 信号日的**下一个工作日**（`entry_rule=next_trading_day_close`）；
- 第 N 根 bar = 入场后第 N 个**工作日**（节假日未校验；`--apply-holidays` 可扣元旦试试差异）；
- 名义金额按总仓位 1.0 等权摊到每票（台账本身不含金额）；
- **只读**：不改 pending/settled，不写台账，不触碰行情。

用法：
    python scripts/paper_calendar.py                # 生成并打印对账结果
    python scripts/paper_calendar.py --apply-holidays
    python scripts/paper_calendar.py --check        # 只对账，rc=1 即节点不符
退出码：0 正常 / 1 与预演节点不符 / 2 台账缺失或无记录
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEDGER = PROJECT_ROOT / "reports" / "paper_ledger_2026.json"
OUT_MD = PROJECT_ROOT / "reports" / "paper_calendar_2026.md"

HORIZONS = (5, 20)
# paper_settle_dryrun_2026.md §四.3 的两个节点（工作日推断口径）
DRYRUN_NODES = {"5": date(2026, 12, 14), "20": date(2027, 1, 4)}
HOLIDAYS = {date(2027, 1, 1)}  # 元旦休市；默认不扣，--apply-holidays 才扣


def is_trading_day(d: date, apply_holidays: bool = False) -> bool:
    if d.weekday() >= 5:
        return False
    return not (apply_holidays and d in HOLIDAYS)


def next_trading_day(d: date, apply_holidays: bool = False) -> date:
    """严格晚于 d 的下一个交易日（入场日 = 信号日之后）。"""
    d += timedelta(days=1)
    while not is_trading_day(d, apply_holidays):
        d += timedelta(days=1)
    return d


def nth_trading_day(start: date, n: int, apply_holidays: bool = False) -> date | None:
    """start 之后第 n 个交易日（不含 start 本身）；n<=0 返回 start。"""
    if n <= 0:
        return start
    d, got = start, 0
    step = timedelta(days=1)
    while got < n:
        d += step
        if is_trading_day(d, apply_holidays):
            got += 1
    # 上面最后一次把 d 推到第 n 个交易日时才 got==n，这里 d 就是答案
    return d


def build_calendar(ledger: dict[str, Any], apply_holidays: bool = False) -> tuple[list[dict], dict[date, list[dict]]]:
    rows: list[dict] = []
    by_day: dict[date, list[dict]] = {}
    for rec in ledger.get("records") or []:
        raw = rec.get("signal_date")
        if not raw:
            continue
        signal = date.fromisoformat(str(raw)[:10])
        picks = rec.get("picks") or []
        entry = next_trading_day(signal, apply_holidays)
        weight = 1.0 / len(picks) if picks else 0.0
        for h in HORIZONS:
            node = nth_trading_day(entry, h, apply_holidays)
            settle = (rec.get("settlements") or {}).get(str(h)) or {}
            row = {
                "kind": rec.get("kind", "?"),
                "signal_date": signal.isoformat(),
                "entry": entry.isoformat(),
                "horizon": h,
                "node": node.isoformat() if node else None,
                "n_picks": len(picks),
                "weight": weight,
                "status": settle.get("status", "missing"),
                "reason": settle.get("reason", ""),
            }
            rows.append(row)
            if node:
                by_day.setdefault(node, []).append(row)
    return rows, by_day


def reconcile(rows: Sequence[dict]) -> list[tuple[str, str, str, bool]]:
    """与预演报告的两个节点逐条对账：返回 (horizon, 实际, 预演, 是否一致)。"""
    out = []
    first = rows[0] if rows else None
    for h in HORIZONS:
        want = DRYRUN_NODES[str(h)]
        got = next((r["node"] for r in rows if first and r["signal_date"] == first["signal_date"]
                    and r["horizon"] == h), None)
        out.append((str(h), str(got), want.isoformat(), got == want.isoformat()))
    return out


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render(ledger: dict[str, Any], rows: list[dict], by_day: dict[date, list[dict]],
           checks: Iterable[tuple[str, str, str, bool]], apply_holidays: bool) -> str:
    lines = [
        "# paper 台账结算日历（2026）",
        "",
        f"> 生成：scripts/paper_calendar.py｜台账 {len(ledger.get('records') or [])} 条记录｜"
        f"口径：入场=信号日后第一个工作日，第 N 根 bar=入场后第 N 个工作日"
        f"{'，已扣元旦' if apply_holidays else '，节假日未校验'}｜只读，不改 pending/settled",
        "",
        "## 一、逐条节点",
        "",
        "| 记录 | 信号日 | 入场日 | 持有期 | 兑现日 | 票数 | 名义金额 | 台账状态 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['kind']} | {r['signal_date']} | {r['entry']} | {r['horizon']} 日 | {r['node']} | "
            f"{r['n_picks']} | {_pct(r['weight'] * r['n_picks'])} | {r['status']} | {r['reason'] or '—'} |")

    lines += ["", "## 二、按日聚合（同名日合并）", "",
              "| 兑现日 | 到期条数 | 票数 | 名义金额 | 待结算项 | 明细 |", "|---|---|---|---|---|---|"]
    for d in sorted(by_day):
        items = by_day[d]
        n_picks = sum(i["n_picks"] for i in items)
        weight = sum(i["weight"] * i["n_picks"] for i in items)
        pending = sum(1 for i in items if i["status"] != "settled")
        detail = "；".join(f"{i['kind']}·{i['horizon']}日·{i['status']}" for i in items)
        lines.append(f"| {d.isoformat()} | {len(items)} | {n_picks} | {_pct(weight)} | {pending} | {detail} |")

    lines += ["", "## 三、与 paper_settle_dryrun_2026 §四.3 对账", "",
              "| 持有期 | 本日历 | 预演报告 | 结论 |", "|---|---|---|---|"]
    ok_all = True
    for h, got, want, ok in checks:
        ok_all = ok_all and ok
        lines.append(f"| {h} 日 | {got} | {want} | {'PASS' if ok else 'FAIL'} |")
    lines += [
        "",
        f"**结论：{'PASS' if ok_all else 'FAIL'}**——"
        + ("节点与预演报告一致。" if ok_all else "节点不一致，先查入场日与口径，别去动 settle。"),
        "",
        "## 四、口径与边界",
        "",
        "- **工作日推断，节假日未校验**：`2027-01-01` 元旦休市，真实第 20 根 bar 会顺延到 `2027-01-05`；"
        "本表默认沿用预演报告的工作日口径以便对账，`--apply-holidays` 可看差异。",
        "- 5 日节点的真实兑现以**行情**为准（`pipeline.paper_ledger.settle` 用数据里的交易日）；"
        "本表只是「哪天该去看」的排班，不是结算结果。",
        "- 名义金额按总仓位 1.0 等权摊到每票，台账不含资金规模；要看金额请先给仓位假设。",
        "- 只读：不改台账、不改 `GOAL.md`、不写任何 status；到期那天仍按 `scripts/paper_ledger.py --settle-only` 跑。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="paper 台账结算日历（q-252，只读）")
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--out", default=str(OUT_MD))
    ap.add_argument("--apply-holidays", action="store_true", help="扣掉 HOLIDAYS 里的休市日再数 bar")
    ap.add_argument("--check", action="store_true", help="只对账不写 md")
    args = ap.parse_args(argv)

    p = Path(args.ledger)
    if not p.exists():
        print(f"台账不存在：{p}")
        return 2
    ledger = json.loads(p.read_text(encoding="utf-8"))
    if not ledger.get("records"):
        print("台账没有记录，无法生成日历")
        return 2

    rows, by_day = build_calendar(ledger, args.apply_holidays)
    checks = reconcile(rows)
    ok_all = all(c[3] for c in checks)

    for h, got, want, ok in checks:
        print(f"{h} 日节点：本日历 {got}｜预演 {want}｜{'PASS' if ok else 'FAIL'}")

    if not args.check:
        out = Path(args.out)
        out.write_text(render(ledger, rows, by_day, checks, args.apply_holidays), encoding="utf-8")
        print(f"写入 {out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
