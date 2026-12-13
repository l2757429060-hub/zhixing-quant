#!/usr/bin/env python
"""research/forward_exec_preflight.py — 首条前瞻快照的次日开盘可执行性预检（q-248）。

读 12-07 22:30 落盘的 forward 快照（只读），用 q-197 的判定（停牌 / 一字涨停 /
开盘涨停，板块幅度容差 0.2pp）逐只回答「次日开盘到底买不买得到」，并给出两种替代
规则的影响：顺延到当日收盘、换第 31 名。

为什么不能提前给结论：12-07 22:30 只有名单，没有 12-08 的开盘价。所以本工具在
「快照缺失」与「次日行情未落盘」时分别以 rc=2 / rc=3 退出，且不写任何编造数字。

用法::

    .venv\\Scripts\\python.exe research/forward_exec_preflight.py --trade-date 2026-12-07
    .venv\\Scripts\\python.exe research/forward_exec_preflight.py --trade-date 2026-12-07 \\
        --exec-date 2026-12-08 --out reports/forward_exec_preflight_2026.md

边界：只读台账与行情 CSV；不改台账、不改选股归档；报告 `promotion_allowed=false`。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date as date_cls
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import (  # noqa: E402
    COST_BASKET_MAX, COST_BASKET_RULE, _load_ledger, ledger_path,
)
from research.exec_sellability import limit_pct                 # noqa: E402
from utils.trading_calendar import is_trading_day, shanghai_now  # noqa: E402

DEFAULT_MD = ROOT / "reports" / "forward_exec_preflight_2026.md"


def next_trading_day(day: str) -> str:
    d = date_cls.fromisoformat(day)
    for _ in range(15):
        d += timedelta(days=1)
        try:
            if is_trading_day(d):
                return d.isoformat()
        except Exception:
            if d.weekday() < 5:
                return d.isoformat()
            continue
    return d.isoformat()


def load_snapshot(trade_date: str, ledger_file: Path | None = None) -> tuple[dict | None, str]:
    path = Path(ledger_file) if ledger_file else ledger_path()
    if not path.is_file():
        return None, f"台账不存在: {path}"
    try:
        data = _load_ledger(path)
    except Exception as exc:
        return None, f"台账读取失败: {type(exc).__name__}: {exc}"
    for record in data.get("records") or []:
        if str(record.get("trade_date")) == trade_date:
            return record, ""
    return None, f"台账里没有 trade_date={trade_date} 的快照（当前 {len(data.get('records') or [])} 条）"


def picks_of(record: dict, limit: int | None = COST_BASKET_MAX) -> list[dict]:
    """consensus 按 rank 排序；``limit`` 取前 N——与 ``COST_BASKET_RULE``（前 30）同口径。

    台账存的是归档全部共识票（12-04 生产归档 132 票），而组合只买前 30 只等权。
    不截断就会把 132 只按 1/132 判可执行性，既不是实际组合，也让「30/30」永远对不上。
    """
    rows = list((record.get("predictions") or {}).get("consensus") or [])
    rows = sorted(rows, key=lambda r: int(r.get("rank") or 0))
    return rows[:limit] if limit is not None else rows


def read_price(data_dir: Path, code: str, exec_date: str) -> dict | None:
    """读单票 CSV 的 exec_date 行与前一交易日收盘；缺文件/缺行/字段坏返回 None。"""
    csv_path = data_dir / str(code).zfill(6)[:2] / f"{str(code).zfill(6)}.csv"
    if not csv_path.is_file():
        return None
    rows = []
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if not row.get("date"):
                    continue
                rows.append(row)
    except OSError:
        return None
    rows.sort(key=lambda r: r["date"])
    idx = next((i for i, r in enumerate(rows) if r["date"] == exec_date), None)
    if idx is None or idx == 0:
        return None
    try:
        row = rows[idx]
        values = {k: float(row[k]) for k in ("open", "high", "low", "close", "volume")}
        preclose = float(rows[idx - 1]["close"])
    except (KeyError, TypeError, ValueError):
        return None
    values["preclose"] = preclose
    return values


def judge_picks(picks: list[dict], data_dir: Path, exec_date: str) -> list[dict]:
    """逐票判定；q-197 的 buy_flags / buy_category 是唯一判定口径。"""
    import numpy as np
    from research.exec_both_sides import buy_category, buy_flags

    rows = []
    for pick in picks:
        code = str(pick.get("code") or "").zfill(6)
        px = read_price(data_dir, code, exec_date)
        if px is None:
            rows.append({
                "rank": pick.get("rank"), "code": code, "name": pick.get("name", ""),
                "category": "缺价", "has_data": False, "gap": None,
                "limit": limit_pct(code),
            })
            continue
        mats = {key: np.array([[px[key]]], dtype=float)
                for key in ("open", "high", "low", "close", "volume")}
        flags = buy_flags(mats, 0, 0, code, px["preclose"])
        gap = (px["close"] / px["open"] - 1.0) if px["open"] > 0 else None
        rows.append({
            "rank": pick.get("rank"), "code": code, "name": pick.get("name", ""),
            "category": buy_category(flags), "has_data": True,
            "gap": gap, "limit": limit_pct(code),
            "open": px["open"], "close": px["close"], "preclose": px["preclose"],
        })
    return rows


def next_ranked(picks: list[dict], record: dict, data_dir: Path) -> list[dict]:
    """第 31 名起的候选：优先 source_archive 的 selection.json consensus 顺序。"""
    archive = str(record.get("source_archive") or "")
    if archive:
        sel = data_dir / "reports" / "selections" / archive / "selection.json"
        if sel.is_file():
            try:
                payload = json.loads(sel.read_text(encoding="utf-8"))
                rows = list(payload.get("consensus") or [])
                picked = {str(p.get("code")).zfill(6) for p in picks}
                return [r for r in rows if str(r.get("code")).zfill(6) not in picked]
            except (json.JSONDecodeError, OSError):
                pass
    return []


def evaluate(trade_date: str, exec_date: str | None = None, *,
             ledger_file: Path | None = None, data_dir: Path | None = None) -> dict:
    data_dir = Path(data_dir) if data_dir else ROOT / "data"
    record, why = load_snapshot(trade_date, ledger_file)
    if record is None:
        return {"ok": False, "rc": 2, "reason": "snapshot_missing",
                "detail": why, "trade_date": trade_date, "exec_date": exec_date or ""}
    picks_all = picks_of(record, limit=None)
    picks = picks_all[:COST_BASKET_MAX]
    exec_date = exec_date or next_trading_day(trade_date)
    rows = judge_picks(picks, data_dir, exec_date)
    if not picks:
        return {"ok": False, "rc": 3, "reason": "empty_picks",
                "detail": "快照存在但 consensus 为空，不能判可执行性",
                "trade_date": trade_date, "exec_date": exec_date}
    missing = [r for r in rows if not r["has_data"]]
    if missing:
        return {"ok": False, "rc": 3, "reason": "exec_data_unavailable",
                "detail": f"{len(missing)}/{len(rows)} 只缺 {exec_date} 开盘数据（行情未落盘）",
                "trade_date": trade_date, "exec_date": exec_date,
                "rows": rows, "record": _record_brief(record),
                "consensus_total": len(picks_all), "basket_rule": COST_BASKET_RULE}

    blocked = [r for r in rows if r["category"] != "可买"]
    n = len(rows)
    w = 1.0 / n
    defer_drag = sum((r["gap"] or 0.0) for r in blocked) / n if blocked else 0.0
    replacements = next_ranked(picks, record, data_dir)
    used = min(len(blocked), len(replacements))
    residual_cash = (len(blocked) - used) * w
    return {
        "ok": True, "rc": 0, "reason": "judged",
        "trade_date": trade_date, "exec_date": exec_date,
        "record": _record_brief(record),
        "rows": rows,
        "outcome": f"{n - len(blocked)}/{n} 可买",
        "blocked": len(blocked),
        "defer_drag_pp": round(defer_drag * 100, 4),
        "consensus_total": len(picks_all),
        "basket_rule": COST_BASKET_RULE,
        "switch": {
            "candidates": [str(r.get("code")).zfill(6) for r in replacements[:len(blocked)]],
            "used": used, "residual_cash_weight": round(residual_cash, 6),
            "weight_delta": 0.0 if used == len(blocked) else round(-residual_cash, 6),
        },
    }


def _record_brief(record: dict) -> dict:
    return {
        "trade_date": record.get("trade_date"),
        "predicted_at": record.get("predicted_at"),
        "backfill": record.get("backfill"),
        "source_archive": record.get("source_archive"),
        "predictions_status": record.get("predictions_status"),
    }


def render(result: dict) -> str:
    lines = ["# 首条前瞻快照的次日开盘可执行性预检", "",
             "> 只读台账与行情 CSV；`promotion_allowed=false`。", ""]
    if result["rc"] == 2:
        lines += [f"**前置未满足（rc=2）**：{result['detail']}", "",
                  f"- trade_date: {result['trade_date']}",
                  f"- 期望快照落盘时点：{result['trade_date']} 22:30",
                  "", "快照不存在时不生成任何 30/30 判定数字；到点后重跑本命令即可：",
                  "",
                  "```powershell",
                  f".venv\\Scripts\\python.exe research/forward_exec_preflight.py "
                  f"--trade-date {result['trade_date']}",
                  "```",
                  "",
                  "注意：22:30 快照落盘后若 12-08 行情尚未更新，会返回 rc=3（行情未就绪）；"
                  "必须等 12-08 开盘数据落盘后才谈得上 30/30。"]
        return "\n".join(lines) + "\n"
    b = result["record"]
    lines += [f"trade_date: {result['trade_date']}｜exec_date: {result['exec_date']}",
              f"predicted_at: {b.get('predicted_at')}｜backfill={b.get('backfill')}｜"
              f"source_archive: {b.get('source_archive')}", ""]
    if result.get("basket_rule"):
        lines += [f"篮子：consensus 共 {result.get('consensus_total')} 票，"
                  f"按 rank 取前 {len(result.get('rows') or [])} 只等权"
                  f"（`{result['basket_rule']}`）", ""]
    if result["rc"] == 3:
        lines += [f"**行情未就绪（rc=3）**：{result['detail']}", ""]
        return "\n".join(lines) + "\n"
    rows = result["rows"]
    lines += [f"**判定：{result['outcome']}**（被挡 {result['blocked']} 只，"
              f"顺序口径按 rank）", "",
              "| rank | code | name | 判定 | 开盘→收盘 | 涨停幅度 |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        gap = "—" if r["gap"] is None else f"{r['gap'] * 100:+.2f}%"
        lines.append(f"| {r['rank']} | {r['code']} | {r['name']} | {r['category']} | "
                     f"{gap} | {r['limit'] * 100:.0f}% |")
    lines += ["", "## 替代规则", "",
              f"- 顺延到当日收盘：组合等权拖累 {result['defer_drag_pp']:+.4f}pp"
              "（被挡票 open→close 的均值除以 N）",
              f"- 换第 {len(rows) + 1} 名起：可用候选 {len(result['switch']['candidates'])} 只，"
              f"实际替换 {result['switch']['used']} 只；"
              f"权重差 {result['switch']['weight_delta']:+.6f}，"
              f"残留现金权重 {result['switch']['residual_cash_weight']:.6f}"]
    if result["switch"]["candidates"]:
        lines.append("- 候选代码：" + "、".join(result["switch"]["candidates"]))
    lines += ["", "## 口径与限制", "",
              "- 判定复用 q-197（`research/exec_both_sides.buy_flags`）：缺价/无量按停牌，"
              "开盘涨幅达板块幅度−0.2pp 记涨停开盘，最低价也在涨停位记一字。",
              "- ST 无标记，一律按主板 10% 处理（已知下偏，沿用 q-197）。",
              "- 等权 1/N 是权重口径；N 只取 consensus 前 30（与 `COST_BASKET_RULE` 同一篮子），"
              "不建冲击成本、盘口深度；样本外单日预检，不作收益表述。",
              "- `promotion_allowed=false`。"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="首条前瞻快照的次日开盘可执行性预检（只读）")
    ap.add_argument("--trade-date", default=shanghai_now().date().isoformat())
    ap.add_argument("--exec-date", default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=str(DEFAULT_MD))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        trade_date = date_cls.fromisoformat(args.trade_date).isoformat()
        exec_date = date_cls.fromisoformat(args.exec_date).isoformat() if args.exec_date else None
    except ValueError as exc:
        print(f"日期非法: {exc}", file=sys.stderr)
        return 2

    result = evaluate(trade_date, exec_date,
                      ledger_file=Path(args.ledger) if args.ledger else None,
                      data_dir=Path(args.data_dir) if args.data_dir else None)
    text = render(result)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"报告已落盘: {out}（rc={result['rc']}）")
    return result["rc"]


if __name__ == "__main__":
    sys.exit(main())
