#!/usr/bin/env python
"""scripts/forward_basket_audit.py — 台账两套篮子的逐行对账（q-297 建议 B → q-338）。

背景：快照里并排落盘两个名单——
``predictions.consensus``（打分篮子，全量）与 ``predicted_cost.basket.codes``
（成本篮子，只取 consensus 排名前 30）。成本模型漏算哪些票，事后只能靠这两套名单
逐位对上才知道；口径写在 ``pipeline.forward_ledger.predicted_cost_block``：
``basket.size == min(30, consensus_count)``、``basket.codes == consensus[:size]``。

本脚本只读 ``daily_snapshots.json``，不写台账、不碰 ``pipeline/``：

* **新行**（有 ``predicted_cost.basket.codes``）：逐位验 ``size`` / ``consensus_count``
  与前缀一致性；不一致就报**首个差异位置**（第几位、篮子是什么、应为多少），rc=1。
* **旧行**（没有 ``predicted_cost`` 或没有 ``codes``）：计作 ``no_codes``，不判错——
  12-04 那两条落地时成本篮子还没带 ``codes``，拿今天的口径去判它们是倒推历史。

三态：PASS rc=0｜有差异 rc=1｜台账缺失 rc=2。

用法::

    .venv\\Scripts\\python.exe scripts/forward_basket_audit.py --report
    .venv\\Scripts\\python.exe scripts/forward_basket_audit.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import COST_BASKET_MAX, ledger_path  # noqa: E402 — 口径唯一来源

DEFAULT_REPORT = ROOT / "reports" / "forward_basket_audit_2026.md"


def _code(item) -> str:
    """consensus 元素可能是 dict（带 code）或裸 code 串。"""
    if isinstance(item, dict):
        return str(item.get("code") or "")
    return str(item)


def basket_of(record: dict) -> tuple[dict | None, str]:
    """取成本篮子；旧行/坏行返回 (None, 原因)，原因进 no_codes 明细。"""
    cost = record.get("predicted_cost")
    if not isinstance(cost, dict):
        return None, "旧行：无 predicted_cost"
    basket = cost.get("basket")
    if not isinstance(basket, dict):
        return None, "predicted_cost 无 basket 块"
    codes = basket.get("codes")
    if not isinstance(codes, list) or not codes:
        return None, "basket.codes 缺失或为空"
    return basket, ""


def audit_record(record: dict) -> dict:
    """单行对账；status: ok / diff / no_codes。"""
    trade_date = str(record.get("trade_date") or "")
    basket, why = basket_of(record)
    if basket is None:
        return {"trade_date": trade_date, "status": "no_codes", "ok": True,
                "detail": why, "first_diff": None}

    preds = record.get("predictions") or {}
    consensus = preds.get("consensus") or []
    codes = [_code(x) for x in consensus]
    declared = preds.get("consensus_count")
    count = declared if isinstance(declared, int) and not isinstance(declared, bool) else len(codes)
    expected_size = min(COST_BASKET_MAX, count)
    size = basket.get("size")
    basket_count = basket.get("consensus_count")
    actual = [str(c) for c in basket.get("codes") or []]
    expected = codes[:expected_size]

    problems: list[str] = []
    first_diff: dict | None = None
    if len(codes) != count:
        problems.append(f"consensus 实际 {len(codes)} 条 != consensus_count {count}")
    if size != expected_size:
        problems.append(f"basket.size={size!r} != min({COST_BASKET_MAX}, consensus_count {count})={expected_size}")
    if basket_count != count:
        problems.append(f"basket.consensus_count={basket_count!r} != predictions.consensus_count={count}")
    if len(actual) != expected_size:
        problems.append(f"basket.codes {len(actual)} 只 != 期望 {expected_size} 只")
    for i, (got, want) in enumerate(zip(actual, expected), start=1):
        if got != want:
            first_diff = {"position": i, "basket": got, "expected": want}
            problems.append(f"第{i}位 code 篮子={got!r} != consensus 前缀={want!r}")
            break

    status = "diff" if problems else "ok"
    return {"trade_date": trade_date, "status": status, "ok": not problems,
            "detail": "；".join(problems) or f"{len(actual)} 只与 consensus 前缀逐位一致",
            "first_diff": first_diff}


def audit_ledger(records: list[dict]) -> dict:
    rows = [audit_record(r) for r in records]
    counts = {
        "total": len(rows),
        "ok": sum(1 for r in rows if r["status"] == "ok"),
        "diff": sum(1 for r in rows if r["status"] == "diff"),
        "no_codes": sum(1 for r in rows if r["status"] == "no_codes"),
    }
    return {"rows": rows, "counts": counts, "rc": 1 if counts["diff"] else 0}


def render_markdown(result: dict, ledger: str) -> str:
    c = result["counts"]
    verdict = "FAIL" if c["diff"] else "PASS"
    lines = [
        "# 台账两套篮子逐行对账（2026）",
        "",
        f"> 生成：{result['generated_at']}｜命令：`python scripts/forward_basket_audit.py --report`",
        f"> 台账：`{ledger}`｜共 {c['total']} 行",
        "",
        f"**结论：{verdict}｜一致 {c['ok']} / 差异 {c['diff']} / 旧行无 codes {c['no_codes']}**",
        "",
        "口径：`basket.size == min(30, consensus_count)`、`basket.codes == predictions.consensus[:size]`"
        "（`pipeline.forward_ledger.predicted_cost_block`）。旧行没有成本篮子 `codes`，计 no_codes、不判错。",
        "",
        "| trade_date | 状态 | 首个差异位 | 证据 |",
        "|---|---|---|---|",
    ]
    for row in result["rows"]:
        mark = {"ok": "PASS", "diff": "**FAIL**", "no_codes": "no_codes"}[row["status"]]
        pos = row["first_diff"]["position"] if row.get("first_diff") else "—"
        detail = str(row["detail"]).replace("|", "\\|")
        lines.append(f"| {row['trade_date']} | {mark} | {pos} | {detail} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="台账 cost basket 与 consensus 前缀逐行对账（只读）")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--ledger", default=None, help="自定义台账路径（默认 <data-dir>/reports/forward_ledger/daily_snapshots.json）")
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None,
                    help=f"写报告 markdown（默认 {DEFAULT_REPORT}）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    ledger = Path(args.ledger) if args.ledger else ledger_path(data_dir)
    if not ledger.exists():
        print(f"台账不存在: {ledger}")
        return 2
    try:
        payload = json.loads(ledger.read_text(encoding="utf-8"))
    except ValueError as exc:
        print(f"台账读不出: {type(exc).__name__}: {exc}")
        return 2
    records = payload.get("records") or []
    result = audit_ledger(records)
    result["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")

    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(result, str(ledger)), encoding="utf-8")
        result["report"] = str(path)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        c = result["counts"]
        print(f"{'FAIL' if c['diff'] else 'PASS'} 台账 {c['total']} 行：一致 {c['ok']} / 差异 {c['diff']} / no_codes {c['no_codes']}")
        for row in result["rows"]:
            print(f"  {row['trade_date']} {row['status']}: {row['detail']}")
        if result.get("report"):
            print(f"报告: {result['report']}")
    return result["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
