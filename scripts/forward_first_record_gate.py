#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""首条真前瞻一键验收门（准备件，q-520）：22:30 落盘后跑一条命令，PASS/FAIL 逐项打印。

与 ``forward_first_record_audit.py``（q-500）的分工：那边是"体检报告"，predicted_cost 缺席
只算 WARN；这边是"闸门"，同一条记录必须 **带上成本篮子 + 哈希可重算** 才算过。
12-04 现存两行都是夹具（backfill=1 / guards_skipped=True）且 predicted_cost 缺失，
所以本门的预演结果必须是 rc=1 并报出 predicted_cost 缺失——门抓不到坏样本就不是门。

只读：不写台账、不改写入逻辑、不回填。复用 audit 的三件检查（backfill/字段/归档对账），
只追加两条更硬的判定：

* 成本篮子：``predicted_cost.basket.codes`` 必存在、1..30 只、与 consensus 前 N 名逐位一致；
* 哈希：``content_hash`` 用 ``pipeline.forward_ledger`` 同一套正文重算，必须相等。

退出码：0 全过；1 有 FAIL（含"该日无记录"）；2 跑不起来（台账不存在/读不懂/参数非法）。
``--expect-fail``：预演用，所有记录都 FAIL 才返回 0（证明门确实能抓住坏样本）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import forward_first_record_audit as audit  # noqa: E402

try:  # 哈希必须与写入端同一实现，不能自己另写一份
    from pipeline.forward_ledger import _content_hash, _hash_body
except Exception as exc:  # pragma: no cover - 只在环境坏时触发
    _content_hash = _hash_body = None
    _HASH_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _HASH_IMPORT_ERROR = ""

DEFAULT_SELECTIONS = audit.DEFAULT_SELECTIONS if hasattr(audit, "DEFAULT_SELECTIONS") else ROOT / "data" / "reports" / "selections"
BASKET_MAX = getattr(audit, "COST_BASKET_MAX", 30)


def _codes(items: Any) -> List[str]:
    out = []
    for it in items or []:
        if isinstance(it, dict) and isinstance(it.get("code"), str):
            out.append(it["code"])
    return out


def check_basket_strict(record: Dict[str, Any]) -> Tuple[bool, str]:
    """首条必须带成本篮子：1..30 只、与 consensus 前 N 名逐位一致。"""
    cost = record.get("predicted_cost")
    if not isinstance(cost, dict):
        return False, "predicted_cost 缺失（首条记录必须带成本篮子，不能当 WARN 放行）"
    basket = cost.get("basket")
    if not isinstance(basket, dict):
        return False, "predicted_cost.basket 缺失或不是对象"
    codes = basket.get("codes")
    if not isinstance(codes, list) or not codes:
        return False, "predicted_cost.basket.codes 为空或不是数组"
    if not all(isinstance(c, str) and c for c in codes):
        return False, "predicted_cost.basket.codes 含非法元素"
    if len(codes) > BASKET_MAX:
        return False, f"成本篮子 {len(codes)} 只，超过上限 {BASKET_MAX}"
    consensus = _codes((record.get("predictions") or {}).get("consensus"))
    if not consensus:
        return False, "predictions.consensus 为空，无法核对篮子来源"
    n = len(codes)
    if codes != consensus[:n]:
        bad = next((i for i, (a, b) in enumerate(zip(codes, consensus)) if a != b), None)
        where = f"第 {bad + 1} 位" if bad is not None else f"长度 {n}"
        return False, f"篮子与 consensus 前 {n} 名不一致（{where}）"
    count = (record.get("predictions") or {}).get("consensus_count")
    if isinstance(count, int) and count < n:
        return False, f"篮子 {n} 只超过 consensus_count={count}"
    return True, f"篮子 {n} 只，与 consensus 前 {n} 名逐位一致"


def check_hash(record: Dict[str, Any]) -> Tuple[bool, str]:
    """用写入端同一套正文重算哈希；缺字段/不等都判红。"""
    stored = record.get("content_hash")
    if not isinstance(stored, str) or not stored:
        return False, "content_hash 缺失"
    if _content_hash is None or _hash_body is None:
        return False, f"无法重算哈希（导入失败：{_HASH_IMPORT_ERROR}）"
    actual = _content_hash(_hash_body(record))
    if stored != actual:
        return False, f"哈希不一致：写入={stored[:12]}… 重算={actual[:12]}…"
    return True, f"哈希一致（{actual[:12]}…）"


def gate_record(record: Dict[str, Any], selections_dir: Path,
                expected_date: Optional[str] = None) -> Dict[str, Any]:
    """一条记录全部闸门项；pure read。"""
    items: List[Dict[str, Any]] = []
    base = audit.audit_record(record, selections_dir)
    for f in base.get("findings", []):
        if f.get("field") == "predicted_cost.basket":
            continue  # 体检口径只算 WARN，本门用下面更硬的判定，避免同名两项一真一假
        items.append({"item": f.get("field"), "ok": False, "detail": f.get("detail")})
    date = record.get("trade_date")
    if expected_date:
        ok = date == expected_date
        items.append({"item": "trade_date", "ok": ok,
                      "detail": f"记录 {date} vs 期望 {expected_date}"})
    ok, detail = check_basket_strict(record)
    items.append({"item": "predicted_cost.basket", "ok": ok, "detail": detail})
    ok, detail = check_hash(record)
    items.append({"item": "content_hash", "ok": ok, "detail": detail})
    failed = [i for i in items if not i["ok"]]
    return {
        "trade_date": date,
        "source_archive": record.get("source_archive"),
        "items": items,
        "verdict": "PASS" if not failed else "FAIL",
        "failed": len(failed),
    }


def gate_records(records: Sequence[Dict[str, Any]], selections_dir: Path,
                 expected_date: Optional[str] = None) -> List[Dict[str, Any]]:
    return [gate_record(r, selections_dir, expected_date) for r in records]


def render(results: List[Dict[str, Any]], day: Optional[str]) -> str:
    out = [f"FORWARD GATE {day or '(全部记录)'}：{len(results)} 条"]
    for i, res in enumerate(results, 1):
        out.append(f"[{i}] {res['source_archive']} ({res['trade_date']})")
        for it in res["items"]:
            mark = "PASS" if it["ok"] else "FAIL"
            out.append(f"  {mark} {it['item']}：{it['detail']}")
    verdict = "PASS" if results and all(r["verdict"] == "PASS" for r in results) else "FAIL"
    out.append(f"VERDICT {verdict}｜通过 {sum(r['verdict'] == 'PASS' for r in results)}/{len(results)}")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="首条真前瞻一键验收门（只读）")
    ap.add_argument("--ledger", default=None, help="台账文件或目录；缺省走 pipeline 口径")
    ap.add_argument("--selections-dir", default=None, help="归档目录；缺省 data/reports/selections")
    ap.add_argument("--date", default=None, help="只验该交易日的记录")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--expect-fail", action="store_true",
                    help="预演：所有记录都 FAIL 才返回 0（证明门能抓住坏样本）")
    args = ap.parse_args(argv)

    ledger = Path(args.ledger) if args.ledger else audit.ledger_default()
    selections = Path(args.selections_dir) if args.selections_dir else DEFAULT_SELECTIONS
    if not ledger.exists():
        print(f"CANNOT_RUN 台账不存在：{ledger}")
        return 2
    try:
        records = audit.load_records(ledger)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"CANNOT_RUN 台账读不懂：{type(exc).__name__}: {exc}")
        return 2
    if args.date:
        records = [r for r in records if str(r.get("trade_date")) == args.date]
    if not records:
        print(f"FAIL 无记录：台账里没有{' ' + args.date if args.date else '任何'}记录，验收门无法开张")
        return 1

    results = gate_records(records, selections, args.date)
    print(json.dumps(results, ensure_ascii=False, indent=1) if args.json else render(results, args.date))
    all_failed = all(r["verdict"] == "FAIL" for r in results)
    if args.expect_fail:
        print(f"REHEARSAL {'OK：坏样本全部被抓' if all_failed else 'BROKEN：门放过了坏样本'}")
        return 0 if all_failed else 1
    return 0 if all(r["verdict"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
