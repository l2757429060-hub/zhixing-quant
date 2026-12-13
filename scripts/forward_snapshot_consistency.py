#!/usr/bin/env python3
"""scripts/forward_snapshot_consistency.py — 快照持仓/排名 vs selection.json 对账（q-606）

问题：台账快照里的持仓名单（``predictions.consensus`` / ``predicted_cost.basket`` /
``cadence_obs.monthly``）是从归档 ``selection.json`` 抄来的。抄错、抄少、抄串了
（拿夹具归档当生产归档）都不会让内容哈希失效——哈希只保证「写进去之后没被人改」，
保证不了「写进去的东西和原件一致」。所以必须**在归档原件 vs 台账记录之间比**。

本脚本只做一件事：吃 (快照记录, selection.json)，逐对比出

1. **日期**：快照 ``trade_date`` vs 归档 ``evaluation_metadata.signal_date``
   （缺省退回归档目录名里的日期），不一致即 FAIL；
2. **名单规模**：快照持仓条数 vs 期望 top_n（默认 30），少/多都 FAIL；
3. **缺票**：快照持仓里有、归档 consensus 里没有的代码（``HOLDINGS_NOT_IN_SELECTION``），
   以及归档前 top_n 里有、快照没持有的代码（``SELECTION_TOP_NOT_HELD``）；
4. **名次漂移**：同一代码在快照里的 rank 与在归档 consensus 里的位置不一致（``RANK_DRIFT``）；
5. 附带把快照 ``predictions_status`` 非 ok 记 FAIL（没归档就没有可对账的名单）。

口径与出处：

- *持仓名单来源*：优先 ``predicted_cost.basket.codes``（q-308 成本篮子，顺序即当日 consensus
  名次），其次 ``predictions.consensus`` 前 top_n（与 ``pipeline.forward_ledger._cadence_basket``
  同一口径，直接调用，不另写一份）；``cadence_obs`` 只在两者都缺时兜底并记 WARN——
  它是**冻结到上一个月初的调仓组合**，月中本来就该与当日 top30 不同，拿来判 FAIL 是假警报。
  老记录（12-04 那两条）只有第二种，如实标注来源；
- *归档侧名次*：``consensus`` 列表顺序即名次（归档本身不写 rank 字段，已核 12-04 生产归档）；
- 名次比较**允许差 0**（不做容差）：并列分打平的顺序差异会被如实报出来，因为纸面结算
  按这份名单等权买入，名次错就意味着「买的不是当时排名前 30 的那 30 只」。

只读：不写台账、不写归档、不落状态文件。dry-run 用的合成快照只在内存里生成
（``snapshot_from_selection``），不会写进 ``daily_snapshots.json``。

退出码：

    0  PASS：日期一致、持仓 = 归档前 top_n、无缺票、无名次漂移
    1  FAIL：任一 FAIL 类 finding（见 ``FAIL_KINDS``；WARN 类不算）
    2  CANNOT_RUN：台账/归档读不到、该日无记录、归档无 consensus

用法::

    .venv\\Scripts\\python.exe scripts\\forward_snapshot_consistency.py --date 2026-12-04
    .venv\\Scripts\\python.exe scripts\\forward_snapshot_consistency.py --date 2026-12-04 \\
        --selection data/reports/selections/2026-12-04_204049_064526/selection.json --json
    # dry-run 自证：用真实归档现造一份快照（只在内存里），证明 30/30 的 PASS 路径走得通
    .venv\\Scripts\\python.exe scripts\\forward_snapshot_consistency.py --date 2026-12-04 \\
        --selection data/reports/selections/2026-12-04_204049_064526/selection.json \\
        --fixture-from-selection
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import (  # noqa: E402 — 名单口径唯一来源
    CADENCE_TOP_N,
    _cadence_basket,
    ledger_path,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_TOP_N = CADENCE_TOP_N  # 30

#: 判 FAIL 的 finding 类型；其余（如 ARCHIVE_INCONSISTENT / FIXTURE_ARCHIVE）只算 WARN。
FAIL_KINDS = frozenset({
    "DATE_MISMATCH",
    "ARCHIVE_MISSING",
    "NO_CONSENSUS",
    "EMPTY_HOLDINGS",
    "COUNT_SHORT",
    "COUNT_LONG",
    "DUPLICATE_CODE",
    "HOLDINGS_NOT_IN_SELECTION",
    "SELECTION_TOP_NOT_HELD",
    "RANK_DRIFT",
    "STATUS_NOT_OK",
})

WARN_KINDS = frozenset({"ARCHIVE_INCONSISTENT", "FIXTURE_ARCHIVE", "CADENCE_FROZEN_BASKET"})


# ── 归档侧 ───────────────────────────────────────────────────────────────────
def selection_signal_date(payload: dict[str, Any], dir_name: str | None = None) -> str | None:
    """归档交易日：evaluation_metadata.signal_date 优先，退回目录名前 10 位。"""
    meta = payload.get("evaluation_metadata") if isinstance(payload, dict) else None
    raw = meta.get("signal_date") if isinstance(meta, dict) else None
    if isinstance(raw, str) and len(raw) == 10 and raw[:4].isdigit():
        return raw
    if dir_name:
        head = dir_name[:10]
        if len(head) == 10 and head[:4].isdigit() and head[4] == "-":
            return head
    return None


def selection_rank(payload: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    """归档 consensus → (按名次的代码序列, code→名次)；重复代码只留第一次出现。"""
    codes: list[str] = []
    rank: dict[str, int] = {}
    for item in payload.get("consensus") or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code", "")).strip()
        if not code or code in rank:
            continue
        codes.append(code)
        rank[code] = len(codes)
    return codes, rank


# ── 快照侧 ───────────────────────────────────────────────────────────────────
def snapshot_holdings(record: dict[str, Any], top_n: int = DEFAULT_TOP_N) -> dict[str, Any]:
    """快照记录 → 当日持仓名单（rank + code）与来源标签。

    优先级（**当日 top30 口径优先**，冻结组合最后）：

    1. ``predicted_cost.basket.codes``（q-308 成本篮子，顺序即 consensus 名次，与归档同日可比）；
    2. ``predictions.consensus`` 前 top_n（调用 ``pipeline.forward_ledger._cadence_basket``，不另写一份）；
    3. ``cadence_obs.cadences.monthly/quarterly.basket``——这是**冻结到上一个月初的调仓组合**，
       月中本来就该和当日 top30 不同，只能当兜底，取用时记 WARN。

    老记录（12-04 那两条）只有第 2 种，如实标注来源。
    """
    cost = record.get("predicted_cost")
    if isinstance(cost, dict):
        basket = cost.get("basket")
        codes = basket.get("codes") if isinstance(basket, dict) else None
        if codes:
            rows = [{"rank": i, "code": str(c).strip()} for i, c in enumerate(codes, start=1)
                    if str(c).strip()]
            return {"rows": rows[:top_n], "source": "predicted_cost.basket"}

    predictions = record.get("predictions") if isinstance(record.get("predictions"), dict) else {}
    consensus = predictions.get("consensus")
    if isinstance(consensus, list) and consensus:
        rows = [{"rank": int(r["rank"]), "code": r["code"]} for r in
                _cadence_basket(consensus, top_n)]
        # _cadence_basket 直接给 rank=位置；显式 rank 字段若存在则用它（老 12-04 记录有 rank）
        explicit = {str(item.get("code", "")).strip(): item.get("rank")
                    for item in consensus if isinstance(item, dict)}
        for row in rows:
            rank = explicit.get(row["code"])
            if isinstance(rank, int) and rank > 0:
                row["rank"] = rank
        return {"rows": rows, "source": "predictions.consensus"}

    cadence = record.get("cadence_obs")
    if isinstance(cadence, dict):
        for key in ("monthly", "quarterly"):
            block = (cadence.get("cadences") or {}).get(key)
            if not isinstance(block, dict):
                continue
            basket = block.get("basket") or block.get("basket_codes")
            if not basket:
                continue
            rows = []
            for i, item in enumerate(basket, start=1):
                if isinstance(item, dict):
                    code = str(item.get("code", "")).strip()
                    rank = item.get("rank") or i
                else:
                    code, rank = str(item).strip(), i
                if code:
                    rows.append({"rank": int(rank), "code": code})
            if rows:
                return {"rows": rows[:top_n], "source": f"cadence_obs.{key}"}
    return {"rows": [], "source": "none"}


# ── 对账 ─────────────────────────────────────────────────────────────────────
def compare(record: dict[str, Any], payload: dict[str, Any] | None, *,
            top_n: int = DEFAULT_TOP_N, selection_dir_name: str | None = None) -> dict[str, Any]:
    """快照一条记录 vs 归档原件；纯函数，返回 findings + 30/30 计数。"""
    findings: list[dict[str, Any]] = []
    trade_date = str(record.get("trade_date") or "").strip() or None
    status = record.get("predictions_status")

    if payload is None:
        findings.append({"kind": "ARCHIVE_MISSING", "detail": "selection.json 不存在或读不懂"})
        return {"trade_date": trade_date, "passed": False, "findings": findings,
                "holdings_source": "none", "holdings": 0, "selection_top": 0, "matched": 0,
                "rank_drift": [], "missing": [], "signal_date": None}

    sig_date = selection_signal_date(payload, selection_dir_name)
    codes, rank_map = selection_rank(payload)
    if not codes:
        findings.append({"kind": "NO_CONSENSUS", "detail": "归档 consensus 为空，无可对账名单"})

    held = snapshot_holdings(record, top_n)
    rows = held["rows"]
    held_codes = [r["code"] for r in rows]

    if held["source"].startswith("cadence_obs"):
        findings.append({"kind": "CADENCE_FROZEN_BASKET",
                         "detail": f"持仓取自 {held['source']}（冻结到上一个月初的调仓组合），"
                                   f"月中与当日 top30 不同属正常，名次比较仅供参考"})

    dup = sorted({c for c in held_codes if held_codes.count(c) > 1})
    if dup:
        findings.append({"kind": "DUPLICATE_CODE", "detail": f"快照持仓内重复代码：{dup}"})

    if status not in (None, "ok"):
        findings.append({"kind": "STATUS_NOT_OK", "detail": f"predictions_status={status}"})
    if not rows:
        findings.append({"kind": "EMPTY_HOLDINGS", "detail": "快照没有任何持仓名单"})

    if trade_date and sig_date and trade_date != sig_date:
        findings.append({"kind": "DATE_MISMATCH",
                         "detail": f"快照 trade_date={trade_date} vs 归档 signal_date={sig_date}"})

    if len(rows) < top_n:
        findings.append({"kind": "COUNT_SHORT",
                         "detail": f"持仓 {len(rows)}/{top_n}（少 {top_n - len(rows)} 只）"})
    elif len(rows) > top_n:
        findings.append({"kind": "COUNT_LONG",
                         "detail": f"持仓 {len(rows)} 超过 top_n={top_n}"})

    # 缺票两侧：快照有归档没有 / 归档前 top_n 有快照没有
    not_in_selection = [c for c in held_codes if c not in rank_map]
    if not_in_selection:
        findings.append({"kind": "HOLDINGS_NOT_IN_SELECTION",
                         "detail": f"快照持有但归档 consensus 没有：{not_in_selection}"})
    top_codes = codes[:top_n]
    top_not_held = [c for c in top_codes if c not in held_codes]
    if top_not_held:
        findings.append({"kind": "SELECTION_TOP_NOT_HELD",
                         "detail": f"归档前 {top_n} 名里快照没持有：{top_not_held}"})

    # 名次漂移：快照 rank vs 归档位置，差 0 才算一致
    drift: list[dict[str, Any]] = []
    for row in rows:
        code = row["code"]
        if code not in rank_map:
            continue
        delta = int(row["rank"]) - int(rank_map[code])
        if delta != 0:
            drift.append({"code": code, "snapshot_rank": row["rank"],
                          "selection_rank": rank_map[code], "delta": delta})
    if drift:
        findings.append({"kind": "RANK_DRIFT", "detail": drift})

    # WARN：比对的归档不是记录自报的那个来源
    source_archive = record.get("source_archive")
    if selection_dir_name and source_archive and selection_dir_name != source_archive:
        findings.append({"kind": "ARCHIVE_INCONSISTENT",
                         "detail": f"记录 source_archive={source_archive}，本次比对的是 {selection_dir_name}"})
    stats = payload.get("stats") if isinstance(payload.get("stats"), dict) else {}
    if stats.get("guards_skipped"):
        findings.append({"kind": "FIXTURE_ARCHIVE",
                         "detail": "归档 stats.guards_skipped=True（夹具归档，不是全市场生产归档）"})

    matched = sum(1 for c in top_codes if c in held_codes)
    passed = not any(f["kind"] in FAIL_KINDS for f in findings)
    return {
        "trade_date": trade_date,
        "signal_date": sig_date,
        "passed": passed,
        "findings": findings,
        "holdings_source": held["source"],
        "holdings": len(rows),
        "top_n": top_n,
        "selection_top": min(len(codes), top_n),
        "selection_total": len(codes),
        "matched": matched,
        "rank_drift": drift,
        "missing": sorted(set(not_in_selection) | set(top_not_held)),
    }


def snapshot_from_selection(payload: dict[str, Any], trade_date: str,
                            top_n: int = DEFAULT_TOP_N) -> dict[str, Any]:
    """dry-run 用：把真实归档的前 top_n 名造成一条「合成快照」。只存在于内存。"""
    codes, rank_map = selection_rank(payload)
    rows = [{"rank": rank_map[c], "code": c} for c in codes[:top_n]]
    return {
        "record_type": "synthetic_fixture",
        "trade_date": trade_date,
        "backfill": 0,
        "predictions_status": "ok",
        "source_archive": None,
        "predictions": {"consensus": rows, "consensus_count": len(rows)},
        "note": "由 scripts/forward_snapshot_consistency.py --fixture-from-selection 在内存生成，不写台账",
    }


# ── CLI ──────────────────────────────────────────────────────────────────────
def _load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return [r for r in payload["records"] if isinstance(r, dict)]
    if isinstance(payload, dict) and "trade_date" in payload:
        return [payload]
    raise ValueError("既不是台账（records 数组）也不是单条快照记录")


def _pick_record(records: Sequence[dict[str, Any]], date: str | None) -> dict[str, Any] | None:
    """同一交易日多行时优先真实前瞻（backfill=0），无则取最后一行。"""
    if date:
        same = [r for r in records if str(r.get("trade_date")) == date]
    else:
        same = list(records)
    if not same:
        return None
    forward = [r for r in same if r.get("backfill") == 0]
    return (forward or same)[-1]


def _render(result: dict[str, Any]) -> None:
    top_n = result.get("top_n") or DEFAULT_TOP_N
    print(f"\n{result['trade_date']}  holdings={result['holdings']} "
          f"(source={result['holdings_source']})  selection_top={result['selection_top']} "
          f"(total={result.get('selection_total')})  signal_date={result['signal_date']}")
    matched = result["matched"]
    ok = result["passed"] and matched == top_n
    print(f"  名单匹配：{matched}/{top_n} "
          f"{'是' if ok else '否'}"
          f"｜名次漂移 {len(result['rank_drift'])}｜缺票 {len(result['missing'])}")
    for finding in result["findings"]:
        print(f"  {finding['kind']:<26} {finding['detail']}")
    print(f"  {'PASS' if result['passed'] else 'FAIL'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="快照持仓/排名 vs selection.json 对账（只读）")
    parser.add_argument("--date", default=None, help="交易日；缺省=台账里所有记录")
    parser.add_argument("--snapshot", default=None, help="台账或单条快照记录路径；缺省走 forward_ledger.ledger_path()")
    parser.add_argument("--selection", default=None, help="selection.json 路径；缺省按记录 source_archive 找")
    parser.add_argument("--selections-dir", default=None, help="归档目录；缺省 data/reports/selections")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_N, help=f"持仓名数，默认 {DEFAULT_TOP_N}")
    parser.add_argument("--fixture-from-selection", action="store_true",
                        help="用 --selection 的真实归档现造合成快照做 dry-run（只存内存，不写台账）")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    selections = Path(args.selections_dir) if args.selections_dir else ROOT / "data" / "reports" / "selections"

    # 先定记录（非 dry-run），归档缺省优先记录自报的 source_archive
    record: dict[str, Any] | None = None
    if not args.fixture_from_selection:
        snapshot_path = Path(args.snapshot) if args.snapshot else ledger_path()
        if not snapshot_path.is_file():
            print(f"CANNOT_RUN 台账不存在：{snapshot_path}")
            return 2
        try:
            records = _load_records(snapshot_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"CANNOT_RUN 台账读不懂：{type(exc).__name__}: {exc}")
            return 2
        if args.date:
            records = [r for r in records if str(r.get("trade_date")) == args.date]
        record = _pick_record(records, args.date)
        if record is None:
            print(f"CANNOT_RUN 台账里没有 {args.date or '任何'} 记录")
            return 2

    # 归档 payload + 目录名
    payload: dict[str, Any] | None = None
    selection_path: Path | None = None
    if args.selection:
        selection_path = Path(args.selection)
    elif record is not None and isinstance(record.get("source_archive"), str) and record["source_archive"]:
        candidate = selections / record["source_archive"] / "selection.json"
        if candidate.is_file():
            selection_path = candidate
    if selection_path is None and (args.date or (record and record.get("trade_date"))):
        day = args.date or str(record.get("trade_date"))
        candidates = sorted(selections.glob(f"{day}_*/selection.json"))
        # 同日多份归档且记录没自报来源：取最大的一份，只作兜底
        if candidates:
            selection_path = max(candidates, key=lambda p: p.stat().st_size)
    if selection_path is not None:
        try:
            payload = json.loads(selection_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"CANNOT_RUN 归档读不到：{selection_path} ({type(exc).__name__}: {exc})")
            return 2
        dir_name = selection_path.parent.name
    else:
        dir_name = None
        if not args.fixture_from_selection:
            print("CANNOT_RUN 找不到 selection.json（用 --selection 指定，或确认归档已生成）")
            return 2

    if args.fixture_from_selection:
        if payload is None:
            print("CANNOT_RUN --fixture-from-selection 需要 --selection 指向真实归档")
            return 2
        date = args.date or selection_signal_date(payload, dir_name)
        if not date:
            print("CANNOT_RUN 归档里没有可用 signal_date")
            return 2
        record = snapshot_from_selection(payload, date, args.top)
        fixture = True
    else:
        if record is None:  # 理论上不会到这里；留作防御
            print("CANNOT_RUN 记录为空")
            return 2
        fixture = False

    result = compare(record, payload, top_n=args.top, selection_dir_name=dir_name)
    result["fixture"] = fixture
    result["selection_path"] = str(selection_path) if selection_path else None
    result["snapshot_source_archive"] = record.get("source_archive")
    result["backfill"] = record.get("backfill")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _render(result)
        if fixture:
            print("  WARN  合成快照（--fixture-from-selection，内存生成，不写台账）")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
