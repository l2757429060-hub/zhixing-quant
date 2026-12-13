#!/usr/bin/env python3
"""scripts/prep_first_snapshot_kit.py — 首条快照 trio CLI（准备件，q-525 / b-414）

22:30 落盘之后，**一条命令**回答四件事，避免那几个小时里靠人肉逐字段翻 JSON：

1. 落盘时点：``predicted_at`` 折算 +08:00 是否 ≥ 22:30，且 ``forward_eligible()`` 认它是前瞻；
2. 名单数：``predictions.consensus`` 条数 / ``predictions.consensus_count`` / 归档 consensus 条数三方一致；
3. 分数逐位：与归档 ``consensus`` 同序号 ``composite_score`` **严格相等**（无容差，+1e-6 也算红）；
4. predicted_at：带时区 ISO 可解析，且 +08:00 本地日期 == ``trade_date``（早于或晚于都不算当日前瞻）。

子命令::

    check  四项自检，逐项 PASS / FAIL / MISSING
    diff   与上一交易日台账记录的名单对称差 + 最大分数差
    bad    反向自测：好样本必须 PASS，三类坏样本必须 FAIL（门抓不到坏样本就不是门）
    run    check + diff + 首条硬门（复用 forward_first_record_gate），收成一条命令

判断口径不在这里复写：落盘时点 / predicted_at 的格式与边界来自
``scripts/forward_e2e_audit.audit_record()``（q-146 八项全审的唯一实现）；
归档定位与读取用它的 ``_load_archive()``；哈希重算用
``pipeline.forward_ledger._content_hash/_hash_body``（写入端同一实现）。
本脚本只把这套口径**投影**成上面四项，并加两件本来没有的活：日间 diff、坏样本自测。

退出码：0 PASS｜1 FAIL｜2 CANNOT_RUN｜3 MISSING（台账无该日记录，不许签字）
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline.forward_ledger import _content_hash, _hash_body, ledger_path  # noqa: E402
from scripts.forward_e2e_audit import (  # noqa: E402 — 时点/字段口径唯一来源
    MIN_PICK_TIME,
    SHANGHAI,
    _load_archive,
    _parse_iso,
    audit_record,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ITEM_ORDER = ("timing", "roster", "score", "predicted_at")
ITEM_LABELS = {
    "timing": "落盘时点",
    "roster": "名单数",
    "score": "分数逐位",
    "predicted_at": "predicted_at",
}
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"
RC_BY_VERDICT = {"PASS": 0, "FAIL": 1, "CANNOT_RUN": 2, "MISSING": 3}


# ── 读台账 ────────────────────────────────────────────────────────────────
def read_rows(ledger: Path) -> list[dict[str, Any]]:
    """原样读台账（不过滤损坏行）；读不懂抛 ValueError。"""
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    rows = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("台账里没有 records 数组")
    return [row for row in rows if isinstance(row, dict)]


def rows_on_date(rows: Sequence[dict[str, Any]], trade_date: str) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("trade_date")) == trade_date]


def _item(name: str, state: str, detail: str) -> dict[str, Any]:
    assert state in ("PASS", "FAIL", "MISSING"), state
    return {"name": name, "label": ITEM_LABELS[name], "state": state, "detail": detail}


def _codes(items: Any) -> list[str]:
    return [str(it.get("code")) for it in items or [] if isinstance(it, dict)]


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


# ── 四项投影 ──────────────────────────────────────────────────────────────
def check_record(record: dict[str, Any], selections_dir: Path) -> list[dict[str, Any]]:
    """一条记录 → 四项（每项 PASS / FAIL / MISSING）；纯读，不写任何文件。"""
    checks = audit_record(record, selections_dir, min_pick_time=MIN_PICK_TIME)
    by_name = {c.get("name"): c for c in checks}
    timing = by_name.get("timing") or {"ok": False, "detail": "无 timing 证据"}
    prov = by_name.get("provenance") or {"ok": False, "detail": "无 provenance 证据"}
    payload, archive, err = _load_archive(selections_dir, record)
    preds = record.get("predictions") or {}
    consensus = preds.get("consensus") or []
    count_field = preds.get("consensus_count")

    items: list[dict[str, Any]] = []

    # 1 落盘时点（22:30 边界 / +08:00 折算 / forward_eligible 全在 audit_record 的 timing 项里）
    items.append(_item("timing", "PASS" if timing.get("ok") else "FAIL",
                       str(timing.get("detail") or "无 timing 证据")))

    # 2 名单数：记录内部两处 + 归档一方
    problems = []
    if not consensus:
        problems.append("predictions.consensus 为空")
    if not isinstance(count_field, int) or isinstance(count_field, bool):
        problems.append(f"consensus_count={count_field!r} 不是整数")
    elif count_field != len(consensus):
        problems.append(f"consensus_count={count_field} != 实际 {len(consensus)} 票")
    if payload is None:
        items.append(_item("roster", "MISSING", f"归档不可读，名单数无从对账：{err}"))
    else:
        source = payload.get("consensus") or []
        if len(source) != len(consensus):
            problems.append(f"记录 {len(consensus)} 票 != 归档 {len(source)} 票")
        items.append(_item("roster", "FAIL" if problems else "PASS",
                           "；".join(problems) or
                           f"{len(consensus)} 票，记录/consensus_count/归档三方一致"))

    # 3 分数逐位：严格相等，不给容差（+1e-6 也要红）
    if payload is None:
        items.append(_item("score", "MISSING", f"归档不可读，分数无从对账：{err}"))
    else:
        source = payload.get("consensus") or []
        if len(source) != len(consensus):
            items.append(_item("score", "FAIL",
                               f"名单长度不同（记录 {len(consensus)} / 归档 {len(source)}），逐位无从对账"))
        else:
            bad: list[str] = []
            max_delta = 0.0
            max_at = ""
            for i, (got, want) in enumerate(zip(consensus, source), start=1):
                g, w = _num(got.get("composite_score")), _num(want.get("composite_score"))
                if got.get("composite_score") != want.get("composite_score"):
                    bad.append(f"第{i}票 {got.get('code')} 记录={got.get('composite_score')!r} != 归档={want.get('composite_score')!r}")
                    if g is not None and w is not None and abs(g - w) > max_delta:
                        max_delta, max_at = abs(g - w), f"{got.get('code')}（第{i}票）"
            detail = ("；".join(bad[:4]) + (f"；另 {len(bad) - 4} 处" if len(bad) > 4 else "")) if bad else \
                f"{len(consensus)}/{len(source)} 票逐位一致，max|Δ|={max_delta:.1e}"
            items.append(_item("score", "FAIL" if bad else "PASS", detail))

    # 4 predicted_at：格式（provenance）+ 本地日期必须等于 trade_date
    trade_date = str(record.get("trade_date") or "")
    parsed = _parse_iso(record.get("predicted_at"))
    if not prov.get("ok"):
        detail = f"字段/格式不过：{prov.get('detail')}"
        items.append(_item("predicted_at", "FAIL", detail))
    elif parsed is None:
        items.append(_item("predicted_at", "FAIL",
                           f"predicted_at 不可解析为带时区 ISO：{record.get('predicted_at')!r}"))
    else:
        local_date = parsed.astimezone(SHANGHAI).date().isoformat()
        if local_date != trade_date:
            where = "早于" if local_date < trade_date else "晚于"
            items.append(_item("predicted_at", "FAIL",
                               f"折算 +08:00 为 {local_date}，{where} trade_date={trade_date}"
                               "（隔日补跑不算当日前瞻）"))
        else:
            items.append(_item("predicted_at", "PASS",
                               f"{record.get('predicted_at')}（+08:00 日期 == trade_date）"))

    return items


def _verdict(items: Sequence[dict[str, Any]]) -> str:
    states = {i["state"] for i in items}
    if "FAIL" in states:
        return "FAIL"
    if "MISSING" in states:
        return "MISSING"
    return "PASS"


def check_date(trade_date: str, ledger: Path | str | None = None,
               selections_dir: Path | str | None = None) -> dict[str, Any]:
    """某日四项自检；台账无该日记录 = 四项全 MISSING（不是 PASS）。"""
    ledger_p = Path(ledger) if ledger else ledger_path()
    selections = Path(selections_dir) if selections_dir else DEFAULT_SELECTIONS
    if not ledger_p.is_file():
        return {"trade_date": trade_date, "verdict": "CANNOT_RUN",
                "reason": f"台账不存在：{ledger_p}", "rows": []}
    try:
        rows = read_rows(ledger_p)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"trade_date": trade_date, "verdict": "CANNOT_RUN",
                "reason": f"台账读不懂：{type(exc).__name__}: {exc}", "rows": []}

    on_date = rows_on_date(rows, trade_date)
    if not on_date:
        seen = sorted({str(r.get("trade_date")) for r in rows if r.get("trade_date")})
        missing = [_item(name, "MISSING",
                         f"台账里没有 {trade_date} 的记录（已有日期：{seen[-5:] or '无'}）")
                   for name in ITEM_ORDER]
        return {"trade_date": trade_date, "verdict": "MISSING", "rows": [],
                "items": missing, "reason": f"台账里没有 {trade_date} 的记录"}

    results = []
    for row in on_date:
        items = check_record(row, selections)
        results.append({
            "predicted_at": row.get("predicted_at"),
            "source_archive": row.get("source_archive"),
            "backfill": row.get("backfill"),
            "items": items,
            "verdict": _verdict(items),
        })
    verdict = "PASS" if any(r["verdict"] == "PASS" for r in results) else _verdict(
        [i for r in results for i in r["items"]])
    return {"trade_date": trade_date, "verdict": verdict, "rows": results, "items": [],
            "reason": ""}


# ── 日间 diff ─────────────────────────────────────────────────────────────
def _roster(record: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for it in (record.get("predictions") or {}).get("consensus") or []:
        if isinstance(it, dict) and it.get("code"):
            out[str(it["code"])] = _num(it.get("composite_score"))
    return out


def pick_prev(rows: Sequence[dict[str, Any]], trade_date: str) -> dict[str, Any] | None:
    """上一交易日 = 台账里 trade_date 严格更早的最近一天；同日多行取最后一行（append-only）。"""
    earlier = sorted((str(r.get("trade_date")) for r in rows if str(r.get("trade_date")) < trade_date))
    if not earlier:
        return None
    prev_date = earlier[-1]
    return rows_on_date(rows, prev_date)[-1]


def diff_rows(target: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    """名单对称差 + 同码分数差（纯函数）。"""
    today, before = _roster(target), _roster(prev)
    common = sorted(set(today) & set(before))
    deltas: list[dict[str, Any]] = []
    for code in common:
        t, p = today[code], before[code]
        if _num(t) is None or _num(p) is None:
            continue
        deltas.append({"code": code, "today": t, "prev": p, "delta": t - p})
    max_row = max(deltas, key=lambda r: abs(r["delta"])) if deltas else None
    return {
        "target_date": target.get("trade_date"),
        "prev_date": prev.get("trade_date"),
        "target_count": len(today),
        "prev_count": len(before),
        "common": len(common),
        "only_in_target": sorted(set(today) - set(before)),
        "only_in_prev": sorted(set(before) - set(today)),
        "max_delta": max_row,
        "rank_changed": _rank_changed(target, prev),
    }


def _rank_changed(target: dict[str, Any], prev: dict[str, Any]) -> int:
    """同一只票在两天的名单序号变化数（按 consensus 顺序，不按代码排序）。"""
    order_today = _codes((target.get("predictions") or {}).get("consensus"))
    order_prev = _codes((prev.get("predictions") or {}).get("consensus"))
    prev_pos = {code: i for i, code in enumerate(order_prev, 1)}
    return sum(1 for i, code in enumerate(order_today, 1)
               if code in prev_pos and prev_pos[code] != i)


def diff_date(trade_date: str, prev_date: str | None = None,
              ledger: Path | str | None = None) -> dict[str, Any]:
    ledger_p = Path(ledger) if ledger else ledger_path()
    if not ledger_p.is_file():
        return {"verdict": "CANNOT_RUN", "reason": f"台账不存在：{ledger_p}"}
    try:
        rows = read_rows(ledger_p)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"verdict": "CANNOT_RUN", "reason": f"台账读不懂：{type(exc).__name__}: {exc}"}
    target_rows = rows_on_date(rows, trade_date)
    if not target_rows:
        return {"verdict": "MISSING", "reason": f"台账里没有 {trade_date} 的记录，diff 无从谈起"}
    prev = None
    if prev_date:
        prev_rows = rows_on_date(rows, prev_date)
        prev = prev_rows[-1] if prev_rows else None
    else:
        prev = pick_prev(rows, trade_date)
    if prev is None:
        return {"verdict": "MISSING",
                "reason": f"台账里没有早于 {trade_date} 的记录，首个交易日没有可比对象"}
    result = diff_rows(target_rows[-1], prev)
    result["verdict"] = "PASS"
    return result


# ── 坏样本自测 ────────────────────────────────────────────────────────────
FIXTURE_CODES = [
    ("000001", "平安银行", 8.68), ("600000", "浦发银行", 8.42),
    ("600519", "贵州茅台", 8.10), ("000333", "美的集团", 7.95),
    ("601318", "中国平安", 7.88), ("600036", "招商银行", 7.71),
    ("000858", "五粮液", 7.52), ("002415", "海康威视", 7.33),
    ("600276", "恒瑞医药", 7.10), ("601899", "紫金矿业", 6.98),
]


def build_selection(date: str, consensus=FIXTURE_CODES, valid: int = 100) -> dict[str, Any]:
    generated = f"{date}T21:58:53+08:00"
    # 允许传 (code, name, score) 元组或 dict；不归一化的话 dict 解包会把键名当成代码。
    rows = [(it["code"], it["name"], it["composite_score"]) if isinstance(it, dict) else it
            for it in consensus]
    return {
        "evaluation_metadata": {
            "signal_date": date, "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak", "generated_at": generated,
        },
        "stats": {"valid": valid},
        "consensus": [{"code": c, "name": n, "composite_score": s} for c, n, s in rows],
        "matched": [],
    }


def build_record(date: str, selection: dict[str, Any], *, predicted_at: str | None = None,
                 consensus=None, rehash: bool = True) -> dict[str, Any]:
    meta = selection["evaluation_metadata"]
    sig = list(selection["consensus"]) if consensus is None else list(consensus)
    record = {
        "record_type": "daily_forecast_snapshot", "schema_version": 1,
        "run_id": "q525fixture", "trade_date": date,
        "predicted_at": predicted_at or f"{date}T22:31:05+08:00",
        "factor_snapshot_version": meta["ranking_version"],
        "model_fingerprint": {"fingerprint": "deadbeef1234",
                              "ranking_version": meta["ranking_version"], "legacy": False},
        "data_cutoff": {"signal_date": meta["signal_date"],
                        "archive_generated_at": meta["generated_at"], "data_as_of": date},
        "backfill": 0,
        "source_archive": f"{date}_215853_654238",
        "predictions_status": "ok",
        "input_summary": {"valid_candidates": selection["stats"]["valid"],
                          "signal_date": meta["signal_date"],
                          "point_in_time_complete": True,
                          "ranking_version": meta["ranking_version"],
                          "archives_on_date": 1},
        "predictions": {
            "consensus": [{"rank": i, "code": it["code"], "name": it["name"],
                           "composite_score": it["composite_score"]}
                          for i, it in enumerate(sig, start=1)],
            "matched": [], "consensus_count": len(sig), "matched_count": 0,
        },
        "amv_timing": {"active": False, "signal_date": date},
    }
    if rehash:
        record["content_hash"] = _content_hash(_hash_body(record))
    return record


def _write_case(root: Path, records: list[dict[str, Any]], selections: dict[str, dict]) -> tuple[Path, Path]:
    ledger_dir = root / "data" / "reports" / "forward_ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger = ledger_dir / "daily_snapshots.json"
    ledger.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False, indent=1),
                      encoding="utf-8")
    sdir = root / "data" / "reports" / "selections"
    sdir.mkdir(parents=True, exist_ok=True)
    for name, payload in selections.items():
        arch = sdir / name
        arch.mkdir(parents=True, exist_ok=True)
        (arch / "selection.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    return ledger, sdir


def run_bad(workdir: Path | None = None) -> dict[str, Any]:
    """造 1 好 + 3 坏样本，跑同一个 check_record；好必 PASS、坏必 FAIL。"""
    day = "2026-12-05"
    prev_day = "2026-12-04"
    selection = build_selection(day)
    good = build_record(day, selection)
    # 坏 1：名单缺 1 只（记录 9 票，归档 10 票）
    short = build_record(day, selection, consensus=selection["consensus"][:-1])
    # 坏 2：分数 +1e-6（其它位不动）
    bumped = build_record(day, selection)
    bumped["predictions"]["consensus"][2]["composite_score"] += 1e-6
    bumped["content_hash"] = _content_hash(_hash_body(bumped))
    # 坏 3：predicted_at 早于 trade_date（隔日补跑）
    early = build_record(day, selection, predicted_at=f"{prev_day}T22:31:05+08:00")
    cases = [("good", good, "PASS"), ("roster_missing", short, "FAIL"),
             ("score_1e-6", bumped, "FAIL"), ("predicted_early", early, "FAIL")]

    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="q525bad_"))
    out = []
    for name, record, expect in cases:
        root = tmp / name
        ledger, sdir = _write_case(root, [record], {record["source_archive"]: selection})
        res = check_date(day, ledger, sdir)
        out.append({"case": name, "expect": expect, "actual": res["verdict"],
                    "rows": res["rows"], "ok": res["verdict"] == expect})

    # diff 预演：12-04 → 12-05，换 2 只、1 只分数漂移
    prev_consensus = list(FIXTURE_CODES[:9]) + [("601988", "中国银行", 6.90)]
    prev_sel = build_selection(prev_day, consensus=prev_consensus)
    prev_rec = build_record(prev_day, prev_sel)
    today_rec = build_record(day, selection)
    today_rec["predictions"]["consensus"][0]["composite_score"] += 0.02
    today_rec["content_hash"] = _content_hash(_hash_body(today_rec))
    droot = tmp / "diff"
    _write_case(droot, [prev_rec, today_rec],
                {prev_rec["source_archive"]: prev_sel, today_rec["source_archive"]: selection})
    diff = diff_date(day, ledger=droot / "data" / "reports" / "forward_ledger" / "daily_snapshots.json")

    return {"cases": out, "all_ok": all(c["ok"] for c in out), "diff": diff, "workdir": str(tmp)}


# ── 渲染 ──────────────────────────────────────────────────────────────────
def format_check(result: dict[str, Any]) -> str:
    lines = []
    rows = result.get("rows") or []
    items = result.get("items") or []
    if items:
        for it in items:
            lines.append(f"  {it['state']:<8}{it['label']}：{it['detail']}")
    for i, row in enumerate(rows, 1):
        lines.append(f"[{i}] predicted_at={row['predicted_at']}  archive={row['source_archive']}"
                     f"  backfill={row['backfill']}")
        for it in row["items"]:
            lines.append(f"  {it['state']:<8}{it['label']}：{it['detail']}")
    verdict = result["verdict"]
    states = "  ".join(f"{ITEM_LABELS[n]}={_state_of(result, n)}" for n in ITEM_ORDER)
    tail = f"｜{result['reason']}" if result.get("reason") else ""
    return "\n".join(lines + [f"\n{verdict} date={result['trade_date']} rows={len(rows)}｜{states}{tail}"])


def _state_of(result: dict[str, Any], name: str) -> str:
    rows = result.get("rows") or []
    if rows:
        bad = [r["items"] for r in rows]
        found = [it["state"] for items in bad for it in items if it["name"] == name]
        if found:
            if "FAIL" in found:
                return "FAIL"
            if "MISSING" in found:
                return "MISSING"
            return "PASS"
    for it in result.get("items") or []:
        if it["name"] == name:
            return it["state"]
    return "MISSING"


def format_diff(result: dict[str, Any]) -> str:
    if result["verdict"] != "PASS":
        return f"{result['verdict']} {result.get('reason', '')}".strip()
    md = result.get("max_delta")
    lines = [
        f"DIFF {result['target_date']} vs {result['prev_date']}："
        f"名单 {result['target_count']} vs {result['prev_count']}，共同 {result['common']} 只",
        f"  只在今日：{len(result['only_in_target'])} 只 {result['only_in_target'][:8]}",
        f"  只在昨日：{len(result['only_in_prev'])} 只 {result['only_in_prev'][:8]}",
    ]
    if md:
        lines.append(f"  最大分数差：{md['code']} {md['prev']!r} → {md['today']!r}（Δ={md['delta']:+.6f}）")
    else:
        lines.append("  最大分数差：无可比同码（0 只重合或分数缺失）")
    lines.append(f"  名单内顺序变化 {result['rank_changed']} 只")
    lines.append(f"PASS diff={result['target_date']} 对称差 {len(result['only_in_target']) + len(result['only_in_prev'])} 只")
    return "\n".join(lines)


def format_bad(result: dict[str, Any]) -> str:
    lines = ["BAD 反向自测（同一 check 跑 1 好 3 坏）"]
    for c in result["cases"]:
        mark = "OK" if c["ok"] else "BROKEN"
        lines.append(f"  {mark:<6} {c['case']:<16} expect={c['expect']:<4} actual={c['actual']}")
        for row in c["rows"]:
            failed = [f"{it['label']}={it['state']}" for it in row["items"] if it["state"] != "PASS"]
            if failed:
                lines.append(f"         红项：{'、'.join(failed)}")
    lines.append(f"REHEARSAL {'OK：坏样本全部被抓、好样本没被误杀' if result['all_ok'] else 'BROKEN'}")
    d = result["diff"]
    lines.append(format_diff(d) if d.get("verdict") == "PASS" else f"DIFF 预演 {d.get('verdict')}：{d.get('reason')}")
    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────
def cmd_check(args: argparse.Namespace) -> int:
    result = check_date(args.date, args.ledger, args.selections_dir)
    print(json.dumps(result, ensure_ascii=False, indent=1) if args.json else format_check(result))
    return RC_BY_VERDICT[result["verdict"]]


def cmd_diff(args: argparse.Namespace) -> int:
    result = diff_date(args.date, getattr(args, "prev", None), args.ledger)
    print(json.dumps(result, ensure_ascii=False, indent=1) if args.json else format_diff(result))
    return RC_BY_VERDICT[result["verdict"]]


def cmd_bad(args: argparse.Namespace) -> int:
    result = run_bad(Path(args.workdir) if args.workdir else None)
    print(json.dumps(result, ensure_ascii=False, indent=1) if args.json else format_bad(result))
    return 0 if result["all_ok"] else 1


def cmd_run(args: argparse.Namespace) -> int:
    """一条命令收口：check → diff → 首条硬门（复用 forward_first_record_gate）。"""
    rc_check = cmd_check(args)
    print()
    rc_diff = cmd_diff(args)
    print()
    try:
        import forward_first_record_gate as gate
    except Exception as exc:  # 不静默：打印跳过原因
        print(f"GATE SKIP：导入 forward_first_record_gate 失败（{type(exc).__name__}: {exc}）")
        return rc_check or rc_diff
    gate_args = ["--date", args.date]
    if args.ledger:
        gate_args += ["--ledger", str(args.ledger)]
    if args.selections_dir:
        gate_args += ["--selections-dir", str(args.selections_dir)]
    rc_gate = gate.main(gate_args)
    print(f"\nRUN 收口：check={rc_check} diff={rc_diff} gate={rc_gate}")
    return rc_check or rc_diff or rc_gate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="首条快照 trio CLI（只读；bad 只在临时目录造样本）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--date", default=None, help="trade_date（YYYY-MM-DD）；缺省取台账最新一天")
        p.add_argument("--ledger", default=None, help="台账路径；缺省走 pipeline.forward_ledger.ledger_path()")
        p.add_argument("--selections-dir", default=None, help="归档目录；缺省 data/reports/selections")
        p.add_argument("--json", action="store_true", help="机器可读输出")

    p_check = sub.add_parser("check", help="四项自检：落盘时点/名单数/分数逐位/predicted_at")
    common(p_check)
    p_check.set_defaults(func=cmd_check)

    p_diff = sub.add_parser("diff", help="与上一交易日台账的名单对称差 + 最大分数差")
    common(p_diff)
    p_diff.add_argument("--prev", default=None, help="指定上一交易日；缺省自动取最近的更早一天")
    p_diff.set_defaults(func=cmd_diff)

    p_bad = sub.add_parser("bad", help="反向自测：1 好 3 坏样本 + diff 预演")
    p_bad.add_argument("--workdir", default=None, help="样本落盘目录；缺省用临时目录")
    p_bad.add_argument("--json", action="store_true", help="机器可读输出")
    p_bad.set_defaults(func=cmd_bad)

    p_run = sub.add_parser("run", help="check + diff + 首条硬门，一条命令")
    common(p_run)
    p_run.set_defaults(func=cmd_run)

    args = ap.parse_args(argv)
    if args.cmd == "bad":
        return args.func(args)
    if args.date is None:
        lp = Path(args.ledger) if args.ledger else ledger_path()
        try:
            rows = read_rows(lp)
            args.date = max(str(r.get("trade_date")) for r in rows if r.get("trade_date"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"CANNOT_RUN 无法从台账推断日期：{type(exc).__name__}: {exc}")
            return 2
    else:
        try:
            datetime.strptime(args.date, "%Y-%m-%d")
        except ValueError:
            print(f"CANNOT_RUN trade_date 格式必须为 YYYY-MM-DD: {args.date!r}")
            return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
