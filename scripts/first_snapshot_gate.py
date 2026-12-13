#!/usr/bin/env python3
"""scripts/first_snapshot_gate.py — 首条 forward 快照的落盘三闸（b-059 准备件，q-624）

一条命令回答：**目标日 22:30 记入台账的那条，能不能算「首条真实前瞻」**。

三闸（b-059 accept 第 1 条的口径，逐闸单独给证据，坏在哪一闸一眼可见）：

  闸1 ``trade_date``   必须是目标日；台账里没有目标日记录 = PENDING（不许签字）
  闸2 ``predicted_at`` 折 +08:00 后必须落在目标日 22:30:00 之后；同日但 22:29 = 疑似补录/错日
  闸3 ``backfill``     缺省或 0；1（或其他真值）= 事后补录，不是 A 级证据

附加观测（不参与 verdict，只写进证据）:

  * **名单自洽**：``predictions.consensus`` 前 30 的 code 顺序 与
    ``predicted_cost.basket.codes`` 逐位一致（同一份快照里「打分篮子」和「成本篮子」不许分叉）。
    旧 schema 行没有 ``predicted_cost`` → 记 MISSING，不冒充一致。
  * **paper 旁证**：``reports/portfolio_picks_latest.json`` 是 8 因子 paper 组合，
    与策略 consensus 是两套名单（12-04 实测交集 0，见 reports/forward_basket_identity_2026.md）。
    信号日不是目标日或名单不同源，只记 WARN —— **不拿它判红**，也不把它当签字依据。

判据不在这里复写：verdict 与五项照抄 ``scripts/forward_snapshot_check.py``
（它又把 ``scripts/forward_e2e_audit.audit_record`` 投影成五项）。本脚本只做三闸投影、
incidents 落盘（b-059 要求「早于则判 FAIL 并写 incidents」）和名单旁证。

incidents 写 ``data/alerts/incidents_forward.jsonl``（只追加、一行一条 JSON，多路并发安全），
同时打印一行可直接抄进 ``reports/incidents.md`` 的模板。PASS 不写。

退出码（与签字门同语义，便于替换）::

    0 PASS｜1 FAIL｜2 CANNOT_RUN｜3 PENDING

用法::

    .venv\\Scripts\\python.exe scripts/first_snapshot_gate.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts/first_snapshot_gate.py --date 2026-12-07 --json
    .venv\\Scripts\\python.exe scripts/first_snapshot_gate.py --date 2026-12-07 \
        --incidents data/probes/first_snapshot_gate/incidents_dryrun.jsonl   # 预演不污染真事故账
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible, ledger_path  # noqa: E402 — 台账口径唯一来源
from scripts.forward_e2e_audit import MIN_PICK_TIME  # noqa: E402 — 22:30 唯一来源
from scripts.forward_snapshot_check import (  # noqa: E402 — 签字判据唯一来源
    _read_rows,
    check_date,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SHANGHAI_OFFSET = 8 * 3600
DEFAULT_INCIDENTS = ROOT / "data" / "alerts" / "incidents_forward.jsonl"
DEFAULT_PICKS = ROOT / "reports" / "portfolio_picks_latest.json"
BASKET_TOP_N = 30
RC = {"PASS": 0, "FAIL": 1, "CANNOT_RUN": 2, "PENDING": 3}


def _parse_iso(value: Any) -> datetime | None:
    """带时区的 ISO 时间 → aware datetime；不带时区/非法返回 None（不按本地时间猜）。"""
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo is not None else None


def _local(parsed: datetime) -> datetime:
    """折到 +08:00（与 MIN_PICK_TIME 同口径）。"""
    from datetime import timedelta, timezone
    return parsed.astimezone(timezone(timedelta(seconds=SHANGHAI_OFFSET)))


def three_gates(
    record: dict[str, Any], target: str, min_pick_time: time = MIN_PICK_TIME,
) -> list[dict[str, Any]]:
    """三闸逐项（纯函数）：[(name, ok, detail)]，顺序固定。"""
    gate1 = str(record.get("trade_date") or "") == target
    gate1_detail = f"trade_date={record.get('trade_date')!r}，目标 {target}"

    parsed = _parse_iso(record.get("predicted_at"))
    if parsed is None:
        gate2 = False
        gate2_detail = f"predicted_at 缺失或不是带时区的 ISO 时间: {record.get('predicted_at')!r}"
    else:
        local = _local(parsed)
        same_day = local.date().isoformat() == target
        late_enough = local.timetz().replace(tzinfo=None) >= min_pick_time
        gate2 = same_day and late_enough
        gate2_detail = (
            f"predicted_at 折 +08:00 = {local.isoformat(timespec='seconds')}；"
            f"日期{'==' if same_day else '!='}目标日，"
            f"时刻 {local.strftime('%H:%M:%S')} "
            f"{'≥' if late_enough else '<'} 闸线 {min_pick_time.strftime('%H:%M')}"
            + ("" if gate2 else "（疑似补录/错日）")
        )

    raw_bf = record.get("backfill", 0)
    gate3 = raw_bf in (0, False, None) and not isinstance(raw_bf, (str, float))
    gate3_detail = (
        f"backfill={raw_bf!r}（缺省或 0 = 真实前瞻）" if gate3 else
        f"backfill={raw_bf!r} = 事后补录，不计 A 级证据"
    )

    return [
        {"name": "g1_trade_date", "label": "闸1 trade_date=目标日", "ok": gate1, "detail": gate1_detail},
        {"name": "g2_predicted_at", "label": "闸2 predicted_at 当日≥22:30", "ok": gate2, "detail": gate2_detail},
        {"name": "g3_backfill", "label": "闸3 backfill 缺省或 0", "ok": gate3, "detail": gate3_detail},
    ]


def basket_identity(record: dict[str, Any], top_n: int = BASKET_TOP_N) -> dict[str, Any]:
    """快照内两套名单逐位一致（纯函数）：consensus 前 30 vs predicted_cost.basket.codes。"""
    consensus = (record.get("predictions") or {}).get("consensus") or []
    expected = [str(item.get("code") or "") for item in consensus[:top_n]]
    basket = ((record.get("predicted_cost") or {}).get("basket") or {})
    got = [str(code) for code in (basket.get("codes") or [])]
    if not basket:
        return {"ok": False, "status": "MISSING",
                "detail": "predicted_cost.basket 不存在（旧 schema 行），无法对账两套名单",
                "expected": expected, "got": got, "diff": []}
    diff = []
    for i in range(max(len(expected), len(got))):
        a = expected[i] if i < len(expected) else None
        b = got[i] if i < len(got) else None
        if a != b:
            diff.append({"pos": i + 1, "consensus": a, "basket": b})
    ok = not diff
    detail = (
        f"{len(expected)} 只与 basket.codes 逐位一致（size={basket.get('size')}）" if ok else
        f"逐位不一致：consensus {len(expected)} 只 vs basket {len(got)} 只，"
        f"首个分歧第 {diff[0]['pos']} 位（{diff[0]['consensus']} vs {diff[0]['basket']}）"
    )
    return {"ok": ok, "status": "OK" if ok else "MISMATCH", "detail": detail,
            "expected": expected, "got": got, "diff": diff}


def paper_crosscheck(picks_path: Path | str | None, target: str) -> dict[str, Any]:
    """paper 组合只作旁证：信号日是否目标日、名单评分（纯函数式的读盘）。"""
    path = Path(picks_path) if picks_path else DEFAULT_PICKS
    if not path.is_file():
        return {"available": False, "detail": f"paper 名单不存在：{path}"}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"available": False, "detail": f"paper 名单读不出：{type(exc).__name__}: {exc}"}
    signal_date = str(payload.get("signal_date") or "")
    picks = payload.get("picks") or []
    codes = [str(item.get("code") or "") for item in picks]
    return {
        "available": True,
        "signal_date": signal_date,
        "codes": codes,
        "n": len(codes),
        "same_signal_date": signal_date == target,
        "detail": (
            f"paper 组合 signal_date={signal_date or '?'}，{len(codes)} 只；"
            + ("信号日与目标日一致（仍不参与签字）" if signal_date == target else
               f"信号日不是目标日 {target}（另属一套名单，不参与签字）")
            + "；8 因子 paper 组合与策略 consensus 是两套名单，12-04 实测交集 0"
              "（reports/forward_basket_identity_2026.md）"
        ),
    }


def record_contract(record: dict[str, Any] | None) -> dict[str, Any]:
    """记录自带的字段契约读数（b-023 A2 / b-374 A1 要核的那些字段，一处读全）。"""
    if record is None:
        return {"available": False, "detail": "目标日无记录，字段契约无从核"}
    summary = record.get("input_summary") or {}
    cost = record.get("predicted_cost") or {}
    basket = cost.get("basket") or {}
    payload = {
        "available": True,
        "factor_snapshot_version": record.get("factor_snapshot_version"),
        "consensus_count": (record.get("predictions") or {}).get("consensus_count"),
        "valid_candidates": summary.get("valid_candidates"),
        "archives_on_date": summary.get("archives_on_date"),
        "point_in_time_complete": summary.get("point_in_time_complete"),
        "cost_schema": cost.get("schema"),
        "cost_basket_size": basket.get("size"),
        "cost_basket_rule": basket.get("rule"),
        "is_forward": forward_eligible(record),
    }
    payload["detail"] = (
        f"因子版本={payload['factor_snapshot_version']}；consensus={payload['consensus_count']} 只；"
        f"valid={payload['valid_candidates']}；pit={payload['point_in_time_complete']}；"
        f"成本={payload['cost_schema']}/篮子 {payload['cost_basket_size']} 只；"
        f"is_forward={payload['is_forward']}"
    )
    return payload


def incident_row(
    *, target: str, verdict: str, gates: list[dict[str, Any]],
    record: dict[str, Any] | None, check_reason: str,
    basket: dict[str, Any], paper: dict[str, Any],
    failed_names: list[str] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """一条 incident（纯函数）：结构化证据 + 可直接抄进 incidents.md 的模板行。"""
    moment = now or datetime.now()
    failed = failed_names if failed_names is not None else [
        g["name"] for g in gates if not g["ok"]]
    if verdict == "PENDING":
        cause = "台账里没有目标日记录（快照未落盘或落到了别的日期）"
        failed = failed or ["missing_record"]
    elif verdict == "CANNOT_RUN":
        cause = f"台账读不懂/不存在：{check_reason}"
    else:
        cause = "三闸未过：" + "、".join(failed)
    detail = (
        f"gates={[g['detail'] for g in gates] if gates else 'N/A'}；"
        f"basket={basket.get('detail')}；paper={paper.get('detail')}"
    )
    summary = (
        f"首条快照闸 {verdict}（{target}）：{cause}；"
        f"record={'无' if record is None else str(record.get('source_archive'))}"
        f"/predicted_at={None if record is None else record.get('predicted_at')}"
        f"/backfill={None if record is None else record.get('backfill')}；"
        f"{basket.get('detail')}"
    )
    template = (
        f"- {moment.strftime('%Y-%m-%d %H:%M')}｜首条 forward 快照落盘三闸自动判红"
        f"（{verdict}）｜影响：{target} 的 A 级证据不能签字｜"
        f"处理动作：scripts/first_snapshot_gate.py --date {target}；死因：{cause}｜"
        f"是否回滚：不适用（只读检查）｜后续待办：核对 predicted_at/backfill 与名单来源后重签"
    )
    return {
        "ts": moment.isoformat(timespec="seconds"),
        "kind": "first_snapshot_gate",
        "target": target,
        "verdict": verdict,
        "cause": cause,
        "failed_gates": failed,
        "gates": gates,
        "basket": basket,
        "paper": paper,
        "record": None if record is None else {
            "trade_date": record.get("trade_date"),
            "predicted_at": record.get("predicted_at"),
            "backfill": record.get("backfill"),
            "source_archive": record.get("source_archive"),
            "run_id": record.get("run_id"),
            "content_hash": record.get("content_hash"),
        },
        "summary": summary,
        "template_line": template,
    }


def append_incident(row: dict[str, Any], path: Path | str) -> Path:
    """追加一行 JSONL（只追加；父目录不存在则建）。"""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return target_path


def run_gate(
    target: str,
    *,
    ledger: Path | str | None = None,
    selections_dir: Path | str | None = None,
    min_pick_time: time = MIN_PICK_TIME,
    picks_path: Path | str | None = None,
    incidents: Path | str | None = DEFAULT_INCIDENTS,
) -> dict[str, Any]:
    """跑一次三闸：读台账 → 签字门 verdict → 三闸/名单 → 非 PASS 落 incidents。"""
    ledger_file = Path(ledger) if ledger else ledger_path()
    rows: list[dict[str, Any]] = []
    read_error = ""
    if ledger_file.is_file():
        try:
            rows = _read_rows(ledger_file)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            read_error = f"{type(exc).__name__}: {exc}"
    else:
        read_error = f"台账不存在：{ledger_file}"

    check = check_date(target, ledger_file, selections_dir)
    # 目标日多行（同日双写）时逐行给三闸，主投影取「失败闸最少」的那一行：
    # verdict 仍按签字门口径（任一条过 = PASS），但证据不能只抄最后一行。
    on_date = [r for r in rows if str(r.get("trade_date")) == target]
    per_row = [{"run_id": r.get("run_id"), "source_archive": r.get("source_archive"),
                "gates": three_gates(r, target, min_pick_time)} for r in on_date]
    if per_row:
        primary = min(per_row, key=lambda item: sum(1 for g in item["gates"] if not g["ok"]))
        primary_index = per_row.index(primary)
    else:
        primary = None
        primary_index = None
    record = (on_date[primary_index] if primary_index is not None else None)
    gates = primary["gates"] if primary else []
    basket = (basket_identity(record) if record
              else {"ok": False, "status": "NO_RECORD", "detail": "目标日无记录，名单无从对账",
                    "expected": [], "got": [], "diff": []})
    paper = paper_crosscheck(picks_path, target)
    verdict = check["verdict"]

    result: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "target": target,
        "min_pick_time": min_pick_time.strftime("%H:%M"),
        "verdict": verdict,
        "rc": RC[verdict],
        "check_reason": check.get("reason") or "",
        "pits": gates,
        "pits_by_row": per_row,
        "primary_index": primary_index,
        "rows_on_date": len(on_date),
        "sign_check": {"verdict": verdict, "rows": check.get("rows") or [],
                       "warn": check.get("warn", 0)},
        "basket_identity": basket,
        "record_contract": record_contract(record),
        "paper_crosscheck": paper,
        "incident": None,
    }
    if verdict != "PASS" and incidents is not None:
        all_failed = sorted({g["name"] for item in per_row
                             for g in item["gates"] if not g["ok"]})
        row = incident_row(
            target=target, verdict=verdict, gates=gates, record=record,
            check_reason=read_error or (check.get("reason") or ""),
            basket=basket, paper=paper, failed_names=all_failed,
        )
        result["incident"] = {"path": str(append_incident(row, incidents)), "row": row}
    return result


def _format(result: dict[str, Any]) -> str:
    lines = [f"首条快照三闸｜target={result['target']}｜闸线 {result['min_pick_time']}"]
    for gate in result["pits"]:
        lines.append(f"  {'PASS' if gate['ok'] else 'FAIL'}  {gate['label']}：{gate['detail']}")
    if not result["pits"]:
        lines.append(f"  PENDING  无目标日记录；{result['check_reason']}")
    for index, row in enumerate(result.get("pits_by_row", [])):
        if index == result.get("primary_index"):
            continue
        failed = [g["name"] for g in row["gates"] if not g["ok"]]
        lines.append(f"  同日另 1 行 run_id={row['run_id']} 未过闸={'/'.join(failed) if failed else '无'}")
    if len(result.get("pits_by_row", [])) > 1:
        lines.append(f"  WARN  目标日共 {result['rows_on_date']} 行（同日双写），三闸逐行见 --json")
    lines.append(f"  附加  名单自洽：{result['basket_identity']['detail']}")
    lines.append(f"  契约  {result.get('record_contract', {}).get('detail', '无')}")
    lines.append(f"  旁证  {result['paper_crosscheck']['detail']}")
    lines.append(f"  签字门（五项，判据唯一来源）：{result['verdict']}")
    for row in result["sign_check"]["rows"]:
        failed = [it["name"] for it in row["items"] if not it["ok"]]
        lines.append(f"    source={row['source_archive']} passed={row['passed']}"
                     f" 未过={'/'.join(failed) if failed else '无'}")
    if result["incident"]:
        lines.append(f"incidents → {result['incident']['path']}")
        lines.append(f"待抄 incidents.md：{result['incident']['row']['template_line']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首条 forward 快照落盘三闸（只读）")
    parser.add_argument("--date", default=None, help="目标交易日（YYYY-MM-DD；缺省=今天，上海时区）")
    parser.add_argument("--ledger", default=None, help="台账路径；缺省 pipeline.forward_ledger.ledger_path()")
    parser.add_argument("--selections-dir", default=None, help="归档目录；缺省 data/reports/selections")
    parser.add_argument("--min-pick-time", default=MIN_PICK_TIME.strftime("%H:%M"),
                        help="同日落盘最早时刻（+08:00，默认 22:30）")
    parser.add_argument("--picks-file", default=None, help="paper 旁证名单；缺省 reports/portfolio_picks_latest.json")
    parser.add_argument("--incidents", default=str(DEFAULT_INCIDENTS),
                        help="incidents JSONL 路径；置空字符串则不写（预演用 probe 路径）")
    parser.add_argument("--no-incident", action="store_true", help="不写 incidents")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    target = args.date
    if target is None:
        from zoneinfo import ZoneInfo
        target = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    try:
        date.fromisoformat(target)
    except ValueError:
        print(f"CANNOT_RUN 日期格式必须为 YYYY-MM-DD: {target!r}")
        return 2
    try:
        hh, mm = str(args.min_pick_time).split(":")
        min_pick_time = time(int(hh), int(mm))
    except (TypeError, ValueError):
        print(f"CANNOT_RUN --min-pick-time={args.min_pick_time!r} 不是 HH:MM")
        return 2
    incidents = None if args.no_incident else (args.incidents or None)

    result = run_gate(
        target, ledger=args.ledger, selections_dir=args.selections_dir,
        min_pick_time=min_pick_time, picks_path=args.picks_file, incidents=incidents,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else _format(result))
    return result["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
