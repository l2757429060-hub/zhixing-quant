#!/usr/bin/env python
"""forward 快照前置自检：用历史日期回放，证明快照只读「当日及以前」的数据。

只读脚本：不写台账、不下单、不碰账户。回答三个问题：

1. **回放**：给定 ``--as-of``，用当天的选股归档重建一条快照记录（不落盘），
   断言 ``backfill=0``、``data_as_of == as_of``、信号日与归档生成日都不晚于
   ``as_of``，且归档 JSON 里出现的任何日期都不晚于 ``as_of``。
2. **对账**：把 ``reports/portfolio_picks_latest.json`` 的当日 picks，用「只含
   ``date <= as_of`` 的行情面板」重算一遍，逐码、逐分数比对（默认阈值 1e-9）。
3. **台账体检**：对已落盘台账逐条复核哈希与前瞻标签——``backfill=0`` 的记录
   必须 ``predicted_at`` 的日期 == ``trade_date``，引用的归档也必须在当日生成；
   否则按「假前瞻」报出来（只报告，不改历史数据）。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_snapshot.py replay --as-of 2026-12-04
    .venv\\Scripts\\python.exe scripts\\forward_snapshot.py replay --as-of 2026-12-05
    .venv\\Scripts\\python.exe scripts\\forward_snapshot.py audit

退出码：0 全过｜2 断言失败（真问题）｜3 数据缺失（blocked，不伪造成通过）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import (  # noqa: E402
    build_daily_snapshot,
    find_source_archive,
    ledger_path,
    list_snapshots,
)

ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
DEFAULT_PICKS = ROOT / "reports" / "portfolio_picks_latest.json"
DEFAULT_RESULTS = ROOT / "reports" / "oos_ledger_2026_results.json"


def _walk_dates(obj: Any, out: set[str]) -> None:
    """递归收集 JSON 里出现的所有 ISO 日期（只看字符串，不看键名）。"""
    if isinstance(obj, dict):
        for value in obj.values():
            _walk_dates(value, out)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _walk_dates(value, out)
    elif isinstance(obj, str):
        for match in ISO_DATE_RE.finditer(obj):
            out.add(match.group(1))


def collect_dates(payload: Any) -> list[str]:
    out: set[str] = set()
    _walk_dates(payload, out)
    return sorted(out)


def check_forward_record(record: dict, as_of: str) -> list[str]:
    """纯函数：检查一条「应当被当作真实前瞻」的记录是否成立。"""
    problems: list[str] = []
    if record.get("backfill") != 0:
        problems.append(f"backfill={record.get('backfill')!r}，按真实前瞻校验必须是 0")

    cutoff = record.get("data_cutoff") or {}
    if cutoff.get("data_as_of") != as_of:
        problems.append(f"data_as_of={cutoff.get('data_as_of')!r} 与 as_of={as_of} 不一致")

    signal = cutoff.get("signal_date")
    if not signal:
        problems.append("data_cutoff.signal_date 缺失，无法证明数据截止在当日")
    elif signal > as_of:
        problems.append(f"signal_date={signal} 晚于 as_of={as_of}（读到未来数据）")

    generated = cutoff.get("archive_generated_at")
    archive = record.get("source_archive")
    if generated:
        generated_date = str(generated)[:10]
        if generated_date > as_of:
            problems.append(f"归档生成日 {generated_date} 晚于 as_of={as_of}")
        if archive and generated_date != as_of:
            problems.append(f"归档生成日 {generated_date} 不等于 as_of={as_of}，属隔日归档")
    elif archive:
        problems.append("有归档但缺 archive_generated_at，无法证明生成时点")

    if archive and not str(archive).startswith(f"{as_of}_"):
        problems.append(f"source_archive={archive} 不是 {as_of} 当天的归档")

    if record.get("predictions_status") != "ok":
        problems.append(f"predictions_status={record.get('predictions_status')!r}，快照内容不完整")
    return problems


def _load_archive_payload(archive: Path) -> dict:
    return json.loads((archive / "selection.json").read_text(encoding="utf-8"))


def replay_snapshot(trade_date: str, data_dir: Path) -> dict[str, Any]:
    """重建某日快照并做时点断言（不落盘）。"""
    selections = data_dir / "reports" / "selections"
    archive = find_source_archive(selections, trade_date)
    result: dict[str, Any] = {
        "as_of": trade_date,
        "status": "pass",
        "problems": [],
        "archive": None,
        "record": None,
        "future_dates_in_archive": [],
    }
    if archive is None:
        result["status"] = "blocked"
        result["problems"].append(f"{trade_date} 无选股归档（selections 下没有 {trade_date}_*/selection.json）")
        return result

    payload = _load_archive_payload(archive)
    future_dates = [d for d in collect_dates(payload) if d > trade_date]
    result["archive"] = archive.name
    result["future_dates_in_archive"] = future_dates

    record = build_daily_snapshot(trade_date, data_dir=data_dir, archive_path=archive, backfill=False)
    result["record"] = record
    problems = check_forward_record(record, trade_date)
    if future_dates:
        problems.append(f"归档内含晚于 {trade_date} 的日期: {', '.join(future_dates[:5])}")
    result["problems"] = problems
    if problems:
        result["status"] = "fail"
    return result


def compare_with_ledger(record: dict, data_dir: Path) -> dict[str, Any]:
    """把重建记录与台账同日的真实前瞻记录比对（指纹 / 内容哈希）。"""
    same_day = [r for r in list_snapshots(data_dir) if r.get("trade_date") == record.get("trade_date")]
    info: dict[str, Any] = {"same_day_records": len(same_day), "matched_fingerprint": False,
                            "hash_equal": None, "ledger_problems": []}
    fp = (record.get("model_fingerprint") or {}).get("fingerprint")
    for row in same_day:
        row_fp = (row.get("model_fingerprint") or {}).get("fingerprint")
        if row.get("backfill") == 0 and row_fp == fp:
            info["matched_fingerprint"] = True
            info["hash_equal"] = row.get("content_hash") == record.get("content_hash")
            break
    if not info["matched_fingerprint"]:
        info["ledger_problems"].append("台账无同指纹的真实前瞻行，无法用台账交叉验证（首次落盘前属正常）")
    return info


def replay_picks(as_of: str, picks_path: Path, results_path: Path, data_dir: Path,
                 tol: float = 1e-9) -> dict[str, Any]:
    """用 date<=as_of 的面板重算 picks，与落盘文件逐码逐分对账。"""
    import pandas as pd

    from scripts import oos_portfolio as op
    from scripts import oos_validate as ov

    info: dict[str, Any] = {"checked": False, "status": "pass", "problems": [], "picks": 0}
    if not picks_path.exists() or not results_path.exists():
        info["checked"] = False
        info["problems"].append("picks 文件或 OOS 结果不存在，跳过对账")
        return info

    stored = json.loads(picks_path.read_text(encoding="utf-8"))
    if stored.get("signal_date") != as_of:
        info["checked"] = False
        info["problems"].append(f"picks 信号日 {stored.get('signal_date')} != as_of {as_of}，无可比对象")
        return info

    items = op.passing_items(json.loads(results_path.read_text(encoding="utf-8"))["results"])
    if not items:
        info["checked"] = False
        info["problems"].append("OOS 台账无通过因子，无法重算 picks")
        return info

    ts = pd.Timestamp(as_of)
    codes = ov.load_universe(ov.UNIVERSE_N, str(data_dir))
    raw = ov.load_raw_panel(codes, str(data_dir))
    start = pd.Timestamp(ov.TRAIN_START) - pd.Timedelta(days=ov.WARMUP_DAYS)
    raw = raw[(raw["date"] >= start) & (raw["date"] <= ts)]
    max_date = pd.Timestamp(raw["date"].max())
    if max_date > ts:
        info["status"] = "fail"
        info["problems"].append(f"面板最大日期 {max_date.date()} 晚于 as_of {as_of}")
        return info

    panel = op.composite_panel(raw, items)
    last, picks = op.picks_table(panel, ov.TOP_N)
    info["checked"] = True
    info["picks"] = len(picks)
    info["replay_signal_date"] = last.date().isoformat()
    if last.date().isoformat() != as_of:
        info["status"] = "fail"
        info["problems"].append(f"重算信号日 {last.date()} != as_of {as_of}")
        return info

    stored_picks = stored.get("picks") or []
    if [p["code"] for p in picks] != [str(p.get("code")) for p in stored_picks]:
        info["status"] = "fail"
        info["problems"].append("重算 picks 代码序列与落盘文件不一致")
    else:
        diffs = [abs(float(a["score"]) - float(b["score"])) for a, b in zip(picks, stored_picks)]
        max_diff = max(diffs) if diffs else 0.0
        info["max_score_diff"] = max_diff
        if max_diff > tol:
            info["status"] = "fail"
            info["problems"].append(f"重算分数与落盘文件最大差 {max_diff:.3e} > {tol:g}")
    return info


def audit_ledger(data_dir: Path) -> dict[str, Any]:
    """逐条体检台账：哈希是否对得上、真实前瞻标签是否成立。"""
    records = list_snapshots(data_dir)
    from pipeline.forward_ledger import _content_hash, _hash_body  # 口径唯一来源

    rows: list[dict[str, Any]] = []
    violations: list[str] = []
    for index, record in enumerate(records):
        trade_date = str(record.get("trade_date"))
        issues: list[str] = []
        if record.get("content_hash") != _content_hash(_hash_body(record)):
            issues.append("content_hash 与重算不一致")
        if record.get("backfill") == 0:
            predicted_at = str(record.get("predicted_at") or "")
            if predicted_at[:10] != trade_date:
                issues.append(f"backfill=0 但 predicted_at 日期 {predicted_at[:10]} != trade_date {trade_date}（后补被标成前瞻）")
            for problem in check_forward_record(record, trade_date):
                if problem not in issues:
                    issues.append(problem)
        rows.append({"index": index, "trade_date": trade_date,
                     "backfill": record.get("backfill"),
                     "predicted_at": record.get("predicted_at"),
                     "archive": record.get("source_archive"), "issues": issues})
        violations.extend(f"#{index} {trade_date}: {issue}" for issue in issues)

    dup_keys: dict[tuple, int] = {}
    for record in records:
        key = (record.get("trade_date"), (record.get("model_fingerprint") or {}).get("fingerprint"),
               record.get("backfill"))
        dup_keys[key] = dup_keys.get(key, 0) + 1
    duplicates = [f"{k[0]} fingerprint={k[1]} backfill={k[2]} ×{n}"
                  for k, n in dup_keys.items() if n > 1]
    violations.extend(f"重复记录: {d}" for d in duplicates)

    forward_rows = [r for r in records if r.get("backfill") == 0]
    clean_forward = [r for r in forward_rows
                     if str(r.get("predicted_at") or "")[:10] == str(r.get("trade_date"))]
    return {
        "ledger": str(ledger_path(data_dir)),
        "records": len(records),
        "forward_rows": len(forward_rows),
        "clean_forward_rows": len(clean_forward),
        "rows": rows,
        "duplicates": duplicates,
        "violations": violations,
        "status": "fail" if violations else "pass",
    }


def _print_replay(result: dict[str, Any], ledger_info: dict[str, Any], picks_info: dict[str, Any]) -> None:
    print(f"回放 {result['as_of']}｜status={result['status']}")
    print(f"  archive: {result.get('archive')}")
    record = result.get("record") or {}
    if record:
        cutoff = record.get("data_cutoff") or {}
        print(f"  backfill={record.get('backfill')}｜data_as_of={cutoff.get('data_as_of')}"
              f"｜signal_date={cutoff.get('signal_date')}｜generated_at={cutoff.get('archive_generated_at')}")
        print(f"  fingerprint={ (record.get('model_fingerprint') or {}).get('fingerprint') }"
              f"｜hash={str(record.get('content_hash'))[:16]}…")
        preds = record.get("predictions") or {}
        print(f"  consensus={preds.get('consensus_count')}｜matched={preds.get('matched_count')}")
    print(f"  台账交叉验证: 同指纹行={ledger_info.get('matched_fingerprint')}"
          f"｜哈希一致={ledger_info.get('hash_equal')}")
    print(f"  picks 对账: checked={picks_info.get('checked')}｜n={picks_info.get('picks')}"
          f"｜max_score_diff={picks_info.get('max_score_diff')}")
    for problem in result.get("problems", []) + ledger_info.get("ledger_problems", []) + picks_info.get("problems", []):
        print(f"  ! {problem}")


def cmd_replay(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    result = replay_snapshot(args.as_of, data_dir)
    ledger_info: dict[str, Any] = {}
    picks_info: dict[str, Any] = {}
    code = 0
    if result["status"] == "blocked":
        code = 3
    if result.get("record"):
        ledger_info = compare_with_ledger(result["record"], data_dir)
        if not ledger_info.get("hash_equal") and ledger_info.get("matched_fingerprint"):
            result["problems"].append("重建记录与台账同指纹行的 content_hash 不一致（输入或生成时点漂移）")
            result["status"] = "fail"
        if not args.skip_picks:
            picks_info = replay_picks(args.as_of, Path(args.picks), Path(args.results), data_dir,
                                     tol=args.score_tol)
            if picks_info.get("status") == "fail":
                result["status"] = "fail"
        if result["status"] == "fail":
            code = 2
    elif not args.skip_picks:
        picks_info = replay_picks(args.as_of, Path(args.picks), Path(args.results), data_dir,
                                  tol=args.score_tol)
        if picks_info.get("status") == "fail":
            code = 2

    if args.json:
        print(json.dumps({"replay": result, "ledger": ledger_info, "picks": picks_info},
                         ensure_ascii=False, indent=2, default=str))
    else:
        _print_replay(result, ledger_info, picks_info)
    return code


def cmd_audit(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    result = audit_ledger(data_dir)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(f"台账体检｜status={result['status']}｜records={result['records']}"
              f"｜forward={result['forward_rows']}（标签成立 {result['clean_forward_rows']}）")
        for row in result["rows"]:
            mark = "!" if row["issues"] else "·"
            print(f"  {mark} #{row['index']} {row['trade_date']} backfill={row['backfill']}"
                  f" predicted_at={row['predicted_at']} archive={row['archive']}")
            for issue in row["issues"]:
                print(f"      - {issue}")
    return 2 if result["violations"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="forward 快照前置自检（回放 / 对账 / 台账体检）")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default=str(ROOT / "data"))
    common.add_argument("--json", action="store_true", help="输出结构化 JSON")

    p_replay = sub.add_parser("replay", parents=[common], help="回放某日快照并做时点断言")
    p_replay.add_argument("--as-of", required=True, help="交易日期 YYYY-MM-DD")
    p_replay.add_argument("--picks", default=str(DEFAULT_PICKS))
    p_replay.add_argument("--results", default=str(DEFAULT_RESULTS))
    p_replay.add_argument("--score-tol", type=float, default=1e-9)
    p_replay.add_argument("--skip-picks", action="store_true", help="跳过量价面板重算对账（更快）")

    sub.add_parser("audit", parents=[common], help="台账逐条体检：哈希与前瞻标签")

    args = parser.parse_args(argv)
    if args.command == "replay":
        return cmd_replay(args)
    return cmd_audit(args)


if __name__ == "__main__":
    raise SystemExit(main())
