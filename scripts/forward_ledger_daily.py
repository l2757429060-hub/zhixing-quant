#!/usr/bin/env python3
"""每日 forward ledger 快照落盘 + 回放校验入口。

一条命令把当日候选因子 / 组合预测（含当时可见输入摘要与内容哈希）
按 ``trade_date`` 追加到 append-only 台账；同日同模型重复执行幂等，不产生
重复行。回放校验读回某天落盘，重算哈希并与写入值比对，不一致即报错。

用法（仓库根目录，项目虚拟环境）::

    .venv\\Scripts\\python.exe scripts\\forward_ledger_daily.py
    .venv\\Scripts\\python.exe scripts\\forward_ledger_daily.py --date 2026-12-04
    .venv\\Scripts\\python.exe scripts\\forward_ledger_daily.py --date 2026-11-20 --backfill 1
    .venv\\Scripts\\python.exe scripts\\forward_ledger_daily.py verify
    .venv\\Scripts\\python.exe scripts\\forward_ledger_daily.py verify --date 2026-12-04
    .venv\\Scripts\\python.exe scripts\\forward_ledger_daily.py stats

不传 ``--date`` 时默认最近已收盘的交易日（离线交易日历）。
``--backfill``: auto=按日期自动判定（默认）；1=强制标记事后补录；0=强制真实前瞻。
本脚本只读写台账与只读归档，不注册任何 Windows 计划任务；
每日调度由 ``ops/queue.py`` 的 ledger 职责在 tick 中调用本命令。

退出码：0=已落盘或幂等命中；2=verify 失败；3=record 被门禁拦下（22:30 下闸未开 /
当日归档缺失或不可读 / 零预测，且会被标成 backfill=0），此时**不写台账**，
宁可留空也不造空前瞻。下闸窗口 16:00-22:30 内写当天行会被幂等键钉死成空记录。
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import (  # noqa: E402
    LedgerHashMismatchError,
    LedgerWriteGateError,
    backfill_gate_reason,
    build_daily_snapshot,
    ledger_path,
    list_corrupt_records,
    list_snapshots,
    migrate_ledger,
    record_daily_snapshot,
    split_records,
    verify_daily_snapshot,
    write_gate_reason,
)


def _default_date() -> str:
    from utils.trading_calendar import latest_completed_trading_day
    return latest_completed_trading_day().isoformat()


def _today_iso() -> str:
    """上海时区的「今天」；与门禁同一时钟来源，避免 UTC 机器把日子判偏。"""
    from utils.trading_calendar import shanghai_now
    return shanghai_now().date().isoformat()


def _parse_backfill(value: str | None) -> bool | int | None:
    if value is None or value == "auto":
        return None
    if value in ("1", "true", "True"):
        return True
    if value in ("0", "false", "False"):
        return False
    raise SystemExit(f"--backfill 取值必须是 auto/1/0: {value!r}")


def _records_for_date(records: list[dict], trade_date: str) -> list[dict]:
    return [r for r in records if r.get("trade_date") == trade_date]


def _journal_path(data_dir: str | None) -> Path:
    """journal 跟着 data_dir 走：生产=仓库 data/logs/journal.jsonl，测试=tmp/logs/journal.jsonl。

    为什么不给 ``--journal`` 留一个「缺省就写生产日志」的口子：单测忘了传参就会往
    真日志里灌事件（q-488 就是测试写生产 journal 的翻版）。按 data_dir 派生，
    测试只要照旧传 tmp 就天然隔离。
    """
    base = Path(data_dir) if data_dir else ROOT / "data"
    return base / "logs" / "journal.jsonl"


def _resolve_actor(explicit: str | None) -> str:
    return (explicit or os.environ.get("ASTOCK_ACTOR") or "manual").strip() or "manual"


def _journal_log(action: str, detail: str, target: str, *, actor_id: str,
                 journal: Path) -> bool:
    """追加一条 journal 事件；失败只打一行 stderr，绝不改落盘结果（q-490）。

    为什么按路径加载而不是 ``import ops.journal``：脚本模式下 ``sys.path`` 首位是仓库根，
    ``ops`` 不是包，``ops/queue.py`` 还会遮蔽标准库 ``queue``（q-092 踩过）。按路径加载
    既避开这个坑，也不会把 journal 的逻辑复制一份到这里。
    """
    try:
        spec = importlib.util.spec_from_file_location(
            "_journal_for_forward_ledger_daily", ROOT / "ops" / "journal.py")
        if spec is None or spec.loader is None:  # pragma: no cover — 文件被删才会到这
            raise ImportError("ops/journal.py 加载失败")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.log(action, detail, target=target, actor_id=actor_id, path=journal)
        return True
    except Exception as exc:  # noqa: BLE001 — 日志写不进去不该把落盘带崩
        print(f"journal: 事件未写入（{type(exc).__name__}: {exc}），不影响落盘结果",
              file=sys.stderr)
        return False


def cmd_record(args: argparse.Namespace) -> int:
    trade_date = args.date or _default_date()
    explicit_backfill = _parse_backfill(args.backfill)

    # 22:30 下闸：16:00-22:30 写当天行会因幂等键把空记录钉死，让 22:30 的真实记录
    # 判 already_present，PASS 链/FAIL 审计失真（q-257）。闸在内层 record_daily_snapshot
    # 也会再挡一次，这里先挡是为了不白拼一遍快照。
    gate = write_gate_reason(trade_date)
    if gate:
        print("forward ledger 落盘: BLOCKED（22:30 下闸未开，未写入）")
        print(f"  trade_date: {trade_date}")
        print(f"  原因: {gate}")
        print("  现在可做: verify（回放已有记录）或 scripts/forward_preflight.py（预检）；"
              " 当日链 22:30 起跑后再执行 record")
        return 3

    # 当日 backfill 锁（q-257 事故）：06:57 往当天写 backfill=1 的空记录，
    # 会把「当日无有效前瞻」误判成「已有」，22:35 的补跑不触发。
    bf_gate = backfill_gate_reason(trade_date, explicit_backfill)
    if bf_gate:
        print("forward ledger 落盘: BLOCKED（当日 backfill 锁，未写入）")
        print(f"  trade_date: {trade_date}")
        print(f"  原因: {bf_gate}")
        print("  要补历史 → `--date <那一天> --backfill 1`；当日唯一真源是 22:30 每日链")
        return 3

    # 落盘前先按同一口径拼一遍记录。空归档 / 零预测的记录若按 backfill=0 写进台账，
    # 就会让 GOAL §4 的「A 级证据」凭空多一条没有任何票的空前瞻——所以宁可记 BLOCKED，
    # 也不写空前瞻（q-101：12-07 首条真前瞻落盘前的门禁）。
    candidate = build_daily_snapshot(
        trade_date, data_dir=args.data_dir, backfill=explicit_backfill,
        with_neutral=getattr(args, "with_neutral", True),
    )
    candidate_preds = candidate.get("predictions") or {}
    candidate_empty = (
        candidate.get("predictions_status") != "ok"
        or not (candidate_preds.get("consensus_count") or 0)
    )
    # q-391：``auto`` 在当天 16:00 前会把「今天」解析成 backfill=1，而上面两道闸只挡
    # 「backfill=0 的空记录」和「显式 --backfill 1 的当天写入」——两条都拦不住
    # 「auto 解析成 1 的空记录」。2026-12-07 09:21 实跑就是这么往当天写了一条
    # archive_not_found / backfill=1 的垃圾行（已按字节还原，见 reports/incidents.md）。
    # 当日行的唯一真源是 22:30 每日链，空记录无论标签是 0 还是 1 都不许进台账。
    if candidate_empty and (candidate.get("backfill") == 0 or trade_date == _today_iso()):
        print("forward ledger 落盘: BLOCKED（未写入）")
        print(f"  trade_date: {trade_date}")
        print(f"  backfill(解析后): {candidate.get('backfill')}")
        print(f"  predictions_status: {candidate.get('predictions_status')}")
        print(f"  consensus: {candidate_preds.get('consensus_count', 0)}"
              f" | matched: {candidate_preds.get('matched_count', 0)}")
        print(f"  source_archive: {candidate.get('source_archive')}")
        # q-810：原因行自带 predictions_status。此前死因只在上面的独立一行，
        # `grep '原因:'` 只看到「空归档/零预测」，分不出是归档没找到、还是归档在但零票
        # （前者是数据源断，后者是当日无共识）。把 status 拼进原因行，一行即定位死因。
        status = candidate.get("predictions_status")
        if status != "ok":
            why = f"predictions_status={status}（当日归档缺失/不可用，取不到预测）"
        else:
            why = (f"predictions_status=ok 但 consensus="
                   f"{candidate_preds.get('consensus_count', 0)}（归档在、当日零票）")
        print(f"  原因: {why}；空归档/零预测不得写进台账；当日行（含 auto 解析成 backfill=1）"
              "只能由 22:30 每日链以 backfill=0 落盘；"
              "确属补跑历史请显式 --backfill 1 且 --date 指到那一天")
        return 3

    try:
        path, record, created = record_daily_snapshot(
            trade_date, data_dir=args.data_dir,
            backfill=explicit_backfill,
            with_neutral=getattr(args, "with_neutral", True),
        )
    except LedgerWriteGateError as exc:
        # 内层再挡一次（直接调库的调用方）；退出码与 q-101 门禁一致。
        print("forward ledger 落盘: BLOCKED（22:30 下闸未开，未写入）")
        print(f"  trade_date: {trade_date}")
        print(f"  原因: {exc}")
        return 3
    records = _records_for_date(list_snapshots(data_dir=args.data_dir), trade_date)

    # q-490：新建快照成功后补一条 ``snapshot`` 事件进 journal，作为 forward_provenance
    # 第四环（journal 见证）的真实凭据——台账里的 predicted_at 只是自述，要有别人
    # 「在那一刻看到这份快照」的记录才成链。三条不写：
    #   1) already_present：台账没变，再写一遍等于给旧快照重新盖时间戳；
    #   2) BLOCKED：上面两处已提前 return，走不到这里；
    #   3) journal 写失败：见证缺失是链 FAIL，不是落盘失败，rc 仍以落盘为准（0）。
    if created:
        actor_id = _resolve_actor(getattr(args, "actor", None))
        preds_for_log = record.get("predictions") or {}
        _journal_log(
            "snapshot",
            f"forward 快照落盘｜trade_date={trade_date}"
            f"｜archive={record.get('source_archive')}"
            f"｜content_hash={record.get('content_hash')}"
            f"｜backfill={record.get('backfill')}"
            f"｜consensus={preds_for_log.get('consensus_count', 0)}"
            f"｜predicted_at={record.get('predicted_at')}"
            f"｜actor={actor_id}",
            target=str(record.get("source_archive") or ""),
            actor_id=actor_id,
            journal=_journal_path(args.data_dir),
        )

    preds = record.get("predictions") or {}
    fingerprint = record.get("model_fingerprint") or {}
    cutoff = record.get("data_cutoff") or {}
    print("forward ledger 落盘:")
    print(f"  trade_date: {trade_date}")
    print(f"  status: {'written' if created else 'already_present (idempotent, 无重复行)'}")
    print(f"  records_for_date: {len(records)}")
    print(f"  run_id: {record.get('run_id')}")
    print(f"  predicted_at: {record.get('predicted_at')}")
    print(f"  factor_snapshot_version: {record.get('factor_snapshot_version')}")
    print(f"  model_fingerprint: {fingerprint.get('fingerprint')}")
    print(f"  data_cutoff: signal_date={cutoff.get('signal_date')} archive={cutoff.get('archive_generated_at')}")
    print(f"  consensus: {preds.get('consensus_count', 0)} | matched: {preds.get('matched_count', 0)}")
    print(f"  backfill: {record.get('backfill')}")
    print(f"  source_archive: {record.get('source_archive')}")
    print(f"  predictions_status: {record.get('predictions_status')}")
    neutral = record.get("neutral_observational") or {}
    if neutral:
        ov = neutral.get("overlap_vs_production") or {}
        print(f"  neutral_observational(仅观测, 不进评分): {(ov.get('neutral_count', 0))} 只"
              f" | overlap_vs_production: {ov.get('count', 0)}/{ov.get('production_count', 0)}"
              f"（{float(ov.get('ratio') or 0):.1%}）"
              f" | industry={(neutral.get('industry_map') or {}).get('source')}"
              f" | degraded={neutral.get('degraded')}")
    print(f"  ledger: {path.resolve()}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    trade_date = args.date or _default_date()
    try:
        records = verify_daily_snapshot(trade_date, data_dir=args.data_dir)
    except (FileNotFoundError, KeyError, LedgerHashMismatchError) as exc:
        print(f"verify 失败: {exc}")
        return 2

    path = ledger_path(args.data_dir)
    print("verify forward ledger:")
    print(f"  trade_date: {trade_date}")
    print(f"  records: {len(records)}")
    for record in records:
        digest = record.get("content_hash", "")
        print(f"  hash OK: {digest[:16]}… (source_archive={record.get('source_archive')})")
    corrupt = list_corrupt_records(data_dir=args.data_dir)
    if corrupt:
        print(f"  注意: 台账中有 {len(corrupt)} 条损坏行已跳过（详见 stats 命令）")
    print(f"  ledger: {path.resolve()}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    records = list_snapshots(data_dir=args.data_dir)
    groups = split_records(records)
    corrupt = list_corrupt_records(data_dir=args.data_dir)
    print("forward ledger 统计:")
    print(f"  total_valid: {len(records)}")
    print(f"  forward (真实前瞻, backfill=0 且时间戳合规): {len(groups['forward'])}")
    print(f"  backfill (事后补录, backfill=1): {len(groups['backfill'])}")
    print(f"  mislabelled (backfill=0 但 predicted_at 晚于 trade_date，不计入 forward): {len(groups.get('mislabelled', []))}")
    print(f"  corrupt_rows_skipped: {len(corrupt)}")
    for row in corrupt:
        print(f"    - index={row['index']} reason={row['reason']}")
    if groups.get("mislabelled"):
        print("  提醒: 上面 mislabelled 组的 backfill 标记与时间戳冲突，A 级证据只认 forward 组；"
              "改标签属改历史数据，需人工批准。")
    if groups["backfill"]:
        print("  提醒: 绩效统计只应取 forward 组，backfill 组不得混入样本外表现。")
    return 0


def cmd_migrate(args: argparse.Namespace) -> int:
    summary = migrate_ledger(data_dir=args.data_dir)
    print("forward ledger 旧格式迁移:")
    print(f"  migrated: {summary['migrated']}")
    print(f"  already_ok: {summary['already_ok']}")
    print(f"  skipped_malformed: {summary['skipped']}")
    if summary["backup"]:
        print(f"  backup: {summary['backup']}")
    else:
        print("  backup: 无旧行需要迁移，未产生备份")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """把台账里已到期的预测按真实行情算成收益记录（只读台账，paper 口径）。"""
    from scripts.forward_score import main as score_main

    argv = ["--data-dir", str(args.data_dir or (ROOT / "data"))]
    if args.horizons:
        argv += ["--horizons", args.horizons]
    if args.include_backfill:
        argv.append("--include-backfill")
    return score_main(argv)


def main() -> int:
    parser = argparse.ArgumentParser(description="forward ledger 每日快照落盘 / 回放校验 / 统计 / 旧格式迁移")
    parser.add_argument("command", nargs="?", default="record",
                        choices=["record", "verify", "stats", "migrate", "score"],
                        help="record=落盘快照（默认）；verify=回放哈希校验；stats=前瞻/补录拆分统计；migrate=一次性迁移旧格式记录；score=按真实行情算已实现收益")
    parser.add_argument("--date", help="交易日期 YYYY-MM-DD，默认最近已收盘交易日")
    parser.add_argument("--backfill", choices=["auto", "1", "0"], default="auto",
                        help="auto=自动判定（默认）；1=标记事后补录；0=标记真实前瞻")
    parser.add_argument("--data-dir", default=None, help="数据目录，默认仓库 data/")
    parser.add_argument("--horizons", default=None, help="score 用：观察期，逗号分隔，默认 5,10,20")
    parser.add_argument("--include-backfill", action="store_true", help="score 用：把补录记录也计入（默认剔除）")
    parser.add_argument("--no-neutral", action="store_true",
                        help="q-427：不写 neutral_observational 观测列（默认写；该列只观测、不进评分）")
    parser.add_argument("--actor", default=None,
                        help="q-490：snapshot 事件的 actor（缺省读 ASTOCK_ACTOR，再退回 manual）")
    args = parser.parse_args()
    args.with_neutral = not args.no_neutral

    if args.command == "verify":
        return cmd_verify(args)
    if args.command == "stats":
        return cmd_stats(args)
    if args.command == "migrate":
        return cmd_migrate(args)
    if args.command == "score":
        return cmd_score(args)
    return cmd_record(args)


if __name__ == "__main__":
    raise SystemExit(main())
