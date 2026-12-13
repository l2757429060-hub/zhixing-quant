#!/usr/bin/env python
"""scripts/forward_e2e_audit.py — 首条 A 级前瞻记录的端到端审计（q-146）。

回答一个问题：台账里那条被当作「真实前瞻」的记录，能不能从写入它的归档
逐字段重算回来。九项全过才 PASS：

  1 provenance   必备字段齐全、run_id 非 legacy、predicted_at 带时区
  2 timing       predicted_at 日期 == trade_date（当日收盘后落盘才算前瞻）
  3 factor       factor_snapshot_version 非空且等于 input_summary.ranking_version
  4 hash         content_hash 按 pipeline.forward_ledger 的口径重算一致
  5 archive      source_archive 是当日归档、selection.json 在位、
                 generated_at / signal_date 与记录一致、归档内无晚于 trade_date 的日期；
                 **归档不得是跳门禁/夹具归档**（``stats.guards_skipped`` / synthetic，
                 见 ``pipeline.forward_ledger._archive_skip_reason``）——它的候选池不是全市场
  6 pool         input_summary.valid_candidates == 归档 stats.valid，
                 archives_on_date ≤ 当日现存归档数（归档只追加，落盘后新增不算篡改）；
                 **且 valid_candidates ≥ 当日最大非跳门禁归档 stats.valid 的 1/10**
                 （防 38 只夹具冒充全市场：2026-12-04 夹具 38 vs 生产 4984）
  7 picks        predictions_status=ok、consensus 非空，
                 逐票 code/rank/score 与归档 consensus 逐位一致（名单能追到当日打分）
  8 fingerprint  model_fingerprint.fingerprint 非空
  9 dedup        **同日没有第二条同身份的行**（q-613）：同一 ``run_id`` 在台账出现
                 两次以上，或同一 ``(trade_date, model_fingerprint.fingerprint)``
                 出现两行（幂等键被破），判 FAIL。判定需要整本台账，CLI 恒传
                 ``records``；``audit_record`` 不传时该项显式标「未查重」，不冒充已查。

三态：PASS rc=0｜FAIL rc=1｜PENDING rc=3。

PENDING 只表示「台账里还没有合格的真实前瞻记录」——首个 22:30 快照落盘前，
不能拿补录、标签异常或空记录给它签字；也不写事故（那不是失败，是还没到判决时点）。

但 PENDING 在 `--wire` 下要分两种（q-258）：**未到验收时点**（默认 22:35）仍是静默 PENDING；
**已过时点、当日仍无 eligible 记录**则是 MISSING——写 `data/alerts` 一行并把
`system_health.json` 的 `forward_audit.state` 置 `missing`。先前这两种都只打印 PENDING，
当日归档一个都没产出时整条链看着是安静的，只能靠 record/verify 的 rc 兜底。

验收时点按**被审 trade_date 当天**的 22:35 算，不按本机今天（q-823）：白天 06:00 补审
12-07 的空台账，12-07 的时点早已过去，必须判 MISSING；拿本机钟点比会把整天的断档
静默成「未到点」。历史日按 alert 里的 trade_date 去重，同一天只报一行。

用法::

    .venv\\Scripts\\python.exe scripts/forward_e2e_audit.py --report
    .venv\\Scripts\\python.exe scripts/forward_e2e_audit.py --date 2026-12-07 --json
    .venv\\Scripts\\python.exe scripts/forward_e2e_audit.py --index 1 --no-write
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WIRE_STATE = ROOT / "ops" / ".forward_audit_state.json"
WIRE_ALERTS = ROOT / "data" / "alerts"
WIRE_HEALTH = ROOT / "data" / "logs" / "system_health.json"

from pipeline.forward_ledger import (  # noqa: E402 — 哈希与前瞻口径唯一来源
    REQUIRED_FIELDS,
    _archive_skip_reason,
    _content_hash,
    _hash_body,
    forward_eligible,
    ledger_path,
    list_snapshots,
    scan_source_archives,
)
from scripts.forward_snapshot import collect_dates  # noqa: E402 — 未来日期扫描口径

DEFAULT_REPORT = ROOT / "reports" / "forward_first_audit_2026.md"


def _check(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _parse_iso(value) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo is not None else None


SHANGHAI = timezone(timedelta(hours=8))      # 计划落盘时刻的基准时区（+08:00）
MIN_PICK_TIME = time(22, 30)                 # 22:30 快照链：早于它落盘不算「收盘后前瞻」
ACCEPT_BY = time(22, 35)                     # 22:30 落盘 + 5 分钟余量：过点仍无当日记录 = MISSING（q-258）


def _parse_hhmm(value: str) -> time | None:
    """'22:30' → time(22,30)；非法格式/越界返回 None（CLI 参数错误用它报 rc=2）。"""
    try:
        hh, mm = str(value).split(":")
        return time(int(hh), int(mm))
    except (TypeError, ValueError):
        return None


def _archives_on_date(selections_dir: Path, trade_date: str) -> int:
    if not selections_dir.exists():
        return 0
    return sum(1 for p in selections_dir.iterdir()
               if p.is_dir() and p.name.startswith(f"{trade_date}_"))


def _production_pool_ceiling(selections_dir: Path, trade_date: str) -> tuple[int | None, list[tuple[str, str]]]:
    """当日**非跳门禁**归档里最大的 ``stats.valid``；没有生产归档时返回 None。

    跳门禁归档（``stats.guards_skipped``）的候选池是夹具，2026-12-04 实测 38 只，
    同日生产归档 4984 只。只拿记录自己的归档对账，「38 只冒充全市场」会自洽通过，
    所以池子量级要拿当日生产归档的最大值当分母，不足 1/10 判红。
    """
    production, skipped = scan_source_archives(selections_dir, trade_date)
    best: int | None = None
    for path in production:
        try:
            payload = json.loads((path / "selection.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        valid = (payload.get("stats") or {}).get("valid")
        if isinstance(valid, int) and not isinstance(valid, bool):
            best = valid if best is None else max(best, valid)
    return best, skipped


def _load_archive(selections_dir: Path, record: dict) -> tuple[dict | None, Path | None, str]:
    """按记录的 source_archive 定位归档；返回 (payload, path, 错误说明)。"""
    name = record.get("source_archive")
    if not name:
        return None, None, "source_archive 为空，无法追到当日归档"
    path = selections_dir / str(name)
    if not path.is_dir():
        return None, None, f"归档目录不存在: {path}"
    selection = path / "selection.json"
    if not selection.exists():
        return None, path, f"归档缺 selection.json: {path}"
    try:
        return json.loads(selection.read_text(encoding="utf-8")), path, ""
    except (OSError, ValueError) as exc:
        return None, path, f"selection.json 读不出: {type(exc).__name__}: {exc}"


def _locate_record(records: list[dict], record: dict) -> int | None:
    """在台账里定位这条记录：先按对象身份，再按 (trade_date, run_id, content_hash) 兜底。

    兜底那一路是给「从台账读出来又拷了一份」的调用方用的（``check_row`` 里的行来自
    ``_read_rows``，与外面那份不是同一个对象）。
    """
    for i, row in enumerate(records):
        if row is record:
            return i
    key = (str(record.get("trade_date") or ""), str(record.get("run_id") or ""),
           record.get("content_hash"))
    for i, row in enumerate(records):
        if (str(row.get("trade_date") or ""), str(row.get("run_id") or ""),
                row.get("content_hash")) == key:
            return i
    return None


def dedup_check(record: dict, records: list[dict] | None) -> dict:
    """同日双写判据（q-613）：这条记录的身份在台账里是不是唯一。

    两门判红，都是「同一份快照被写了两次」的签名：

    * **run_id 重复**——``run_id`` 是每次落盘现生成的 ``uuid4().hex``，一次运行
      只该落一条；同一 id 出现两次以上，说明一次写产生了多行（重试竞态、手工
      append、复制粘贴），下游 ``dedupe_by_trade_date`` 只会静默折叠其中一条。
    * **幂等键重复**——``(trade_date, model_fingerprint.fingerprint)`` 是台账自己
      写进 docstring 的幂等键（同一天同一模型只允许一条），重复即写入路径被绕开。

    不复写写入口径（``record_daily_snapshot`` 一字不动），这里只做事后查重：
    q-604 实测 ``ops/check_forward.verify_snapshot``（同日多条取最后一条）与签字
    三件套在双写上都是 PASS——它们压根不看条数，双写进来只会把「最后一条」当成
    当日唯一证据。同日不同指纹的两行是模型升级留下的，按幂等键口径合法，不判红。
    ``records=None`` 时如实标「未查重」，不冒充已查（CLI 恒传整本台账）。
    """
    if records is None:
        return _check("dedup", True, "单条审计（调用方未传整本台账）：未查重")
    trade_date = str(record.get("trade_date") or "")
    run_id = str(record.get("run_id") or "")
    fingerprint = (record.get("model_fingerprint") or {}).get("fingerprint")
    me = _locate_record(records, record)
    peers = [row for i, row in enumerate(records) if i != me and isinstance(row, dict)]

    problems: list[str] = []
    same_run = [row for row in peers if run_id and str(row.get("run_id") or "") == run_id]
    if same_run:
        where = "、".join(str(row.get("trade_date")) for row in same_run[:4])
        problems.append(f"run_id={run_id} 在台账出现 {1 + len(same_run)} 次（另见 {where}）："
                        "一次运行只该落一条，同日双写")
    same_key = [row for row in peers
                if fingerprint and str(row.get("trade_date") or "") == trade_date
                and (row.get("model_fingerprint") or {}).get("fingerprint") == fingerprint]
    if same_key:
        others = "、".join(str(row.get("run_id")) for row in same_key[:4])
        problems.append(f"幂等键 (trade_date={trade_date}, fingerprint={fingerprint}) 重复 "
                        f"{1 + len(same_key)} 行（另见 run_id={others}）："
                        "同日同模型只允许一条，写入路径被绕开")
    return _check("dedup", not problems, "；".join(problems) or
                  f"同日仅 1 条（run_id={run_id}, fingerprint={fingerprint}）")


def audit_record(record: dict, selections_dir: Path, *,
                 min_pick_time: time = MIN_PICK_TIME,
                 records: list[dict] | None = None) -> list[dict]:
    """八项检查 + 查重（第 9 项）；返回 [{name, ok, detail}]，顺序固定。"""
    checks: list[dict] = []
    trade_date = str(record.get("trade_date") or "")

    # 1 provenance
    missing = [f for f in REQUIRED_FIELDS if f not in record]
    run_id = str(record.get("run_id") or "")
    predicted = _parse_iso(record.get("predicted_at"))
    problems = []
    if missing:
        problems.append(f"缺字段 {missing}")
    if not run_id:
        problems.append("run_id 为空")
    if run_id.startswith("legacy-"):
        problems.append("run_id 是 legacy 迁移串，不是真实运行标识")
    if predicted is None:
        problems.append(f"predicted_at 不是带时区的 ISO 时间: {record.get('predicted_at')!r}")
    checks.append(_check("provenance", not problems, "；".join(problems) or
                         f"必备字段齐全，run_id={run_id}"))

    # 2 timing
    problems = []
    if predicted is not None:
        if predicted.date().isoformat() != trade_date:
            problems.append(f"predicted_at 日期 {predicted.date()} != trade_date {trade_date}（隔日补跑不算前瞻）")
        else:
            # 同日也要看时分：22:30 前落盘说明名单在盘后快照之前就写好了，不是「收盘后前瞻」。
            # 一律折算到 +08:00 再比，避免 14:35+00:00 这类 UTC 写法被当成本地时刻。
            local = predicted.astimezone(SHANGHAI)
            actual = local.timetz().replace(tzinfo=None)
            if actual < min_pick_time:
                # 这一条是 22:30 才暴露、也是修起来最贵的坑：record 每天 16:00 后
                # 就按「当天 trade_date」放行，写入幂等按 (trade_date, fingerprint) 去重，
                # 所以 16:xx 抢跑的一行会把当天钉死——22:30 再跑只会 already_present。
                problems.append(
                    f"predicted_at 折算 +08:00 为 {actual.strftime('%H:%M:%S')}，"
                    f"早于计划落盘时刻 {min_pick_time.strftime('%H:%M')}"
                    "（当日收盘后落盘才算 A 级前瞻）"
                    "；写入按 (trade_date, 指纹) 幂等，"
                    f"{min_pick_time.strftime('%H:%M')} 重跑不会替换该行，"
                    "需人工确认是否删行重建（删历史数据属 AUTONOMY §1.3 请示区）")
        generated = str((record.get("data_cutoff") or {}).get("archive_generated_at") or "")
        generated_at = _parse_iso(generated) if generated else None
        if generated_at is not None and generated_at.date().isoformat() > trade_date:
            problems.append(f"归档生成日 {generated_at.date()} 晚于 trade_date")
    if not forward_eligible(record):
        problems.append("forward_eligible()=False（台账口径不认它为真实前瞻）")
    checks.append(_check("timing", not problems, "；".join(problems) or
                         f"predicted_at={record.get('predicted_at')} 当日 "
                         f"{min_pick_time.strftime('%H:%M')} 后落盘"))

    # 3 factor version
    version = record.get("factor_snapshot_version")
    ranking = (record.get("input_summary") or {}).get("ranking_version")
    problems = []
    if not version:
        problems.append("factor_snapshot_version 为空")
    elif ranking != version:
        problems.append(f"factor_snapshot_version={version!r} != input_summary.ranking_version={ranking!r}")
    checks.append(_check("factor", not problems, "；".join(problems) or f"版本={version}"))

    # 4 hash
    stored = record.get("content_hash")
    actual = _content_hash(_hash_body(record))
    checks.append(_check("hash", stored == actual,
                         f"写入={stored}｜重算={actual}" if stored != actual
                         else f"{actual[:24]}… 重算一致"))

    # 5 archive
    payload, archive, err = _load_archive(selections_dir, record)
    problems = []
    if payload is None:
        problems.append(err)
    else:
        meta = payload.get("evaluation_metadata") or {}
        skip_reason = _archive_skip_reason(archive)
        if skip_reason:
            problems.append(
                f"归档 {archive.name} 是跳门禁/夹具归档（{skip_reason}），候选池不是全市场，不能当生产前瞻")
        if not str(archive.name).startswith(f"{trade_date}_"):
            problems.append(f"source_archive={archive.name} 不是 {trade_date} 当日归档")
        # 硬判：归档自报的 signal_date 必须就是本条 trade_date（缺省 = None 也判死）。
        # 只查 point_in_time_complete 不够——pit=True 只说明那一刻数据完整，不能证明
        # 这份名单是给这一天打的；差一天就是把昨日名单挂到今天。
        raw_signal = meta.get("signal_date")
        if raw_signal != trade_date:
            problems.append(
                f"归档 signal_date={raw_signal!r} != trade_date={trade_date!r}"
                "（缺省/差一天都不算当日归档自报）")
        if meta.get("point_in_time_complete") is not True:
            problems.append(f"归档 point_in_time_complete={meta.get('point_in_time_complete')!r}")
        recorded_generated = (record.get("data_cutoff") or {}).get("archive_generated_at")
        if str(meta.get("generated_at")) != str(recorded_generated):
            problems.append(f"归档 generated_at={meta.get('generated_at')!r} != 记录 {recorded_generated!r}")
        future = [d for d in collect_dates(payload) if d > trade_date]
        if future:
            problems.append(f"归档内含晚于 {trade_date} 的日期: {', '.join(future[:5])}")
    checks.append(_check("archive", not problems, "；".join(problems) or
                         f"归档 {archive.name if archive else ''} 在位，"
                         f"signal_date={trade_date} 与 trade_date 一致，pit=True"))

    # 6 pool
    problems = []
    recorded_valid = (record.get("input_summary") or {}).get("valid_candidates")
    recorded_archives = (record.get("input_summary") or {}).get("archives_on_date")
    counted = _archives_on_date(selections_dir, trade_date)
    ceiling, skipped_archives = _production_pool_ceiling(selections_dir, trade_date)
    if payload is None:
        problems.append("归档不可读，池子口径无从复核")
    else:
        valid = (payload.get("stats") or {}).get("valid")
        if recorded_valid != valid:
            problems.append(f"valid_candidates 记录={recorded_valid!r} != 归档 stats.valid={valid!r}")
        # 夹具归档自洽：记录与自己的归档一致，但两者都是 38 只。量级闸用当日
        # 非跳门禁归档的最大 valid 当分母，不足 1/10 就是「小了一个数量级」。
        if (isinstance(recorded_valid, int) and not isinstance(recorded_valid, bool)
                and isinstance(ceiling, int) and ceiling > 0
                and recorded_valid < ceiling / 10.0):
            problems.append(
                f"valid_candidates={recorded_valid} < 当日最大生产归档 {ceiling} 的 1/10"
                f"（差一个数量级，夹具池冒充全市场；跳门禁归档 {len(skipped_archives)} 个）")
        # archives_on_date 是「写入那一刻」的事实，归档目录只会追加不会改写，所以审计时
        # 只要求现存量不少于记录值。严格相等会把「22:30 落盘 → 22:35 审计」之间一次
        # 同日重跑变成假 FAIL（12-04 当天就有相隔 55 秒的两个归档）。
        if not isinstance(recorded_archives, int):
            problems.append(f"archives_on_date 记录={recorded_archives!r}，不是整数，池子口径无从复核")
        elif counted < recorded_archives:
            problems.append(
                f"archives_on_date 记录={recorded_archives} 多于现存 {counted}"
                "（归档被删除或改名，当日池子无法自证）")
    checks.append(_check("pool", not problems, "；".join(problems) or
                         f"valid_candidates={recorded_valid if payload else '?'} 与归档一致；"
                         f"archives_on_date 记录={recorded_archives} 现存={counted}（追加不判死）；"
                         f"当日生产上限={ceiling if ceiling is not None else '无生产归档'}"))

    # 7 picks
    problems = []
    preds = record.get("predictions") or {}
    consensus = preds.get("consensus") or []
    if record.get("predictions_status") != "ok":
        problems.append(f"predictions_status={record.get('predictions_status')!r}（空/坏前瞻不算证据）")
    if not consensus:
        problems.append("consensus 为空：写了一条没有票的前瞻")
    elif payload is None:
        problems.append("归档不可读，名单无从对账")
    else:
        source = payload.get("consensus") or []
        if len(source) != len(consensus):
            problems.append(f"名单条数 记录={len(consensus)} != 归档={len(source)}")
        for i, (got, want) in enumerate(zip(consensus, source), start=1):
            if got.get("rank") != i:
                problems.append(f"第{i}票 rank={got.get('rank')!r} 不是 {i}")
            if str(got.get("code")) != str(want.get("code")):
                problems.append(f"第{i}票 code 记录={got.get('code')!r} != 归档={want.get('code')!r}")
            if got.get("composite_score") != want.get("composite_score"):
                problems.append(f"第{i}票 score 记录={got.get('composite_score')!r} != 归档={want.get('composite_score')!r}")
            if str(got.get("name")) != str(want.get("name")):
                problems.append(f"第{i}票 name 记录={got.get('name')!r} != 归档={want.get('name')!r}")
    checks.append(_check("picks", not problems, "；".join(problems[:6]) or
                         f"{len(consensus)} 票与归档逐位一致"))

    # 8 fingerprint
    fp = record.get("model_fingerprint") or {}
    short = fp.get("fingerprint") if isinstance(fp, dict) else None
    legacy = bool(isinstance(fp, dict) and fp.get("legacy"))
    problems = []
    if not short:
        problems.append("model_fingerprint.fingerprint 为空")
    if legacy:
        problems.append("model_fingerprint 是 legacy 标记，没有真实权重指纹")
    checks.append(_check("fingerprint", not problems, "；".join(problems) or f"fingerprint={short}"))

    # 9 dedup
    checks.append(dedup_check(record, records))

    return checks


def select_target(records: list[dict], *, date: str | None = None,
                  index: int | None = None) -> dict:
    """挑出要审计的记录；没有合格记录时给 PENDING 及其原因。"""
    if index is not None:
        if index < 0 or index >= len(records):
            return {"state": "FAIL", "rc": 1, "reason": f"--index {index} 越界（台账 {len(records)} 条）",
                    "record": None}
        return {"state": "AUDIT", "record": records[index], "index": index}
    if date:
        rows = [(i, r) for i, r in enumerate(records) if str(r.get("trade_date")) == date]
        eligible = [(i, r) for i, r in rows if forward_eligible(r)]
        if eligible:
            i, r = eligible[0]
            return {"state": "AUDIT", "record": r, "index": i}
        if rows:
            why = "；".join(f"#{i} backfill={r.get('backfill')} predicted_at={r.get('predicted_at')}"
                           for i, r in rows)
            return {"state": "PENDING", "rc": 3, "record": None,
                    "reason": f"{date} 有 {len(rows)} 条记录但没有一条算真实前瞻：{why}"}
        return {"state": "PENDING", "rc": 3, "record": None,
                "reason": f"台账无 {date} 的记录"}

    for i, r in enumerate(records):
        if forward_eligible(r):
            return {"state": "AUDIT", "record": r, "index": i}

    suspects = [(i, r) for i, r in enumerate(records) if r.get("backfill") == 0]
    why = "；".join(
        f"#{i} trade_date={r.get('trade_date')} predicted_at={r.get('predicted_at')}" for i, r in suspects
    ) or "台账 backfill=0 的记录 0 条"
    return {"state": "PENDING", "rc": 3, "record": None,
            "reason": f"台账尚无真实前瞻记录（backfill=0 共 {len(suspects)} 条，均不满足 forward_eligible）：{why}"}


def _set_health(path: Path, section: dict) -> None:
    """只改 health 里的 forward_audit 段，其余字段原样保留。"""
    health: dict = {}
    if path.exists():
        try:
            health = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            health = {}
    health["forward_audit"] = section
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(health, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _accept_deadline(audited_date: str, accept_by: time) -> datetime | None:
    """被审 trade_date 当天的 accept_by 时刻（+08:00）；不是合法 ISO 日期返回 None。

    q-823：验收时点是「这一天」的属性，不是「现在几点」的属性。12-07 的 22:35 在
    12-08 早晨早已过去，所以白天补审 12-07 的空台账必须能判出 MISSING。
    """
    try:
        day = date.fromisoformat(audited_date)
    except ValueError:
        return None
    return datetime.combine(day, accept_by, tzinfo=SHANGHAI)


def missing_state(result: dict, *, at: datetime, accept_by: time = ACCEPT_BY) -> dict:
    """判断一条 PENDING 是否已越点成 MISSING：**被审 trade_date 当天**过了验收时点、仍无 eligible 记录。

    返回 `{missing, audited_date, overdue, same_day, deadline, reason}`。

    q-823：时点必须按被审日期算，不能拿本机今天的钟点比。旧判据两处都漏证据断档——
    「本机时分 ≥ accept_by」在本机 06:00 补审 12-07 空台账时判「未到点」（因为
    06:00 < 22:35），`same_day` 门又把所有历史日一律放行。结果是白天巡检、跨日补审永远
    看不到 MISSING，只有恰好 22:35–23:59 跑那一次才写。现在改成「audited 日期的
    accept_by 时刻」（+08:00），过了就算过点；历史日靠 alert 里的 trade_date 去重，
    同一被审日只报一行，不需要再用「不是今天」静默。

    另外两种情况仍分开说：`trade_date` 不是合法 ISO 日期（判不了，不冒充 MISSING）、
    以及被审日期的时点确实还没到（正常等待，不写 alert/health）。
    """
    local = at.astimezone(SHANGHAI)
    today = local.date().isoformat()
    audited = str(result.get("trade_date") or today)
    same_day = audited == today
    edge = accept_by.strftime("%H:%M")
    deadline = _accept_deadline(audited, accept_by)
    overdue = deadline is not None and local >= deadline

    if deadline is None:
        reason = (f"审计日期 {audited!r} 不是 ISO 日期（YYYY-MM-DD），"
                  f"无法判定 {edge} 验收时点，不写 MISSING")
    elif not overdue:
        reason = (f"未到 {edge} 验收时点（+08:00，被审日期 {audited}），"
                  "PENDING 不写 alert/health")
    elif same_day:
        reason = (f"已过 {edge} 验收时点（+08:00），当日 {audited} 仍无 eligible 记录 → MISSING")
    else:
        reason = (f"已过被审日期 {audited} 的 {edge} 验收时点（+08:00，本机今天 {today}），"
                  "仍无 eligible 记录 → MISSING（补审历史日，按 trade_date 去重）")
    return {"missing": bool(overdue), "audited_date": audited,
            "overdue": overdue, "same_day": same_day,
            "deadline": deadline.isoformat() if deadline else None, "reason": reason}


def wire_effects(result: dict, *, state_path: Path = WIRE_STATE, alerts_dir: Path = WIRE_ALERTS,
                 health_path: Path = WIRE_HEALTH, at: datetime | None = None,
                 accept_by: time = ACCEPT_BY) -> dict:
    """把三态接到链上：PASS 记账（按日期去重）、FAIL 写 alert + health=fail、
    PENDING 过点无当日记录写 MISSING（alert + health=missing）、其余 PENDING 不动。

    只做副作用，不改 rc 语义：PENDING/MISSING 都不阻断 22:30 链；FAIL 也不把五段 rc 判失败
    （链的 rc 由 bat 自己算），alert / health 是给人看、给 watchdog 读的。
    """
    when = at or datetime.now().astimezone()
    verdict = result.get("verdict") or result.get("state")
    trade_date = result.get("trade_date")
    stamp = when.isoformat(timespec="seconds")

    if verdict == "PENDING":
        drop = missing_state(result, at=when, accept_by=accept_by)
        if not drop["missing"]:
            return {"action": "pending", "wrote": [], "reason": drop["reason"]}
        # 过点仍无当日记录：这不叫「还没到判决时点」，叫证据断档，必须留痕。
        audited = drop["audited_date"]
        alerts_dir.mkdir(parents=True, exist_ok=True)
        alert = alerts_dir / f"alerts_{when:%Y%m}.log"
        marker = f"MISSING forward_audit trade_date={audited} "
        seen = alert.exists() and marker in alert.read_text(encoding="utf-8", errors="replace")
        if not seen:
            with alert.open("a", encoding="utf-8") as fh:
                fh.write(f"[{when:%Y-%m-%d %H:%M:%S}] {marker}"
                         f"accept_by={accept_by.strftime('%H:%M')} "
                         f"reason={result.get('reason')}\n")
        _set_health(health_path, {"state": "missing", "trade_date": audited, "ts": stamp,
                                  "accept_by": accept_by.strftime("%H:%M"),
                                  "alert": str(alert), "reason": result.get("reason")})
        return {"action": "missing-dedup" if seen else "missing-alert",
                "wrote": [str(alert), str(health_path)], "alert": str(alert),
                "reason": drop["reason"]}

    if verdict == "PASS":
        state: dict = {}
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except ValueError:
                state = {}
        passes = state.setdefault("passes", {})
        dedup = str(trade_date) in passes
        passes.setdefault(str(trade_date), {"run_id": result.get("run_id"),
                                            "n_checks": len(result.get("checks") or []),
                                            "recorded_at": stamp})
        state["last"] = {"state": "pass", "trade_date": trade_date, "ts": stamp}
        state["updated_at"] = stamp
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _set_health(health_path, {"state": "pass", "trade_date": trade_date, "ts": stamp,
                                  "n_dates": len(passes)})
        return {"action": "pass-dedup" if dedup else "pass-recorded",
                "wrote": [str(state_path), str(health_path)]}

    failed = [c["name"] for c in (result.get("checks") or []) if not c.get("ok")]
    alerts_dir.mkdir(parents=True, exist_ok=True)
    alert = alerts_dir / f"alerts_{when:%Y%m}.log"
    line = (f"[{when:%Y-%m-%d %H:%M:%S}] FAIL forward_audit trade_date={trade_date} "
            f"run_id={result.get('run_id')} failed={','.join(failed) or 'unknown'} "
            f"reason={result.get('reason')}")
    with alert.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    _set_health(health_path, {"state": "fail", "trade_date": trade_date, "ts": stamp,
                              "failed": failed, "alert": str(alert)})
    return {"action": "fail-alert", "wrote": [str(alert), str(health_path)], "alert": str(alert)}


def render_markdown(result: dict) -> str:
    head = result["state"]
    one = f"{head} {result.get('trade_date') or '（首条快照尚未落盘）'}"
    if result.get("state") == "AUDIT":
        one = f"{result['verdict']} {result['trade_date']} run_id={result['run_id']}"
    lines = [
        "# 首条 A 级前瞻记录端到端审计（2026）",
        "",
        f"> 生成：{result['generated_at']}｜命令：`python scripts/forward_e2e_audit.py --report`",
        f"> 台账：`{result['ledger']}`｜有效记录 {result['n_records']} 条",
        "",
        f"**结论：{one}**",
        "",
        result["reason"],
        "",
    ]
    if result.get("checks"):
        lines += ["| # | 检查 | 结果 | 证据 |", "|---|---|---|---|"]
        for i, c in enumerate(result["checks"], start=1):
            mark = "PASS" if c["ok"] else "**FAIL**"
            detail = c["detail"].replace("|", "\\|")
            lines.append(f"| {i} | {c['name']} | {mark} | {detail} |")
        lines.append("")
    if result.get("reference"):
        ref = result["reference"]
        lines += [
            f"## 参照：最近一条 backfill=0 记录（#{ref['index']} {ref['trade_date']}）",
            "",
            f"> run_id={ref['run_id']}｜predicted_at={ref['predicted_at']}｜"
            f"未过项：{'、'.join(ref['failed']) or '无'}",
            "",
            "| # | 检查 | 结果 | 证据 |",
            "|---|---|---|---|",
        ]
        for i, c in enumerate(ref["checks"], start=1):
            mark = "PASS" if c["ok"] else "**FAIL**"
            detail = c["detail"].replace("|", "\\|")
            lines.append(f"| {i} | {c['name']} | {mark} | {detail} |")
        lines.append("")
    lines += [
        "口径：哈希重算用 `pipeline.forward_ledger._content_hash(_hash_body(record))`；",
        "「真实前瞻」只认 `forward_eligible()`（backfill=0 且 predicted_at 不晚于 trade_date、归档生成日不晚于 trade_date）。",
        "查重（第 9 项）按台账自身的身份契约判：`run_id` 是每次落盘的 uuid4，"
        "`(trade_date, model_fingerprint.fingerprint)` 是写入幂等键，任一项出现两行即同日双写。",
        "PENDING 不是通过：首个 22:30 快照落盘后重跑本命令（`--date <该交易日> --report`）才产生 PASS/FAIL 判决。",
        "`--wire` 下 PENDING 分两种：未到**被审日期**的验收时点（默认该日 22:35）是正常等待；"
        "过点仍无当日 eligible 记录则写 MISSING（alert + `forward_audit.state=missing`），不再静默。",
        "验收时点按被审 trade_date 当天的钟点判（q-823）：白天补审历史空台账同样判 MISSING，",
        "同一被审日按 alert 里的 trade_date 去重，只报一行。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="首条 A 级前瞻记录端到端审计（只读台账，可选写报告）")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--ledger", default=None, help="自定义台账路径（默认 <data-dir>/reports/forward_ledger/daily_snapshots.json）")
    ap.add_argument("--selections", default=None, help="自定义选股归档目录（默认 <data-dir>/reports/selections）")
    ap.add_argument("--date", default=None, help="指定 trade_date；默认取台账首条真实前瞻")
    ap.add_argument("--index", type=int, default=None, help="按台账下标（0 起）指定记录")
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None,
                    help=f"写报告 markdown（默认 {DEFAULT_REPORT}）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--wire", action="store_true",
                    help="接 22:30 链：PASS 记账（按日期去重）/ FAIL 写 alert 与 health；"
                         "PENDING 过点仍无当日记录写 MISSING，未到点不动")
    ap.add_argument("--state-file", default=str(WIRE_STATE))
    ap.add_argument("--alerts-dir", default=str(WIRE_ALERTS))
    ap.add_argument("--health-file", default=str(WIRE_HEALTH))
    ap.add_argument("--min-pick-time", default=MIN_PICK_TIME.strftime("%H:%M"),
                    help="同日落盘的最早时刻（+08:00，默认 22:30；早于它判 timing FAIL）")
    ap.add_argument("--accept-by", default=ACCEPT_BY.strftime("%H:%M"),
                    help="验收时点（+08:00，默认 22:35）：过点仍无当日 eligible 记录判 MISSING")
    args = ap.parse_args(argv)

    min_pick_time = _parse_hhmm(args.min_pick_time)
    if min_pick_time is None:
        print(f"参数错误：--min-pick-time={args.min_pick_time!r} 不是 HH:MM（例 22:30）")
        return 2
    accept_by = _parse_hhmm(args.accept_by)
    if accept_by is None:
        print(f"参数错误：--accept-by={args.accept_by!r} 不是 HH:MM（例 22:35）")
        return 2

    data_dir = Path(args.data_dir)
    ledger = Path(args.ledger) if args.ledger else ledger_path(data_dir)
    selections = Path(args.selections) if args.selections else data_dir / "reports" / "selections"
    records = list_snapshots(data_dir)
    target = select_target(records, date=args.date, index=args.index)
    now = datetime.now().astimezone()   # 一次取钟：判决文案与 --wire 用同一个时刻，不各读各的

    result: dict = {
        "generated_at": now.isoformat(timespec="seconds"),
        "ledger": str(ledger),
        "n_records": len(records),
        "min_pick_time": min_pick_time.strftime("%H:%M"),
        "state": target["state"],
        "reason": target.get("reason", ""),
    }
    code = 0
    if target["state"] == "AUDIT":
        record = target["record"]
        checks = audit_record(record, selections, min_pick_time=min_pick_time,
                              records=records)
        failed = [c for c in checks if not c["ok"]]
        result.update({
            "state": "FAIL" if failed else "PASS",
            "verdict": "FAIL" if failed else "PASS",
            "trade_date": record.get("trade_date"),
            "run_id": record.get("run_id"),
            "index": target["index"],
            "checks": checks,
            "reason": (f"{len(checks) - len(failed)}/{len(checks)} 项通过"
                       + ("" if not failed else "；未过项: " + "、".join(c["name"] for c in failed))),
        })
        code = 1 if failed else 0
    elif target["state"] == "FAIL":
        code = 1
        result["verdict"] = "FAIL"
        result["trade_date"] = args.date
    else:
        code = 3
        result["verdict"] = "PENDING"
        result["trade_date"] = args.date
        result["accept_by"] = accept_by.strftime("%H:%M")
        # 文案要分得清「未到点」与「过点仍无」：都是 rc=3，但前者是正常等待，
        # 后者是证据断档（--wire 会写 MISSING），不能让人从一句话里猜。
        drop = missing_state(result, at=now, accept_by=accept_by)
        result["missing"] = drop["missing"]
        result["reason"] = f"{result.get('reason') or ''}｜{drop['reason']}"
        # 还没有可签字的记录时，顺带把最近一条 backfill=0 的九项自检摆出来：
        # 「卡在哪一项」比一句 PENDING 有用，也证明链路机制本身是通的。
        reference = [(i, r) for i, r in enumerate(records) if r.get("backfill") == 0]
        if reference:
            i, r = reference[-1]
            checks = audit_record(r, selections, min_pick_time=min_pick_time,
                                  records=records)
            result["reference"] = {
                "index": i, "trade_date": r.get("trade_date"),
                "predicted_at": r.get("predicted_at"),
                "run_id": r.get("run_id"),
                "checks": checks,
                "failed": [c["name"] for c in checks if not c["ok"]],
            }

    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(result), encoding="utf-8")
        result["report"] = str(path)

    if args.wire:
        result["wire"] = wire_effects(result, state_path=Path(args.state_file),
                                      alerts_dir=Path(args.alerts_dir),
                                      health_path=Path(args.health_file),
                                      at=now, accept_by=accept_by)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"{result['verdict']} {result.get('trade_date') or '（首条快照尚未落盘）'}：{result['reason']}")
        for c in result.get("checks", []):
            print(f"  {'✓' if c['ok'] else '✗'} {c['name']}: {c['detail']}")
        if result.get("report"):
            print(f"报告: {result['report']}")
        if result.get("wire"):
            w = result["wire"]
            print(f"接链: {w['action']}" + (f" → {w['wrote']}" if w.get("wrote") else ""))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
