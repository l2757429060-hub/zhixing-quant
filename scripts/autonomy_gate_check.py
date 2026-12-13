"""scripts/autonomy_gate_check.py — AUTONOMY §2 判据机器可检性体检（q-510）。

只回答一件事：AUTONOMY §2 的三类指标（主指标 / 判决指标 / 工程指标）
**现在有哪些可机器判定的字段与产物、缺的落在哪个文件**。它不计算收益、
不解释判据、不放宽标准，也不自动放行任何晋升；输出 PASS / MISSING / UNKNOWN 清单。

口径对齐（不另写一份判定）：
* forward 台账路径与必备字段 = ``pipeline.forward_ledger``（REQUIRED_FIELDS /
  forward_eligible）。本脚本只读 JSON、不 import 包，避免为一次体检拉起 pandas；
  前瞻判定函数 ``_forward_eligible`` 与 ``forward_eligible`` 三条同构。
* 报告完整率 = 与 ``ops/check_reports.py`` 同口径（round_N.md 编号连续性 / 空文件 / 重复号）。
* 告警/熔断去重率 = ``ops/journal.py`` 的 warn/error 冷却口径（「已合并 xN」收口行 +
  ``journal.dedup.json`` 未收口计数）。
* 服务存活 = ``data/logs/system_health.json`` 的 ports（dashboard_8091 / legacy_8090 / teacher_8081）。

用法：
    python scripts/autonomy_gate_check.py                 # 人读表格
    python scripts/autonomy_gate_check.py --json           # 机器读
    python scripts/autonomy_gate_check.py --root <dir> --today 2026-12-07
退出码：0 全 PASS；1 有 MISSING；2 只有 UNKNOWN（无 MISSING）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Iterable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]

PASS, MISSING, UNKNOWN = "PASS", "MISSING", "UNKNOWN"
CAT_MAIN, CAT_VERDICT, CAT_ENG = "主指标", "判决指标", "工程指标"

#: AUTONOMY §2 主指标：forward ledger 的 6 个月实盘外推收益。半年按日历日 183 天。
SIX_MONTH_DAYS = 183
#: 与 pipeline.forward_ledger.REQUIRED_FIELDS 同步（改那边记得改这里，测试会比对）。
FORWARD_REQUIRED_FIELDS = (
    "trade_date",
    "predicted_at",
    "factor_snapshot_version",
    "model_fingerprint",
    "run_id",
    "backfill",
)
#: 工程指标里的服务口径（与 ops/daily_digest.py 同源）。
SERVICES = ("dashboard_8091", "legacy_8090", "teacher_8081")
HEALTH_FRESH_SECONDS = 3600
MERGED_TAG = "已合并"
_MERGED_RE = re.compile(r"x(\d+)")
_ROUND_RE = re.compile(r"^round_(\d+)\.md$")


@dataclass
class Check:
    """一条判据的体检结果。``status`` 只描述可机检性/条件是否成立，不评价指标好坏。"""

    id: str
    category: str
    item: str
    requirement: str
    status: str
    source: str
    missing: str = ""
    evidence: str = ""


# ── 通用读取 ────────────────────────────────────────────────────────────────

def _read_json(path: Path) -> tuple[Any | None, str | None]:
    """读 JSON；返回 (内容, 错误)。不存在与解析失败分开描述。"""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), None
    except FileNotFoundError:
        return None, "文件不存在"
    except (OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _read_text(path: Path) -> tuple[str | None, str | None]:
    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _parse_day(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _parse_dt(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


# ── 主指标：forward ledger ──────────────────────────────────────────────────

def _forward_eligible(record: dict[str, Any]) -> bool:
    """真实前瞻 = backfill=0 且 predicted_at 日 ≤ trade_date、归档生成日 ≤ trade_date。

    与 ``pipeline.forward_ledger.forward_eligible`` 同构（q-358 唯一口径）；
    任何时间戳不可解析都按「不是前瞻」，宁可低估证据。
    """
    if record.get("backfill", 0) != 0:
        return False
    trade_day = _parse_day(record.get("trade_date"))
    predicted_day = _parse_day(record.get("predicted_at"))
    if trade_day is None or predicted_day is None or predicted_day > trade_day:
        return False
    generated = (record.get("data_cutoff") or {}).get("archive_generated_at")
    generated_day = _parse_day(generated) if generated else None
    if generated and generated_day is None:
        return False
    if generated_day is not None and generated_day > trade_day:
        return False
    return True


def check_forward(root: Path) -> list[Check]:
    ledger = root / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
    rows: list[Check] = []
    data, err = _read_json(ledger)
    ok_file = isinstance(data, dict) and isinstance(data.get("records"), list)
    rows.append(Check(
        "forward_ledger_file", CAT_MAIN, "forward ledger 文件",
        "台账文件存在且 JSON 可解析（6 个月外推收益的唯一来源）",
        PASS if ok_file else MISSING, str(ledger),
        "" if ok_file else f"{ledger}（{err or '不是含 records 的 JSON 对象'}）",
        f"{len(data.get('records') or [])} 条记录" if ok_file else "",
    ))
    if not ok_file:
        return rows

    records = [r for r in data["records"] if isinstance(r, dict)]

    # 字段齐全（只看必备字段与内容哈希，不做收益解释）
    broken: list[str] = []
    for idx, rec in enumerate(records):
        for field in FORWARD_REQUIRED_FIELDS:
            if field not in rec:
                broken.append(f"records[{idx}].{field}")
        if rec.get("backfill") not in (0, 1, False, True):
            broken.append(f"records[{idx}].backfill=非法值")
        if not isinstance(rec.get("content_hash"), str) or len(rec.get("content_hash") or "") != 64:
            broken.append(f"records[{idx}].content_hash")
    rows.append(Check(
        "forward_record_schema", CAT_MAIN, "记录必备字段",
        "每条记录含 trade_date/predicted_at/factor_snapshot_version/model_fingerprint/"
        "run_id/backfill 与 64 位 content_hash",
        PASS if not broken else MISSING, str(ledger),
        "" if not broken else "、".join(broken[:8]) + ("…" if len(broken) > 8 else ""),
        f"{len(records)} 条记录逐字段核对",
    ))

    forward = [r for r in records if _forward_eligible(r)]
    backfill = [r for r in records if r.get("backfill", 0) != 0]
    mislabelled = [r for r in records if r.get("backfill", 0) == 0 and not _forward_eligible(r)]

    rows.append(Check(
        "forward_real_records", CAT_MAIN, "真实前瞻记录（backfill=0）",
        "至少 1 条 forward_eligible 记录（仅 backfill 字段写 0 不算，时间戳不得晚于 trade_date）",
        PASS if forward else MISSING, str(ledger),
        "" if forward else "records[*].backfill / predicted_at（无符合条件的真实前瞻行）",
        f"forward={len(forward)}｜backfill={len(backfill)}｜标签异常={len(mislabelled)}",
    ))

    days = [_parse_day(r.get("trade_date")) for r in forward]
    days = [d for d in days if d is not None]
    span = (max(days) - min(days)).days if days else 0
    if forward and span >= SIX_MONTH_DAYS:
        span_status, span_missing = PASS, ""
    else:
        span_status = MISSING
        span_missing = (
            f"forward 记录时间跨度（当前 {span} 天 / {len(forward)} 条，需 ≥{SIX_MONTH_DAYS} 天）"
            if forward else
            f"forward 记录（0 条，无法起算 {SIX_MONTH_DAYS} 天跨度）"
        )
    rows.append(Check(
        "forward_six_month_span", CAT_MAIN, "6 个月时间跨度",
        f"真实前瞻记录最早与最晚 trade_date 相差 ≥{SIX_MONTH_DAYS} 天",
        span_status, str(ledger), span_missing,
        f"跨度 {span} 天｜{min(days) if days else '-'} → {max(days) if days else '-'}",
    ))

    score = root / "pipeline" / "forward_score.py"
    text, _ = _read_text(score)
    caliber_ok = bool(text and "DEFAULT_HORIZONS" in text and "score_pick" in text)
    rows.append(Check(
        "forward_return_caliber", CAT_MAIN, "收益口径可复算",
        "pipeline/forward_score.py 提供入场/出场/持有期与成本口径（台账本身不落结算字段）",
        PASS if caliber_ok else MISSING, str(score),
        "" if caliber_ok else "pipeline/forward_score.py（score_pick / DEFAULT_HORIZONS 缺失）",
        "现算：5/10/20 交易日，单边 0.25%；records[*].settlement / nav 不在台账 schema" if caliber_ok else "",
    ))
    return rows


# ── 判决指标：holdout 月度揭封 ──────────────────────────────────────────────

def _latest_holdout_result(root: Path) -> tuple[Path | None, Any | None, str | None]:
    sealed = root / "data" / "holdout" / "sealed"
    files = sorted(sealed.glob("result_*.json"))
    if not files:
        return None, None, "data/holdout/sealed/result_*.json 不存在"
    latest = files[-1]
    data, err = _read_json(latest)
    return latest, data, err


_CONCLUSION_RE = re.compile(r"^\s*[-*]?\s*结论\s*[:：]\s*(?P<value>.*)$")
_DEATH_RE = re.compile(r"^\s*[-*]?\s*死因\s*[:：]\s*(?P<value>.*)$")


def _report_verdict(text: str) -> str | None:
    """从月度报告正文抽「结论」行（只认行首字段，避免把前言里「勿引用其结论」当真）。

    不通过优先：一条结论里同时出现「不通过…通过」时按 fail 读。
    """
    conclusion = ""
    for line in text.splitlines():
        m = _CONCLUSION_RE.match(line)
        if m and m.group("value").strip():
            conclusion = m.group("value")
            break
    if not conclusion:
        return None
    if "不通过" in conclusion or "fail" in conclusion.lower():
        return "fail"
    if "通过" in conclusion or "pass" in conclusion.lower():
        return "pass"
    return None


def _death_cause_text(text: str) -> str:
    for line in text.splitlines():
        m = _DEATH_RE.match(line)
        if m and m.group("value").strip():
            return m.group("value").strip()
    return ""


def check_holdout(root: Path) -> list[Check]:
    rows: list[Check] = []
    result_path, data, err = _latest_holdout_result(root)
    if result_path is None or not isinstance(data, dict):
        for cid, item, req, src in (
            ("holdout_result_file", "封存结果文件", "data/holdout/sealed/result_<month>.json 存在且可解析", "data/holdout/sealed/result_*.json"),
            ("holdout_verdict_fields", "通过/不通过 + 死因字段", "month/verdict/death_cause 齐全；fail 必须带非空 death_cause", "data/holdout/sealed/result_*.json"),
            ("holdout_monthly_report", "月度揭封报告", "reports/holdout_<month>.md 存在且结论与封存件一致", "reports/holdout_<month>.md"),
            ("holdout_seal_hash", "封存哈希可校验", "manifest 条目 sha256 与结果文件字节一致", "data/holdout/sealed/manifest.json"),
            ("holdout_month_cadence", "月度周期（每月 1 号）", "result month 与文件名一致、evaluated_at 在同月", "data/holdout/sealed/result_*.json"),
            ("holdout_reveal_flag", "揭封状态字段", "manifest 条目带 revealed 布尔", "data/holdout/sealed/manifest.json"),
        ):
            rows.append(Check(cid, CAT_VERDICT, item, req, MISSING, src,
                              f"{src}（{err or '无可用结果文件'}）"))
        return rows

    month = str(data.get("month") or "")
    verdict = str(data.get("verdict") or "").lower()
    death = str(data.get("death_cause") or "").strip()
    mtime = datetime.fromtimestamp(result_path.stat().st_mtime).isoformat(timespec="seconds")
    rows.append(Check(
        "holdout_result_file", CAT_VERDICT, "封存结果文件",
        "data/holdout/sealed/result_<month>.json 存在且可解析",
        PASS, str(result_path), "", f"month={month or '-'}｜mtime={mtime}",
    ))

    field_missing = [f for f in ("month", "verdict", "death_cause") if f not in data]
    verdict_ok = verdict in ("pass", "fail")
    if not field_missing and verdict_ok and (verdict == "pass" or death):
        h2_status, h2_missing = PASS, ""
    else:
        h2_status = MISSING
        bits = []
        if field_missing:
            bits.append("缺字段 " + "、".join(field_missing))
        if not verdict_ok:
            bits.append(f"verdict={data.get('verdict')!r} 不在 pass/fail")
        if verdict == "fail" and not death:
            bits.append("fail 但 death_cause 为空")
        h2_missing = "data/holdout/sealed/" + result_path.name + "（" + "；".join(bits) + "）"
    rows.append(Check(
        "holdout_verdict_fields", CAT_VERDICT, "通过/不通过 + 死因字段",
        "month/verdict/death_cause 齐全；verdict∈{pass,fail}；fail 必须带非空 death_cause",
        h2_status, str(result_path), h2_missing,
        f"verdict={verdict or '-'}｜death_cause={'非空' if death else '空'}",
    ))

    report = root / "reports" / f"holdout_{month}.md"
    rtext, rerr = _read_text(report) if month else (None, "result 缺 month")
    if rtext is None:
        rows.append(Check(
            "holdout_monthly_report", CAT_VERDICT, "月度揭封报告",
            "reports/holdout_<month>.md 存在，结论与封存件 verdict 一致；fail 带死因",
            MISSING, str(report), f"{report}（{rerr}）",
        ))
    else:
        reported = _report_verdict(rtext)
        mismatch = reported is not None and verdict_ok and reported != verdict
        miss: list[str] = []
        if reported is None:
            miss.append("报告无「结论：通过/不通过」行")
        elif mismatch:
            miss.append(f"报告结论={reported} 与封存件 verdict={verdict} 相反")
        if reported == "fail" and not _death_cause_text(rtext):
            miss.append("报告 fail 但无「死因：」内容")
        rows.append(Check(
            "holdout_monthly_report", CAT_VERDICT, "月度揭封报告",
            "reports/holdout_<month>.md 存在，结论与封存件 verdict 一致；fail 带死因",
            PASS if not miss else MISSING, str(report),
            "" if not miss else f"{report}「结论」行（" + "；".join(miss) + "）",
            f"报告结论={reported or '-'}｜封存 verdict={verdict or '-'}｜mtime={datetime.fromtimestamp(report.stat().st_mtime).isoformat(timespec='seconds')}",
        ))

    manifest_path = root / "data" / "holdout" / "sealed" / "manifest.json"
    manifest, merr = _read_json(manifest_path)
    entry = None
    if isinstance(manifest, dict):
        entry = next(
            (e for e in (manifest.get("entries") or [])
             if isinstance(e, dict) and e.get("artifact") == result_path.name),
            None,
        )
    if entry is None or not isinstance(entry.get("sha256"), str):
        rows.append(Check(
            "holdout_seal_hash", CAT_VERDICT, "封存哈希可校验",
            "manifest 有该文件条目且 sha256 与文件字节一致",
            MISSING, str(manifest_path),
            f"{manifest_path} entries[artifact={result_path.name}].sha256（{merr or '无匹配条目'}）",
        ))
    else:
        import hashlib
        actual = hashlib.sha256(result_path.read_bytes()).hexdigest()
        match = actual == entry.get("sha256")
        rows.append(Check(
            "holdout_seal_hash", CAT_VERDICT, "封存哈希可校验",
            "manifest 有该文件条目且 sha256 与文件字节一致",
            PASS if match else MISSING, str(manifest_path),
            "" if match else f"{manifest_path} entries[artifact={result_path.name}].sha256（记录 {entry.get('sha256')[:12]}≠实际 {actual[:12]}）",
            f"sha256 {actual[:12]}…｜size {entry.get('size_bytes')}",
        ))

    stamp = _parse_dt((data.get("meta") or {}).get("evaluated_at"))
    month_of_file = result_path.stem.replace("result_", "")
    consistent = month == month_of_file and stamp is not None and stamp.strftime("%Y-%m") == month
    if consistent and stamp.day == 1:
        cad_status, cad_missing = PASS, ""
        cad_evidence = f"evaluated_at={stamp.isoformat()}（1 号）"
    elif consistent:
        cad_status, cad_missing = UNKNOWN, "调度时刻（每月 1 号）无法只由产物判定"
        cad_evidence = f"evaluated_at={stamp.isoformat()}（非 1 号；月/文件一致）"
    else:
        cad_status = MISSING
        cad_missing = "data/holdout/sealed/" + result_path.name + "（month 与文件名/evaluated_at 月份不一致）"
        cad_evidence = f"month={month or '-'}｜file={month_of_file}｜evaluated_at={(stamp.isoformat() if stamp else '-')}"
    rows.append(Check(
        "holdout_month_cadence", CAT_VERDICT, "月度周期（每月 1 号）",
        "result month 与文件名一致、evaluated_at 落在同一月；揭封日是否为 1 号",
        cad_status, str(result_path), cad_missing, cad_evidence,
    ))

    reveal = entry.get("revealed") if isinstance(entry, dict) else None
    rows.append(Check(
        "holdout_reveal_flag", CAT_VERDICT, "揭封状态字段",
        "manifest 条目带 revealed 布尔（可见性靠它，不靠文件权限）",
        PASS if isinstance(reveal, bool) else MISSING, str(manifest_path),
        "" if isinstance(reveal, bool) else f"{manifest_path} entries[artifact={result_path.name}].revealed",
        f"revealed={reveal}" if isinstance(reveal, bool) else "",
    ))
    return rows


# ── 工程指标 ────────────────────────────────────────────────────────────────

def _latest_run_reports(root: Path) -> Path | None:
    base = root / "data" / "reports" / "qwen_tuning" / "self_train"
    if not base.is_dir():
        return None
    runs = sorted((p for p in base.glob("run_*") if (p / "reports").is_dir()), reverse=True)
    return runs[0] / "reports" if runs else None


def _reports_stats(directory: Path) -> dict[str, Any]:
    numbers: dict[int, list[str]] = {}
    empty: list[str] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        m = _ROUND_RE.match(path.name)
        if not m:
            continue
        numbers.setdefault(int(m.group(1)), []).append(path.name)
        if path.stat().st_size == 0:
            empty.append(path.name)
    missing = [n for n in range(1, max(numbers) + 1) if n not in numbers] if numbers else []
    duplicates = {n: names for n, names in numbers.items() if len(names) > 1}
    total = len(numbers) + len(missing)
    rate = len(numbers) / total if total else 1.0
    return {"files": len(numbers), "missing": missing, "empty": empty,
            "duplicates": duplicates, "rate": rate}


def _journal_rows(path: Path) -> list[dict[str, Any]]:
    text, _ = _read_text(path)
    rows: list[dict[str, Any]] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _test_baseline_ok(root: Path) -> tuple[bool, str]:
    data, err = _read_json(root / "ops" / "test_baseline_baseline.json")
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        return False, err or "白名单不是含 entries 的 JSON 对象"
    for i, entry in enumerate(data["entries"]):
        if not isinstance(entry, dict) or not all(k in entry for k in ("nodeid", "reason", "registered")):
            return False, f"entries[{i}] 缺 nodeid/reason/registered"
    return True, f"{len(data['entries'])} 条已登记失败"


def check_engineering(root: Path, now: datetime) -> list[Check]:
    rows: list[Check] = []
    cache = root / ".pytest_cache" / "v" / "cache"
    nodeids, nerr = _read_json(cache / "nodeids")
    lastfailed, lerr = _read_json(cache / "lastfailed")
    baseline_ok, baseline_note = _test_baseline_ok(root)
    collected = len(nodeids) if isinstance(nodeids, list) else None
    failed = len([k for k, v in lastfailed.items() if v]) if isinstance(lastfailed, dict) else None
    collect_ok = isinstance(nodeids, list) and isinstance(lastfailed, dict) and baseline_ok
    rows.append(Check(
        "tests_collectable", CAT_ENG, "测试集合与失败集可读",
        ".pytest_cache nodeids / lastfailed 与失败白名单均可解析",
        PASS if collect_ok else MISSING, str(cache),
        "" if collect_ok else f"{cache}（nodeids:{nerr or 'ok'}；lastfailed:{lerr or 'ok'}；白名单:{baseline_note}）",
        f"collected={collected}｜lastfailed={failed}｜{baseline_note}",
    ))

    health_path = root / "data" / "logs" / "system_health.json"
    health, herr = _read_json(health_path)
    tests = health.get("tests") if isinstance(health, dict) else None
    pass_ok = isinstance(tests, dict) and isinstance(tests.get("passed"), int) and isinstance(tests.get("total"), int)
    rows.append(Check(
        "tests_pass_count", CAT_ENG, "测试通过数落盘",
        "健康快照有持久化 tests.passed / tests.total（缓存只有 collected 与 failed，给不出通过数）",
        PASS if pass_ok else MISSING, str(health_path),
        "" if pass_ok else f"{health_path} → tests.passed / tests.total（当前无 tests 段）",
        f"passed={tests.get('passed')} / total={tests.get('total')}" if pass_ok else
        f"collected={collected}｜lastfailed={failed}（通过数需现场跑 pytest，未落盘）",
    ))

    run_reports = _latest_run_reports(root)
    if run_reports is None:
        rows.append(Check(
            "reports_completeness", CAT_ENG, "报告完整率",
            "夜训 run 目录 round_N.md 编号连续性可算",
            MISSING, "data/reports/qwen_tuning/self_train/run_*/reports",
            "data/reports/qwen_tuning/self_train/run_*/reports（没有可扫的 run 目录）",
        ))
    else:
        stats = _reports_stats(run_reports)
        rows.append(Check(
            "reports_completeness", CAT_ENG, "报告完整率",
            "夜训 run 目录 round_N.md 编号连续性可算",
            PASS, str(run_reports), "",
            f"完整率 {stats['rate']:.1%}｜文件 {stats['files']}｜缺号 {len(stats['missing'])}｜空文件 {len(stats['empty'])}｜重号 {len(stats['duplicates'])}",
        ))

    journal = root / "data" / "logs" / "journal.jsonl"
    jrows = _journal_rows(journal) if journal.exists() else []
    warn_rows = [r for r in jrows if r.get("action") in ("warn", "error")]
    merged = [r for r in warn_rows if MERGED_TAG in str(r.get("detail") or "")]
    merged_orig = sum(int(m.group(1)) for r in merged for m in [_MERGED_RE.search(str(r.get("detail") or ""))] if m)
    state, serr = _read_json(root / "data" / "logs" / "journal.dedup.json")
    pending = 0
    if isinstance(state, dict) and isinstance(state.get("entries"), dict):
        pending = sum(max(0, int(e.get("count", 1)) - 1) for e in state["entries"].values() if isinstance(e, dict))
    suppressed = max(0, merged_orig - len(merged)) + pending
    original = len(warn_rows) + suppressed
    rate = suppressed / original if original else None
    dedupe_ok = journal.exists() and isinstance(state, dict)
    rows.append(Check(
        "breaker_alarm_dedupe", CAT_ENG, "告警/熔断去重率",
        "journal warn/error 的「已合并 xN」与冷却状态可算被抑制条数",
        PASS if dedupe_ok else MISSING, str(journal),
        "" if dedupe_ok else f"{journal} / data/logs/journal.dedup.json（{serr or '冷却状态缺失'}）",
        (f"落盘 {len(warn_rows)}｜合并回填 {suppressed}（收口行 {len(merged)}，待收口 {pending}）"
         f"｜去重率 {rate:.1%}" if rate is not None else "无 warn/error 记录，分母为 0"),
    ))

    ports = health.get("ports") if isinstance(health, dict) else None
    if isinstance(ports, dict) and all(k in ports for k in SERVICES):
        down = [name for name in SERVICES if not ports.get(name)]
        rows.append(Check(
            "service_alive", CAT_ENG, "服务存活率",
            "system_health.ports 三个服务布尔字段齐全",
            PASS, str(health_path), "",
            f"{len(SERVICES) - len(down)}/{len(SERVICES)} 在听" + (f"｜掉线 {'/'.join(down)}" if down else ""),
        ))
    else:
        rows.append(Check(
            "service_alive", CAT_ENG, "服务存活率",
            "system_health.ports 三个服务布尔字段齐全",
            MISSING, str(health_path),
            f"{health_path} → ports.{'/'.join(SERVICES)}（{herr or '字段缺失'}）",
        ))

    ts = _parse_dt(health.get("ts")) if isinstance(health, dict) else None
    age = (now - ts).total_seconds() if ts is not None else None
    fresh_ok = age is not None and 0 <= age <= HEALTH_FRESH_SECONDS
    rows.append(Check(
        "health_snapshot_fresh", CAT_ENG, "健康快照新鲜度",
        f"system_health.ts 距现在 ≤{HEALTH_FRESH_SECONDS}s（过期则存活率不可信）",
        PASS if fresh_ok else UNKNOWN, str(health_path),
        "" if fresh_ok else f"{health_path} → ts（{'缺失' if ts is None else f'已过期 {age/60:.0f} 分钟'}）",
        f"ts={ts.isoformat() if ts else '-'}｜age={age:.0f}s" if age is not None else "",
    ))
    return rows


def run_checks(root: Path, today: date | None = None, now: datetime | None = None) -> list[Check]:
    today = today or date.today()
    now = now or datetime.now()
    return check_forward(root) + check_holdout(root) + check_engineering(root, now)


# ── 输出 ────────────────────────────────────────────────────────────────────

def summarize(checks: Iterable[Check]) -> dict[str, int]:
    counts = {PASS: 0, MISSING: 0, UNKNOWN: 0}
    for c in checks:
        counts[c.status] = counts.get(c.status, 0) + 1
    return counts


def render(checks: list[Check], root: Path, now: datetime) -> str:
    counts = summarize(checks)
    lines = [
        f"AUTONOMY §2 判据机器可检性体检｜{root}｜{now.isoformat(timespec='seconds')}",
        f"汇总：PASS {counts[PASS]} / MISSING {counts[MISSING]} / UNKNOWN {counts[UNKNOWN]}",
        "",
    ]
    for category in (CAT_MAIN, CAT_VERDICT, CAT_ENG):
        lines.append(f"== {category} ==")
        for c in [x for x in checks if x.category == category]:
            lines.append(f"[{c.status:<7}] {c.id}｜{c.item}")
            lines.append(f"    判据：{c.requirement}")
            if c.evidence:
                lines.append(f"    现状：{c.evidence}")
            if c.missing:
                lines.append(f"    缺口：{c.missing}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AUTONOMY §2 判据机器可检性体检（只读，不放行晋升）")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--today", default=None, help="YYYY-MM-DD，仅用于固定日期口径")
    ap.add_argument("--now", default=None, help="ISO 时间，测试/演练用")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = ap.parse_args(argv)

    root = Path(args.root)
    now = datetime.fromisoformat(args.now) if args.now else datetime.now()
    today = date.fromisoformat(args.today) if args.today else now.date()
    checks = run_checks(root, today=today, now=now)
    counts = summarize(checks)

    if args.json:
        payload = {
            "generated_at": now.isoformat(timespec="seconds"),
            "root": str(root),
            "summary": counts,
            "checks": [asdict(c) for c in checks],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render(checks, root, now), end="")

    if counts[MISSING]:
        return 1
    if counts[UNKNOWN]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
