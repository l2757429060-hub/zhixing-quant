#!/usr/bin/env python3
"""scripts/forward_legacy_record_triage.py — 非 A 级存量记录的处置准备件（q-779）。

为什么需要它：12-04 台账里躺着两条记录，都不算 A 级证据，但处置口径没人写死——
一条是 ``backfill=1`` 的夹具池补录（valid=38 / consensus=1），一条标了 ``backfill=0``
却在 12-05 21:53 才写入（开盘时刻级属"隔天回填"）。「保留 / 标注 / 迁移」三档各有代价：
改写已落盘记录会重算 ``content_hash`` 并打断 chain head，删记录更不行。所以本脚本
只做**取证 + 建议**，一条命令把每条非 A 记录为什么不算 A 级写清，处置留给人拍板。

只判四件事（全程只读：不写台账、不删记录、不迁移、不跑引擎、不写链头）：

1. **backfill 标记**：``backfill!=0`` 直接不算；非法值单列。
2. **时序**：复用 ``scripts/forward_audit_chain.py`` 的开盘时刻级判据
   （``pre_open`` / ``same_day_after_open`` / ``after_trade_date`` / ``unparsable``），
   同一份判据不另写一套，免得报告和审计器各说各话。
3. **归档生成日**：记录 ``data_cutoff.archive_generated_at`` 是否晚于 ``trade_date``。
4. **名单 vs 同日生产归档**：记录 ``predictions.consensus`` 条数与代码，对比同日
   **生产归档**（``scan_source_archives`` 剔掉 ``guards_skipped``/合成）的 consensus；
   首差写法与 ``scripts/forward_day1_recheck.py``（q-773）同口径（``#n a≠b`` / ``长度 a≠b``）。

三档处置建议（**只建议，不执行**）：

* ``migrate_legacy``：旧格式行（缺必备字段但带 ``captured_at``/``source_archive``），
  只有 ``migrate_ledger`` 能把它并入统一口径。
* ``survey_only``：来源归档是夹具池/合成/缺失，或名单和池子量级都对不上当日生产归档——
  只能当抽样观测标注，不许进池子证据。
* ``keep_v1_legacy``：schema 完整、来源就是当日生产归档，只是 backfill/时序标记不当——
  原样留作 v1 存量（改写会重算 content_hash 打断链），统计口径按 ``split_records`` 剔除。

三档之外单列 ``manual_review``：连必备字段都没有、也不是旧格式的行——判不了，不给建议，
避免把坏行硬塞进三档。

对账：与 ``data/logs/forward_audit_head.json`` 的 ``count`` / ``verdict`` / ``chain_status``
逐项比对。rc=0 表示对账一致（不代表台账健康，台账该处置仍处置）；rc=1 表示
链头与实测矛盾（点名差异）；rc=2 参数错；rc=3 台账读不了或含无法识读的行，判不了。

用法::

    .venv\\Scripts\\python.exe scripts/forward_legacy_record_triage.py
    .venv\\Scripts\\python.exe scripts/forward_legacy_record_triage.py --json
    .venv\\Scripts\\python.exe scripts/forward_legacy_record_triage.py --focus 2026-12-04
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_HEAD = ROOT / "data" / "logs" / "forward_audit_head.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"
DEFAULT_REPORT = ROOT / "reports" / "forward_legacy_record_triage_2026.md"
DEFAULT_FOCUS = "2026-12-04"

RC_OK = 0
RC_MISMATCH = 1
RC_BAD_ARG = 2
RC_CANNOT_RUN = 3
VERDICT = {
    RC_OK: "0 CONSISTENT",
    RC_MISMATCH: "1 MISMATCH",
    RC_BAD_ARG: "2 BAD_ARG",
    RC_CANNOT_RUN: "3 CANNOT_RUN",
}

TIER_MIGRATE = "migrate_legacy"
TIER_SURVEY = "survey_only"
TIER_KEEP = "keep_v1_legacy"
TIER_MANUAL = "manual_review"
TIER_LABELS = {
    TIER_MIGRATE: "迁移 migrate_legacy",
    TIER_SURVEY: "标注 survey_only",
    TIER_KEEP: "保留为 v1 存量",
    TIER_MANUAL: "人工重录（判不了）",
}

TIMING_LABELS = {
    "na_backfill": "backfill=1，时序不适用",
    "pre_open": "早于开盘（合格）",
    "same_day_after_open": "同日开盘后写入",
    "after_trade_date": "晚于 trade_date（隔天回填）",
    "unparsable": "时间戳缺失/非法",
    "bad_trade_date": "trade_date 非法",
    "unreadable": "schema 校验不过，时序未判",
}


def _load_sibling(name: str, rel: str):
    """按路径加载同仓脚本（``scripts/`` 不是包，不能直接 import）。"""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _audit_chain():
    """生产审计器模块：时序判据与链头比对只认它，不另写一套。"""
    return _load_sibling("forward_audit_chain_shared", "scripts/forward_audit_chain.py")


def _ledger_module():
    from pipeline import forward_ledger

    return forward_ledger


# ---------------------------------------------------------------- 取证

def codes(items: Any) -> list[str]:
    """名单 → 代码列表（只认 dict 里的 ``code``，与 q-773 复核器一致）。"""
    out: list[str] = []
    for item in items or []:
        if isinstance(item, dict):
            code = str(item.get("code") or "")
            if code:
                out.append(code)
    return out


def first_diff(left: Sequence[str], right: Sequence[str]) -> str:
    """两串名单第一处不同：``#n a≠b``；前缀全同则报长度差。

    写法与 ``scripts/forward_day1_recheck.py``（q-773）逐字符一致，单测交叉核对防漂移。
    """
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return f"#{index + 1} {a}≠{b}"
    return f"长度 {len(left)}≠{len(right)}"


def _date_of(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def archive_facts(name: Any, selections_dir: Path) -> dict[str, Any]:
    """来源归档事实：在不在、什么池子、多少票。``trust`` 是池子可信度的机器码。"""
    facts: dict[str, Any] = {
        "name": name, "path": None, "exists": False,
        "trust": "missing_name" if not name else "not_found",
        "skip_reason": "", "valid": None, "consensus": [],
    }
    if not name:
        return facts
    path = selections_dir / str(name)
    facts["path"] = str(path)
    if not path.is_dir() or not (path / "selection.json").exists():
        return facts
    facts["exists"] = True
    ledger = _ledger_module()
    skip = ledger._archive_skip_reason(path)
    facts["skip_reason"] = skip
    try:
        payload = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # noqa: BLE001 — 读不出就是不可用
        facts["trust"] = f"unreadable:{type(exc).__name__}"
        return facts
    stats = payload.get("stats") or {}
    valid = stats.get("valid")
    facts["valid"] = valid if isinstance(valid, int) and not isinstance(valid, bool) else None
    facts["consensus"] = codes(payload.get("consensus"))
    facts["guards_skipped"] = stats.get("guards_skipped") is True
    facts["synthetic_data"] = bool(payload.get("synthetic_data"))
    if skip.startswith("unreadable"):
        facts["trust"] = "unreadable"
    elif skip == "guards_skipped":
        facts["trust"] = "fixture"
    elif skip:
        facts["trust"] = "synthetic"
    else:
        facts["trust"] = "production"
    return facts


def production_pool(selections_dir: Path, trade_date: str) -> dict[str, Any] | None:
    """同日最新**生产归档**的池子事实；当日没有生产归档返回 None。"""
    ledger = _ledger_module()
    production, _skipped = ledger.scan_source_archives(selections_dir, trade_date)
    if not production:
        return None
    path = production[0]
    try:
        payload = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"name": path.name, "valid": None, "consensus": [], "production_count": len(production)}
    stats = payload.get("stats") or {}
    valid = stats.get("valid")
    return {
        "name": path.name,
        "valid": valid if isinstance(valid, int) and not isinstance(valid, bool) else None,
        "consensus": codes(payload.get("consensus")),
        "production_count": len(production),
    }


def inspect(record: dict[str, Any], index: int, selections_dir: Path,
            audit_rows: dict[int, dict[str, Any]], production: dict[str, Any] | None,
            ) -> dict[str, Any]:
    """单条 schema 合格记录取证 + 处置建议（纯只读，不写任何东西）。"""
    ledger = _ledger_module()
    trade_date = str(record.get("trade_date") or "")
    backfill = record.get("backfill", 0)
    audit = audit_rows.get(index) or {}
    timing = audit.get("timing") or {"kind": "unknown", "detail": "审计器没给判定"}
    consensus = codes((record.get("predictions") or {}).get("consensus"))
    row: dict[str, Any] = {
        "index": index,
        "trade_date": trade_date,
        "predicted_at": record.get("predicted_at"),
        "backfill": backfill,
        "run_id": record.get("run_id"),
        "source_archive": record.get("source_archive"),
        "schema_ok": True,
        "legacy_shaped": False,
        "timing_kind": timing.get("kind"),
        "timing_label": TIMING_LABELS.get(str(timing.get("kind")), str(timing.get("kind"))),
        "timing_detail": timing.get("detail"),
        "audit_problems": list(audit.get("problems") or []),
        "record_consensus_n": len(consensus),
        "record_codes": consensus,
        "record_valid_candidates": (record.get("input_summary") or {}).get("valid_candidates"),
        "production_pool": production,
        "picks_diff": None,
    }

    cutoff = record.get("data_cutoff") or {}
    generated_at = str(cutoff.get("archive_generated_at") or "")
    row["archive_generated_at"] = generated_at or None
    gen_day, trade_day = _date_of(generated_at), _date_of(trade_date)
    row["generated_late"] = (gen_day > trade_day) if (gen_day and trade_day) else None

    archive = archive_facts(record.get("source_archive"), selections_dir)
    row["archive"] = {k: v for k, v in archive.items() if k != "consensus"}
    row["archive"]["consensus_n"] = len(archive["consensus"])
    if production and production.get("consensus") and consensus and consensus != production["consensus"]:
        row["picks_diff"] = first_diff(consensus, production["consensus"])

    row["tier"], row["tier_reason"] = suggest(row, archive)
    return row


def unreadable_row(record: Any, index: int, problem: str, selections_dir: Path) -> dict[str, Any]:
    """schema 校验不过的行：旧格式能认就去 migrate，认不出的只报 manual_review。"""
    ledger = _ledger_module()
    payload = record if isinstance(record, dict) else {}
    consensus = codes((payload.get("predictions") or {}).get("consensus"))
    archive = archive_facts(payload.get("source_archive"), selections_dir)
    legacy = ledger._is_legacy_record(payload)
    row: dict[str, Any] = {
        "index": index,
        "trade_date": str(payload.get("trade_date") or "—"),
        "predicted_at": payload.get("predicted_at") or payload.get("captured_at"),
        "backfill": payload.get("backfill", "—"),
        "run_id": payload.get("run_id") or payload.get("source_archive"),
        "source_archive": payload.get("source_archive"),
        "schema_ok": False,
        "legacy_shaped": legacy,
        "timing_kind": "unreadable",
        "timing_label": TIMING_LABELS["unreadable"],
        "timing_detail": problem,
        "audit_problems": [problem],
        "record_consensus_n": len(consensus),
        "record_codes": consensus,
        "record_valid_candidates": None,
        "production_pool": None,
        "picks_diff": None,
        "archive_generated_at": None,
        "generated_late": None,
    }
    row["archive"] = {k: v for k, v in archive.items() if k != "consensus"}
    row["archive"]["consensus_n"] = len(archive["consensus"])
    if legacy:
        row["tier"] = TIER_MIGRATE
        row["tier_reason"] = f"旧格式行（{problem}）：带 captured_at/source_archive，只有 migrate_ledger 能并入统一口径（本次不执行）"
    else:
        row["tier"] = TIER_MANUAL
        row["tier_reason"] = f"必备字段缺失且无旧格式痕迹（{problem}）：判不了，不给处置建议"
    return row


def suggest(row: dict[str, Any], archive: dict[str, Any]) -> tuple[str, str]:
    """三档建议的固定优先级（写死在代码里，报告照抄，不许临场换口径）。

    1. 池子不可信（夹具/合成/缺失/读不出）或名单与当日生产归档不一致 → survey_only；
    2. 其余 → keep（schema 完整、来源就是当日生产归档）。
    """
    trust = str(archive.get("trust") or "")
    if trust != "production":
        return TIER_SURVEY, (
            f"来源归档不可采信（{trust}）：valid={archive.get('valid')}、"
            f"consensus={len(archive.get('consensus') or [])}，只能当抽样观测，不许进池子证据"
        )
    if row["picks_diff"]:
        return TIER_SURVEY, (
            f"名单与同日生产归档不一致（{row['picks_diff']}）："
            f"{row['record_consensus_n']} 只 vs 生产 "
            f"{len((row['production_pool'] or {}).get('consensus') or [])} 只"
        )
    return TIER_KEEP, (
        "schema 完整、来源为当日生产归档，仅 backfill/时序标记不当："
        "原样留作 v1 存量（改写会重算 content_hash 打断链头），统计按 split_records 剔除"
    )


# ---------------------------------------------------------------- 主流程

def triage(ledger_path: Path, head_path: Path, selections_dir: Path,
           focus_date: str = DEFAULT_FOCUS) -> dict[str, Any]:
    """只读清点：返回逐条证据、三档建议、链头对账与 rc。"""
    ledger = _ledger_module()
    chain = _audit_chain()
    path = Path(ledger_path)
    result: dict[str, Any] = {
        "ledger": str(path),
        "head_file": str(head_path),
        "focus_date": focus_date,
        "exists": path.exists(),
        "corrupt": [],
        "rows": [],
        "focus_rows": [],
        "reconcile": {},
        "diffs": [],
        "rc": RC_CANNOT_RUN,
    }
    if not path.exists():
        result["diffs"] = [f"台账不存在：{path}"]
        result["verdict"] = VERDICT[RC_CANNOT_RUN]
        result["reason"] = "台账不存在，判不了"
        return result

    try:
        raw = ledger._load_raw_ledger(path)
    except Exception as exc:  # noqa: BLE001 — 台账读不了必须判不了，不能当健康
        result["diffs"] = [f"台账读不了：{type(exc).__name__}: {exc}"]
        result["verdict"] = VERDICT[RC_CANNOT_RUN]
        result["reason"] = "台账读不了，判不了"
        return result

    all_records = list(raw.get("records") or [])
    problems = {i: ledger._record_problems(rec) for i, rec in enumerate(all_records)}
    valid_pairs = [(i, rec) for i, rec in enumerate(all_records) if problems[i] is None]

    audited = chain.audit_records([rec for _, rec in valid_pairs])
    audit_rows: dict[int, dict[str, Any]] = {}
    for pos, (orig, _rec) in enumerate(valid_pairs):
        audit_rows[orig] = audited["rows"][pos]
    result["corrupt"] = [{"index": i, "reason": p} for i, p in problems.items() if p]

    production_cache: dict[str, dict[str, Any] | None] = {}
    focus: list[dict[str, Any]] = []
    manual = 0
    for index, record in enumerate(all_records):
        problem = problems[index]
        if problem is not None:
            row = unreadable_row(record, index, problem, selections_dir)
            manual += 1 if row["tier"] == TIER_MANUAL else 0
        else:
            if record.get("backfill", 0) == 0 and ledger.forward_eligible(record):
                continue  # A 级记录不在本件范围
            day = str(record.get("trade_date") or "")
            if day not in production_cache:
                production_cache[day] = production_pool(selections_dir, day) if day else None
            row = inspect(record, index, selections_dir, audit_rows, production_cache[day])
        result["rows"].append(row)
        if row["trade_date"] == focus_date:
            focus.append(row)
    result["focus_rows"] = focus

    # 链头对账：count / verdict / chain_status 三项，逐项点名差异
    hashes = [str(r["hash"]["stored"] or "") for r in audited["rows"]]
    measured_chain = chain.chain_compare(chain.load_head(head_path), hashes)
    measured_verdict = chain.PASS if (not audited["suspicious"] and not result["corrupt"]) else chain.FAIL
    head: dict[str, Any] | None = None
    head_error = ""
    if not Path(head_path).exists():
        head_error = "链头文件不存在"
    else:
        try:
            payload = json.loads(Path(head_path).read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                head = payload
            else:
                head_error = "链头文件根节点不是 JSON 对象"
        except (OSError, ValueError) as exc:
            head_error = f"链头文件读不了：{type(exc).__name__}: {exc}"

    recon = {
        "head": head,
        "head_error": head_error,
        "measured": {
            "count": len(valid_pairs),
            "a_level": audited["a_level"],
            "backfill": audited["backfill"],
            "suspicious": len(audited["suspicious"]),
            "chain_status": measured_chain["status"],
            "chain_detail": measured_chain["detail"],
            "verdict": measured_verdict,
            "raw_rows": len(all_records),
        },
        "non_a": len(result["rows"]),
    }
    diffs: list[str] = []
    count_match = verdict_match = chain_match = False
    if head:
        count_match = int(head.get("count") or -1) == len(valid_pairs)
        verdict_match = str(head.get("verdict") or "") == measured_verdict
        chain_match = str(head.get("chain_status") or "") == measured_chain["status"]
        if not count_match:
            diffs.append(f"count 不符：链头 {head.get('count')} vs 实测 {len(valid_pairs)} 条")
        if not verdict_match:
            diffs.append(f"verdict 不符：链头 {head.get('verdict')} vs 实测 {measured_verdict}")
        if not chain_match:
            diffs.append(f"chain_status 不符：链头 {head.get('chain_status')} vs 实测 {measured_chain['status']}")
    else:
        diffs.append(head_error or "链头缺失")
    if manual:
        diffs.append(f"{manual} 条 schema 不过且非旧格式，判不了")
    recon.update({"count_match": count_match, "verdict_match": verdict_match,
                  "chain_match": chain_match,
                  "consistent": bool(head) and count_match and verdict_match and chain_match})
    result["reconcile"] = recon
    result["diffs"] = diffs

    if manual:
        rc = RC_CANNOT_RUN
        reason = "含无法识读的行，处置判不了：" + "；".join(diffs)
    elif not head:
        rc = RC_MISMATCH
        reason = "链头缺失，对账不成立：" + "；".join(diffs)
    elif recon["consistent"]:
        rc = RC_OK
        reason = (f"对账一致：count={len(valid_pairs)}、verdict={measured_verdict}、"
                  f"chain={measured_chain['status']}；非 A 级 {len(result['rows'])} 条待处置")
    else:
        rc = RC_MISMATCH
        reason = "链头与实测矛盾：" + "；".join(diffs)
    result["rc"] = rc
    result["verdict"] = VERDICT[rc]
    result["reason"] = reason
    return result


# ---------------------------------------------------------------- 输出

def render(result: dict[str, Any], now: str) -> str:
    recon = result["reconcile"]
    measured = recon.get("measured") or {}
    lines = [
        "# 非 A 级存量记录处置准备件（只读取证 + 三档建议）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/forward_legacy_record_triage.py`",
        f"> 生成时间：{now}｜台账 `{result['ledger']}`｜链头 `{result['head_file']}`",
        "> 只读：不写台账、不删记录、不执行迁移、不跑引擎、不写链头。",
        "",
        f"## 结论：{result['verdict']}（rc={result['rc']}）",
        "",
        f"- {result['reason']}",
        "- 待处置清单：" + "、".join(
            f"#{r['index']} {r['trade_date']}→{TIER_LABELS[r['tier']]}" for r in result["rows"]),
        "",
        "## 与链头（forward_audit_head.json）对账",
        "",
        "| 项 | 链头 | 实测 | 一致 |",
        "|---|---|---|---|",
        f"| count | {head_value(recon, 'count')} | {measured.get('count')} | "
        f"{'是' if recon.get('count_match') else '否'} |",
        f"| verdict | {head_value(recon, 'verdict')} | {measured.get('verdict')} | "
        f"{'是' if recon.get('verdict_match') else '否'} |",
        f"| chain_status | {head_value(recon, 'chain_status')} | {measured.get('chain_status')} | "
        f"{'是' if recon.get('chain_match') else '否'} |",
        "",
        f"- 链头更新于 {head_value(recon, 'updated_at')}；实测 A 级 {measured.get('a_level')} 条、"
        f"已标记补录 {measured.get('backfill')} 条、可疑 {measured.get('suspicious')} 条"
        f"（回放 {measured.get('count')} 条 / 原始行 {measured.get('raw_rows')} 条）。",
        f"- 实测链判定：{measured.get('chain_status')}（{measured.get('chain_detail')}）",
    ]
    if recon.get("head_error"):
        lines.append(f"- 链头问题：{recon['head_error']}")
    for diff in result["diffs"]:
        lines.append(f"- 差异：{diff}")

    lines += ["", "## 逐条证据与建议", "",
              "| # | trade_date | predicted_at | backfill | 时序 | 来源归档（池子） | 名单（记录 vs 生产） | 建议 |",
              "|---|---|---|---|---|---|---|---|"]
    for row in result["rows"]:
        archive = row["archive"]
        picks = f"{row['record_consensus_n']}"
        if row.get("production_pool"):
            picks += f" vs {len(row['production_pool'].get('consensus') or [])}"
        lines.append(
            f"| {row['index']} | {row['trade_date']} | {row['predicted_at']} | {row['backfill']} | "
            f"{row['timing_label']} | {archive.get('name')}（{archive.get('trust')}·valid={archive.get('valid')}） | "
            f"{picks} | {TIER_LABELS[row['tier']]} |")

    focus = result.get("focus_rows") or []
    lines += ["", f"## 重点日 {result['focus_date']} 逐条点名", ""]
    if not focus:
        lines.append(f"无 {result['focus_date']} 的非 A 级记录。")
    for row in focus:
        archive = row["archive"]
        lines.append(f"### #{row['index']} run_id `{row['run_id']}`｜{TIER_LABELS[row['tier']]}")
        lines.append("")
        lines.append(f"- backfill：{row['backfill']}"
                     + ("（补录行，不计 A 级）" if row["backfill"] not in (0, False)
                        else "（标了 0，但仍要过时序关）"))
        timing_text = str(row["timing_label"])
        if row["timing_detail"] and row["timing_detail"] != row["timing_label"]:
            timing_text += f"｜{row['timing_detail']}"
        lines.append(f"- 时序：{timing_text}")
        generated = row.get("archive_generated_at")
        if generated:
            tail = ("（晚于 trade_date）" if row.get("generated_late")
                    else "（不晚于 trade_date）" if row.get("generated_late") is False
                    else "（日期读不出）")
        else:
            tail = "（缺字段）"
        lines.append(f"- 归档生成日：{generated or '—'}{tail}")
        lines.append(f"- 来源归档 `{archive.get('name')}`：{archive.get('trust')}，"
                     f"valid={archive.get('valid')}、consensus={archive.get('consensus_n')}"
                     + (f"，skip={archive.get('skip_reason')}" if archive.get("skip_reason") else ""))
        pool = row.get("production_pool")
        if pool:
            lines.append(f"- 同日生产归档 `{pool.get('name')}`：valid={pool.get('valid')}、"
                         f"consensus={len(pool.get('consensus') or [])}"
                         + (f"；名单首差 {row['picks_diff']}" if row["picks_diff"] else "；名单一致"))
        else:
            lines.append("- 同日无生产归档可对（名单量级无法核）")
        if row["audit_problems"]:
            lines.append(f"- 审计器硬伤：{'；'.join(str(p) for p in row['audit_problems'])}")
        lines.append(f"- 建议：**{TIER_LABELS[row['tier']]}**——{row['tier_reason']}")
        lines.append("")

    lines += [
        "## 三档定义与执行边界",
        "",
        f"- `{TIER_KEEP}`（保留为 v1 存量）：schema 完整、来源可追，仅标记不当。"
        "**不迁移、不改写**——改写会重算 `content_hash` 打断 chain head；统计走 `split_records` 剔除。",
        f"- `{TIER_SURVEY}`（标注 survey_only）：池子不可采信（夹具/合成/缺失）或名单与生产归档不一致。"
        "只能在报告里当抽样观测引用，不许进 A 级计数、不许进绩效。",
        f"- `{TIER_MIGRATE}`（迁移 migrate_legacy）：旧格式行缺必备字段。迁移会重算哈希并改写台账，"
        "属 `AUTONOMY §1.3`「删除或覆盖历史数据」范围——**须人工批准后单独执行**，本件只给建议。",
        f"- `{TIER_MANUAL}`：既缺必备字段又无旧格式痕迹，`migrate_legacy` 也救不了，只能人工重录；"
        "单列在这里是为了不把坏行硬塞进三档。",
        "",
        "## 口径说明",
        "",
        "- 时序判据复用 `scripts/forward_audit_chain.py` 的开盘时刻级（09:30 +8），"
        "与 `forward_eligible` 的日期级有意不同：日期级只判「同不同天」，取证要判「开盘前后」。",
        "- 「同日生产归档」取 `scan_source_archives` 剔掉 `guards_skipped`/合成后的最新一份；"
        "夹具池（valid=38）与生产池（valid=4984）不可互换。",
        "- 名单差异写法与 `scripts/forward_day1_recheck.py`（q-773）同口径，单测交叉核对防漂移。",
        "",
    ]
    return "\n".join(lines)


def head_value(recon: dict[str, Any], key: str) -> Any:
    head = recon.get("head") or {}
    value = head.get(key)
    return "—" if value is None else value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="非 A 级台账记录处置准备件（只读）")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--head", default=str(DEFAULT_HEAD))
    parser.add_argument("--selections", default=str(DEFAULT_SELECTIONS))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--focus", default=DEFAULT_FOCUS, help="重点日（逐条点名）")
    parser.add_argument("--json", action="store_true", help="只打机读结果，不写报告")
    parser.add_argument("--no-report", action="store_true", help="不写报告")
    args = parser.parse_args(argv)

    if _date_of(args.focus) is None:
        print(f"[BAD_ARG] --focus 不是合法日期：{args.focus!r}", file=sys.stderr)
        return RC_BAD_ARG

    result = triage(Path(args.ledger), Path(args.head), Path(args.selections), args.focus)
    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")

    if not args.json:
        print(f"[{result['verdict']}] {result['reason']}")
        for row in result["rows"]:
            print(f"  #{row['index']} {row['trade_date']} {row['predicted_at']} "
                  f"backfill={row['backfill']} → {row['tier']}")

    if not args.json and not args.no_report and result["exists"]:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render(result, now), encoding="utf-8")
        print(f"写入 {report}")

    if args.json:
        print(json.dumps({
            "rc": result["rc"], "verdict": result["verdict"], "reason": result["reason"],
            "reconcile": {k: v for k, v in result["reconcile"].items() if k != "head"},
            "diffs": result["diffs"],
            "rows": [{k: r[k] for k in ("index", "trade_date", "predicted_at", "backfill",
                                        "timing_kind", "tier", "picks_diff")}
                     for r in result["rows"]],
        }, ensure_ascii=False))
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
