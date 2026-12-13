"""forward 台账「折算名单」可追溯性审计（q-507，只读）。

问题：``pipeline/stages.py`` 的 ScoreStage 会按 ``ai_veto × 0.3`` /
``industry_overweight × 0.7`` 折算候选名单，但 forward 快照落盘时
``_clean_consensus`` 只保留最终 ``composite_score``，把「是否被折算、为什么被折算」
的证据丢掉了。本脚本只读扫 ``data/reports/forward_ledger`` 与当日 selection.json：

1. 逐条记录核对 ``source_archive`` 的 ai_veto / industry_overweight 集合，
   看记录里能否找到对应旗标（缺哪些字段名）；
2. 把「台账来源档」与「当日最新生产档」（与 ``find_source_archive`` 同口径：
   跳过 guards_skipped / synthetic）并排，指出不一致处；
3. 给出三条修复候选（补字段 / 补指纹 / 只标注），**只报告不实施**。

口径写死：
- 折算集合只认 ``pipeline/stages.py`` 的两个乘数：ai_veto×0.3、industry_overweight×0.7；
  ai_boost×1.2 是加强不是折算，不在本审计范围。
- 名单可解释 = 记录里每个 code 都在来源档里、分数一致，且被折算的 code 在记录里
  带着同旗标（ai_veto 还要带非空 reason）。
- 折算集合可覆盖 = 来源档所有被折算的 code 都出现在记录名单里；缺席的 code 无法
  从记录解释「是被折算压下去还是本来就没进榜」。
- 只读：不写台账、不改 schema、不加字段、不碰 strategy/、不产生收益判断。
  ``promotion_allowed=false``。

运行：
    python scripts/ai_veto_provenance_audit.py
    python scripts/ai_veto_provenance_audit.py --ledger <path> --selections <dir> --out <md>
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"
DEFAULT_OUT = ROOT / "reports" / "ai_veto_provenance_2026.md"
DEFAULT_JSON = ROOT / "reports" / "ai_veto_provenance_2026.json"

# 与 pipeline/stages.py ScoreStage 的折算系数对齐（只审计这两个降权项）
DISCOUNT_FLAGS = (
    ("ai_veto", 0.3, "ai_veto_reason"),
    ("industry_overweight", 0.7, None),
)
PER_ITEM_FIELDS = ("ai_veto", "ai_veto_reason", "industry_overweight")
SCORE_TOL = 1e-9

REPAIR_CANDIDATES = (
    {
        "id": "add_fields",
        "title": "补字段",
        "detail": ("_clean_consensus 增带 ai_veto / ai_veto_reason / industry_overweight，"
                   "input_summary 始终带 source_archive_production；只影响新行，旧行哈希不变"),
        "files": ["pipeline/forward_ledger.py", "tests/test_forward_ledger.py"],
        "affects": "新落盘记录（回填不追溯）",
    },
    {
        "id": "add_fingerprint",
        "title": "补指纹",
        "detail": ("落盘时记 source_roster_sha256（source_archive + 全量 code/score + 折算集合的规范化哈希），"
                   "可复算但不展开明细；档案丢失时只能证明不一致，读不出名字"),
        "files": ["pipeline/forward_ledger.py", "scripts/roster_fingerprint.py"],
        "affects": "新落盘记录；依赖 q-506 的指纹口径",
    },
    {
        "id": "annotate_only",
        "title": "只标注",
        "detail": ("不改 schema 不加字段：给旧行标 provenance_status=unexplainable_legacy，"
                   "A 级证据只从首条 backfill=0 且来源为生产档的记录起算；成本最低、可回滚"),
        "files": ["reports/ai_veto_provenance_2026.md"],
        "affects": "仅审计报告/标注，不碰记录本身",
    },
)


# ------------------------------------------------------------------ 读盘
def load_ledger(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else payload
    return [r for r in (records or []) if isinstance(r, dict)]


def archive_skip_reason(payload: dict[str, Any]) -> str:
    """与 ``pipeline/forward_ledger._archive_skip_reason`` 同口径（本地复制，脚本零依赖）。"""
    stats = payload.get("stats") or {}
    if stats.get("guards_skipped") is True:
        return "guards_skipped"
    meta = payload.get("evaluation_metadata") or {}
    if payload.get("synthetic_data") or meta.get("synthetic") is True:
        return "synthetic"
    return ""


def load_archive(selections_dir: Path, run_id: str | None) -> dict[str, Any] | None:
    """读一档归档；不存在/读不动返回 None（错误原因由调用方按存在性判断）。"""
    if not run_id:
        return None
    path = Path(selections_dir) / str(run_id) / "selection.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    consensus = payload.get("consensus") or []
    meta = payload.get("evaluation_metadata") or {}
    stats = payload.get("stats") or {}
    return {
        "run_id": str(run_id),
        "signal_date": meta.get("signal_date"),
        "guards_skipped": bool(stats.get("guards_skipped")),
        "skip_reason": archive_skip_reason(payload),
        "valid": stats.get("valid"),
        "n_consensus": len(consensus),
        "by_code": {str(c.get("code")): c for c in consensus if isinstance(c, dict)},
        "codes": [str(c.get("code")) for c in consensus if isinstance(c, dict)],
    }


def scan_archives(selections_dir: Path, trade_date: str) -> list[dict[str, Any]]:
    """当日全部归档，按目录名倒序（新→旧）。"""
    base = Path(selections_dir)
    if not base.is_dir():
        return []
    rows = []
    for p in sorted(base.iterdir(), key=lambda x: x.name, reverse=True):
        if not (p.is_dir() and p.name.startswith(f"{trade_date}_") and (p / "selection.json").is_file()):
            continue
        arc = load_archive(base, p.name)
        if arc is not None:
            rows.append(arc)
    return rows


def production_archive(selections_dir: Path, trade_date: str) -> dict[str, Any] | None:
    """当日最新生产档（跳过夹具/合成），对齐 ``find_source_archive`` 口径。"""
    for arc in scan_archives(selections_dir, trade_date):
        if not arc["skip_reason"]:
            return arc
    return None


# ------------------------------------------------------------------ 审计
def discount_sets(arc: dict[str, Any]) -> dict[str, list[str]]:
    """来源档里被 ai_veto×0.3 / industry_overweight×0.7 折算的 code 集合。"""
    out: dict[str, list[str]] = {}
    for flag, _mult, _reason_field in DISCOUNT_FLAGS:
        out[flag] = sorted(str(c.get("code")) for c in arc["by_code"].values() if c.get(flag))
    return out


def audit_item(item: dict[str, Any], arc: dict[str, Any] | None) -> dict[str, Any]:
    """单个记录条目在来源档里能否被解释。"""
    code = str(item.get("code"))
    row: dict[str, Any] = {
        "code": code,
        "name": item.get("name"),
        "record_score": item.get("composite_score"),
        "archive_score": None,
        "record_flags": {f: item.get(f) for f in PER_ITEM_FIELDS},
    }
    if arc is None:
        row.update(status="source_archive_missing", missing_fields=list(PER_ITEM_FIELDS))
        return row
    aitem = arc["by_code"].get(code)
    if aitem is None:
        row.update(status="not_in_archive", missing_fields=[])
        return row
    row["archive_score"] = aitem.get("composite_score")
    score_match = (row["record_score"] is not None and row["archive_score"] is not None
                   and abs(float(row["record_score"]) - float(row["archive_score"])) <= SCORE_TOL)
    if not score_match:
        row.update(status="score_mismatch", missing_fields=[])
        return row

    missing: list[str] = []
    inconsistent: list[str] = []
    for flag, _mult, reason_field in DISCOUNT_FLAGS:
        archive_flag = bool(aitem.get(flag))
        record_flag = item.get(flag)
        if archive_flag:
            if not record_flag:
                missing.append(flag)
            if reason_field and not item.get(reason_field):
                missing.append(reason_field)
        elif record_flag:
            inconsistent.append(flag)
    row["archive_flags"] = {f: bool(aitem.get(f)) for f, _m, _r in DISCOUNT_FLAGS}
    row["missing_fields"] = missing
    if inconsistent:
        row.update(status="flag_inconsistent", inconsistent_flags=inconsistent)
    elif missing:
        row.update(status="missing_discount_evidence")
    else:
        row.update(status="ok")
    return row


def audit_record(record: dict[str, Any], selections_dir: Path) -> dict[str, Any]:
    source = record.get("source_archive")
    arc = load_archive(selections_dir, source)
    consensus = ((record.get("predictions") or {}).get("consensus") or [])
    record_fields = set()
    for item in consensus:
        if isinstance(item, dict):
            record_fields.update(k for k in PER_ITEM_FIELDS if k in item)
    item_rows = [audit_item(it, arc) for it in consensus if isinstance(it, dict)]
    roster_ok = bool(consensus) and all(r["status"] == "ok" for r in item_rows)

    block: dict[str, Any] = {
        "run_id": record.get("run_id"),
        "trade_date": record.get("trade_date"),
        "predicted_at": record.get("predicted_at"),
        "backfill": record.get("backfill"),
        "source_archive": source,
        "predictions_status": record.get("predictions_status"),
        "record_roster_size": len(consensus),
        "record_fields_present": sorted(record_fields),
        "archive": None,
        "items": item_rows,
        "missing_fields": [],
        "blocking_reasons": [],
    }
    missing: list[str] = []
    input_summary = record.get("input_summary") or {}
    if arc is not None:
        for flag, _mult, reason_field in DISCOUNT_FLAGS:
            if any(c.get(flag) for c in arc["by_code"].values()):
                if flag not in record_fields:
                    missing.append(flag)
                if reason_field and reason_field not in record_fields:
                    missing.append(reason_field)
    if "source_archive_production" not in input_summary:
        missing.append("source_archive_production")

    if arc is None:
        block["blocking_reasons"].append(f"source_archive_not_found: {source}")
    else:
        block["source_archive_production"] = not bool(arc["skip_reason"])
        block["archive"] = {
            "signal_date": arc["signal_date"],
            "guards_skipped": arc["guards_skipped"],
            "skip_reason": arc["skip_reason"],
            "valid": arc["valid"],
            "n_consensus": arc["n_consensus"],
            "discount_sets": discount_sets(arc),
        }
        if arc["skip_reason"]:
            block["blocking_reasons"].append(f"non_production_archive: {arc['skip_reason']}")
        if record.get("predictions_status") not in (None, "ok"):
            block["blocking_reasons"].append(f"predictions_status: {record['predictions_status']}")

    discount_codes = set()
    if arc is not None:
        for flag, _m, _r in DISCOUNT_FLAGS:
            discount_codes |= {c for c, v in arc["by_code"].items() if v.get(flag)}
    roster_codes = {r["code"] for r in item_rows}
    covered = discount_codes & roster_codes
    block["discount_codes"] = sorted(discount_codes)
    block["discount_codes_in_record"] = sorted(covered)
    block["discount_codes_absent"] = sorted(discount_codes - roster_codes)
    block["discount_set_covered"] = (not discount_codes) or discount_codes <= roster_codes
    block["roster_explainable"] = roster_ok and not block["blocking_reasons"]
    if not consensus:
        block["blocking_reasons"].append("empty_roster")

    if block["roster_explainable"] and block["discount_set_covered"]:
        block["verdict"] = "explainable"
    elif block["roster_explainable"]:
        block["verdict"] = "partial"
    else:
        block["verdict"] = "unexplainable"
    block["missing_fields"] = sorted(set(missing))
    block["schema_missing_fields"] = [f for f in PER_ITEM_FIELDS if f not in record_fields]
    return block


def compare_with_production(block: dict[str, Any], prod: dict[str, Any] | None,
                            n_production: int = 0) -> dict[str, Any]:
    """台账来源档 vs 当日最新生产档。"""
    cmp: dict[str, Any] = {
        "production_archive": prod["run_id"] if prod else None,
        "production_n_consensus": prod["n_consensus"] if prod else None,
        "n_production_archives": n_production,
        "production_top30": prod["codes"][:30] if prod else [],
        "mismatch": False,
        "reasons": [],
    }
    if prod is None:
        cmp["reasons"].append("no_production_archive")
        cmp["mismatch"] = True
        return cmp
    if block["source_archive"] != prod["run_id"]:
        cmp["mismatch"] = True
        cmp["reasons"].append(f"source_archive_differs: {block['source_archive']} != {prod['run_id']}")
    if block.get("source_archive_production") is False:
        cmp["mismatch"] = True
        cmp["reasons"].append("ledger_source_is_non_production")
    if block["record_roster_size"] != prod["n_consensus"]:
        cmp["mismatch"] = True
        cmp["reasons"].append(
            f"roster_size: record {block['record_roster_size']} vs production {prod['n_consensus']}")
    record_codes = {r["code"] for r in block["items"]}
    cmp["overlap_with_production_top30"] = len(record_codes & set(cmp["production_top30"]))
    cmp["mismatch"] = cmp["mismatch"] or bool(record_codes - set(prod["codes"]))
    return cmp


def score_variants(selections_dir: Path, trade_date: str, codes: list[str]) -> dict[str, list[dict[str, Any]]]:
    """同一 code 在当日全部归档里的取值——用来证明记录分是不是某个折算变体。"""
    out: dict[str, list[dict[str, Any]]] = {c: [] for c in codes}
    for arc in scan_archives(selections_dir, trade_date):
        for code in codes:
            item = arc["by_code"].get(code)
            if item is None:
                continue
            out[code].append({
                "archive": arc["run_id"],
                "production": not arc["skip_reason"],
                "skip_reason": arc["skip_reason"],
                "score": item.get("composite_score"),
                "flags": {f: bool(item.get(f)) for f, _m, _r in DISCOUNT_FLAGS},
            })
    return out


def analyze(ledger_path: Path, selections_dir: Path) -> dict[str, Any]:
    records = load_ledger(ledger_path)
    prod_cache: dict[str, dict[str, Any] | None] = {}
    prod_count: dict[str, int] = {}
    audited = []
    for rec in records:
        block = audit_record(rec, Path(selections_dir))
        date = str(block.get("trade_date"))
        if date not in prod_cache:
            prod_cache[date] = production_archive(Path(selections_dir), date)
            prod_count[date] = sum(
                1 for a in scan_archives(Path(selections_dir), date) if not a["skip_reason"])
        block["production_comparison"] = compare_with_production(
            block, prod_cache[date], prod_count[date])
        audited.append(block)

    # 记录名单里每个 code 在各档归档中的取值（同分不重复列，按档类型聚合）
    codes_by_date: dict[str, set[str]] = {}
    for block in audited:
        codes_by_date.setdefault(str(block["trade_date"]), set()).update(
            r["code"] for r in block["items"])
    for block in audited:
        date = str(block["trade_date"])
        variants = score_variants(Path(selections_dir), date, sorted(codes_by_date[date]))
        block["score_variants"] = {
            code: [{"score": v["score"], "production": v["production"], "archive": v["archive"],
                    "flags": v["flags"]} for v in rows]
            for code, rows in variants.items()
        }

    all_missing = sorted({m for b in audited for m in b["missing_fields"]})
    all_schema_missing = sorted({m for b in audited for m in b.get("schema_missing_fields", [])})
    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "ledger": str(ledger_path),
            "selections_dir": str(selections_dir),
            "promotion_allowed": False,
            "schema": "read-only audit; no schema change, no new fields",
        },
        "records": audited,
        "summary": {
            "n_records": len(audited),
            "n_explainable": sum(1 for b in audited if b["verdict"] == "explainable"),
            "n_partial": sum(1 for b in audited if b["verdict"] == "partial"),
            "n_unexplainable": sum(1 for b in audited if b["verdict"] == "unexplainable"),
            "missing_fields": all_missing,
            "schema_missing_fields": all_schema_missing,
            "n_mismatch_vs_production": sum(
                1 for b in audited if b["production_comparison"]["mismatch"]),
        },
        "repair_candidates": [dict(c, schema_change=False) for c in REPAIR_CANDIDATES],
    }


# ------------------------------------------------------------------ 渲染
def _fmt_score(v: Any) -> str:
    return "—" if v is None else f"{float(v):.2f}"


def render(payload: dict[str, Any]) -> str:
    meta, summary = payload["meta"], payload["summary"]
    lines = [
        "# forward 台账的「折算名单」可追溯性审计：2026-12-04（q-507）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/ai_veto_provenance_audit.py`",
        f"> 生成 {meta['generated_at']}｜只读：不改 schema、不加字段、不碰 strategy/｜"
        "`promotion_allowed=false`",
        "",
        "## 一句话",
        "",
    ]
    if summary["n_records"] == 0:
        lines.append("台账为空，无可审计记录。")
    elif summary["n_explainable"] == summary["n_records"]:
        lines.append(f"{summary['n_records']} 条记录全部可解释：来源档是生产档、"
                     "名单逐码对得上、折算旗标齐全。")
    else:
        lines.append(
            f"{summary['n_records']} 条台账记录里 {summary['n_explainable']} 条可解释、"
            f"{summary['n_partial']} 条部分可解释、{summary['n_unexplainable']} 条不可解释；"
            f"与当日生产档不一致 {summary['n_mismatch_vs_production']} 条；"
            f"证据级缺字段：{', '.join(summary['missing_fields']) or '无'}"
            f"（schema 缺字段：{', '.join(summary.get('schema_missing_fields', [])) or '无'}）。"
        )
    lines += ["", "## 逐条记录", ""]
    for b in payload["records"]:
        mismatch = b["production_comparison"]
        lines += [
            f"### `{b['run_id']}`（trade_date={b['trade_date']}，backfill={b['backfill']}）",
            "",
            f"- 判级：**{b['verdict']}**｜来源档 `{b['source_archive']}`"
            f"（生产档={'是' if b.get('source_archive_production') else '否'}"
            f"，consensus {b['archive']['n_consensus'] if b['archive'] else '—'} 只）"
            f"｜记录名单 {b['record_roster_size']} 只",
            f"- 记录里出现的字段：{', '.join(b['record_fields_present']) or '（无折算旗标字段）'}",
            f"- 缺字段（证据级）：{', '.join(b['missing_fields']) or '无'}",
            f"- 记录 schema 缺字段：{', '.join(b.get('schema_missing_fields', [])) or '无'}",
        ]
        ok_rows = [r for r in b["items"] if r["status"] == "ok"]
        bad_rows = [r for r in b["items"] if r["status"] != "ok"]
        lines.append(f"- 条目级：可解释 {len(ok_rows)} 只"
                     + (f"（{', '.join(r['code'] for r in ok_rows)}）" if ok_rows else "")
                     + f"、不可解释 {len(bad_rows)} 只"
                     + (f"（{'；'.join(r['code'] + ':' + r['status'] for r in bad_rows)}）"
                        if bad_rows else ""))
        if b["blocking_reasons"]:
            lines.append(f"- 阻断原因：{'；'.join(b['blocking_reasons'])}")
        if b["archive"]:
            sets = b["archive"]["discount_sets"]
            lines.append(f"- 来源档折算集合：ai_veto×0.3 {len(sets.get('ai_veto', []))} 只"
                         f"（{', '.join(sets.get('ai_veto', [])[:6]) or '无'}）、"
                         f"industry_overweight×0.7 {len(sets.get('industry_overweight', []))} 只")
            lines.append(f"- 折算码覆盖：记录内 {len(b['discount_codes_in_record'])} 只、"
                         f"缺席 {len(b['discount_codes_absent'])} 只"
                         f"（缺席码在快照里无法区分「被折算」还是「本来没进榜」）")
        lines.append(f"- 与生产档对比：`{mismatch['production_archive']}`"
                     f"（consensus {mismatch['production_n_consensus']} 只），"
                     f"前 30 重合 {mismatch['overlap_with_production_top30']}/30"
                     f"｜不一致 {'是' if mismatch['mismatch'] else '否'}")
        if mismatch["reasons"]:
            lines.append(f"  - {'；'.join(mismatch['reasons'])}")
        if b["items"]:
            lines += ["", "| code | 名称 | 记录分 | 来源档分 | 来源档旗标 | 记录状态 |",
                      "|---|---|---|---|---|---|"]
            for row in b["items"][:12]:
                flags = row.get("archive_flags") or {}
                on = [f for f, v in flags.items() if v]
                lines.append(
                    f"| {row['code']} | {row.get('name') or ''} | {_fmt_score(row['record_score'])} | "
                    f"{_fmt_score(row['archive_score'])} | {('、'.join(on) or '无')} | {row['status']} |")
            if len(b["items"]) > 12:
                lines.append(f"| …其余 {len(b['items']) - 12} 只见 `--json` 明细 | | | | | |")
        variants = b.get("score_variants") or {}
        if variants:
            lines += ["", "同一 code 在当日各档归档里的取值（记录分落在哪个变体）：", "",
                      "| code | 生产档取值 | 夹具/合成档取值 |", "|---|---|---|"]
            for code, rows in variants.items():
                prod = [r for r in rows if r["production"]]
                nonprod = [r for r in rows if not r["production"]]
                def _agg(rs):
                    if not rs:
                        return "—"
                    counts: dict[str, int] = {}
                    for r in rs:
                        key = _fmt_score(r["score"])
                        counts[key] = counts.get(key, 0) + 1
                    return "、".join(f"{k}（{v} 档）" for k, v in sorted(counts.items()))
                lines.append(f"| {code} | {_agg(prod)} | {_agg(nonprod)} |")
        lines.append("")

    lines += ["## 台账档 vs 生产档（不一致处）", "",
              "| 记录 | 台账档 | 台账档是生产档 | 记录名单 | 生产档（最新） | 生产名单 | 前 30 重合 |",
              "|---|---|---|---|---|---|---|"]
    for b in payload["records"]:
        cmp = b["production_comparison"]
        lines.append(
            f"| {b['run_id']} | {b['source_archive']} | "
            f"{'是' if b.get('source_archive_production') else '否'} | {b['record_roster_size']} | "
            f"{cmp['production_archive'] or '—'} | {cmp['production_n_consensus'] or '—'} | "
            f"{cmp['overlap_with_production_top30']}/30 |")
    mismatches = [b for b in payload["records"] if b["production_comparison"]["mismatch"]]
    if mismatches:
        first = mismatches[0]
        cmp = first["production_comparison"]
        lines += ["",
                  f"{len(mismatches)}/{len(payload['records'])} 条记录的来源档与当日最新生产档不一致："
                  f"当日生产档共 {cmp['n_production_archives']} 个，最新为 `{cmp['production_archive']}`"
                  f"（consensus {cmp['production_n_consensus']} 只），而台账绑的是 "
                  f"`{first['source_archive']}`（生产档={'是' if first.get('source_archive_production') else '否'}"
                  f"，consensus {first['archive']['n_consensus'] if first['archive'] else '—'} 只）。"
                  "台账名单规模与生产档对不上，事后仅凭记录无法还原当时到底筛掉了哪些名字。"]
    lines += ["", "## 折算证据缺口", "",
              f"- 证据级缺字段（来源档确实发生了折算、但记录里没有对应证据）："
              f"{', '.join(payload['summary']['missing_fields']) or '无'}；"
              f"schema 级缺字段（记录条目干脆没有这些键）："
              f"{', '.join(payload['summary'].get('schema_missing_fields', [])) or '无'}。"]
    seen_variant: set[tuple[str, str]] = set()
    for b in payload["records"]:
        variants = b.get("score_variants") or {}
        for code, rows in variants.items():
            record_score = next((r["record_score"] for r in b["items"] if r["code"] == code), None)
            same = [r for r in rows if record_score is not None and r["score"] is not None
                    and abs(float(r["score"]) - float(record_score)) <= SCORE_TOL]
            key = (code, _fmt_score(record_score))
            if key in seen_variant:
                continue
            if same and all(not r["production"] for r in same):
                seen_variant.add(key)
                lines.append(
                    f"- `{code}` 的台账分 {_fmt_score(record_score)} 只在非生产档出现"
                    f"（{', '.join(r['archive'] for r in same)}），生产档取值为 "
                    f"{'、'.join(sorted({_fmt_score(r['score']) for r in rows if r['production']}))}；"
                    "记录不写折算旗标，读不出这个分是哪种折算的结果。")
    lines.append("")

    lines += ["## 修复候选（只报告，不改 schema）", "",
              "| 方案 | 做法 | 影响范围 | 代价 |", "|---|---|---|---|"]
    cost = {"add_fields": "新行内容哈希变；旧行不动（不建议回填）",
            "add_fingerprint": "只证一致/不一致，读不出名字；需 q-506 指纹口径",
            "annotate_only": "零 schema 变更；A 级从首条生产档 backfill=0 起算"}
    for c in payload["repair_candidates"]:
        lines.append(f"| {c['title']} | {c['detail']} | {c['affects']} | {cost.get(c['id'], '—')} |")
    lines += [
        "",
        "## 读法 / 边界",
        "",
        "- 本审计只回答「快照能不能解释名单」，不评价名单好坏，也不构成收益判断。",
        "- 折算集合只认 `pipeline/stages.py` 的两条降权（ai_veto×0.3、industry_overweight×0.7）；"
        "ai_boost×1.2 是加强，不在范围。",
        "- 「不可解释」不等于记录造假：它只说明事后仅凭台账复现不了名单，"
        "必须回读 `data/reports/selections/<source_archive>/selection.json`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward 台账折算名单可追溯性审计（q-507，只读）")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--selections", default=str(DEFAULT_SELECTIONS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--json", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)
    payload = analyze(Path(args.ledger), Path(args.selections))
    Path(args.out).write_text(render(payload), encoding="utf-8")
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    s = payload["summary"]
    print(f"records={s['n_records']} explainable={s['n_explainable']} partial={s['n_partial']} "
          f"unexplainable={s['n_unexplainable']} missing_fields={','.join(s['missing_fields']) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
