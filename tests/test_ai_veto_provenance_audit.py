"""q-507 forward 台账折算名单可追溯性审计——口径单测（手造 selection.json，不碰生产归档）。"""
import json
from pathlib import Path

import scripts.ai_veto_provenance_audit as audit


def _archive(root: Path, run_id: str, rows, *, guards_skipped=False,
             signal_date="2026-12-04", synthetic=False, flags=None) -> Path:
    """rows: [(code, score), ...]；flags: {code: {...}} 写进对应 consensus 记录。"""
    d = root / "reports" / "selections" / run_id
    d.mkdir(parents=True)
    payload = {
        "evaluation_metadata": {"signal_date": signal_date, "ranking_version": "consensus-v2-tiebreak"},
        "stats": {"guards_skipped": guards_skipped, "valid": len(rows)},
        "consensus": [{"code": c, "name": f"name{c}", "composite_score": s, **(flags or {}).get(c, {})}
                      for c, s in rows],
    }
    if synthetic:
        payload["synthetic_data"] = True
    (d / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def _ledger(root: Path, records) -> Path:
    p = root / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False), encoding="utf-8")
    return p


def _record(source_archive, rows, *, record_flags=None, trade_date="2026-12-04",
            backfill=0, summary_production=None, predictions_status="ok", run_id="r1"):
    """rows: [(code, score)] 写成记录里的 predictions.consensus（字段与 _clean_consensus 一致）。"""
    consensus = [
        {"rank": i + 1, "code": c, "name": f"name{c}", "composite_score": s,
         "strategies": ["BrickChartStrategy"], "industry": "深市主板",
         **((record_flags or {}).get(c, {}))}
        for i, (c, s) in enumerate(rows)
    ]
    summary = {"valid_candidates": 38, "signal_date": trade_date}
    if summary_production is not None:
        summary["source_archive_production"] = summary_production
    return {
        "run_id": run_id, "trade_date": trade_date, "predicted_at": "2026-12-05T19:43:18+08:00",
        "backfill": backfill, "source_archive": source_archive, "predictions_status": predictions_status,
        "input_summary": summary,
        "predictions": {"consensus": consensus, "matched": []},
    }


def _analyze(tmp_path, records):
    ledger = _ledger(tmp_path, records)
    return audit.analyze(ledger, tmp_path / "reports" / "selections")


# ------------------------------------------------------------------ 单测
def test_explainable_when_flags_and_production_source(tmp_path):
    _archive(tmp_path, "2026-12-04_100000", [("000001", 12.4), ("000002", 8.68)],
             flags={"000002": {"industry_overweight": True}})
    rec = _record("2026-12-04_100000",
                  [("000001", 12.4), ("000002", 8.68)],
                  record_flags={"000002": {"industry_overweight": True}},
                  summary_production=True)
    p = _analyze(tmp_path, [rec])
    b = p["records"][0]
    assert b["verdict"] == "explainable" and b["roster_explainable"]
    assert b["missing_fields"] == [] and b["discount_set_covered"]
    assert p["summary"]["n_explainable"] == 1


def test_score_mismatch_with_archive_is_unexplainable(tmp_path):
    _archive(tmp_path, "2026-12-04_100000", [("000001", 12.4)],
             flags={"000001": {"industry_overweight": True}})
    rec = _record("2026-12-04_100000", [("000001", 8.68)], summary_production=True)
    b = _analyze(tmp_path, [rec])["records"][0]
    assert b["verdict"] == "unexplainable"
    assert b["items"][0]["status"] == "score_mismatch"


def test_same_score_but_stripped_flag_is_unexplainable(tmp_path):
    """12-04 实况：000001 记录分 8.68 = 12.4×0.7，但记录没有 industry_overweight 旗标。"""
    _archive(tmp_path, "2026-12-04_100000", [("000001", 8.68)],
             flags={"000001": {"industry_overweight": True}})
    rec = _record("2026-12-04_100000", [("000001", 8.68)], summary_production=True)
    b = _analyze(tmp_path, [rec])["records"][0]
    assert b["verdict"] == "unexplainable"
    assert b["items"][0]["status"] == "missing_discount_evidence"
    assert "industry_overweight" in b["missing_fields"]
    assert b["items"][0]["archive_flags"]["industry_overweight"] is True


def test_non_production_source_and_mismatch(tmp_path):
    _archive(tmp_path, "2026-12-04_100000", [("000001", 12.4), ("000002", 11.0)])   # 生产档
    _archive(tmp_path, "2026-12-04_220000", [("000001", 8.68)], guards_skipped=True)  # 夹具
    rec = _record("2026-12-04_220000", [("000001", 8.68)])
    b = _analyze(tmp_path, [rec])["records"][0]
    assert b["verdict"] == "unexplainable"
    assert "non_production_archive: guards_skipped" in b["blocking_reasons"]
    cmp = b["production_comparison"]
    assert cmp["mismatch"] and cmp["production_archive"] == "2026-12-04_100000"
    assert any("source_archive_differs" in r for r in cmp["reasons"])
    assert any("roster_size" in r for r in cmp["reasons"])


def test_missing_source_archive(tmp_path):
    rec = _record("2099-01-01_000000", [("000001", 8.68)])
    b = _analyze(tmp_path, [rec])["records"][0]
    assert b["verdict"] == "unexplainable"
    assert "source_archive_not_found" in b["blocking_reasons"][0]
    assert b["production_comparison"]["mismatch"]


def test_production_scan_skips_fixture_and_synthetic(tmp_path):
    _archive(tmp_path, "2026-12-04_090000", [("000003", 9.0)], synthetic=True)
    _archive(tmp_path, "2026-12-04_100000", [("000001", 12.4)])
    _archive(tmp_path, "2026-12-04_110000", [("000002", 10.0)], guards_skipped=True)
    prod = audit.production_archive(tmp_path / "reports" / "selections", "2026-12-04")
    assert prod is not None and prod["run_id"] == "2026-12-04_100000"


def test_discount_codes_outside_roster_is_partial(tmp_path):
    rows = [(f"{i:06d}", 12.4) for i in range(40)]
    _archive(tmp_path, "2026-12-04_100000", rows,
             flags={"000035": {"ai_veto": True, "ai_veto_reason": "x"}})
    rec = _record("2026-12-04_100000", rows[:30], summary_production=True)
    b = _analyze(tmp_path, [rec])["records"][0]
    assert b["roster_explainable"] and not b["discount_set_covered"]
    assert b["verdict"] == "partial"
    assert b["discount_codes_absent"] == ["000035"]


def test_repair_candidates_are_three_and_schema_free(tmp_path):
    _archive(tmp_path, "2026-12-04_100000", [("000001", 12.4)])
    rec = _record("2026-12-04_100000", [("000001", 12.4)])
    p = _analyze(tmp_path, [rec])
    ids = {c["id"] for c in p["repair_candidates"]}
    assert ids == {"add_fields", "add_fingerprint", "annotate_only"}
    assert all(c["schema_change"] is False for c in p["repair_candidates"])


def test_render_contains_key_sections(tmp_path):
    _archive(tmp_path, "2026-12-04_100000", [("000001", 8.68)],
             flags={"000001": {"industry_overweight": True}})
    rec = _record("2026-12-04_100000", [("000001", 8.68)])
    p = _analyze(tmp_path, [rec])
    md = audit.render(p)
    assert "可追溯性审计" in md and "逐条记录" in md and "修复候选" in md
    assert "industry_overweight" in md and "unexplainable" in md
    assert "promotion_allowed=false" in md


def test_cli_writes_markdown_and_json(tmp_path):
    _archive(tmp_path, "2026-12-04_100000", [("000001", 12.4)])
    ledger = _ledger(tmp_path, [_record("2026-12-04_100000", [("000001", 12.4)],
                                       summary_production=True)])
    out = tmp_path / "out.md"
    js = tmp_path / "out.json"
    rc = audit.main(["--ledger", str(ledger), "--selections", str(tmp_path / "reports" / "selections"),
                     "--out", str(out), "--json", str(js)])
    assert rc == 0 and out.is_file() and js.is_file()
    assert json.loads(js.read_text(encoding="utf-8"))["summary"]["n_records"] == 1
