"""tests/test_forward_record_field_check.py — q-306 字段对账准备件

夜间 22:30 落第一条真实快照后，`input_summary` 只能靠人肉 diff 的话，抄错字段
（比如 ranking_version 写成 05 号的、valid 抄成夹具的 38）会以"自洽的错"混进哈希。
这里把「记录 vs 归档原件」的比较固化成函数，并用临时归档造出 全对 / 缺字段 / 不一致
三种样本，保证首晚那条命令不是空跑。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "forward_record_field_check", ROOT / "scripts" / "forward_record_field_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()

GOOD_META = {
    "signal_date": "2026-12-04",
    "point_in_time_complete": True,
    "ranking_version": "v4.0-rank",
    "ranking_frozen_on": "2026-12-04",
}
GOOD_STATS = {"valid": 4984}
GOOD_SUMMARY = {
    "signal_date": "2026-12-04",
    "point_in_time_complete": True,
    "ranking_version": "v4.0-rank",
    "ranking_frozen_on": "2026-12-04",
    "valid_candidates": 4984,
}


def _payload(meta=None, stats=None):
    return {"evaluation_metadata": meta if meta is not None else dict(GOOD_META),
            "stats": stats if stats is not None else dict(GOOD_STATS)}


def _record(summary=None):
    return {
        "trade_date": "2026-12-04",
        "predicted_at": "2026-12-04T22:31:00+08:00",
        "source_archive": "2026-12-04_204049_064526",
        "predictions_status": "ok",
        "input_summary": dict(summary if summary is not None else GOOD_SUMMARY),
    }


def _write_ledger(path: Path, records) -> Path:
    path.write_text(json.dumps({"version": 1, "records": list(records)}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _write_archive(selections: Path, name: str, payload) -> None:
    directory = selections / name
    directory.mkdir(parents=True)
    (directory / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_compare_fields_all_match():
    assert mod.compare_fields(_record(), _payload()) == []


def test_compare_fields_missing_in_record():
    summary = dict(GOOD_SUMMARY)
    summary.pop("ranking_version")
    findings = mod.compare_fields(_record(summary), _payload())
    assert [f for f in findings if f["kind"] == "MISSING" and f["side"] == "record"] == [
        {"field": "ranking_version", "kind": "MISSING", "side": "record",
         "record": None, "archive": "v4.0-rank"}]


def test_compare_fields_mismatch():
    summary = dict(GOOD_SUMMARY, valid_candidates=38)   # 夹具的 38 冒充全市场
    findings = mod.compare_fields(_record(summary), _payload())
    assert findings == [{"field": "valid_candidates", "kind": "MISMATCH", "side": "both",
                         "record": 38, "archive": 4984}]


def test_compare_fields_type_only_diff_is_mismatch():
    summary = dict(GOOD_SUMMARY, valid_candidates="4984")  # 字符串 vs 整数也要红
    assert mod.compare_fields(_record(summary), _payload())[0]["kind"] == "MISMATCH"


def test_compare_fields_archive_unreadable():
    findings = mod.compare_fields(_record(), None)
    assert len(findings) == len(mod.FIELD_MAP)
    assert {f["kind"] for f in findings} == {"MISSING"}
    assert {f["side"] for f in findings} == {"archive"}


def test_check_record_warns_on_fixture_source(tmp_path):
    payload = _payload(stats={"valid": 38, "guards_skipped": True})
    _write_archive(tmp_path, "2026-12-04_215853_654238", payload)
    record = dict(_record(dict(GOOD_SUMMARY, valid_candidates=38)), source_archive="2026-12-04_215853_654238")
    result = mod.check_record(record, tmp_path)
    assert result["findings"] == []
    assert any("guards_skipped" in w for w in result["warns"])


def test_check_record_missing_archive_dir(tmp_path):
    result = mod.check_record(_record(), tmp_path)
    assert len(result["findings"]) == len(mod.FIELD_MAP)
    assert all(f["side"] == "archive" for f in result["findings"])


def test_main_pass_end_to_end(tmp_path, capsys):
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [_record()])
    _write_archive(tmp_path / "selections", "2026-12-04_204049_064526", _payload())
    rc = mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "selections")])
    assert rc == 0
    assert "PASS" in capsys.readouterr().out


def test_main_fail_end_to_end(tmp_path):
    record = _record(dict(GOOD_SUMMARY, signal_date="2026-12-03"))
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    _write_archive(tmp_path / "selections", "2026-12-04_204049_064526", _payload())
    rc = mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "selections")])
    assert rc == 1


def test_main_cannot_run_without_date(tmp_path):
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [_record()])
    rc = mod.main(["--date", "2026-12-07", "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "selections")])
    assert rc == 2


def test_main_json_mode(tmp_path, capsys):
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [_record()])
    _write_archive(tmp_path / "selections", "2026-12-04_204049_064526", _payload())
    rc = mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "selections"), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True and payload["missing"] == 0 and payload["mismatch"] == 0


# ── q-576：契约（input_summary.contract）也要被审计看见 ─────────────────────────
def _contract(name="selection_v1", sig_src="evaluation_metadata", pit_src="evaluation_metadata",
              problems=None):
    return {"name": name, "signal_date_source": sig_src,
            "point_in_time_complete_source": pit_src, "problems": list(problems or [])}


def _record_with_contract(contract, summary_over=None):
    record = _record(summary_over)
    record["input_summary"]["contract"] = contract
    return record


def test_contract_absent_is_warn_not_failure(tmp_path, capsys):
    """老记录（早于 q-568）没有 contract 键：值仍照比，但不算失败，只 WARN。"""
    assert "contract" not in _record()["input_summary"]
    assert [f["kind"] for f in mod.audit_contract(_record(), _payload())] == ["CONTRACT_ABSENT"]
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [_record()])
    _write_archive(tmp_path / "selections", "2026-12-04_204049_064526", _payload())
    rc = mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "selections")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "contract 缺失" in out


def test_contract_problem_fails_even_when_field_values_match(tmp_path, capsys):
    """contract.problems 非空 = 记录自报降级，哪怕五个字段都能对上也要判 FAIL。"""
    record = _record_with_contract(_contract(problems=["signal_date_missing_or_invalid=None"]))
    assert [f["kind"] for f in mod.audit_contract(record, _payload())] == ["DEGRADED"]
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    _write_archive(tmp_path / "selections", "2026-12-04_204049_064526", _payload())
    rc = mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "selections")])
    out = capsys.readouterr().out
    assert rc == 1 and "DEGRADED=1" in out
    assert "signal_date_missing_or_invalid=None" in out


def test_contract_provenance_contradiction(tmp_path):
    """契约记「退回目录名」，但归档明明有合法 signal_date → 出处矛盾。"""
    record = _record_with_contract(_contract(sig_src="archive_dir_name"))
    findings = mod.audit_contract(record, _payload())
    assert [(f["kind"], f["field"]) for f in findings] == [
        ("CONTRACT_MISMATCH", "contract.signal_date_source")]
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    _write_archive(tmp_path / "selections", "2026-12-04_204049_064526", _payload())
    assert mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                     "--selections-dir", str(tmp_path / "selections")]) == 1


def test_contract_claims_clean_but_archive_missing_pit(tmp_path):
    """problems=[] 自称干净，但归档缺 point_in_time_complete → 契约与原件不符。"""
    meta = {k: v for k, v in GOOD_META.items() if k != "point_in_time_complete"}
    payload = {"evaluation_metadata": meta, "stats": dict(GOOD_STATS)}
    record = _record_with_contract(_contract(pit_src="absent_default_false"),
                                   dict(GOOD_SUMMARY, point_in_time_complete=False))
    findings = mod.audit_contract(record, payload)
    mismatch = [f for f in findings if f["kind"] == "CONTRACT_MISMATCH"]
    assert any("problems=[]" in f["reason"] for f in mismatch)
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    _write_archive(tmp_path / "selections", "2026-12-04_204049_064526", payload)
    assert mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                     "--selections-dir", str(tmp_path / "selections")]) == 1


def test_contract_clean_passes(tmp_path, capsys):
    record = _record_with_contract(_contract())
    assert mod.audit_contract(record, _payload()) == []
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    _write_archive(tmp_path / "selections", "2026-12-04_204049_064526", _payload())
    rc = mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "selections")])
    out = capsys.readouterr().out
    assert rc == 0 and "PASS" in out
    assert "contract name='selection_v1'" in out


def test_pit_false_from_archive_is_warn_only(tmp_path, capsys):
    """归档自报 pit=False：值一致不算失败，但必须 WARN 出来（硬判归 q-578）。"""
    payload = _payload(meta=dict(GOOD_META, point_in_time_complete=False))
    record = _record_with_contract(_contract(), dict(GOOD_SUMMARY, point_in_time_complete=False))
    _write_archive(tmp_path / "selections", "2026-12-04_204049_064526", payload)
    result = mod.check_record(record, tmp_path / "selections")
    assert result["findings"] == [] and result["contract_findings"] == []
    assert any("point_in_time_complete=False" in w for w in result["warns"])
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    rc = mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "selections"), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["contract_absent"] == 0 and out["degraded"] == 0
    assert out["records"][0]["contract"]["name"] == "selection_v1"


def test_unreadable_archive_still_reports_contract_degradation(tmp_path, capsys):
    """归档读不到时只报记录侧契约问题：DEGRADED 不会被 MISSING 淹没。"""
    record = _record_with_contract(_contract(problems=["signal_date_missing_or_invalid=None"]))
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    (tmp_path / "selections").mkdir()
    assert mod.main(["--date", "2026-12-04", "--ledger", str(ledger),
                     "--selections-dir", str(tmp_path / "selections")]) == 1
    out = capsys.readouterr().out
    assert "DEGRADED=1" in out

