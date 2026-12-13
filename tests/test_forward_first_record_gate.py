"""q-520 首条前瞻验收门单测：五类结果 + 预演开关，全部合成台账/归档，不读生产数据。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import forward_first_record_audit as audit  # noqa: E402
import forward_first_record_gate as gate  # noqa: E402

DAY = "2026-12-07"
CODES = ["000001", "000002", "600519"]


def _archive(tmp_path: Path, name: str = f"{DAY}_223000_123456") -> Path:
    d = tmp_path / "selections" / name
    d.mkdir(parents=True)
    (d / "selection.json").write_text(json.dumps({
        "consensus": [{"rank": i + 1, "code": c} for i, c in enumerate(CODES)],
        "matched": [{"rank": i + 1, "code": c} for i, c in enumerate(CODES)],
        "stats": {"guards_skipped": False},
    }, ensure_ascii=False), encoding="utf-8")
    return d


def _record(name: str = f"{DAY}_223000_123456", **over) -> dict:
    rec = {
        "record_type": "daily_forecast_snapshot", "schema_version": 1,
        "run_id": "run-abc", "trade_date": DAY, "predicted_at": f"{DAY}T22:30:00+08:00",
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "deadbeef1234"},
        "backfill": 0, "source_archive": name, "predictions_status": "ok",
        "predictions": {"consensus": [{"rank": i + 1, "code": c} for i, c in enumerate(CODES)],
                        "consensus_count": len(CODES), "matched_count": len(CODES),
                        "matched": [{"rank": i + 1, "code": c} for i, c in enumerate(CODES)]},
        "input_summary": {"valid_candidates": 10, "signal_date": DAY, "point_in_time_complete": True},
    }
    if "predicted_cost" not in over:
        rec["predicted_cost"] = {"basket": {"codes": list(CODES), "consensus_count": len(CODES)},
                                 "basket_size": len(CODES)}
    rec.update(over)
    rec["content_hash"] = gate._content_hash(gate._hash_body(rec))
    return rec


def _ledger(tmp_path: Path, records: list[dict]) -> Path:
    p = tmp_path / "daily_snapshots.json"
    p.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False), encoding="utf-8")
    return p


def test_gate_passes_on_clean_record(tmp_path):
    _archive(tmp_path)
    res = gate.gate_record(_record(), tmp_path / "selections", DAY)
    assert res["verdict"] == "PASS" and res["failed"] == 0
    items = {i["item"]: i for i in res["items"]}
    assert items["predicted_cost.basket"]["ok"]
    assert "逐位一致" in items["predicted_cost.basket"]["detail"]
    assert items["content_hash"]["ok"]


def test_gate_fails_on_missing_predicted_cost(tmp_path):
    _archive(tmp_path)
    rec = _record()
    rec.pop("predicted_cost")
    rec["content_hash"] = gate._content_hash(gate._hash_body(rec))
    res = gate.gate_record(rec, tmp_path / "selections", DAY)
    assert res["verdict"] == "FAIL"
    detail = next(i["detail"] for i in res["items"] if i["item"] == "predicted_cost.basket")
    assert "predicted_cost 缺失" in detail


def test_gate_fails_on_basket_mismatch(tmp_path):
    _archive(tmp_path)
    rec = _record(predicted_cost={"basket": {"codes": CODES[1:]}})
    rec["content_hash"] = gate._content_hash(gate._hash_body(rec))
    res = gate.gate_record(rec, tmp_path / "selections", DAY)
    assert res["verdict"] == "FAIL"
    detail = next(i["detail"] for i in res["items"] if i["item"] == "predicted_cost.basket")
    assert "不一致" in detail


def test_gate_fails_on_broken_hash(tmp_path):
    _archive(tmp_path)
    rec = _record()
    rec["content_hash"] = "0" * 32
    res = gate.gate_record(rec, tmp_path / "selections", DAY)
    assert res["verdict"] == "FAIL"
    detail = next(i["detail"] for i in res["items"] if i["item"] == "content_hash")
    assert "哈希不一致" in detail


def test_gate_fails_on_backfill_fixture(tmp_path):
    _archive(tmp_path)
    rec = _record(backfill=1)
    rec["content_hash"] = gate._content_hash(gate._hash_body(rec))
    res = gate.gate_record(rec, tmp_path / "selections", DAY)
    assert res["verdict"] == "FAIL"
    assert any("backfill" in i["item"] for i in res["items"] if not i["ok"])


def test_gate_fails_on_wrong_date(tmp_path):
    _archive(tmp_path)
    rec = _record(trade_date="2026-12-04")
    rec["content_hash"] = gate._content_hash(gate._hash_body(rec))
    res = gate.gate_record(rec, tmp_path / "selections", DAY)
    assert res["verdict"] == "FAIL"
    assert any(i["item"] == "trade_date" and not i["ok"] for i in res["items"])


# ---------------------------------------------------------------- CLI rc

def test_main_returns_1_when_no_record(tmp_path):
    p = _ledger(tmp_path, [])
    rc = gate.main(["--ledger", str(p), "--selections-dir", str(tmp_path / "selections"), "--date", DAY])
    assert rc == 1


def test_main_returns_2_when_ledger_missing(tmp_path):
    rc = gate.main(["--ledger", str(tmp_path / "nope.json")])
    assert rc == 2


def test_main_rc0_on_clean(tmp_path):
    _archive(tmp_path)
    p = _ledger(tmp_path, [_record()])
    rc = gate.main(["--ledger", str(p), "--selections-dir", str(tmp_path / "selections"), "--date", DAY])
    assert rc == 0


def test_main_rc1_and_expect_fail_ok_on_bad_rows(tmp_path):
    _archive(tmp_path)
    bad1 = _record(backfill=1)
    bad1.pop("predicted_cost")
    bad1["content_hash"] = gate._content_hash(gate._hash_body(bad1))
    bad2 = _record(predicted_cost={"basket": {"codes": CODES[:2]}})
    bad2["content_hash"] = gate._content_hash(gate._hash_body(bad2))
    p = _ledger(tmp_path, [bad1, bad2])
    base = ["--ledger", str(p), "--selections-dir", str(tmp_path / "selections"), "--date", DAY]
    assert gate.main(base) == 1
    assert gate.main(base + ["--expect-fail"]) == 0


def test_expect_fail_rc1_when_gate_is_too_loose(tmp_path):
    _archive(tmp_path)
    p = _ledger(tmp_path, [_record()])
    rc = gate.main(["--ledger", str(p), "--selections-dir", str(tmp_path / "selections"),
                    "--date", DAY, "--expect-fail"])
    assert rc == 1     # 好样本不该被预演判成坏样本


def test_json_output_is_machine_readable(tmp_path, capsys):
    _archive(tmp_path)
    p = _ledger(tmp_path, [_record()])
    gate.main(["--ledger", str(p), "--selections-dir", str(tmp_path / "selections"),
               "--date", DAY, "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["verdict"] == "PASS"
