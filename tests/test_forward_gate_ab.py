"""tests/test_forward_gate_ab.py — 22:30 时点闸 A/B 的判据（q-619）

守五件事：
1. 现口径与「同 22:30 闸」在验收要求的两组（同日 09:00 / 同日 22:31）上的三档
   forward / mislabelled / total 各是多少（数字写死，改了口径要显式翻测试）；
2. 边界：22:30:00 放行、22:29:59 拒绝；无时区时间戳按 +08:00；
3. 闸只动同日行：前一日 22:30 预测次日仍算 forward（`same_day_gate`），
   而 `absolute_gate` 会把它一起改判——这是不推荐绝对下界的硬证据；
4. 基口径已判死的记录不再被闸补一个理由（一条记录只有一个死因）；
5. 只读：跑完台账 sha256 不变，`main()` 返回的 `ledger_unchanged` 为真；
   归档时刻扫描能分出「早于 22:30 / 晚于 22:30 / 无 JSON / 跳门禁」。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = __import__("importlib.util", fromlist=["spec_from_file_location"]).spec_from_file_location(
    "forward_gate_ab_under_test", ROOT / "research" / "forward_gate_ab.py")
fga = __import__("importlib.util", fromlist=["module_from_spec"]).module_from_spec(_spec)
sys.modules[_spec.name] = fga
_spec.loader.exec_module(fga)

REAL_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"


def _fixture(fid: str) -> dict:
    return next(f["record"] for f in fga.fixtures() if f["id"] == fid)


def test_boundary_2230_passes_gate():
    assert fga.gate_reason(_fixture("same_day_2230_boundary"), fga.MODE_SAME_DAY) is None
    assert fga.classify(_fixture("same_day_2230_boundary"), fga.MODE_SAME_DAY)[0] == "forward"


def test_one_second_before_gate_is_rejected():
    rec = fga._record("2026-12-04", "2026-12-04T22:29:59+08:00")
    assert fga.classify(rec, fga.MODE_CURRENT)[0] == "forward"
    assert fga.classify(rec, fga.MODE_SAME_DAY)[0] == "mislabelled"


def test_naive_timestamp_is_treated_as_shanghai():
    rec = fga._record("2026-12-04", "2026-12-04T22:31:00")
    assert fga.parse_ts(rec["predicted_at"]).utcoffset().total_seconds() == 8 * 3600
    assert fga.classify(rec, fga.MODE_SAME_DAY)[0] == "forward"


def test_group_0900_three_buckets_both_modes():
    ids = fga.FIXTURE_GROUPS["0900"]
    records = [f["record"] for f in fga.fixtures() if f["id"] in ids]
    current = fga.evaluate(records, fga.MODE_CURRENT)["counts"]
    gated = fga.evaluate(records, fga.MODE_SAME_DAY)["counts"]
    assert current == {"forward": 2, "mislabelled": 0, "backfill": 0, "total": 2}
    assert gated == {"forward": 0, "mislabelled": 2, "backfill": 0, "total": 2}


def test_group_2230_after_three_buckets_both_modes():
    ids = fga.FIXTURE_GROUPS["2230_after"]
    records = [f["record"] for f in fga.fixtures() if f["id"] in ids]
    current = fga.evaluate(records, fga.MODE_CURRENT)["counts"]
    gated = fga.evaluate(records, fga.MODE_SAME_DAY)["counts"]
    assert current == {"forward": 2, "mislabelled": 0, "backfill": 0, "total": 2}
    assert gated == current  # 22:30 之后两条都不动


def test_real_ledger_three_buckets_unchanged_by_gate():
    records = fga.load_records(REAL_LEDGER)
    assert records is not None
    for mode in fga.MODES:
        counts = fga.evaluate(records, mode)["counts"]
        assert counts == {"forward": 0, "mislabelled": 1, "backfill": 1, "total": 2}


def test_same_day_gate_keeps_previous_day_prediction():
    rec = _fixture("prev_day_2230")
    assert fga.classify(rec, fga.MODE_SAME_DAY)[0] == "forward"
    assert fga.classify(rec, fga.MODE_ABSOLUTE)[0] == "mislabelled"


def test_gate_does_not_add_second_reason_for_base_failure():
    rec = _fixture("next_day_mislabelled")
    bucket, why = fga.classify(rec, fga.MODE_SAME_DAY)
    assert bucket == "mislabelled"
    assert "时点闸" not in why  # 日期级已经判死，不该再挂闸的理由


def test_flip_split_separates_right_from_wrong():
    split = fga.flip_split(fga.fixtures(), fga.MODE_SAME_DAY)
    assert split["gate_right"] == ["same_day_0900_contradiction", "same_day_1605"]
    assert split["gate_wrong"] == ["same_day_0900_preopen", "same_day_2159_after_archive"]


def test_archive_bound_gate_kills_only_the_contradiction():
    split = fga.flip_split(fga.fixtures(), fga.MODE_ARCHIVE_BOUND)
    assert split["gate_right"] == ["same_day_0900_contradiction"]
    assert split["gate_wrong"] == []            # 一条都不误伤
    records = [f["record"] for f in fga.fixtures()]
    counts = fga.evaluate(records, fga.MODE_ARCHIVE_BOUND)["counts"]
    assert counts == {"forward": 6, "mislabelled": 2, "backfill": 0, "total": 8}


def test_archive_bound_accepts_record_right_after_its_archive():
    assert fga.classify(_fixture("same_day_2159_after_archive"), fga.MODE_ARCHIVE_BOUND)[0] == "forward"
    # 归档字段缺失时不下判：按时点/日期口径放行，不凭空前置判死
    rec = fga._record("2026-12-04", "2026-12-04T21:00:00+08:00")
    rec["data_cutoff"].pop("archive_generated_at")
    assert fga.classify(rec, fga.MODE_ARCHIVE_BOUND)[0] == "forward"


def test_scan_archive_times_classifies_four_kinds(tmp_path):
    def _archive(name: str, payload: dict | None):
        d = tmp_path / name
        d.mkdir()
        if payload is not None:
            (d / "selection.json").write_text(json.dumps(payload), encoding="utf-8")
        return d

    _archive("2026-12-04_210000", {"generated_at": "2026-12-04T21:00:00+08:00", "stats": {"valid": 1}})
    _archive("2026-12-04_223100", {"generated_at": "2026-12-04T22:31:00+08:00", "stats": {"valid": 1}})
    _archive("2026-12-04_000000", None)
    _archive("2026-12-04_120000",
             {"generated_at": "2026-12-04T12:00:00+08:00",
              "stats": {"guards_skipped": True, "valid": 38}})
    result = fga.scan_archive_times(tmp_path)
    assert result["archives"] == 4
    assert result["timestamp_known"] == 3
    assert result["before_gate"] == 2          # 21:00 与 12:00
    assert result["production_known"] == 2     # 21:00 与 22:31（跳门禁那条不算生产）
    assert result["production_before_gate"] == 1
    rows = {r["archive"]: r for r in result["rows"]}
    assert rows["2026-12-04_000000"]["note"] == "无 selection.json"
    assert rows["2026-12-04_120000"]["production"] is False
    assert rows["2026-12-04_223100"]["before_gate"] is False


def test_main_is_read_only_and_reports_unchanged(tmp_path, capsys):
    before = fga.sha256_of(REAL_LEDGER)
    rc = fga.main(["--ledger", str(REAL_LEDGER), "--json",
                   "--selections", str(tmp_path)])
    assert rc == 0
    assert fga.sha256_of(REAL_LEDGER) == before
    payload = json.loads(capsys.readouterr().out)
    assert payload["ledger_unchanged"] is True
    assert payload["ledger_sha256_before"] == payload["ledger_sha256_after"]


def test_missing_ledger_is_not_a_pass(tmp_path):
    assert fga.main(["--ledger", str(tmp_path / "nope.json")]) == 2
