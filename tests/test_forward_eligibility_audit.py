"""tests/test_forward_eligibility_audit.py — A 级计数防误记审计器（q-697）

守五件事：

1. 每一条判据都有独立坏样本：backfill≠0 / predicted_at 不同日 / 归档跳门禁 /
   valid_candidates 低于池子量级 / consensus<20，单点破坏只出对应那条 reason；
2. 合格样本五类全过，且与生产 ``forward_eligible`` 一致（无 divergence）；
3. 生产口径允许 predicted_at 早于 trade_date，本审计按验收要求同日 —— 差异必须
   显式标 ``divergence``，不许静默把生产口径当 A 级计数；
4. 整本台账汇总（eligible / 生产桶 / 原因计数）与 CLI 退出码（0/1/2/3）；
5. **只读**：跑完审计，台账与归档字节不变。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "forward_eligibility_audit_under_test", ROOT / "scripts" / "forward_eligibility_audit.py")
fea = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fea)

DATE = "2026-12-04"
PROD = f"{DATE}_220000_prod"
FIXTURE = f"{DATE}_215853_654238"


def _archive(selections: Path, name: str, valid: int, *, guards_skipped=False, synthetic=False) -> Path:
    path = selections / name
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "stats": {"valid": valid},
        "evaluation_metadata": {"generated_at": f"{DATE}T22:00:00+08:00", "signal_date": DATE},
        "consensus": [],
    }
    if guards_skipped:
        payload["stats"]["guards_skipped"] = True
    if synthetic:
        payload["synthetic_data"] = True
    (path / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _record(**overrides) -> dict:
    record = {
        "trade_date": DATE,
        "predicted_at": f"{DATE}T22:35:00+08:00",
        "backfill": 0,
        "source_archive": PROD,
        "input_summary": {"valid_candidates": 4800},
        "predictions": {
            "consensus_count": 25,
            "consensus": [{"code": f"60{i:04d}", "rank": i + 1} for i in range(25)],
        },
        "data_cutoff": {"archive_generated_at": f"{DATE}T22:00:00+08:00"},
    }
    record.update(overrides)
    return record


def _codes(result: dict) -> list[str]:
    return [reason["code"] for reason in result["reasons"]]


@pytest.fixture()
def selections(tmp_path: Path) -> Path:
    base = tmp_path / "data" / "reports" / "selections"
    base.mkdir(parents=True)
    _archive(base, PROD, 4800)
    return base


def test_clean_record_is_eligible(selections):
    result = fea.audit_record(_record(), selections, ceiling=4800)
    assert result["eligible"] is True
    assert result["reasons"] == []
    assert result["prod_forward_eligible"] is True
    assert result["divergence"] is False


def test_backfill_nonzero_fails(selections):
    result = fea.audit_record(_record(backfill=1), selections, ceiling=4800)
    assert result["eligible"] is False
    assert "backfill_nonzero" in _codes(result)
    assert result["prod_forward_eligible"] is False


def test_predicted_at_next_day_fails(selections):
    result = fea.audit_record(
        _record(predicted_at="2026-12-05T19:43:18+08:00"), selections, ceiling=4800)
    assert result["eligible"] is False
    assert _codes(result) == ["predicted_at_not_trade_date"]
    assert result["prod_forward_eligible"] is False


@pytest.mark.parametrize("predicted_at", ["", "not-a-date"])
def test_predicted_at_missing_or_invalid_fails(selections, predicted_at):
    result = fea.audit_record(_record(predicted_at=predicted_at), selections, ceiling=4800)
    assert result["eligible"] is False
    assert _codes(result) == ["predicted_at_invalid"]


def test_archive_guards_skipped_fails(tmp_path):
    selections = tmp_path / "data" / "reports" / "selections"
    selections.mkdir(parents=True)
    _archive(selections, FIXTURE, 38, guards_skipped=True)
    _archive(selections, PROD, 4800)
    result = fea.audit_record(
        _record(source_archive=FIXTURE, input_summary={"valid_candidates": 38}, predictions={"consensus_count": 25}),
        selections, ceiling=4800,
    )
    assert result["eligible"] is False
    assert "archive_guards_skipped" in _codes(result)
    assert "valid_candidates_below_pool" in _codes(result)


def test_archive_synthetic_fails(tmp_path):
    selections = tmp_path / "data" / "reports" / "selections"
    selections.mkdir(parents=True)
    _archive(selections, f"{DATE}_synthetic", 4800, synthetic=True)
    result = fea.audit_record(
        _record(source_archive=f"{DATE}_synthetic"), selections, ceiling=4800)
    assert result["eligible"] is False
    assert _codes(result) == ["archive_synthetic"]


def test_archive_missing_fails(selections):
    result = fea.audit_record(_record(source_archive=f"{DATE}_no_such"), selections, ceiling=4800)
    assert result["eligible"] is False
    assert _codes(result) == ["archive_missing"]


def test_valid_below_pool_floor_fails(tmp_path):
    selections = tmp_path / "data" / "reports" / "selections"
    selections.mkdir(parents=True)
    _archive(selections, f"{DATE}_small_prod", 38)   # 生产但只有 38 只
    _archive(selections, PROD, 4800)
    result = fea.audit_record(
        _record(source_archive=f"{DATE}_small_prod", input_summary={"valid_candidates": 38}),
        selections, ceiling=4800,
    )
    assert result["eligible"] is False
    assert _codes(result) == ["valid_candidates_below_pool"]


def test_pool_unknown_without_ceiling_or_valid(selections):
    no_ceiling = fea.audit_record(_record(), selections, ceiling=None)
    assert "pool_unknown" in _codes(no_ceiling)
    no_valid = fea.audit_record(_record(input_summary={}), selections, ceiling=4800)
    assert "pool_unknown" in _codes(no_valid)


def test_consensus_below_min_fails(selections):
    result = fea.audit_record(
        _record(predictions={"consensus_count": 3, "consensus": [{"code": "600000"}]}),
        selections, ceiling=4800,
    )
    assert result["eligible"] is False
    assert _codes(result) == ["consensus_below_min"]


def test_multiple_reasons_accumulate(selections):
    result = fea.audit_record(
        _record(backfill=1, predicted_at="2026-12-05T21:00:00+08:00",
                predictions={"consensus_count": 1, "consensus": []}),
        selections, ceiling=4800,
    )
    assert result["eligible"] is False
    assert set(_codes(result)) == {
        "backfill_nonzero", "predicted_at_not_trade_date", "consensus_below_min"
    }


def test_earlier_predicted_at_is_divergence_not_silent(selections):
    result = fea.audit_record(
        _record(predicted_at="2026-12-01T09:00:00+08:00"), selections, ceiling=4800)
    assert result["eligible"] is False
    assert _codes(result) == ["predicted_at_not_trade_date"]
    assert result["prod_forward_eligible"] is True
    assert result["divergence"] is True
    assert "审计更严" in result["divergence_detail"]


def test_audit_ledger_summary(selections, tmp_path):
    records = [
        _record(),
        _record(backfill=1, source_archive=FIXTURE,
                input_summary={"valid_candidates": 38}, predictions={"consensus_count": 1}),
    ]
    _archive(selections, FIXTURE, 38, guards_skipped=True)
    result = fea.audit_ledger(records, selections)
    summary = result["summary"]
    assert summary["records"] == 2
    assert summary["eligible"] == 1
    assert summary["not_eligible"] == 1
    assert summary["prod_bucket"] == {"forward": 1, "backfill": 1, "mislabelled": 0}
    assert result["records"][0]["prod_bucket"] == "forward"
    assert result["records"][1]["prod_bucket"] == "backfill"


def test_cli_exit_codes_and_read_only(selections, tmp_path, capsys):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"version": 1, "records": [_record(), _record(backfill=1)]},
                                 ensure_ascii=False), encoding="utf-8")
    digest_before = hashlib.sha256(ledger.read_bytes()).hexdigest()

    rc = fea.main(["--ledger", str(ledger), "--data-dir", str(tmp_path / "data"),
                   "--expect-eligible", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "eligible=TRUE" in out and "eligible=FALSE" in out
    assert "eligible=1 / 2" in out
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == digest_before

    rc = fea.main(["--ledger", str(ledger), "--data-dir", str(tmp_path / "data"),
                   "--expect-eligible", "2"])
    assert rc == 1

    rc = fea.main(["--ledger", str(tmp_path / "missing.json"), "--data-dir", str(tmp_path / "data")])
    assert rc == 2

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    rc = fea.main(["--ledger", str(corrupt), "--data-dir", str(tmp_path / "data")])
    assert rc == 3


def test_pool_ceiling_ignores_skipped_archives(tmp_path):
    selections = tmp_path / "selections"
    selections.mkdir()
    _archive(selections, FIXTURE, 38, guards_skipped=True)
    _archive(selections, PROD, 4800)
    ceiling, skipped = fea.pool_ceiling(selections, DATE)
    assert ceiling == 4800
    assert skipped == 1
