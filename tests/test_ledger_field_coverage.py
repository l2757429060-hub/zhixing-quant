"""scripts/ledger_field_coverage.py 单测（q-521）。

体检脚本最怕两件事：(1) 把「行不存在」和「行存在但空」混成一个数——
前者说明字段没写，后者说明写了但拿不到数据（degraded），处置完全不同；
(2) 把备份里被 selfclean 的误写行当成当前覆盖率，看起来 100% 实际台账没有。
所以这里覆盖：空/降级分开计、备份只作溯源不并进覆盖率、坏备份不中断、
只读不改字节、CLI 退出码与 JSON 可解析。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import ledger_field_coverage as lfc


def _rec(trade_date="2026-12-04", run_id="r1", predicted_at=None, **extra):
    rec = {"trade_date": trade_date, "run_id": run_id}
    if predicted_at:
        rec["predicted_at"] = predicted_at
    rec.update(extra)
    return rec


def _write(path: Path, records: list[dict]) -> Path:
    path.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _cost_block(degraded=False):
    return {"schema": "cost_band_v1", "basket": {"size": 30},
            "calibers": {"fixed_1pct": {}, "event_m": {}},
            "degraded": degraded, "degraded_reason": "缺 amount" if degraded else None}


def _neutral_block(degraded=False):
    return {"observational_only": True, "top_n": 30,
            "overlap_vs_production": {"count": 12},
            "industry_map": {"source": "tdx", "degraded": False},
            "degraded": degraded, "degraded_reason": None}


def _cadence_block(degraded=True):
    return {"observational_only": True, "schema": "cadence_obs_v1",
            "history": {"records": 0}, "cadences": {"monthly": {}, "quarterly": {}},
            "degraded": degraded,
            "degraded_reason": "no_prior_snapshot" if degraded else None}


# ---------------------------------------------------------------- 覆盖率口径

def test_all_fields_present_full_coverage(tmp_path: Path):
    ledger = _write(tmp_path / "s.json", [
        _rec(predicted_cost=_cost_block(), neutral_observational=_neutral_block(),
             cadence_obs=_cadence_block()),
    ])
    res = lfc.audit(ledger, include_backups=False)
    for field in lfc.FIELDS:
        b = res["summary"]["fields"][field]
        assert (b["present"], b["missing"], b["rate"]) == (1, 0, 1.0)
        assert b["first"]["trade_date"] == "2026-12-04"


def test_absent_fields_are_zero_not_error(tmp_path: Path):
    ledger = _write(tmp_path / "s.json", [_rec(), _rec(run_id="r2")])
    res = lfc.audit(ledger, include_backups=False)
    for field in lfc.FIELDS:
        b = res["summary"]["fields"][field]
        assert b["present"] == 0 and b["missing"] == 2
        assert b["rate"] == 0.0
        assert b["first"] is None


def test_null_counts_as_present_but_null(tmp_path: Path):
    ledger = _write(tmp_path / "s.json", [
        _rec(predicted_cost=None, cadence_obs=None),
    ])
    res = lfc.audit(ledger, include_backups=False)
    b = res["summary"]["fields"]["predicted_cost"]
    assert b["present"] == 1 and b["null"] == 1 and b["degraded"] == 1
    assert res["summary"]["fields"]["cadence_obs"]["null"] == 1


def test_degraded_is_counted_separately_from_null(tmp_path: Path):
    ledger = _write(tmp_path / "s.json", [
        _rec(predicted_cost=_cost_block(degraded=True),
             neutral_observational=_neutral_block(degraded=True),
             cadence_obs=_cadence_block(degraded=True)),
        _rec(run_id="r2", predicted_cost=_cost_block(degraded=False)),
    ])
    res = lfc.audit(ledger, include_backups=False)
    pc = res["summary"]["fields"]["predicted_cost"]
    assert pc["present"] == 2 and pc["null"] == 0 and pc["degraded"] == 1
    assert pc["per_record"][0]["degraded_reason"] == "缺 amount"
    assert res["summary"]["fields"]["cadence_obs"]["degraded"] == 1


def test_non_dict_field_value_is_treated_as_broken(tmp_path: Path):
    ledger = _write(tmp_path / "s.json", [_rec(predicted_cost="oops")])
    b = lfc.audit(ledger, include_backups=False)["summary"]["fields"]["predicted_cost"]
    assert b["present"] == 1 and b["null"] == 0 and b["degraded"] == 1


# ---------------------------------------------------------------- 首次出现 / 备份

def test_first_appearance_ignores_backups_for_coverage(tmp_path: Path):
    ledger = _write(tmp_path / "daily_snapshots.json", [_rec(), _rec(run_id="r2")])
    _write(tmp_path / "daily_snapshots.json.bak-20261207_0708_selfclean",
           [_rec(trade_date="2026-12-07", run_id="b9", predicted_at="2026-12-07T06:57:59+08:00",
                 predicted_cost=_cost_block(degraded=True))])
    res = lfc.audit(ledger, include_backups=True)
    # 当前覆盖率仍是 0/2，备份行不许并进来
    assert res["summary"]["fields"]["predicted_cost"]["present"] == 0
    fa = res["first_appearance"]["predicted_cost"]
    assert fa["source"] == "backup"
    assert fa["source_name"] == "daily_snapshots.json.bak-20261207_0708_selfclean"
    assert fa["trade_date"] == "2026-12-07"
    assert res["first_appearance"]["neutral_observational"] is None


def test_first_appearance_prefers_earlier_predicted_at(tmp_path: Path):
    ledger = _write(tmp_path / "daily_snapshots.json", [
        _rec(trade_date="2026-12-07", run_id="late",
             predicted_at="2026-12-07T10:00:00+08:00", cadence_obs=_cadence_block()),
    ])
    _write(tmp_path / "daily_snapshots.json.bak-old", [
        _rec(trade_date="2026-12-06", run_id="early",
             predicted_at="2026-12-06T22:30:00+08:00", cadence_obs=_cadence_block()),
    ])
    res = lfc.audit(ledger, include_backups=True)
    assert res["summary"]["fields"]["cadence_obs"]["first"]["run_id"] == "late"
    assert res["first_appearance"]["cadence_obs"]["run_id"] == "early"


def test_missing_predicted_at_falls_back_to_trade_date(tmp_path: Path):
    ledger = _write(tmp_path / "s.json", [
        _rec(run_id="b", predicted_cost=_cost_block()),
        _rec(run_id="a", tool_a_unused=True, predicted_cost=_cost_block()),
    ])
    res = lfc.audit(ledger, include_backups=False)
    first = res["summary"]["fields"]["predicted_cost"]["first"]
    assert first["run_id"] == "b"  # 同 trade_date 时按 run_id 稳定排序


def test_corrupt_backup_is_reported_not_fatal(tmp_path: Path):
    ledger = _write(tmp_path / "daily_snapshots.json", [_rec()])
    (tmp_path / "daily_snapshots.json.bak-broken").write_text("{not json", encoding="utf-8")
    _write(tmp_path / "daily_snapshots.json.bak-good", [_rec(predicted_cost=_cost_block())])
    res = lfc.audit(ledger, include_backups=True)
    names = {b["name"]: b for b in res["backups"]}
    assert "error" in names["daily_snapshots.json.bak-broken"]
    assert names["daily_snapshots.json.bak-good"]["summary"]["fields"]["predicted_cost"]["present"] == 1
    assert res["first_appearance"]["predicted_cost"]["source"] == "backup"


def test_audit_does_not_treat_ledger_itself_as_backup(tmp_path: Path):
    ledger = _write(tmp_path / "daily_snapshots.json", [_rec(predicted_cost=_cost_block())])
    res = lfc.audit(ledger, include_backups=True)
    assert all(b["name"] != "daily_snapshots.json" for b in res["backups"])


# ---------------------------------------------------------------- 只读 / 坏台账 / CLI

def test_audit_is_read_only(tmp_path: Path):
    ledger = _write(tmp_path / "s.json", [_rec(predicted_cost=_cost_block())])
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    lfc.audit(ledger, include_backups=False)
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("content", ["{broken", "[]", '{"records": [1]}', '{"version": 1}'])
def test_bad_ledger_raises_and_cli_returns_2(tmp_path: Path, content: str):
    ledger = tmp_path / "bad.json"
    ledger.write_text(content, encoding="utf-8")
    with pytest.raises(lfc.LedgerFormatError):
        lfc.audit(ledger, include_backups=False)
    assert lfc.main(["--ledger", str(ledger), "--no-backups"]) == lfc.EXIT_BAD_LEDGER


def test_cli_json_output_is_parseable(tmp_path: Path, capsys):
    ledger = _write(tmp_path / "s.json", [
        _rec(predicted_cost=_cost_block(), neutral_observational=_neutral_block()),
    ])
    rc = lfc.main(["--ledger", str(ledger), "--no-backups", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fields"] == list(lfc.FIELDS)
    assert payload["summary"]["fields"]["neutral_observational"]["present"] == 1


def test_cli_out_writes_json_file(tmp_path: Path):
    ledger = _write(tmp_path / "s.json", [_rec()])
    out = tmp_path / "coverage.json"
    assert lfc.main(["--ledger", str(ledger), "--no-backups",
                     "--json", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["total_records"] == 1


def test_record_view_detail_summaries(tmp_path: Path):
    ledger = _write(tmp_path / "s.json", [
        _rec(predicted_cost=_cost_block(), neutral_observational=_neutral_block(),
             cadence_obs=_cadence_block()),
    ])
    rec = lfc.load_ledger(ledger)["records"][0]
    assert lfc.record_view(rec, "predicted_cost")["detail"] == {
        "schema": "cost_band_v1", "basket_size": 30,
        "calibers": ["event_m", "fixed_1pct"]}
    assert lfc.record_view(rec, "neutral_observational")["detail"]["overlap_count"] == 12
    assert lfc.record_view(rec, "cadence_obs")["detail"]["cadences"] == ["monthly", "quarterly"]


def test_real_ledger_smoke():
    """真实台账存在时必须能读、字段键齐全（不存在就跳过，不造假通过）。"""
    if not lfc.DEFAULT_LEDGER.exists():
        pytest.skip("真实台账不存在")
    res = lfc.audit(lfc.DEFAULT_LEDGER, include_backups=True)
    assert res["summary"]["total_records"] >= 1
    assert set(res["summary"]["fields"]) == set(lfc.FIELDS)
