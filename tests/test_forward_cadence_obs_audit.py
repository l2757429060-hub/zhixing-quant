"""scripts/forward_cadence_obs_audit.py 单测（q-618）。

底稿一律用**生产构造函数**（``predicted_cost_block`` / ``build_cadence_observation``）
造，再按需破坏一处，确认三条判据互不吞并：

* 正样本（40 只 consensus）→ PASS；
* 12-04 真记录（只读干跑）→ PASS（台账不在就跳过）；
* 名单错位 / 篮子缺数 / 时点不符 各自的变体只报自己那一类；
* 缺字段单列，不混进三类；
* CLI 退出码 0/1/2，跑前跑后台账 sha256 不变。
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from pipeline.forward_ledger import build_cadence_observation, predicted_cost_block
from scripts import forward_cadence_obs_audit as fca

LEDGER = Path("data") / "reports" / "forward_ledger" / "daily_snapshots.json"
CONSENSUS = [{"code": f"{i:06d}", "name": f"样本{i}"} for i in range(1, 41)]


def _record(date: str = "2026-12-07", consensus: list[dict] | None = None,
            history: list[dict] | None = None) -> dict:
    consensus = consensus if consensus is not None else CONSENSUS
    return {
        "trade_date": date,
        "run_id": "r-test",
        "data_cutoff": {"signal_date": date},
        "predictions": {"consensus": consensus},
        "predicted_cost": predicted_cost_block(
            [row["code"] for row in consensus], date, "missing_dir",
            computed_at=f"{date}T21:00:00+08:00"),
        "cadence_obs": build_cadence_observation(date, consensus, history=history or []),
    }


def _classes(result: dict) -> set[str]:
    return {c for c, n in result["by_class"].items() if n}


def _all_lists(record: dict):
    lists = [record["predicted_cost"]["basket"]["codes"]]
    for name in ("monthly", "quarterly"):
        lists.append(record["cadence_obs"]["cadences"][name]["basket_codes"])
    return lists


# ─────────────────────────────────────────────────────── 正样本
def test_good_record_passes():
    res = fca.audit_record(_record(), ledger_records=[])
    assert res["verdict"] == "PASS", res["findings"]
    assert res["consensus_count"] == 40
    assert res["cost_basket_size"] == 30
    assert res["cadence_basket_sizes"] == {"monthly": 30, "quarterly": 30}


@pytest.mark.skipif(not LEDGER.exists(), reason="12-04 真台账不在本机")
def test_real_1204_record_dry_run_passes():
    records = fca._load_ledger(LEDGER)
    record = fca._pick(records, "2026-12-04")
    assert not isinstance(record.get("cadence_obs"), dict)  # 老行确实缺字段
    filled = fca.dry_run_record(record, ledger_records=records)
    assert isinstance(filled["predicted_cost"], dict)
    res = fca.audit_record(filled, ledger_records=records)
    assert res["verdict"] == "PASS", res["findings"]
    assert res["trade_date"] == "2026-12-04"


# ─────────────────────────────────────────────────────── 名单错位
def test_name_mismatch_isolated():
    bad = _record()
    for codes in _all_lists(bad):
        codes[-1] = "600519"
    res = fca.audit_record(bad, ledger_records=[])
    assert res["verdict"] == "FAIL"
    assert _classes(res) == {fca.CLASS_NAME_MISMATCH}
    assert any("第 30 位" in f["detail"] for f in res["findings"])


def test_cadence_vs_cost_cross_mismatch_is_name_class():
    bad = _record()
    bad["cadence_obs"]["cadences"]["monthly"]["basket_codes"][0] = "600519"
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_NAME_MISMATCH}
    assert any("与成本篮子第 1 位不一致" in f["detail"] for f in res["findings"])


def test_top_n_mismatch_is_name_class():
    bad = _record()
    bad["cadence_obs"]["cadences"]["monthly"]["top_n"] = 20
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_NAME_MISMATCH}


# ─────────────────────────────────────────────────────── 篮子缺数
def test_basket_short_isolated():
    bad = _record()
    for block in [bad["predicted_cost"]["basket"]] + [
        bad["cadence_obs"]["cadences"][n] for n in ("monthly", "quarterly")
    ]:
        key = "codes" if "codes" in block else "basket_codes"
        block[key] = block[key][:-1]
        if "size" in block:
            block["size"] = len(block[key])
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_BASKET_SHORT}
    assert any("缺 1 只" in f["detail"] for f in res["findings"])


def test_declared_size_mismatch_is_basket_class():
    bad = _record()
    bad["predicted_cost"]["basket"]["size"] = 29
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_BASKET_SHORT}


def test_consensus_count_mismatch_is_basket_class():
    bad = _record()
    bad["predicted_cost"]["basket"]["consensus_count"] = 39
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_BASKET_SHORT}


# ─────────────────────────────────────────────────────── 时点不符
def test_cadence_trade_date_mismatch_isolated():
    bad = _record()
    bad["cadence_obs"]["trade_date"] = "2026-12-03"
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_TIMEPOINT}
    assert res["findings"][0]["field"] == "cadence_obs.trade_date"


def test_as_of_mismatch_is_timepoint():
    bad = _record()
    bad["cadence_obs"]["cadences"]["quarterly"]["as_of"] = "2026-12-04"
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_TIMEPOINT}


def test_cost_trade_date_mismatch_is_timepoint():
    bad = _record()
    bad["predicted_cost"]["trade_date"] = "2026-12-04"
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_TIMEPOINT}


def test_signal_date_mismatch_is_timepoint():
    bad = _record()
    bad["data_cutoff"]["signal_date"] = "2026-12-04"
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_TIMEPOINT}


def test_history_last_date_on_today_is_timepoint():
    bad = _record("2026-12-07")
    bad["cadence_obs"]["history"]["last_date"] = "2026-12-07"
    res = fca.audit_record(bad, ledger_records=[])
    assert _classes(res) == {fca.CLASS_TIMEPOINT}


def test_history_records_count_mismatch_is_timepoint():
    history = [
        {"trade_date": "2026-12-01", "predictions": {"consensus": CONSENSUS}},
        {"trade_date": "2026-12-02", "predictions": {"consensus": CONSENSUS}},
    ]
    rec = _record("2026-12-07", history=history)
    res = fca.audit_record(rec, ledger_records=history)
    assert res["verdict"] == "PASS", res["findings"]
    assert rec["cadence_obs"]["history"]["records"] == 2

    bad = copy.deepcopy(rec)
    bad["cadence_obs"]["history"]["records"] = 1
    res = fca.audit_record(bad, ledger_records=history)
    assert _classes(res) == {fca.CLASS_TIMEPOINT}


# ─────────────────────────────────────────────────────── 缺字段
def test_missing_fields_reported_as_missing_class_only():
    rec = _record()
    rec.pop("predicted_cost")
    rec.pop("cadence_obs")
    res = fca.audit_record(rec, ledger_records=[])
    assert res["verdict"] == "FAIL"
    assert _classes(res) == {fca.CLASS_MISSING}
    assert len(res["findings"]) == 2


def test_empty_consensus_passes_with_warning():
    """空名单：三份名单都 0 只，判据上「没冲突」，但不是「已验证」——必须带告警。"""
    rec = _record(consensus=[])
    res = fca.audit_record(rec, ledger_records=[])
    assert res["verdict"] == "PASS"
    assert res["findings"] == []
    assert len(res["warnings"]) == 1
    assert "无从落地" in res["warnings"][0]

    with pytest.raises(ValueError):
        fca.demo_bad_cases(rec, ledger_records=[])


# ─────────────────────────────────────────────────────── 负样本预演与 CLI
def test_demo_bad_three_classes_each_isolated():
    base = _record("2026-12-07")
    cases = fca.demo_bad_cases(base, ledger_records=[])
    assert [c["expect"] for c in cases] == [
        fca.CLASS_NAME_MISMATCH, fca.CLASS_BASKET_SHORT, fca.CLASS_TIMEPOINT,
    ]
    for case in cases:
        res = fca.audit_record(case["record"], ledger_records=[])
        assert res["verdict"] == "FAIL"
        assert _classes(res) == {case["expect"]}, (case["name"], res["findings"])


def _write_ledger(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False),
                    encoding="utf-8")


def test_cli_exit_codes(tmp_path, capsys):
    good = tmp_path / "good.json"
    _write_ledger(good, [_record()])
    assert fca.main(["--ledger", str(good)]) == fca.EXIT_PASS
    assert "判定：**PASS**" in capsys.readouterr().out

    bad = tmp_path / "bad.json"
    broken = _record()
    broken["cadence_obs"]["trade_date"] = "2026-12-06"
    _write_ledger(bad, [broken])
    assert fca.main(["--ledger", str(bad)]) == fca.EXIT_FAIL
    assert "时点不符" in capsys.readouterr().out

    assert fca.main(["--ledger", str(tmp_path / "nope.json")]) == fca.EXIT_BAD_LEDGER


def test_cli_demo_bad_exit_and_json(tmp_path, capsys):
    path = tmp_path / "ledger.json"
    _write_ledger(path, [_record()])
    assert fca.main(["--ledger", str(path), "--demo-bad"]) == fca.EXIT_PASS
    out = capsys.readouterr().out
    assert "期望命中 名单错位 → YES" in out

    assert fca.main(["--ledger", str(path), "--demo-bad", "--json"]) == fca.EXIT_PASS
    payload = json.loads(capsys.readouterr().out)
    assert payload["bad"] == 0
    assert [c["expect"] for c in payload["cases"]] == [
        fca.CLASS_NAME_MISMATCH, fca.CLASS_BASKET_SHORT, fca.CLASS_TIMEPOINT,
    ]


def test_ledger_bytes_untouched_by_dry_run(tmp_path):
    path = tmp_path / "ledger.json"
    _write_ledger(path, [_record()])
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    assert fca.main(["--ledger", str(path)]) == fca.EXIT_PASS
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
