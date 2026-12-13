"""tests/test_consensus_weight_derive.py — q-627 权重可推导性预演的纯函数覆盖。

accept 要求的三例：条目缺 weight→DERIVED；weight 与 1/N 相对差>1e-6→MISMATCH（报 code 与差值）；
Σ≠1→FAIL。另覆盖：空 picks、坏 JSON→NOT_READY、只读（run 不改文件内容）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import consensus_weight_derive as cw  # noqa: E402


def _rec(picks):
    return {"kind": "composite_oos_v1", "signal_date": "2026-12-04", "picks": picks}


def test_derive_missing_weight_all_derived_and_sum_one():
    d = cw.derive_record(_rec([{"code": "a"}, {"code": "b"}, {"code": "c"}, {"code": "d"}]))
    assert d["status"] == "DERIVED"
    assert d["n"] == 4 and d["target"] == pytest.approx(0.25)
    assert d["sum"] == pytest.approx(1.0, abs=1e-12)
    assert all(r["tag"] == "DERIVED" and r["given"] is None for r in d["rows"])


def test_derive_weight_matching_one_over_n_is_pass():
    picks = [{"code": "a", "weight": 1 / 3}, {"code": "b", "weight": 1 / 3},
             {"code": "c", "weight": 1 / 3}]
    d = cw.derive_record(_rec(picks))
    assert d["status"] == "PASS" and d["n_mismatch"] == 0
    assert all(r["tag"] == "OK" for r in d["rows"])


def test_derive_mismatch_reports_code_and_diff():
    """Σ=1 但偏离 1/N 的票要逐只报出来（1/3 之外的 0.4/0.3/0.3 都偏）。"""
    picks = [{"code": "a", "weight": 0.4}, {"code": "b", "weight": 0.3}, {"code": "c", "weight": 0.3}]
    d = cw.derive_record(_rec(picks))
    assert d["status"] == "MISMATCH"
    bad = {r["code"]: r for r in d["rows"] if r["tag"] == "MISMATCH"}
    assert set(bad) == {"a", "b", "c"}
    assert bad["a"]["rel_diff"] == pytest.approx((0.4 - 1 / 3) / (1 / 3))
    assert d["sum"] == pytest.approx(1.0)


def test_derive_sum_not_one_is_fail():
    picks = [{"code": "a", "weight": 0.5}, {"code": "b", "weight": 0.4},
             {"code": "c", "weight": 0.05}, {"code": "d", "weight": 0.05}]
    d = cw.derive_record(_rec(picks))       # Σ=1.0 但不等于 1/N 分布
    assert d["status"] == "MISMATCH"
    d2 = cw.derive_record(_rec([{"code": "a", "weight": 0.6}, {"code": "b"}]), sum_tol=1e-9)
    assert d2["status"] == "FAIL"
    assert d2["sum_diff"] == pytest.approx(0.1)


def test_derive_empty_picks_fail():
    d = cw.derive_record(_rec([]))
    assert d["status"] == "FAIL" and d["n"] == 0 and d["sum"] is None


def test_derive_bad_weight_type_is_mismatch():
    d = cw.derive_record(_rec([{"code": "a", "weight": "x"}, {"code": "b"}]))
    assert d["status"] == "MISMATCH"
    assert d["rows"][0]["tag"] == "MISMATCH" and d["rows"][0]["rel_diff"] is None


def test_run_missing_ledger_not_ready(tmp_path):
    payload = cw.run([tmp_path / "nope.json"])
    assert payload["ledgers"][0]["ok"] is False
    assert cw.overall_rc(payload) == cw.RC_NOT_READY


def test_run_reads_records_and_is_read_only(tmp_path):
    p = tmp_path / "ledger.json"
    p.write_text(json.dumps({"records": [_rec([{"code": "a"}, {"code": "b"}])]}), encoding="utf-8")
    h0 = cw.sha256(p)
    payload = cw.run([p])
    assert payload["ledgers"][0]["n_records"] == 1
    assert payload["ledgers"][0]["records"][0]["status"] == "DERIVED"
    assert cw.sha256(p) == h0
    assert cw.overall_rc(payload) == cw.RC_OK


def test_render_contains_status_and_sha(tmp_path):
    payload = cw.run([tmp_path / "nope.json"])
    md = cw.render(payload, {p.name: "h" for p in [tmp_path / "nope.json"]}, {"nope.json": "h"})
    assert "NOT_READY" in md and "只读校验" in md
