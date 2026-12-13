"""tests/test_selection_vs_snapshot_diff.py — 归档↔快照逐位对账的口径钉子（q-625 / b-374 准备件）

验收（抄队列，不放宽）：
    ① 30 vs 30 全对 → PASS；
    ② 缺 1 只 → 报出 code 与死因；
    ③ 权重相对差 > 1e-6 → FAIL；
    ④ weight 字段缺失 → 降级 WARN，**不许静默判 PASS**；
    ⑤ 归档或快照不存在 → NOT_READY rc=3。

全程 tmp_path 现造归档/台账；不碰真实 data/，不跑网络。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "selection_vs_snapshot_diff", ROOT / "scripts" / "selection_vs_snapshot_diff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


svd = _load()
DAY = "2026-12-07"
ARCH = f"{DAY}_223001_000000"


def _codes(n: int) -> list[str]:
    return [f"{600000 + i}" for i in range(n)]


def _selection(codes, weights=None, guards_skipped=None):
    picks = []
    for i, c in enumerate(codes):
        item = {"rank": i + 1, "code": c, "name": f"票{c}"}
        if weights is not None:
            item["weight"] = weights[i]
        picks.append(item)
    return {"stats": ({"guards_skipped": True} if guards_skipped else {}),
            "consensus": picks}


def _record(codes, weights=None, *, backfill=0, trade_date=DAY, source=ARCH,
            predicted_at=f"{DAY}T22:31:00+08:00", with_cost=True):
    picks = []
    for i, c in enumerate(codes):
        item = {"rank": i + 1, "code": c, "name": f"票{c}"}
        if weights is not None:
            item["weight"] = weights[i]
        picks.append(item)
    rec = {"run_id": "r1", "trade_date": trade_date, "predicted_at": predicted_at,
           "data_cutoff": {"signal_date": trade_date},
           "backfill": backfill, "source_archive": source,
           "predictions": {"consensus": picks, "consensus_count": len(picks)}}
    if with_cost:
        rec["predicted_cost"] = {"basket": {"codes": codes[:30]}}
    return rec


def _kinds(result):
    return {f["kind"]: f["severity"] for f in result["findings"]}


def test_30_vs_30_all_equal_is_pass():
    """30 vs 30 且权重齐、逐位一致 → PASS（缺权重那一组按规则只能 DEGRADED）。"""
    codes = _codes(30)
    w = [1 / 30] * 30
    result = svd.diff(_selection(codes, w), _record(codes, w), archive_name=ARCH, trade_date=DAY)
    assert result["verdict"] == "PASS", result["findings"]
    assert result["stats"]["matched_positions"] == 30


def test_same_length_weight_equal_within_tolerance():
    codes = _codes(3)
    result = svd.diff(_selection(codes, [0.5, 0.3, 0.2]),
                      _record(codes, [0.5, 0.3, 0.2]), archive_name=ARCH, trade_date=DAY)
    assert result["verdict"] == "PASS"


def test_missing_one_reports_code_and_cause():
    codes = _codes(30)
    result = svd.diff(_selection(codes), _record(codes[:29]), archive_name=ARCH, trade_date=DAY)
    kinds = _kinds(result)
    assert kinds["PICK_MISSING"] == "FAIL" and kinds["LIST_LENGTH"] == "FAIL"
    missing = [f for f in result["findings"] if f["kind"] == "PICK_MISSING"][0]
    assert missing["code"] == codes[29] and missing["index"] == 29
    assert "截断" in missing["detail"], "死因要写清是截断还是未知"


def test_fixture_archive_cause_is_named():
    codes = _codes(2)
    result = svd.diff(_selection(codes, guards_skipped=True), _record(codes[:1]),
                      archive_name=ARCH, trade_date=DAY, archive_reason="guards_skipped")
    missing = [f for f in result["findings"] if f["kind"] == "PICK_MISSING"][0]
    assert "夹具" in missing["detail"]


def test_weight_relative_diff_over_tolerance_fails():
    codes = _codes(2)
    result = svd.diff(_selection(codes, [0.5, 0.5]), _record(codes, [0.5, 0.5000009]),
                      archive_name=ARCH, trade_date=DAY)
    assert _kinds(result)["WEIGHT_MISMATCH"] == "FAIL"


def test_weight_absent_is_warn_not_pass():
    """当前台账真实状态：两边都没有 weight。降级，但**不许落成 PASS**。"""
    codes = _codes(5)
    result = svd.diff(_selection(codes), _record(codes), archive_name=ARCH, trade_date=DAY)
    # 这一组没有传 weights → 两边都 absent
    assert _kinds(result)["WEIGHT_ABSENT"] == "WARN"
    assert result["verdict"] == "DEGRADED", "缺 weight 不许静默判通过"


def test_weight_on_one_side_only_is_warn():
    codes = _codes(3)
    result = svd.diff(_selection(codes, [0.4, 0.3, 0.3]), _record(codes),
                      archive_name=ARCH, trade_date=DAY)
    assert _kinds(result)["WEIGHT_MISSING"] == "WARN"
    assert result["verdict"] == "DEGRADED"


def test_order_swap_and_code_mismatch_fail():
    codes = _codes(3)
    swapped = [codes[1], codes[0], codes[2]]
    result = svd.diff(_selection(codes), _record(swapped), archive_name=ARCH, trade_date=DAY)
    kinds = _kinds(result)
    assert kinds["ORDER_SWAPPED"] == "FAIL"

    other = [codes[0], "000001", codes[2]]
    result2 = svd.diff(_selection(codes), _record(other), archive_name=ARCH, trade_date=DAY)
    assert _kinds(result2)["CODE_MISMATCH"] == "FAIL"


def test_backfill_and_source_archive_are_hard_fails():
    codes = _codes(2)
    res = svd.diff(_selection(codes), _record(codes, backfill=1), archive_name=ARCH, trade_date=DAY)
    assert _kinds(res)["BACKFILL_NONZERO"] == "FAIL"
    res2 = svd.diff(_selection(codes), _record(codes, source="2026-12-04_215853_654238"),
                    archive_name=ARCH, trade_date=DAY)
    assert _kinds(res2)["SOURCE_ARCHIVE_MISMATCH"] == "FAIL"


def test_pick_record_prefers_matching_clean_record():
    ledger = {"records": [
        {"trade_date": DAY, "predicted_at": f"{DAY}T23:00:00+08:00", "source_archive": "x",
         "backfill": 0},
        {"trade_date": DAY, "predicted_at": f"{DAY}T22:31:00+08:00", "source_archive": ARCH,
         "backfill": 0},
        {"trade_date": DAY, "predicted_at": f"{DAY}T22:30:00+08:00", "source_archive": ARCH,
         "backfill": 1},
    ]}
    assert svd.pick_record(ledger, DAY, ARCH)["predicted_at"] == f"{DAY}T22:31:00+08:00"
    assert svd.pick_record(ledger, "2026-12-08", ARCH) is None


def test_main_not_ready_when_archive_missing(tmp_path, capsys):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"records": []}), encoding="utf-8")
    rc = svd.main(["--date", DAY, "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "empty")])
    assert rc == 3
    assert "NOT_READY" in capsys.readouterr().err


def test_main_not_ready_when_snapshot_missing(tmp_path, capsys):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"records": []}), encoding="utf-8")
    sel_dir = tmp_path / "sel"
    d = sel_dir / ARCH
    d.mkdir(parents=True)
    (d / "selection.json").write_text(json.dumps(_selection(_codes(2))), encoding="utf-8")
    rc = svd.main(["--date", DAY, "--ledger", str(ledger), "--selections-dir", str(sel_dir)])
    assert rc == 3
    assert "没有" in capsys.readouterr().err


def test_main_pass_via_cli(tmp_path):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"records": [_record(_codes(30), [0.0333] * 30)]}),
                      encoding="utf-8")
    sel_dir = tmp_path / "sel"
    d = sel_dir / ARCH
    d.mkdir(parents=True)
    (d / "selection.json").write_text(
        json.dumps(_selection(_codes(30), [0.0333] * 30)), encoding="utf-8")
    rc = svd.main(["--date", DAY, "--ledger", str(ledger), "--selections-dir", str(sel_dir)])
    assert rc == 0
