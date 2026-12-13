"""tests/test_forward_basket_audit.py — 台账两套篮子逐行对账（q-338）。

守四件事：

1. **真实台账**：生产 `daily_snapshots.json` 里 12-04 那两条是旧行（没有
   `predicted_cost.basket.codes`），只能计 no_codes、不能判错——否则等于用今天的口径
   倒推历史。同时断言只读：跑完台账 sha256 不变。
2. **新行一致**：有 codes 且等于 consensus 前 min(30, N)，rc=0。
3. **新行不一致**：改一位就判红，并报出**首个差异位置**（第几位、篮子是多少、应为多少）。
4. **CLI 只写报告**：`--report` 之外不多写文件，rc 跟着结论走。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "forward_basket_audit_under_test", ROOT / "scripts" / "forward_basket_audit.py")
fba = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fba)

REAL_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DATE = "2026-12-07"
MAX = fba.COST_BASKET_MAX

CONSENSUS = [(f"{i:06d}", f"票{i}", round(9.0 - i * 0.01, 4)) for i in range(1, 36)]


def _record(*, codes=None, size=None, consensus_count=None, with_cost=True,
            consensus=None, date: str = DATE) -> dict:
    """一条带 cost basket 的新行；codes/size 可单独改坏。"""
    picks = consensus if consensus is not None else CONSENSUS
    count = len(picks) if consensus_count is None else consensus_count
    expected_size = min(MAX, count)
    basket_codes = codes if codes is not None else [c for c, _, _ in picks[:expected_size]]
    record = {
        "record_type": "daily_forecast_snapshot",
        "trade_date": date,
        "predicted_at": f"{date}T22:31:05+08:00",
        "predictions": {
            "consensus": [{"rank": i, "code": c, "name": n, "composite_score": s,
                           "strategies": ["BrickChartStrategy"]}
                          for i, (c, n, s) in enumerate(picks, start=1)],
            "consensus_count": count,
        },
    }
    if with_cost:
        record["predicted_cost"] = {
            "schema": "cost_band_v1",
            "basket": {
                "size": expected_size if size is None else size,
                "rule": "consensus 排名前 30（与 q-180/q-192 top30 篮子对齐）；不足 30 用全部",
                "source": "predictions.consensus",
                "consensus_count": count,
                "codes": basket_codes,
            },
        }
    return record


def _write_ledger(tmp: Path, records: list[dict]) -> Path:
    path = tmp / "daily_snapshots.json"
    path.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False,
                               indent=2), encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── 1. 真实台账 ───────────────────────────────────────────────────────────────


def test_real_ledger_old_rows_are_no_codes_not_errors():
    if not REAL_LEDGER.exists():
        pytest.skip(f"生产台账不存在: {REAL_LEDGER}")
    before = _sha256(REAL_LEDGER)
    payload = json.loads(REAL_LEDGER.read_text(encoding="utf-8"))
    result = fba.audit_ledger(payload.get("records") or [])
    assert _sha256(REAL_LEDGER) == before, "对账改动了生产台账"

    assert result["rc"] == 0, result["rows"]
    counts = result["counts"]
    assert counts["total"] == 2 and counts["no_codes"] == 2 and counts["diff"] == 0
    assert all(r["status"] == "no_codes" for r in result["rows"])
    assert all("无 predicted_cost" in r["detail"] or "basket.codes" in r["detail"]
               for r in result["rows"])


# ── 2. 新行一致 ───────────────────────────────────────────────────────────────


def test_new_row_codes_equal_consensus_prefix_passes():
    result = fba.audit_ledger([_record()])
    assert result["rc"] == 0 and result["counts"]["ok"] == 1
    row = result["rows"][0]
    assert row["status"] == "ok" and row["first_diff"] is None
    assert f"{MAX} 只" in row["detail"]


def test_new_row_shorter_than_30_uses_all_codes():
    """不足 30 只：size == consensus_count，前缀就是全量。"""
    picks = CONSENSUS[:12]
    result = fba.audit_ledger([_record(consensus=picks)])
    assert result["rc"] == 0, result["rows"]
    assert result["rows"][0]["status"] == "ok"


# ── 3. 新行不一致 ─────────────────────────────────────────────────────────────


def test_swapped_code_reports_first_diff_position():
    codes = [c for c, _, _ in CONSENSUS[:MAX]]
    codes[5], codes[6] = codes[6], codes[5]        # 第 6 位被换掉
    result = fba.audit_ledger([_record(codes=codes)])
    assert result["rc"] == 1
    row = result["rows"][0]
    assert row["status"] == "diff"
    assert row["first_diff"] == {"position": 6, "basket": codes[5], "expected": CONSENSUS[5][0]}
    assert "第6位" in row["detail"]
    assert codes[5] in row["detail"] and CONSENSUS[5][0] in row["detail"]


def test_size_and_count_drift_are_caught():
    result = fba.audit_ledger([_record(size=MAX - 1, consensus_count=34)])
    assert result["rc"] == 1
    detail = result["rows"][0]["detail"]
    assert f"basket.size={MAX - 1}" in detail and "consensus_count 34)=30" in detail
    assert "consensus 实际 35 条 != consensus_count 34" in detail


def test_basket_without_codes_is_no_codes_not_red():
    record = _record()
    del record["predicted_cost"]["basket"]["codes"]
    result = fba.audit_ledger([record])
    assert result["rc"] == 0
    assert result["rows"][0]["status"] == "no_codes"
    assert "basket.codes 缺失或为空" in result["rows"][0]["detail"]


# ── 4. CLI ────────────────────────────────────────────────────────────────────


def test_cli_writes_only_report_and_returns_diff_rc(tmp_path: Path, capsys):
    codes = [c for c, _, _ in CONSENSUS[:MAX]]
    codes[0] = "999999"
    ledger = _write_ledger(tmp_path, [_record(codes=codes)])
    report = tmp_path / "audit.md"

    rc = fba.main(["--ledger", str(ledger), "--report", str(report)])
    out = capsys.readouterr().out
    assert rc == 1 and out.startswith("FAIL")
    text = report.read_text(encoding="utf-8")
    assert "**FAIL**" in text and "| 1 |" in text and "999999" in text
    # 除报告外没多写东西
    assert sorted(p.name for p in tmp_path.iterdir()) == ["audit.md", "daily_snapshots.json"]


def test_cli_missing_ledger_is_rc2(tmp_path: Path):
    rc = fba.main(["--ledger", str(tmp_path / "nope.json")])
    assert rc == 2
