"""tests/test_forward_cost_replay.py — 从归档重放成本块（q-363）。

守四件事：

1. **生产归档能复现报告**：`2026-12-04_204049_064526`（consensus 132 → 前 30）重放得到
   fixed_1pct 19.7379 / event_m 19.6456 / m 0.841688（±5e-4），与
   `reports/forward_cost_band_2026.md` 一位不差；且跑前跑后台账 sha256 不变（只读）。
2. **夹具归档复现不了**：`2026-12-04_215853_654238` 是 `guards_skipped` 夹具
   （valid=38 / consensus=1），重放 m≈1.028、event≈19.7535，与报告目标差 0.186/0.108；
   脚本必须判 FAIL 并标明「样本源非生产」，不能把夹具数字当生产数字报绿。
3. **缺行情只报 degraded**：数据目录里没有这 30 只的 CSV → m/event 为 null、
   `degraded=True`、rc=2（不判定），不补数、不改台账。
4. **CLI**：`--json` 可机读、`--report` 只多写一个文件，rc 跟判决走。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "forward_cost_replay_under_test", ROOT / "scripts" / "forward_cost_replay.py")
fcr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fcr)

SEL = ROOT / "data" / "reports" / "selections"
PROD = SEL / "2026-12-04_204049_064526"
FIXTURE = SEL / "2026-12-04_215853_654238"
LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── 1. 生产归档 ───────────────────────────────────────────────────────────────


def test_production_archive_reproduces_report_numbers_and_is_readonly():
    if not (PROD / "selection.json").exists():
        pytest.skip(f"生产归档不存在: {PROD}")
    before = _sha(LEDGER) if LEDGER.exists() else ""
    res = fcr.replay(PROD)
    after = _sha(LEDGER) if LEDGER.exists() else ""
    assert before == after, "重放改动了生产台账"

    assert res["rc"] == 0 and res["verdict"] == "PASS", res
    assert res["source_verdict"] == "production"
    assert res["consensus_count"] == 132 and res["basket"]["size"] == 30
    assert res["basket"]["codes"][:5] == ["002966", "002557", "600887", "600900", "601288"]
    assert res["m"] == pytest.approx(0.841688, abs=5e-4)
    assert res["fixed_1pct"] == pytest.approx(19.7379, abs=5e-4)
    assert res["event_m"] == pytest.approx(19.6456, abs=5e-4)
    assert res["degraded"] is False and res["diff_unit"] == pytest.approx(-0.0923, abs=5e-4)
    assert all(v == pytest.approx(0.0, abs=5e-4) for v in res["delta"].values())


# ── 2. 夹具归档 ───────────────────────────────────────────────────────────────


def test_guards_skipped_fixture_is_not_production_and_fails_expectation():
    if not (FIXTURE / "selection.json").exists():
        pytest.skip(f"夹具归档不存在: {FIXTURE}")
    res = fcr.replay(FIXTURE)
    assert res["source_verdict"] == "guards_skipped"
    assert res["consensus_count"] == 1 and res["basket"]["size"] == 1
    assert res["basket"]["codes"] == ["000001"]
    assert res["rc"] == 1 and "样本源非生产" in res["verdict"]
    # 夹具单只票的 m/event 与报告目标差一个量级，正是台账缺成本块的原因
    assert res["m"] == pytest.approx(1.028025, abs=5e-4)
    assert res["event_m"] == pytest.approx(19.7535, abs=5e-4)
    assert res["delta"]["m"] == pytest.approx(0.186337, abs=5e-4)
    assert res["delta"]["event"] == pytest.approx(0.1079, abs=5e-4)


# ── 3. 缺行情 ─────────────────────────────────────────────────────────────────


def test_missing_market_data_is_degraded_not_failed(tmp_path: Path):
    if not (PROD / "selection.json").exists():
        pytest.skip(f"生产归档不存在: {PROD}")
    empty_data = tmp_path / "data"
    empty_data.mkdir()
    res = fcr.replay(PROD, data_dir=empty_data)
    assert res["degraded"] is True
    assert res["m"] is None and res["event_m"] is None
    assert res["rc"] == 2 and res["verdict"] == "DEGRADED"
    assert "missing_adv20" in (res["degraded_reason"] or "")
    assert "missing_day_amount" in (res["degraded_reason"] or "")
    # 固定口径不依赖行情，仍能报
    assert res["fixed_1pct"] == pytest.approx(19.7379, abs=5e-4)


# ── 4. CLI ────────────────────────────────────────────────────────────────────


def test_cli_json_and_report_only(tmp_path: Path, capsys):
    if not (PROD / "selection.json").exists():
        pytest.skip(f"生产归档不存在: {PROD}")
    report = tmp_path / "replay.md"
    rc = fcr.main(["--archive", str(PROD), "--report", str(report), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out.split("written")[0].strip())
    assert payload["matched"] is True and payload["ledger_sha_unchanged"] is True
    assert "PASS" in report.read_text(encoding="utf-8")
    # 除报告外没多写东西
    assert sorted(p.name for p in tmp_path.iterdir()) == ["replay.md"]


def test_scan_lists_production_and_skipped(capsys):
    if not SEL.exists():
        pytest.skip(f"选股归档目录不存在: {SEL}")
    rc = fcr.main(["--trade-date", "2026-12-04", "--scan"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "2026-12-04_204049_064526" in out
    assert "guards_skipped" in out and "2026-12-04_215853_654238" in out
