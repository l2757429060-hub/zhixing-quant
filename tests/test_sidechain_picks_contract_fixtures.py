"""tests/test_sidechain_picks_contract_fixtures.py — 契约闸的真实样本 fixture（q-817）。

fixture 全部落在 tests/fixtures/sidechain_picks/，不引用 data/probe 或 reports/ 在线路径：
  1) picks_20261204.json —— 冒烟 checked 合规样本（源 data/probe/q792_smoke/_baseline，逐字段照搬）；
  2) picks_20261203.json —— 历史 legacy 样本（源 reports/strategy_lab/sidechain/_baseline，逐字段照搬）；
  3) picks_20261205.json —— 合成坏样本：n_scored=0 但 top 有 1 只，只触发 n_scored_below_top。

本测试不改 scripts/sidechain_picks_contract.py 的判定，只把「闸门现在怎么判」钉在稳定样本上。
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.sidechain_picks_contract import audit, check_file, main

FIX = Path(__file__).parent / "fixtures" / "sidechain_picks"
GOOD = FIX / "picks_20261204.json"
LEGACY = FIX / "picks_20261203.json"
BAD = FIX / "picks_20261205.json"


def _doc(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 汇总计数

def test_audit_counts_on_fixture_root():
    """3 份 fixture：1 legacy / 2 checked / 1 failed（坏样本既是 checked 又 failed）。"""
    payload = audit(FIX)
    assert payload["files"] == 3
    assert payload["legacy_count"] == 1
    assert payload["checked_count"] == 2
    assert payload["failed_count"] == 1
    assert payload["violation_count"] == 1
    failed_rows = [r for r in payload["rows"] if r["violations"]]
    assert len(failed_rows) == 1
    assert failed_rows[0]["file"].endswith("picks_20261205.json")


# ---------------------------------------------------------------- 合规样本

def test_good_fixture_is_compliant():
    """冒烟 checked 样本：status=blocked、top 为空、n_scored=0，四项判定全过。"""
    row = check_file(GOOD)
    assert row["legacy"] is False
    assert row["violations"] == []
    doc = _doc(GOOD)
    assert doc["status"] == "blocked"
    assert doc["top"] == []
    assert doc["data_cutoff"]["n_scored"] == 0
    assert doc["data_cutoff"]["scored_codes_n"] == 0
    assert doc["reconciliation"]["baseline_source"] == "self_copy"


# ---------------------------------------------------------------- legacy 样本

def test_legacy_fixture_is_skipped_not_failed():
    """历史样本三个新标记全缺 → legacy 跳过、不产生任何违规。"""
    row = check_file(LEGACY)
    assert row["legacy"] is True
    assert row["violations"] == []
    doc = _doc(LEGACY)
    assert doc["status"] == "ok"
    assert len(doc["top"]) == 7
    assert "as_of" not in doc["data_cutoff"]
    assert "n_scored" not in doc["data_cutoff"]
    assert "scored_codes_n" not in doc["data_cutoff"]
    assert "baseline_source" not in doc["reconciliation"]


# ---------------------------------------------------------------- 坏样本只点这一条

def test_bad_fixture_names_only_n_scored_below_top():
    """坏样本只违反 n_scored < len(top)，不夹带别的违规。"""
    row = check_file(BAD)
    assert row["legacy"] is False
    assert row["violations"] == ["n_scored_below_top: n_scored=0 < len(top)=1"]


# ---------------------------------------------------------------- fixture 自包含

def test_fixtures_do_not_reference_online_paths():
    """fixture 不许引用 data/probe、reports/strategy_lab 等在线路径（否则会跟真数据漂）。"""
    for path in sorted(FIX.glob("picks_*.json")):
        text = path.read_text(encoding="utf-8")
        for token in ("data/probe", "reports/strategy_lab", "D:\\Projects", "a-share-quant-selector"):
            assert token not in text, f"{path.name} 引用了在线路径 {token}"


# ---------------------------------------------------------------- CLI 语义

def test_cli_returns_1_when_bad_sample_present(capsys):
    """对 fixture 根跑 CLI：有坏样本 → rc=1，且逐条点名 n_scored_below_top。"""
    rc = main(["--root", str(FIX)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "n_scored_below_top" in out
    assert "FILES 3" in out
