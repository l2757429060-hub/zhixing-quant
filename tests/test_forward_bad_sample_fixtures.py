"""tests/test_forward_bad_sample_fixtures.py — 坏样本夹具的验收测试（q-604）

守三件事：
1. 夹具是**自容**的：只写探针目录、不读当日真实归档，两次 build 逐字节相同；
2. **对照必须过**：健康快照在两个门禁上都 PASS——没有这条，坏样本"全部 FAIL"
   可能只是因为夹具本身就是坏的；
3. **每类畸形都命中预期检查项**（不是"随便红一项"）：失败项集合精确匹配，
   门禁变弱（漏判）或耦合变化（多判）都会让测试报出来。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import _archive_skip_reason  # noqa: E402
from scripts import forward_bad_sample_fixtures as fx  # noqa: E402
from scripts.forward_e2e_audit import audit_record  # noqa: E402
from scripts.forward_snapshot_check import check_date  # noqa: E402

CASES = fx.cases()
MALFORMED = [c for c in CASES if c["key"] != "control"]


@pytest.fixture()
def probe(tmp_path: Path) -> Path:
    root = tmp_path / "forward_bad"
    fx.build(root)
    return root


def test_control_plus_six_malformed_cases():
    keys = [c["key"] for c in CASES]
    assert keys[0] == "control"
    assert len(MALFORMED) == 6, f"畸形样本应为 6 类，实际 {len(MALFORMED)}：{[c['key'] for c in MALFORMED]}"
    assert len({c["trade_date"] for c in CASES}) == len(CASES), "每类必须独占一个 trade_date，便于 --date 只选中一条"


def test_build_is_deterministic_and_self_contained(probe: Path):
    ledger = probe / fx.LEDGER_REL
    first = ledger.read_bytes()
    fx.build(probe)
    assert ledger.read_bytes() == first, "同一夹具两次 build 必须逐字节相同"
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    assert len(payload["records"]) == len(CASES)
    for case in CASES:
        for name in case["archives"]:
            assert (probe / fx.SELECTIONS_REL / name / "selection.json").is_file(), f"缺归档 {name}"


def test_probe_archives_are_plain_production(probe: Path):
    """夹具归档不能被写成跳门禁/夹具归档，否则每类都会先被 archive 项判死，测不到目标检查项。"""
    for case in CASES:
        for name in case["archives"]:
            assert _archive_skip_reason(probe / fx.SELECTIONS_REL / name) == "", f"{name} 被标成了跳门禁归档"


def test_control_passes_both_gates(probe: Path):
    case = CASES[0]
    ledger, selections = probe / fx.LEDGER_REL, probe / fx.SELECTIONS_REL
    snap = check_date(case["trade_date"], ledger, selections)
    assert snap["verdict"] == "PASS", f"健康对照被三件套判红：{snap}"
    checks = audit_record(case["record"], selections)
    assert [c["name"] for c in checks if not c["ok"]] == [], f"健康对照被全审判红"


@pytest.mark.parametrize("case", MALFORMED, ids=[c["key"] for c in MALFORMED])
def test_malformed_case_hits_exactly_the_expected_checks(probe: Path, case: dict):
    ledger, selections = probe / fx.LEDGER_REL, probe / fx.SELECTIONS_REL
    snap = check_date(case["trade_date"], ledger, selections)
    assert snap["verdict"] == case["expect_snapshot"], (
        f"{case['key']}：三件套 verdict={snap['verdict']}，预期 {case['expect_snapshot']}")
    items = sorted({item["name"] for row in snap["rows"] for item in row["items"] if not item["ok"]})
    assert items == case["expect_snapshot_items"], f"{case['key']}：三件套未过项 {items} != 预期"

    checks = audit_record(case["record"], selections)
    failed = sorted(c["name"] for c in checks if not c["ok"])
    assert failed == case["expect_audit_items"], f"{case['key']}：全审未过项 {failed} != 预期"


def test_one_command_verify_reports_no_signed_gate_leak(probe: Path):
    """一键命令要把「三件套签字门还漏不漏」显式报出来：q-612 补齐 archive/pool 后应为空。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "forward_bad_sample_fixtures.py"),
         "--verify", "--root", str(probe), "--json", "--report", str(probe / "report.md")],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    assert proc.returncode == 0, f"verify rc={proc.returncode}\n{proc.stderr[-800:]}"
    result = json.loads(proc.stdout)
    assert result["ok"] is True and result["failures"] == []
    # q-604 时这两类在三件套下判 PASS（漏签），q-612 补了 archive/pool 投影后两个门禁都红。
    # 这条从「必须报出两类漏网」翻成「必须报出零漏网」：投影再被改弱，这里先炸。
    assert result["signed_gate_leaks"] == []
    assert (probe / fx.COVERAGE_JSON).is_file()
