"""tests/test_report_a_count_scan.py — 报告 A 级计数自述 vs 台账（q-832）

守五件事：

1. 三类样本（一致 / 偏差 / 无自述）同场，只有偏差被点名，rc=0/1 分明；
2. 台账路径可注入，扫描**不 import 真实台账**也能跑（子进程去掉 PYTHONPATH、cwd 在临时目录）；
3. 非事实自述（``非 A 级 2 条`` / 括号旁注 / 「测试覆盖」小节）不算偏差；
4. 台账读不出、报告目录不存在、JSON 坏行一律 rc=2，不许静默当 0 条；
5. 只读：跑完台账字节不变；本地同源判据与生产 ``forward_eligible`` 逐条一致。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "report_a_count_scan.py"

_SPEC = importlib.util.spec_from_file_location("report_a_count_scan_under_test", SCRIPT)
scan = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = scan  # dataclass 解析需要模块已在 sys.modules 里
_SPEC.loader.exec_module(scan)


def _forward_record(**overrides) -> dict:
    record = {
        "trade_date": "2026-12-04",
        "predicted_at": "2026-12-04T22:35:00+08:00",
        "backfill": 0,
    }
    record.update(overrides)
    return record


def _write_ledger(path: Path, records: list[dict]) -> Path:
    path.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _clean_env() -> dict[str, str]:
    """去掉 PYTHONPATH/PYTHONHOME：子进程只能靠 --ledger 注入，不能摸到真实台账。"""
    return {k: v for k, v in os.environ.items()
            if k not in {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"}}


def _run(reports_dir: Path, ledger: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT),
           "--reports-dir", str(reports_dir), "--ledger", str(ledger), *extra]
    cwd = reports_dir if reports_dir.is_dir() else reports_dir.parent
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          cwd=str(cwd), env=_clean_env(), timeout=120)


def test_consistent_scan_is_rc0(tmp_path: Path) -> None:
    ledger = _write_ledger(tmp_path / "ledger.json", [_forward_record()])
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "ok.md").write_text("# 一致\n\n台账里 A 级 1 条，与 GOAL 对齐。\n",
                                   encoding="utf-8")

    proc = _run(reports, ledger)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "actual_forward=1" in proc.stdout
    assert "pipeline=absent" in proc.stdout   # 子进程无法 import 真实台账，走本地判据
    assert "DEVIATION 0" in proc.stdout
    assert "DEVIATION ok.md" not in proc.stdout


def test_only_deviation_is_named(tmp_path: Path) -> None:
    ledger = _write_ledger(tmp_path / "ledger.json", [])
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "consistent.md").write_text("A 级 0 条，无新增。\n", encoding="utf-8")
    (reports / "drifted.md").write_text(
        "开头一句。\n\n上周结论：A 级 2 条可入账。\n", encoding="utf-8")
    (reports / "silent.md").write_text("本报告不含任何计数自述。\n", encoding="utf-8")

    proc = _run(reports, ledger)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "actual_forward=0" in proc.stdout
    assert "CLAIMS 2" in proc.stdout
    dev_line = next(i for i, line in enumerate(
        (reports / "drifted.md").read_text(encoding="utf-8").splitlines(), 1)
        if "A 级 2 条" in line)
    assert f"DEVIATION drifted.md:{dev_line}" in proc.stdout
    assert "claimed=2 actual=0 diff=+2" in proc.stdout
    assert "DEVIATION consistent.md" not in proc.stdout
    assert "CONSISTENT" not in proc.stdout  # 一致的用 OK 标签，偏差只用 DEVIATION 点名
    json_proc = _run(reports, ledger, "--json")
    payload = json.loads(json_proc.stdout)
    assert [d["file"] for d in payload["deviations"]] == ["drifted.md"]
    assert payload["actual_forward"] == 0


def test_no_statement_is_rc0(tmp_path: Path) -> None:
    ledger = _write_ledger(tmp_path / "ledger.json", [])
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "empty.md").write_text("# 没有自述\n\n只有文字。\n", encoding="utf-8")

    proc = _run(reports, ledger)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "CLAIMS 0" in proc.stdout
    assert "DEVIATION 0" in proc.stdout


def test_non_fact_statements_are_skipped(tmp_path: Path) -> None:
    ledger = _write_ledger(tmp_path / "ledger.json", [])
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "guards.md").write_text(
        "- 非 A 级 2 条待处置\n"
        "- 12-04 的两条 forward 记录（1 条 backfill=1）都不是样本\n"
        "- 上一棒目标复核（A 级证据仍 0 条，见 goal_review.md）\n"
        "## 五、测试覆盖\n"
        "- 三日有效 → A 级 3 条、有效日 3 天\n",
        encoding="utf-8")

    proc = _run(reports, ledger)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "DEVIATION 0" in proc.stdout
    assert "CLAIMS 0" in proc.stdout
    assert "reason=negated" in proc.stdout
    assert "reason=parenthetical" in proc.stdout
    assert "reason=section:测试" in proc.stdout
    assert "DEVIATION guards.md" not in proc.stdout


def test_unreadable_inputs_are_rc2(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "x.md").write_text("A 级 0 条\n", encoding="utf-8")

    missing_ledger = _run(reports, tmp_path / "nope.json")
    assert missing_ledger.returncode == 2
    assert "UNREADABLE" in missing_ledger.stdout

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    corrupted = _run(reports, bad_json)
    assert corrupted.returncode == 2

    not_a_list = _write_ledger(tmp_path / "shape.json", ["oops"])  # type: ignore[list-item]
    assert _run(reports, not_a_list).returncode == 2

    good_ledger = _write_ledger(tmp_path / "ok.json", [])
    absent_dir = _run(tmp_path / "no_reports", good_ledger)
    assert absent_dir.returncode == 2


def test_scan_is_read_only(tmp_path: Path) -> None:
    ledger = _write_ledger(tmp_path / "ledger.json", [_forward_record(), _forward_record(backfill=1)])
    digest = hashlib.sha256(ledger.read_bytes()).hexdigest()
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "r.md").write_text("A 级 0 条\n", encoding="utf-8")

    _run(reports, ledger)
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == digest


def test_local_rule_matches_production() -> None:
    pipeline = pytest.importorskip("pipeline.forward_ledger",
                                   reason="裸解释器缺 pandas，生产口径单测在 venv 下跑")
    records = [
        _forward_record(),
        _forward_record(backfill=1),
        _forward_record(predicted_at="2026-12-05T09:00:00+08:00"),
        _forward_record(data_cutoff={"archive_generated_at": "2026-12-05T22:00:00+08:00"}),
        _forward_record(data_cutoff={"archive_generated_at": "2026-12-04T22:00:00+08:00"}),
        {"trade_date": "2026-12-04", "backfill": 0},           # 缺 predicted_at
        _forward_record(predicted_at="not-a-date"),
    ]
    for record in records:
        assert scan.locally_forward_eligible(record) == pipeline.forward_eligible(record), record
