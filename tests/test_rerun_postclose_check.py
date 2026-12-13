"""tests/test_rerun_postclose_check.py — rerun_postclose 的只读对账模式（q-324）

守四件事：
  1 历史日期在 --check 下能跑（补跑闸门的 not_today 只作提示，不挡住对账）；
  2 三处齐全 → consistent=True / rc=0；缺一处 → consistent=False / rc=1；
  3 --check 永不执行管线（run 被调用即失败）；
  4 --check 与 --run、--ledger 与无 --check 的组合按参数错误退出 2。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rp = _load("rerun_postclose_under_test", "ops/rerun_postclose.py")

DAY = "2026-12-04"
NOW = datetime(2026, 12, 7, 8, 30)


def make_archive(data_dir: Path, day: str, stamp: str = "180421", updated: int = 5171) -> None:
    archive = data_dir / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    payload = {
        "archive_id": f"{day}_{stamp}",
        "created_at": f"{day}T18:04:21+08:00",
        "reference_date": day,
        "source": "shared_indicators",
        "stats": {"total_stocks": 5189, "updated": updated, "failed": 0},
        "extra": {},
    }
    (archive / f"{day}_{stamp}.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def make_selection(data_dir: Path, day: str, stamp: str = "110726_267870") -> None:
    d = data_dir / "reports" / "selections" / f"{day}_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.md").write_text("# report\n", encoding="utf-8")
    (d / "selection.json").write_text("{}", encoding="utf-8")


def make_gate(gate_log: Path, day: str, line: str) -> None:
    gate_log.parent.mkdir(parents=True, exist_ok=True)
    gate_log.write_text(f"{day} 09:00:00 {line}\n", encoding="utf-8")


def test_check_accepts_historical_date_that_rerun_refuses(tmp_path):
    """12-04 是历史日期：--run 会被 not_today 拒绝，--check 照样给结论。"""
    data_dir = tmp_path / "data"
    gate_log = tmp_path / "pipeline_gate.log"
    make_gate(gate_log, DAY, "启动 daily_pipeline.bat")
    make_archive(data_dir, DAY)
    make_selection(data_dir, DAY)

    guard = rp.guard(DAY, now=NOW, gate_log=gate_log, data_dir=data_dir)
    assert guard["ok"] is False and guard["code"] == "not_today"

    payload = rp.check(DAY, now=NOW, gate_log=gate_log, data_dir=data_dir, root=tmp_path)
    assert payload["mode"] == "check" and payload["date"] == DAY
    assert payload["counts"] == {"gate_lines": 1, "archive": 1, "selection": 1}
    assert payload["consistent"] is True
    assert payload["rerun_guard"]["code"] == "not_today"   # 提示保留，但不影响 rc
    assert payload["errors"] == 0


def test_check_flags_missing_side_as_inconsistent(tmp_path):
    """gate 有启动、归档有 1 份，但选股目录缺失 → error + consistent=False。"""
    data_dir = tmp_path / "data"
    gate_log = tmp_path / "pipeline_gate.log"
    make_gate(gate_log, DAY, "启动 daily_pipeline.bat")
    make_archive(data_dir, DAY)

    payload = rp.check(DAY, now=NOW, gate_log=gate_log, data_dir=data_dir, root=tmp_path)
    codes = {f["code"] for f in payload["findings"]}
    assert "archive_without_selection" in codes
    assert payload["consistent"] is False and payload["errors"] >= 1
    text = rp.format_check(payload)
    assert "差异" in text and "补跑闸门" in text


def test_check_never_runs_the_pipeline(tmp_path, monkeypatch):
    """--check 只读：真跑 main 一次，run() 不该被调用。"""
    data_dir = tmp_path / "data"
    gate_log = tmp_path / "pipeline_gate.log"
    make_gate(gate_log, DAY, "启动 daily_pipeline.bat")
    make_archive(data_dir, DAY)
    make_selection(data_dir, DAY)

    def boom(*_a, **_k):
        raise AssertionError("--check 不许执行管线")

    monkeypatch.setattr(rp, "run", boom)
    monkeypatch.setattr(rp, "ROOT", tmp_path)
    rc = rp.main(["--check", "--date", DAY, "--gate-log", str(gate_log),
                  "--data-dir", str(data_dir)])
    assert rc == 0


def test_check_rc_one_when_errors_present(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    gate_log = tmp_path / "pipeline_gate.log"     # 故意不建：gate_log_missing 是 error
    make_archive(data_dir, DAY)
    monkeypatch.setattr(rp, "ROOT", tmp_path)
    rc = rp.main(["--check", "--date", DAY, "--gate-log", str(gate_log),
                  "--data-dir", str(data_dir)])
    assert rc == 1


def test_param_guards():
    assert rp.main(["--check", "--run", "--date", DAY]) == 2
    assert rp.main(["--ledger", "--date", DAY]) == 2


def test_ledger_section_is_opt_in(tmp_path, monkeypatch):
    """不传 --ledger 时不碰 ledger（也不 import pandas 那条链）。"""
    data_dir = tmp_path / "data"
    gate_log = tmp_path / "pipeline_gate.log"
    make_gate(gate_log, DAY, "启动 daily_pipeline.bat")
    make_archive(data_dir, DAY)
    make_selection(data_dir, DAY)
    payload = rp.check(DAY, now=NOW, gate_log=gate_log, data_dir=data_dir, root=tmp_path)
    assert "ledger" not in payload
