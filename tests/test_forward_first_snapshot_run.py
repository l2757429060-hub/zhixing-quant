"""tests/test_forward_first_snapshot_run.py — 三闸一条命令的编排边界（q-650）

守四件事（accept 四条）：

1. 全过：三条按序各跑一次，最后只打一行 PASS + 三闸各自 rc；
2. 任一非 0 立即停：后面的闸不许再跑（前一条 FAIL 之后的对账不能当地盘证据）；
3. 命令缺失 → rc=2，且一条都不执行；
4. --dry-run 只打印三条命令，不执行。

编排器本身不判任何一闸：这里用 tmp 根下三条假脚本（只回声 + 按环境变量退出）当靶子，
所以测的是「顺序 / 停不停 / rc 透不透 / 是否真执行」，而不是三闸口径。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "forward_first_snapshot_run_under_test", ROOT / "ops" / "forward_first_snapshot_run.py")
runmod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = runmod  # dataclass 要按 __module__ 回查，未注册会 AttributeError
_spec.loader.exec_module(runmod)

DATE = "2026-12-07"
SCRIPTS = {
    "gate": ("scripts/first_snapshot_gate.py", "FAKE_RC_GATE"),
    "record": ("scripts/check_forward_chain.py", "FAKE_RC_RECORD"),
    "diff": ("scripts/selection_vs_snapshot_diff.py", "FAKE_RC_DIFF"),
}


def _fake_body(name: str, envkey: str) -> str:
    return (
        "import os, sys\n"
        "from pathlib import Path\n"
        "with open(os.environ['FAKE_LOG'], 'a', encoding='utf-8') as fh:\n"
        f"    fh.write('{name} ' + ' '.join(sys.argv[1:]) + '\\n')\n"
        f"print('{name} ran')\n"
        f"sys.exit(int(os.environ.get('{envkey}', '0')))\n"
    )


def _make_root(tmp_path: Path, monkeypatch, *, skip: tuple[str, ...] = ()) -> Path:
    """tmp 仓库根：只放需要的假脚本；FAKE_LOG 指向 tmp 里的执行记录。"""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    log = tmp_path / "ran.log"
    monkeypatch.setenv("FAKE_LOG", str(log))
    for name, (rel, envkey) in SCRIPTS.items():
        if name in skip:
            continue
        (root / rel).write_text(_fake_body(name, envkey), encoding="utf-8")
    return root


def _ran(tmp_path: Path) -> list[str]:
    log = tmp_path / "ran.log"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def _invoke(tmp_path: Path, root: Path, *extra: str) -> tuple[int, str]:
    argv = ["--root", str(root), "--python", sys.executable, "--date", DATE, *extra]
    rc = runmod.main(argv)
    return rc, ""


def test_all_pass_runs_three_in_order_and_prints_one_pass_line(tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, monkeypatch)
    rc = runmod.main(["--root", str(root), "--python", sys.executable,
                      "--date", DATE, "--no-incident"])
    assert rc == 0
    ran = _ran(tmp_path)
    assert len(ran) == 3, ran
    # 顺序 + 同一个日期串给三条 + --no-incident 只落在闸1
    assert ran[0] == f"gate --date {DATE} --no-incident", ran
    assert ran[1] == f"record --date {DATE} --record", ran
    assert ran[2] == f"diff --date {DATE}", ran

    out = capsys.readouterr().out.strip().splitlines()
    assert out[-1].startswith("PASS "), out[-1]
    assert f"date={DATE}" in out[-1]
    assert "gate=0" in out[-1] and "record=0" in out[-1] and "diff=0" in out[-1]
    assert sum(1 for line in out if line.startswith("PASS")) == 1


def test_pending_gate_stops_before_record(tmp_path, monkeypatch, capsys):
    """闸1 rc=3=PENDING（快照还没落盘）：后面两闸一条都不许跑。"""
    root = _make_root(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_RC_GATE", "3")
    rc = runmod.main(["--root", str(root), "--python", sys.executable,
                      "--date", DATE, "--no-incident"])
    assert rc == 3
    assert len(_ran(tmp_path)) == 1
    out = capsys.readouterr().out
    assert "PENDING" in out and "STOP 闸1/3" in out
    assert "gate=3" in out and "record=" not in out


def test_failure_returns_that_rc_and_stops(tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_RC_RECORD", "1")
    rc = runmod.main(["--root", str(root), "--python", sys.executable,
                      "--date", DATE, "--no-incident"])
    assert rc == 1
    ran = _ran(tmp_path)
    assert [line.split()[0] for line in ran] == ["gate", "record"], ran
    out = capsys.readouterr().out
    assert "STOP 闸2/3 未过（FAIL）" in out
    assert "gate=0" in out and "record=1" in out and "diff=" not in out
    assert "PASS " not in out


@pytest.mark.parametrize("missing", ["gate", "diff"])
def test_missing_command_returns_rc2_and_runs_nothing(tmp_path, monkeypatch, capsys, missing):
    root = _make_root(tmp_path, monkeypatch, skip=(missing,))
    rc = runmod.main(["--root", str(root), "--python", sys.executable,
                      "--date", DATE, "--no-incident"])
    assert rc == 2
    out = capsys.readouterr().out
    assert "命令缺失" in out and SCRIPTS[missing][0] in out
    if missing == "gate":
        assert _ran(tmp_path) == []
    else:
        assert [line.split()[0] for line in _ran(tmp_path)] == ["gate", "record"]


def test_missing_interpreter_returns_rc2(tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, monkeypatch)
    rc = runmod.main(["--root", str(root), "--python", str(tmp_path / "no-python.exe"),
                      "--date", DATE])
    assert rc == 2
    assert "解释器缺失" in capsys.readouterr().out
    assert _ran(tmp_path) == []


def test_dry_run_prints_three_commands_without_running(tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    rc = runmod.main(["--root", str(root), "--python", sys.executable,
                      "--date", DATE, "--dry-run"])
    assert rc == 0
    assert _ran(tmp_path) == []
    out = capsys.readouterr().out
    for rel, _ in SCRIPTS.values():
        assert str(root / rel) in out
    assert out.count(f"--date {DATE}") == 3
    assert "DRY-RUN 未执行任何命令" in out


def test_bad_date_returns_rc2(tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, monkeypatch)
    rc = runmod.main(["--root", str(root), "--date", "12-07"])
    assert rc == 2
    assert "YYYY-MM-DD" in capsys.readouterr().out
    assert _ran(tmp_path) == []


def test_evidence_all_pass_writes_three_logs_and_summary(tmp_path, monkeypatch):
    """全过：三份 log + summary，rc 全 0、verdict=PASS、stopped_at 为空。"""
    root = _make_root(tmp_path, monkeypatch)
    ev = tmp_path / "ev"
    rc = runmod.main(["--root", str(root), "--python", sys.executable,
                      "--date", DATE, "--evidence", str(ev)])
    assert rc == 0
    assert sorted(p.name for p in ev.iterdir()) == ["diff.log", "gate.log", "record.log", "summary.json"]
    summary = json.loads((ev / "summary.json").read_text(encoding="utf-8"))
    assert summary["verdict"] == "PASS" and summary["stopped_at"] is None
    assert summary["date"] == DATE
    assert [step["rc"] for step in summary["steps"]] == [0, 0, 0]
    assert [step["key"] for step in summary["steps"]] == ["gate", "record", "diff"]
    assert "gate ran" in (ev / "gate.log").read_text(encoding="utf-8")


def test_evidence_record_fail_leaves_two_logs_and_stopped_at(tmp_path, monkeypatch):
    """闸2 FAIL：只有 gate/record 两份 log，summary 记 stopped_at=record、verdict=STOP。"""
    root = _make_root(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_RC_RECORD", "1")
    ev = tmp_path / "ev"
    rc = runmod.main(["--root", str(root), "--python", sys.executable,
                      "--date", DATE, "--evidence", str(ev)])
    assert rc == 1
    assert sorted(p.name for p in ev.iterdir()) == ["gate.log", "record.log", "summary.json"]
    assert not (ev / "diff.log").exists()
    summary = json.loads((ev / "summary.json").read_text(encoding="utf-8"))
    assert summary["verdict"] == "STOP"
    assert summary["stopped_at"] == "record"
    assert [step["key"] for step in summary["steps"]] == ["gate", "record"]
    assert summary["steps"][1]["rc"] == 1


def test_evidence_dir_not_created_on_dry_run(tmp_path, monkeypatch, capsys):
    """--dry-run 不许建 evidence 目录。"""
    root = _make_root(tmp_path, monkeypatch)
    ev = tmp_path / "ev"
    rc = runmod.main(["--root", str(root), "--python", sys.executable,
                      "--date", DATE, "--dry-run", "--evidence", str(ev)])
    assert rc == 0
    assert not ev.exists()
    assert _ran(tmp_path) == []
