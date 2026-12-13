"""ops/preflight_night.py 的离线单测：只测判定，不碰真实计划任务与显存。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ops import preflight_night as pf


def _write_script(tmp_path: Path, body: str, bom: bool = True) -> Path:
    path = tmp_path / "night_train.ps1"
    data = body.encode("utf-8")
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + data)
    return path


GOOD = """
$env:USE_HUB_KERNELS = "NO"
$gateScript = Join-Path $PSScriptRoot 'model_load_gate.py'
$pyQwen = Join-Path $root ".venv-qwen\\Scripts\\python.exe"
$gateOut = (& $pyQwen $gateScript 2>&1 | Out-String)
& $py -c "from qwen_tuning import train_control; r=train_control.apply({'paused': False}, by='night_window')"
& $py -m qwen_tuning.self_train_loop --samples 12
& $py -c "from qwen_tuning import train_control; r=train_control.apply({'paused': True}, by='night_window')"
"""


def test_has_utf8_bom_true_and_false():
    assert pf.has_utf8_bom(b"\xef\xbb\xbfabc")
    assert not pf.has_utf8_bom(b"abc")
    assert not pf.has_utf8_bom(b"")
    assert not pf.has_utf8_bom(b"\xef\xbb")


def test_gate_must_come_before_unpause():
    assert pf.gate_before_unpause(GOOD)

    # 只保留赋值行、把真正的执行挪到解暂停之后：必须判 False
    reordered = GOOD.replace(
        "$gateOut = (& $pyQwen $gateScript 2>&1 | Out-String)",
        "",
    ).replace(
        "& $py -m qwen_tuning.self_train_loop --samples 12",
        "& $py -m qwen_tuning.self_train_loop --samples 12\n& $pyQwen $gateScript",
    )
    assert not pf.gate_before_unpause(reordered)

    # 只有赋值、根本没有执行：也算不通过
    assert not pf.gate_before_unpause(
        "$gateScript = Join-Path $PSScriptRoot 'model_load_gate.py'\n"
        "& $py -c \"apply({'paused': False})\""
    )
    assert not pf.gate_before_unpause("nothing here")


def test_gate_env_detects_plain_venv():
    assert pf.gate_uses_qwen_env(GOOD)
    wrong = GOOD.replace("& $pyQwen $gateScript", "& $py $gateScript")
    assert not pf.gate_uses_qwen_env(wrong)


def test_repause_present():
    assert pf.repause_present(GOOD)
    assert not pf.repause_present("apply({'paused': False})")


def test_validate_not_hardcoded():
    assert pf.validate_not_hardcoded('-File "night_train.ps1"')
    assert not pf.validate_not_hardcoded('-File "night_train.ps1" -Validate')
    assert not pf.validate_not_hardcoded('-File "night_train.ps1" -DryRun')


def test_parse_task_json_maps_enum_state():
    raw = json.dumps(
        {
            "State": 3,
            "Actions": {"Execute": "powershell.exe", "Arguments": '-File "x.ps1"'},
            "Triggers": {"StartBoundary": "2026-12-06T02:00:00+08:00"},
        }
    )
    parsed = pf.parse_task_json(raw)
    assert parsed["state"] == "Ready"
    assert parsed["arguments"] == '-File "x.ps1"'
    assert parsed["start_boundary"].startswith("2026-12-06T02:00")


def test_parse_task_json_accepts_list_and_bad_input():
    assert pf.parse_task_json("[]") == {
        "state": "", "execute": "", "arguments": "", "start_boundary": "",
    }
    assert pf.parse_task_json("not json") == {}


def test_judge_task_flags_validate_and_disabled():
    checks = {c.name: c for c in pf.judge_task(
        {"state": "Disabled", "arguments": "-File night_train.ps1 -Validate",
         "start_boundary": "2026-12-06T02:00:00"}
    )}
    assert not checks["task.state"].ok
    assert not checks["task.no_validate"].ok
    assert checks["task.script"].ok
    assert checks["task.trigger_0200"].ok


def test_judge_script_all_pass(tmp_path: Path):
    path = _write_script(tmp_path, GOOD)
    checks = {c.name: c for c in pf.judge_script(path, GOOD)}
    assert all(c.ok for c in checks.values()), {n: c.detail for n, c in checks.items()}


def test_judge_script_missing_bom_is_blocking(tmp_path: Path):
    path = _write_script(tmp_path, GOOD, bom=False)
    checks = {c.name: c for c in pf.judge_script(path, GOOD)}
    assert not checks["script.bom"].ok
    assert checks["script.bom"].blocking


def test_judge_script_reports_missing_file(tmp_path: Path):
    checks = pf.judge_script(tmp_path / "nope.ps1", None)
    assert len(checks) == 1 and not checks[0].ok


def test_judge_control_requires_true():
    assert pf.judge_control({"paused": True}).ok
    assert not pf.judge_control({"paused": False}).ok
    assert not pf.judge_control({}).ok


def test_report_exit_codes():
    r = pf.Report()
    r.add(pf.Check("a", True, "ok"))
    assert r.exit_code == 0
    r.add(pf.Check("b", False, "warn", blocking=False))
    assert r.exit_code == 2
    r.add(pf.Check("c", False, "block", blocking=True))
    assert r.exit_code == 1
    assert len(r.blockers) == 1 and len(r.warnings) == 1


def test_run_preflight_uses_injected_task_probe(tmp_path: Path):
    """整条链路可以完全不碰真实计划任务：注入 probe 即可。"""
    (tmp_path / "scripts").mkdir()
    _write_script(tmp_path / "scripts", GOOD)
    task = {
        "state": "Ready",
        "arguments": '-File "night_train.ps1"',
        "start_boundary": "2026-12-06T02:00:00+08:00",
    }
    report = pf.run_preflight(tmp_path, task_probe=lambda _name: task, skip_env=True)
    names = {c.name for c in report.checks}
    assert "task.no_validate" in names
    assert "script.bom" in names
    # skip_env 时不出现导入检查
    assert not any(n.startswith("env.import") for n in names)


# ── Python 版窗口（ops/jobs/night_train.py）的判据 ──────────────────────────────
GOOD_JOB = """
WINDOW_START_HOUR = 2
WINDOW_END_HOUR = 4


def run_gate():
    return _run([str(venv_python(".venv-qwen")), str(GATE)])


def set_paused(paused, reason):
    pass


def main():
    if not run_gate():
        return 0
    set_paused(False, "start")
    set_paused(True, "end")
"""

GOOD_SHIM = '$env:USE_HUB_KERNELS = "NO"\n$cli = @("-m", "ops.jobs.night_train")\n'


def _job_scenario(tmp_path: Path, job_body: str = GOOD_JOB, shim_body: str = GOOD_SHIM):
    script = tmp_path / "scripts"
    script.mkdir(parents=True, exist_ok=True)
    path = _write_script(script, shim_body)
    job = tmp_path / "ops" / "jobs" / "night_train.py"
    job.parent.mkdir(parents=True, exist_ok=True)
    job.write_text(job_body, encoding="utf-8")
    return {c.name: c for c in pf.judge_script(path, shim_body)}


def test_job_style_checks_all_pass(tmp_path: Path):
    checks = _job_scenario(tmp_path)
    assert all(c.ok for c in checks.values()), {n: c.detail for n, c in checks.items()}
    assert "job.syntax" in checks and "shim.delegates" in checks


def test_job_gate_after_unpause_blocks(tmp_path: Path):
    bad = GOOD_JOB.replace(
        '    if not run_gate():\n        return 0\n    set_paused(False, "start")',
        '    set_paused(False, "start")\n    if not run_gate():\n        return 0',
    )
    checks = _job_scenario(tmp_path, job_body=bad)
    assert not checks["job.gate_before_unpause"].ok
    assert checks["job.gate_before_unpause"].blocking


def test_job_gate_env_must_be_qwen(tmp_path: Path):
    bad = GOOD_JOB.replace('venv_python(".venv-qwen")', 'venv_python(".venv")')
    checks = _job_scenario(tmp_path, job_body=bad)
    assert not checks["job.gate_env"].ok


def test_job_repause_required(tmp_path: Path):
    bad = GOOD_JOB.replace('    set_paused(True, "end")\n', "")
    checks = _job_scenario(tmp_path, job_body=bad)
    assert not checks["job.repause"].ok


def test_shim_with_training_body_blocks(tmp_path: Path):
    shim = GOOD_SHIM + '& $py -m qwen_tuning.self_train_loop --samples 12\n'
    checks = _job_scenario(tmp_path, shim_body=shim)
    assert not checks["shim.delegates"].ok


def test_job_window_change_is_warning_not_blocker(tmp_path: Path):
    changed = GOOD_JOB.replace("WINDOW_START_HOUR = 2", "WINDOW_START_HOUR = 1")
    checks = _job_scenario(tmp_path, job_body=changed)
    assert not checks["job.window"].ok
    assert not checks["job.window"].blocking
