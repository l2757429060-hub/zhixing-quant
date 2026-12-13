"""distill_window.ps1 的 -Task 透传与 -DryRun（q-361）。

背景：q-355 体检出配比偏斜——factor_expr 767 条（51.8%），需求占比约 8%；
缺口全在 announcement_extract / kb_qa / ai_review。窗口脚本原来是四任务混采，
补采时没法只跑缺的三类，等于每多跑一条 factor_expr 都在放大偏斜。

改法是给 distill_window.ps1 加 -Task（透传给 distill_batch 的 --task），
并加 -DryRun：只打印要交给 python 的 argv 就退出，不查 GPU、不起老师。
本测试就是靠 -DryRun 在不占显存的前提下把「参数到底传没传进去」钉住。
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "distill_window.ps1"


def run_window(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPT),
            *args,
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


def dryrun_argv(*args: str) -> list[str]:
    proc = run_window("-DryRun", "-BudgetSeconds", "600", *args)
    assert proc.returncode == 0, proc.stderr
    line = next(
        (ln for ln in proc.stdout.splitlines() if ln.startswith("DRYRUN ")),
        "",
    )
    assert line, f"没有 DRYRUN 行：{proc.stdout!r} {proc.stderr!r}"
    return line[len("DRYRUN ") :].split()


def test_script_exists():
    assert SCRIPT.exists(), "scripts/distill_window.ps1 不见了"


def test_dryrun_without_task_has_no_task_flag():
    argv = dryrun_argv()
    assert "--task" not in argv
    assert "--budget-seconds" in argv
    assert argv[argv.index("--budget-seconds") + 1] == "600"


def test_task_is_passed_through_verbatim():
    argv = dryrun_argv("-Task", "announcement_extract,kb_qa,ai_review")
    idx = argv.index("--task")
    assert argv[idx + 1] == "announcement_extract,kb_qa,ai_review"


def test_single_task_passthrough():
    argv = dryrun_argv("-Task", "announcement_extract")
    assert argv[argv.index("--task") + 1] == "announcement_extract"


def test_dryrun_never_starts_teacher_or_builds_real_args():
    """-DryRun 必须真的只打印：stdout 里不该出现「起老师」那类运行时日志。"""
    proc = run_window("-DryRun", "-BudgetSeconds", "600")
    assert proc.returncode == 0
    for marker in ("老师", "BLOCK", "起老师前可用内存"):
        assert marker not in proc.stdout


def test_param_block_declares_new_switches():
    text = SCRIPT.read_text(encoding="utf-8-sig")
    assert "[string]$Task" in text
    assert "[switch]$DryRun" in text
