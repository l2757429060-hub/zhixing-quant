"""tests/test_dashboard_instance_count.py — 8091 看板实例计数（q-559）的单测。

守四件事：
  1 真机形状（.venv 启动器 + 它 exec 出的解释器，命令行逐字相同）→ roots=1 total=2 rc=0；
  2 真双开（两个各自独立的 root）→ roots=2 rc=1；
  3 父子顺序乱序 / 父进程不在表里 / 表被裁剪 → 判根不依赖行序，也不靠父进程必须出现；
  4 命令行、pid 重复、ExecutablePath 读不到这些脏数据的口径不许漂。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dic = _load("dashboard_instance_count_under_test", "scripts/dashboard_instance_count.py")

VENV = str(dic.VENV_PYTHON)
CAP = r"D:\Python\Python314\python.exe"
CMD = f'"{VENV}" -m qwen_tuning.web_dashboard --host 127.0.0.1 --port 8091 --trust-proxy'


def P(pid, ppid, exe, cmd=CMD):
    return dic.Proc(pid, ppid, exe, cmd)


def test_zero_instances_is_quiet():
    r = dic.count([])
    assert (r["roots"], r["total"], r["exit_code"]) == (0, 0, 0)
    assert "roots=0 total=0" in dic.render(r)


def test_shim_plus_interpreter_is_one_instance():
    """真机 2026-12-07 的形状：34308 启动器(ppid=43516) → 24736 解释器(ppid=34308)。"""
    r = dic.count([P(24736, 34308, CAP), P(34308, 43516, VENV)])
    assert (r["roots"], r["total"]) == (1, 2)
    assert r["root_pids"] == [34308]
    assert r["exit_code"] == 0
    assert r["procs"][0]["role"] == "interpreter"  # 按 pid 排序，24736 在前
    assert r["procs"][1]["role"] == "root"


def test_two_independent_roots_is_double_start():
    r = dic.count([
        P(100, 1, VENV), P(101, 100, CAP),
        P(200, 1, VENV), P(201, 200, CAP),
    ])
    assert (r["roots"], r["total"], r["exit_code"]) == (2, 4, 1)
    assert r["root_pids"] == [100, 200]
    assert "疑似双开" in dic.render(r)


def test_parent_missing_from_table_still_root():
    """父进程已被回收、表里没有 → 父不是看板，仍是 root（不能因此漏数）。"""
    r = dic.count([P(34308, 999999, VENV)])
    assert (r["roots"], r["total"], r["exit_code"]) == (1, 1, 0)


def test_order_does_not_matter():
    a = dic.count([P(24736, 34308, CAP), P(34308, 43516, VENV)])
    b = dic.count([P(34308, 43516, VENV), P(24736, 34308, CAP)])
    assert (a["roots"], a["total"], a["root_pids"]) == (b["roots"], b["total"], b["root_pids"])
    assert a["root_pids"] == [34308]


def test_lone_interpreter_is_not_a_root():
    """只剩解释器、启动器不在表里：可执行文件不是 .venv shim → 不算 root（按定义不猜）。"""
    r = dic.count([P(24736, 34308, CAP)])
    assert (r["roots"], r["total"], r["exit_code"]) == (0, 1, 0)
    assert "看板未运行" in dic.render(r)


def test_cmdline_variants_and_non_dashboard_ignored():
    r = dic.count([
        P(10, 1, VENV, cmd=f'"{VENV}" -m qwen_tuning.web_dashboard --port 8091'),
        P(11, 1, VENV, cmd=f'"{VENV}" qwen_tuning/web_dashboard.py --port 8091'),
        P(12, 1, VENV, cmd=f'"{VENV}" qwen_tuning\\web_dashboard.py --port 8091'),
        P(13, 1, VENV, cmd=f'"{VENV}" -m qwen_tuning.web_dashboard_helper --port 8091'),
        P(14, 1, VENV, cmd=f'"{VENV}" -m webui.gateway --port 8090'),
        P(15, 1, VENV, cmd=f'"{VENV}" scripts/dashboard_instance_count.py'),
    ])
    assert r["total"] == 3
    assert r["roots"] == 3
    assert r["exit_code"] == 1


def test_duplicate_pid_deduped():
    r = dic.count([P(34308, 43516, VENV), P(34308, 43516, VENV), P(24736, 34308, CAP)])
    assert (r["roots"], r["total"], r["duplicates"]) == (1, 2, 1)


def test_unreadable_executable_is_reported_not_guessed():
    r = dic.count([P(34308, 43516, ""), P(24736, 34308, CAP)])
    assert r["roots"] == 0 and r["total"] == 2
    assert r["unknown_exe"] == [34308]
    assert "roots 可能低报" in dic.render(r)


def test_cli_uses_injected_collector(capsys):
    rc = dic.main([], collect=lambda: [P(34308, 43516, VENV), P(24736, 34308, CAP)])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines()[0] == "roots=1 total=2"


def test_cli_double_start_rc1_and_json(capsys):
    rc = dic.main(["--json"], collect=lambda: [P(100, 1, VENV), P(200, 1, VENV)])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1 and payload["roots"] == 2 and payload["total"] == 2


def test_cli_collect_failure_is_rc3(capsys):
    def boom():
        raise RuntimeError("cim 挂了")

    rc = dic.main([], collect=boom)
    assert rc == 3
    assert "collect failed" in capsys.readouterr().err


def test_table_file_offline(tmp_path, capsys):
    table = tmp_path / "table.json"
    table.write_text(json.dumps([
        {"ProcessId": 34308, "ParentProcessId": 43516, "ExecutablePath": VENV, "CommandLine": CMD},
        {"ProcessId": 24736, "ParentProcessId": 34308, "ExecutablePath": CAP, "CommandLine": CMD},
    ]), encoding="utf-8")
    rc = dic.main(["--table", str(table)])
    assert rc == 0
    assert "roots=1 total=2" in capsys.readouterr().out
