"""测试日志隔离回归：pytest 进程不得把测试日志写进生产 logs/app.log。

背景：此前 pytest 全量运行会把测试夹具数据（如不存在的代码 000000）的
"无市值数据"等告警写进生产 app.log，连续多轮误导日志巡检（2026-09-05 第3/4/6/7轮）。
修复：tests/conftest.py 导入期设置 LOG_DIR=<root>/logs/pytest。
"""
import logging
import os
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PYTEST_LOG_DIR = _PROJECT_ROOT / "logs" / "pytest"


def _env_without_log_dir():
    """去掉 LOG_DIR 的干净环境，模拟"没有 conftest 帮忙设置"的直跑入口。"""
    return {k: v for k, v in os.environ.items() if k != "LOG_DIR"}


def _app_log_handlers():
    """root logger 中所有 baseFilename 指向 app.log 的文件 handler。"""
    out = []
    for h in logging.getLogger().handlers:
        fn = getattr(h, "baseFilename", "")
        if fn and Path(fn).name == "app.log":
            out.append(h)
    return out


def test_no_handler_points_to_production_app_log():
    """当前 pytest 进程内，不允许任何文件 handler 指向生产 logs/app.log。"""
    prod = (_PROJECT_ROOT / "logs" / "app.log").resolve()
    for h in _app_log_handlers():
        base = Path(h.baseFilename).resolve()
        assert base != prod, f"发现指向生产 app.log 的文件 handler: {base}"


def test_fresh_init_redirects_to_logs_pytest():
    """子进程全新初始化 utils.logger 时，文件日志必须落在 logs/pytest。

    pytest 进程内 root logger 已被插件占用，无法原地触发干净初始化，
    故用子进程模拟真实首次初始化路径（conftest 设置的 LOG_DIR 会被继承）。
    """
    code = (
        "from utils.logger import get_logger;"
        "get_logger('tests.log_isolation_subproc');"
        "import logging;"
        "fs=[getattr(h,'baseFilename','') for h in logging.getLogger().handlers"
        " if getattr(h,'baseFilename','') and __import__('pathlib').Path(getattr(h,'baseFilename')).name=='app.log'];"
        "print('HANDLERS:' + repr(fs))"
    )
    r = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        cwd=str(_PROJECT_ROOT), capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"子进程初始化失败: {r.stderr[-500:]}"
    line = next(l for l in r.stdout.splitlines() if l.startswith("HANDLERS:"))
    handlers = eval(line[len("HANDLERS:"):])
    assert handlers, "全新初始化应挂载 app.log 文件 handler"
    for fn in handlers:
        assert Path(fn).resolve().parent == _PYTEST_LOG_DIR.resolve(), (
            f"测试文件日志必须写入 logs/pytest，实际: {fn}"
        )


def test_pytest_process_without_conftest_still_isolated():
    """保险丝回归：conftest 未生效（如 --noconftest、直跑测试文件）时，
    只要 pytest 在 sys.modules，utils.logger 也必须把文件日志重定向到 logs/pytest。

    背景：2026-09-05 10:24 生产 app.log 再现夹具特征日志（000001 假交易日），
    说明存在绕过 conftest 的 pytest 类入口；第8轮在 logger 内加保险丝兜底。
    """
    code = (
        "import pytest, os;"  # noqa: F401 — 模拟 pytest 进程但无 conftest 设置 LOG_DIR
        "os.environ.pop('LOG_DIR', None);"
        "from utils.logger import get_logger;"
        "get_logger('tests.fuse_probe');"
        "import logging, pathlib;"
        "fs=[getattr(h,'baseFilename','') for h in logging.getLogger().handlers"
        " if getattr(h,'baseFilename','') and pathlib.Path(getattr(h,'baseFilename')).name=='app.log'];"
        "print('HANDLERS:' + repr(fs))"
    )
    r = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        cwd=str(_PROJECT_ROOT), capture_output=True, text=True, timeout=60,
        env=_env_without_log_dir(),
    )
    assert r.returncode == 0, f"子进程初始化失败: {r.stderr[-500:]}"
    line = next(l for l in r.stdout.splitlines() if l.startswith("HANDLERS:"))
    handlers = eval(line[len("HANDLERS:"):])
    assert handlers, "pytest 进程应挂载 app.log 文件 handler"
    for fn in handlers:
        assert Path(fn).resolve().parent == _PYTEST_LOG_DIR.resolve(), (
            f"无 conftest 时 pytest 进程也必须写入 logs/pytest，实际: {fn}"
        )


def test_dump_e2e_payload_self_isolates():
    """dump_e2e_payload.py 直跑（非 pytest、无 conftest）必须自隔离到 logs/pytest。

    背景：2026-09-05 10:34 该脚本直跑把 50 只夹具股票的整条流水线日志
    （股票总数: 50、市值覆盖率过低等）写进了生产 logs/app.log。
    """
    target = _PROJECT_ROOT / "tests" / "dump_e2e_payload.py"
    code = (
        "import os, runpy, pathlib, logging;"
        "os.environ.pop('LOG_DIR', None);"
        "runpy.run_path(r'" + str(target) + "', run_name='wb_probe');"
        "fs=[getattr(h,'baseFilename','') for h in logging.getLogger().handlers"
        " if getattr(h,'baseFilename','') and pathlib.Path(getattr(h,'baseFilename')).name=='app.log'];"
        "print('HANDLERS:' + repr(fs))"
    )
    r = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        cwd=str(_PROJECT_ROOT), capture_output=True, text=True, timeout=120,
        env=_env_without_log_dir(),
    )
    assert r.returncode == 0, f"dump 脚本导入失败: {r.stderr[-500:]}"
    line = next(l for l in r.stdout.splitlines() if l.startswith("HANDLERS:"))
    handlers = eval(line[len("HANDLERS:"):])
    assert handlers, "导入 dump 脚本应触发 logger 初始化并挂载文件 handler"
    for fn in handlers:
        assert Path(fn).resolve().parent == _PYTEST_LOG_DIR.resolve(), (
            f"dump 脚本直跑必须写入 logs/pytest，实际: {fn}"
        )
