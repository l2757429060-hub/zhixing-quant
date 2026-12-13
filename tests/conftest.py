"""测试默认离线。需要HTTP响应的单测必须显式mock，禁止真实AI/通知副作用。"""
import os
import sys
from pathlib import Path

import pytest
import requests

# ── 测试日志隔离 ──
# pytest 进程若不设置 LOG_DIR，utils.logger 会把测试输出写进生产 logs/app.log，
# 测试夹具数据（如不存在的代码 000000）产生的告警曾多次误导日志巡检。
# 必须在 conftest 导入期（任何测试模块 import utils.logger 之前）设置。
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 强制赋值（非 setdefault）：测试日志必须隔离，不受外部环境误设的 LOG_DIR 影响。
# utils/logger.py 另有 pytest 保险丝兜底 --noconftest / 直跑测试文件等绕过场景。
os.environ["LOG_DIR"] = str(_PROJECT_ROOT / "logs" / "pytest")

# ── 标准库同名遮蔽隔离（q-285） ──
# `ops/queue.py` 与标准库 `queue` 同名。哪个测试把 `ops/` 插进 sys.path，随后用
# ProcessPoolExecutor 就会炸：Windows spawn 子进程会**复制父进程的 sys.path**，
# 子进程 `from queue import Empty` 命中 `ops/queue.py` →
# `ImportError: cannot import name 'Empty' from 'queue' (…\ops\queue.py)`。
# 实测 tests/test_queue_dupe.py 在收集期插入 `ops/`，和 test_review_repairs 的
# ProcessPool 用例组合跑就失败，单文件独跑才绿。
# 这里在每个用例前后都摘掉「目录里有 queue.py 的 sys.path 条目」——不靠插条目的测试记得还回去。
_SHADOW_MODULES = ("queue",)


def stdlib_shadow_paths(paths=None) -> list[str]:
    """sys.path 里会把标准库同名模块遮蔽掉的**项目内**目录（本项目就是 ops/）。

    只查项目根以内的条目：标准库自己的 `Lib/` 目录里也有 queue.py，那是正主，
    摘掉它整台机器就 `No module named 'pdb'` 了（2026-12-07 实测踩过）。
    """
    bad: list[str] = []
    root = _PROJECT_ROOT.resolve()
    for p in list(sys.path if paths is None else paths):
        if not p:
            continue
        try:
            pp = Path(p).resolve()
            if pp == root or root not in pp.parents:
                continue  # 项目根必须留着（import backtest/utils），项目外一律不动
            if any((pp / f"{name}.py").is_file() for name in _SHADOW_MODULES):
                bad.append(p)
        except OSError:
            continue
    return bad


def sanitize_sys_path() -> list[str]:
    """摘掉遮蔽条目，返回被摘掉的（幂等）。"""
    dropped = stdlib_shadow_paths()
    for p in dropped:
        while p in sys.path:
            sys.path.remove(p)
    return dropped


sanitize_sys_path()  # 收集期就清一次，防 conftest 之前被别的插件插进来


@pytest.fixture(autouse=True)
def isolate_stdlib_shadow():
    """每个用例前后都清：ProcessPool 复制的是「建池那一刻」的 sys.path，必须干净。"""
    sanitize_sys_path()
    yield
    sanitize_sys_path()


# ── gitlock journal 隔离（q-488） ──
# 单测只 monkeypatch 锁文件（`ASTOCK_GITLOCK_PATH`/`gling.LOCK`），`_jlog` 却一直写生产
# `data/logs/journal.jsonl`：2026-12-07 12:10~12:50 实测 657 条 actor=manual 的
# gitlock/gitlock_reclaim/gitunlock 事件全是 pytest 产生的（每次跑换一个 pid），
# 既冲掉协作健康里的冲突白干口径，又让 journal 体量虚增。
# 这里在会话级把 gitlock 的 journal 落到临时文件；子进程测试继承环境变量同样生效。
@pytest.fixture(autouse=True, scope="session")
def isolate_gitlock_journal(tmp_path_factory):
    sink = tmp_path_factory.mktemp("gitlock_journal") / "journal.jsonl"
    prev = os.environ.get("ASTOCK_GITLOCK_JOURNAL")
    os.environ["ASTOCK_GITLOCK_JOURNAL"] = str(sink)
    try:
        yield sink
    finally:
        if prev is None:
            os.environ.pop("ASTOCK_GITLOCK_JOURNAL", None)
        else:
            os.environ["ASTOCK_GITLOCK_JOURNAL"] = prev


# ── journal 默认写入口隔离（q-498） ──
# dispatcher 的 warn 走 `_sibling("journal").log(...)`，默认路径是生产
# `data/logs/journal.jsonl`；单测里加载 dispatcher 并触发 warn 就会往生产灌假事件
# （2026-12-07 当天 5337 条 warn 里就有测试进程的份）。
# ops/journal.py 加了 `ASTOCK_JOURNAL_PATH` 注入口，这里会话级指到临时文件：
# 显式传 path 的用例不受影响，子进程（继承 env）也一样。
@pytest.fixture(autouse=True, scope="session")
def isolate_default_journal(tmp_path_factory):
    sink = tmp_path_factory.mktemp("journal_sink") / "journal.jsonl"
    prev = os.environ.get("ASTOCK_JOURNAL_PATH")
    os.environ["ASTOCK_JOURNAL_PATH"] = str(sink)
    try:
        yield sink
    finally:
        if prev is None:
            os.environ.pop("ASTOCK_JOURNAL_PATH", None)
        else:
            os.environ["ASTOCK_JOURNAL_PATH"] = prev


@pytest.fixture(autouse=True)
def no_external_http(monkeypatch):
    def blocked(self, method, url, **kwargs):
        raise requests.ConnectionError('测试禁止真实HTTP调用，请显式mock: ' + str(url).split('?')[0])
    monkeypatch.setattr(requests.sessions.Session, 'request', blocked)
