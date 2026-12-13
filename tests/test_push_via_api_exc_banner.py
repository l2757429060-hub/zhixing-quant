"""q-852：scripts/push_via_api.py 未捕获异常的首行可见性。

锁死五件事（验收口径 1/2/3）：
1. 未捕获异常先打一行 `PUSH EXC <类型>: <消息首行>`，再按原退出码 1 退出（rc≠0）；
2. 成功路径不出现该行，返回值原样透传；
3. 横幅只占一行（多行消息只取首行），空消息也带类名，不退回 Traceback 黑箱；
4. SystemExit / KeyboardInterrupt 原样上抛，既有 rc 不被改写；
5. 既有解析契约不变：remote head / `update ref: 200` / `push tree <sha>` 仍可匹配，
   横幅文本自身不会被 push_guard 误判成推送成功（classify_push 口径也不改）。

不触网：全部用假 main / 假 api，只在内存里跑；导入本模块只读本地 git 配置。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCRIPT = PROJECT_ROOT / "scripts" / "push_via_api.py"


def _load() -> "module":  # type: ignore[valid-type]
    spec = importlib.util.spec_from_file_location("pv_api_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def pv():
    return _load()


def _raiser(exc: BaseException):
    def _boom():
        raise exc

    return _boom


# ————————————————— 1) 异常 → 横幅 + rc=1 —————————————————
def test_uncaught_exception_prints_banner_then_rc1(monkeypatch, capsys, pv):
    monkeypatch.setattr(pv, "main", _raiser(ValueError("boom in replay")))
    rc = pv.run()
    out = capsys.readouterr().out
    assert rc == 1
    assert "PUSH EXC ValueError: boom in replay" in out.splitlines()
    # 横幅必须是**第一行**（类名在首行，别让 Traceback 抢在前面）
    assert out.splitlines()[0].startswith("PUSH EXC ValueError:")
    # 不打 traceback 污染解析
    assert "Traceback (most recent call last)" not in out


def test_banner_names_class_for_nonstandard_exception(monkeypatch, capsys, pv):
    class GitJsonBroken(Exception):
        pass

    monkeypatch.setattr(pv, "main", _raiser(GitJsonBroken("expecting value: line 1")))
    assert pv.run() == 1
    out = capsys.readouterr().out
    assert "PUSH EXC GitJsonBroken: expecting value: line 1" in out


def test_empty_message_still_carries_class(monkeypatch, capsys, pv):
    monkeypatch.setattr(pv, "main", _raiser(RuntimeError("")))
    assert pv.run() == 1
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("PUSH EXC RuntimeError:")
    assert "(无消息)" in first


def test_multiline_message_keeps_banner_single_line(monkeypatch, capsys, pv):
    monkeypatch.setattr(
        pv, "main", _raiser(ConnectionError("10054 连接被重置\nTraceback 假第二行")))
    assert pv.run() == 1
    lines = capsys.readouterr().out.splitlines()
    banners = [ln for ln in lines if ln.startswith("PUSH EXC ")]
    assert banners == ["PUSH EXC ConnectionError: 10054 连接被重置"]
    assert all("假第二行" not in ln for ln in banners)


def test_banner_carries_site_line(monkeypatch, capsys, pv):
    monkeypatch.setattr(pv, "main", _raiser(ValueError("where")))
    assert pv.run() == 1
    lines = capsys.readouterr().out.splitlines()
    site = [ln for ln in lines if ln.startswith("PUSH EXC-AT ")]
    assert site and ":" in site[0]


# ————————————————— 2) 成功路径 / 原 rc 不被改写 —————————————————
def test_success_path_has_no_banner(monkeypatch, capsys, pv):
    monkeypatch.setattr(pv, "main", lambda: 0)
    assert pv.run() == 0
    assert "PUSH EXC" not in capsys.readouterr().out


def test_system_exit_passes_through(monkeypatch, capsys, pv):
    monkeypatch.setattr(pv, "main", _raiser(SystemExit(3)))
    with pytest.raises(SystemExit) as ei:
        pv.run()
    assert ei.value.code == 3
    assert "PUSH EXC" not in capsys.readouterr().out


def test_keyboard_interrupt_passes_through(monkeypatch, capsys, pv):
    monkeypatch.setattr(pv, "main", _raiser(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        pv.run()
    assert "PUSH EXC" not in capsys.readouterr().out


# ————————————————— 3) 既有解析契约不变 —————————————————
def test_existing_receipt_parsers_still_match():
    from ops import push_guard as g

    text = ("remote head " + "a" * 40 + "\nupdate ref: 200 {}\npush tree " + "b" * 40 + "\n")
    status = g.UPDATE_REF_RE.search(text)
    tree = g.PUSH_TREE_RE.search(text)
    assert status is not None and status.group(1) == "200"
    assert tree is not None and tree.group(1) == "b" * 40


def test_banner_is_not_mistaken_for_success():
    from ops import push_guard as g

    banner = "PUSH EXC ValueError: expecting value: line 1 column 1 (char 0)"
    res = g.classify_push(banner, rc=1)
    assert res["cls"] == g.Cls.UNKNOWN          # 口径不改：仍归 unknown
    assert "ValueError" in res["detail"]       # 但 detail 现在带类名，不再只剩 Traceback
    assert "update ref" not in res["detail"].lower()


def test_banner_keywords_still_feed_classify():
    """横幅里的网络关键词仍按原规则归类（只加可见性，不动分类）。"""
    from ops import push_guard as g

    banner = "PUSH EXC ConnectionResetError: [WinError 10054] 远程主机强迫关闭了一个现有的连接"
    assert g.classify_push(banner, rc=1)["cls"] == g.Cls.TLS_RESET
