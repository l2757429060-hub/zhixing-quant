"""tests/test_gitlock_journal_isolation.py — 测试事件不许写进生产 journal（q-488）

起因：2026-12-07 12:10~12:50 的 40 分钟里，`data/logs/journal.jsonl` 进了 657 条
actor=manual 的 gitlock / gitlock_reclaim / gitunlock 事件（`触发场景 acquire/test`、
pid 999999 一类），全是 pytest 直跑 `ops/gitlock.py` 产生的：
单测都 monkeypatch 了锁文件（`ASTOCK_GITLOCK_PATH`/`gling.LOCK`），唯独 `_jlog`
一直写生产 journal，每次 pytest 换一个 pid。

验收口径（抄队列，不放宽）：
① 定位写源；② 测试一律注入临时 journal（`ASTOCK_GITLOCK_JOURNAL`：off=不写、<路径>=落到该文件）；
③ 跑完测试真 journal 行数不变；④ 相关用例全绿；⑤ 实跑前后行数打印一致。
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REAL_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
JOURNAL_ENV = "ASTOCK_GITLOCK_JOURNAL"


def _load_gitlock():
    """独立加载一份 gitlock（不共享 test_gitlock.py 里被 patch 过的模块实例）。"""
    spec = importlib.util.spec_from_file_location("ops_gitlock_journal_probe", ROOT / "ops" / "gitlock.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gling = _load_gitlock()


def _real_journal_has(token: str) -> bool:
    """生产 journal 里有没有这个令牌。按内容查而不是比行数：别的 tick 同时在写，行数会动。"""
    if not REAL_JOURNAL.exists():
        return False
    return token in REAL_JOURNAL.read_text(encoding="utf-8", errors="replace")


def _token() -> str:
    return f"q488probe{uuid.uuid4().hex[:8]}"


# --- ① 写源定位：注入语义本身 -------------------------------------------------


@pytest.mark.parametrize("raw,skip", [("", False), ("off", True), ("0", True),
                                      ("false", True), ("no", True), ("OFF", True)])
def test_journal_target_parsing(monkeypatch, raw, skip):
    if raw:
        monkeypatch.setenv(JOURNAL_ENV, raw)
    else:
        monkeypatch.delenv(JOURNAL_ENV, raising=False)
    got_skip, got_path = gling.journal_target()
    assert got_skip is skip
    assert got_path is None


def test_journal_target_path_injection(monkeypatch, tmp_path):
    meta = tmp_path / "journal.jsonl"
    monkeypatch.setenv(JOURNAL_ENV, str(meta))
    skip, path = gling.journal_target()
    assert skip is False and path == meta


# --- ②③ 不设置时写真实 journal 的风险由 conftest 兜住 -------------------------------


def test_conftest_points_journal_elsewhere():
    """conftest 会话级注入必须生效——这是「跑完测试真 journal 不变」的总闸。"""
    sink = os.environ.get(JOURNAL_ENV, "")
    assert sink, f"未设 {JOURNAL_ENV}：测试会污生产 journal"
    assert Path(sink).resolve() != REAL_JOURNAL.resolve()


def test_jlog_off_writes_nothing(monkeypatch, tmp_path):
    """off：真调用 acquire/release（走真实 _jlog，不 patch 它）也不许在生产 journal 留痕。"""
    monkeypatch.setattr(gling, "LOCK", tmp_path / ".git_write.lock")
    monkeypatch.setattr(gling, "POLL", 0.05)
    monkeypatch.setenv(JOURNAL_ENV, "off")
    tok = _token()
    assert gling.acquire(wait=0, by=tok) is True
    assert gling.release(by=tok) is True
    assert not _real_journal_has(tok), "off 仍写进生产 journal"


def test_jlog_path_injection_lands_in_temp_file(monkeypatch, tmp_path):
    """<路径>：事件落到注入文件，生产 journal 里查不到这个令牌。"""
    meta = tmp_path / "j.jsonl"
    monkeypatch.setenv(JOURNAL_ENV, str(meta))
    monkeypatch.setattr(gling, "LOCK", tmp_path / ".git_write.lock")
    tok = _token()
    assert gling.acquire(wait=0, by=tok) is True
    assert gling.release(by=tok) is True
    rows = [json.loads(ln) for ln in meta.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["action"] for r in rows] == ["gitlock", "gitunlock"]
    assert all(tok in (r.get("actor") or "") for r in rows)
    assert not _real_journal_has(tok)


# --- ④ 老毛病复现：只换锁路径、不 patch `_jlog` 的进程 --------------------------------

_PROBE_WORKER = r'''
import importlib.util, os, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("gl_probe", r"__GL__")
gl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gl)
lock = Path(r"__LOCK__")
gl.LOCK = lock                      # 只换锁路径——旧写法就是这样，_jlog 仍指向生产 journal
lock.write_text("999999 2020-01-01T00:00:00", encoding="utf-8")
ok = gl.acquire(wait=0, by="__TOKEN__")   # 触发僵尸锁回收（触发场景 acquire）
gl.release(by="__TOKEN__")
print("OK" if ok else "FAIL")
'''


def test_naive_subprocess_cannot_touch_real_journal(tmp_path):
    """端到端：子进程跑「只 monkeypatch 锁路径」的老写法，生产 journal 行数/内容都不变。"""
    sink = os.environ.get(JOURNAL_ENV, "")
    if not sink:
        pytest.skip(f"未设 {JOURNAL_ENV}，跳过（避免本用例自己去污染生产 journal）")
    tok = _token()
    code = (_PROBE_WORKER
            .replace("__GL__", str(ROOT / "ops" / "gitlock.py"))
            .replace("__LOCK__", str(tmp_path / ".git_write.lock"))
            .replace("__TOKEN__", tok))
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    before = REAL_JOURNAL.stat().st_size if REAL_JOURNAL.exists() else 0
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-400:]
    assert not _real_journal_has(tok), "子进程仍写进了生产 journal"
    # 生产 journal 只可能因为别的 tick 并发写入变大；这里只断「没有本用例的令牌」，
    # 行数一致性在实跑证据里打印（不能与并发 tick 抢行数断言）。
    assert REAL_JOURNAL.stat().st_size >= before
    # 而且事件确实被记下来了（落注入文件，不是丢掉）
    sink_text = Path(sink).read_text(encoding="utf-8") if Path(sink).exists() else ""
    assert tok in sink_text, "注入文件中没有本次事件：journal 被静默丢弃了"
