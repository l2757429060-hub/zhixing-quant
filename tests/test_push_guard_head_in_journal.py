"""tests/test_push_guard_head_in_journal.py — 失败/未验证事件进 journal 要带本地完整 head（q-807）

q-785 的归因脚本（scripts/push_gap_after_fix.py）用 `journal_push_proof_audit.parse_detail`
抽 `local <sha>`，失败事件整段没有这个形状，于是「推的是哪个提交」事后答不出。这里钉死：

1. 失败事件的 journal detail 带 `head=<40 位本地 HEAD>`，且能被 parse_detail 认成 local；
2. 未验证事件同样带 head=<40 位>，`local ?` 能补就补成完整 sha；
3. 成功事件一个字都不加 head；
4. HEAD 读不到/抛异常 → `head=-`、不崩（只降级，不改变结论）；
5. 推送判定与退出码不变（_success_report / _fail_report 的 rc 与改前一致）；
6. 幂等：同一条文本补两次不会出现两个 head=。
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pg = _load("push_guard_head_in_journal_under_test", "ops/push_guard.py")
audit = _load("journal_push_proof_audit_under_test",
              "scripts/journal_push_proof_audit.py")

REAL_HEAD = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                           capture_output=True, text=True, check=True).stdout.strip()
SHA40 = re.compile(r"[0-9a-f]{40}")


def _capture(monkeypatch) -> list[dict]:
    """把 jlog 换成只记账的假实现：检验写进 journal 的原文，不真写盘。"""
    rows: list[dict] = []

    def fake(action: str, detail: str, target: str = "") -> None:
        rows.append({"action": action, "detail": detail, "target": target})

    monkeypatch.setattr(pg, "jlog", fake)
    return rows


def _args():
    return SimpleNamespace(close=False, keep=False)


def _fail(cls: str = "dns") -> dict:
    """用演练错误串造一条该分类的失败结果；unknown 用无法识别的串。"""
    if cls == "unknown":
        return pg.classify_push("weird transport error, exit rc=1", rc=1)
    return pg.classify_push(pg._SIMULATED_ERRORS[cls], rc=1)


def test_failure_journal_carries_full_head(monkeypatch, tmp_path):
    """失败事件：journal detail 带 head=<40hex>，且审计口径能解析出 local sha。"""
    monkeypatch.setattr(pg, "FAILURE_LOG", tmp_path / "f.jsonl")
    rows = _capture(monkeypatch)

    pg.record_push_failure(_fail("dns"), "直连")

    assert len(rows) == 1, "一次失败只该留一条 push 记录"
    d = rows[0]["detail"]
    assert d.startswith("推送失败[直连]｜cls=dns｜"), d
    assert f"head={REAL_HEAD}" in d
    assert f"local {REAL_HEAD}" in d
    assert "next=" in d and "getaddrinfo failed" in d
    assert d.count("head=") == 1, f"head= 不许叠两个：{d}"
    # 真正补洞：q-785 的 parse_detail 认得出本地提交，不再算「缺 local sha」
    proof = audit.parse_detail(d)
    assert proof["local"] == REAL_HEAD, proof
    assert proof["state"] == "failed"


def test_unverified_journal_carries_full_head(monkeypatch, capsys):
    """未验证事件：head=<40hex> 插在「推送未验证」之后，rc 仍是 4。"""
    rows = _capture(monkeypatch)
    monkeypatch.setattr(pg, "divergence",
                        lambda: {"state": "unknown", "local_head": "", "remote_head": "",
                                 "error": "API ERR status=403"})

    rc = pg._success_report(True, "直连", _args(), None, False,
                            out="update ref: 200\n")  # 没有 push tree，自证不了

    out = capsys.readouterr().out
    assert rc == pg.RC_PUSH_UNVERIFIED and "PUSH UNVERIFIED" in out
    d = rows[0]["detail"]
    assert d.startswith("直连推送未验证"), d
    assert f"head={REAL_HEAD}" in d
    assert f"local {REAL_HEAD}" in d, "local ? 能补就补成完整 sha"
    assert d.count("head=") == 1
    proof = audit.parse_detail(d)
    assert proof["local"] == REAL_HEAD and proof["state"] == "unverified"


def test_ok_journal_has_no_head(monkeypatch, capsys):
    """成功事件不加 head（它只属于失败/未验证）。"""
    rows = _capture(monkeypatch)
    monkeypatch.setattr(pg, "divergence",
                        lambda: {"state": "same", "local_head": REAL_HEAD,
                                 "remote_head": REAL_HEAD, "error": ""})

    rc = pg._success_report(True, "直连", _args(), None, False, out="update ref: 200\n")

    assert rc == pg.RC_PUSH_OK and "PUSH OK" in capsys.readouterr().out
    assert "head=" not in rows[0]["detail"], rows[0]["detail"]


def test_head_unreadable_degrades_to_dash(monkeypatch, tmp_path, capsys):
    """HEAD 读不到/抛异常 → head=-，不抛异常；local 段宁缺不编。"""
    monkeypatch.setattr(pg, "FAILURE_LOG", tmp_path / "f.jsonl")
    rows = _capture(monkeypatch)

    def boom():
        raise RuntimeError("git gone")

    monkeypatch.setattr(pg, "local_head", boom)

    pg.record_push_failure(_fail("unknown"), "无代理直连")   # 不许把异常带出来
    d = rows[0]["detail"]
    assert "head=-" in d and re.search(r"\blocal [0-9a-f]", d) is None, d

    err = capsys.readouterr().err
    assert "WARN" in err and "RuntimeError" in err, "降级也要留一行证据"

    # 未验证同样降级，rc 不变
    rows.clear()
    monkeypatch.setattr(pg, "divergence",
                        lambda: {"state": "unknown", "local_head": "", "remote_head": "",
                                 "error": "API ERR status=403"})
    rc = pg._success_report(True, "直连", _args(), None, False, out="update ref: 200\n")
    assert rc == pg.RC_PUSH_UNVERIFIED
    assert "head=-" in rows[0]["detail"]


def test_rc_unchanged(monkeypatch, tmp_path):
    """判定与退出码不变：失败仍 rc=1，成功仍 0，未验证仍 4。"""
    monkeypatch.setattr(pg, "FAILURE_LOG", tmp_path / "f.jsonl")
    _capture(monkeypatch)

    assert pg._fail_report(_fail("auth"), "直连", None, False, _args()) == 1

    monkeypatch.setattr(pg, "divergence",
                        lambda: {"state": "same", "local_head": REAL_HEAD,
                                 "remote_head": REAL_HEAD, "error": ""})
    assert pg._success_report(True, "直连", _args(), None, False, "update ref: 200\n") == 0

    monkeypatch.setattr(pg, "divergence",
                        lambda: {"state": "unknown", "local_head": "", "remote_head": "",
                                 "error": "API ERR status=403"})
    assert pg._success_report(True, "直连", _args(), None, False, "update ref: 200\n") \
        == pg.RC_PUSH_UNVERIFIED


def test_unverified_detail_is_idempotent(monkeypatch):
    """同一条文本补两次也只留一个 head=。"""
    text = "直连推送未验证 local ? / remote ?（API ERR status=403）"
    once = pg.unverified_journal_detail(text, head=REAL_HEAD)
    twice = pg.unverified_journal_detail(once, head=REAL_HEAD)
    assert once == twice
    assert once.count("head=") == 1 and f"local {REAL_HEAD}" in once
