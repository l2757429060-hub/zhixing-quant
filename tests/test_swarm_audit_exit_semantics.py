"""swarm audit 退出码语义的单测。

背景：``audit`` 在 verdict=critical 时返回 2 是**正常判定**，不是执行失败；
只读巡检若把它当失败（`set -e` / 通用 runner 的 rc!=0），会误报。
本文件锁住三档语义 + 显式 ``--exit-zero``：

1. critical 默认 rc=2（保留给派工器/CI 当硬门槛）；
2. ok rc=0；
3. 执行异常 rc=1（不冒充 critical=2，异常落 stderr）；
4. ``--exit-zero`` 时 critical 仍 rc=0，但 payload.verdict 仍如实为 critical。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops import swarm as S  # noqa: E402


def _stub(monkeypatch, payload=None, exc=None):
    def fake_audit(root=S.ROOT):
        if exc is not None:
            raise exc
        return payload

    monkeypatch.setattr(S, "audit", fake_audit)


def test_critical默认返回2(monkeypatch, capsys):
    _stub(monkeypatch, {"verdict": "critical", "risks": []})

    rc = S.cli(["audit", "--json"])

    assert rc == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "critical"


def test_ok返回0(monkeypatch, capsys):
    _stub(monkeypatch, {"verdict": "ok", "risks": []})

    rc = S.cli(["audit", "--json"])

    assert rc == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "ok"


def test_异常返回1且不冒充critical(monkeypatch, capsys):
    _stub(monkeypatch, exc=RuntimeError("boom"))

    rc = S.cli(["audit"])

    assert rc == 1
    captured = capsys.readouterr()
    assert "执行失败" in captured.err
    assert "RuntimeError: boom" in captured.err


def test_exit_zero_critical仍rc0但payload不改(monkeypatch, capsys):
    _stub(monkeypatch, {"verdict": "critical", "risks": [{"kind": "x"}]})

    rc = S.cli(["audit", "--json", "--exit-zero"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "critical"
    assert payload["risks"] == [{"kind": "x"}]


def test_check别名同语义(monkeypatch):
    _stub(monkeypatch, {"verdict": "critical", "risks": []})

    assert S.cli(["check", "--exit-zero"]) == 0
