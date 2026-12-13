"""q-283：`queue.py fail` 的存活性闸。

2026-12-07 q-268 竞态：A 路还在跑，B 路一条 fail 就把任务关了。claim 记的
holder_pid 本来就是「这个人还活着」的证据，fail 不看它等于白设租约。

守三件事：
1. in_progress + holder_pid 探活为 True → 拒绝（rc=3），任务仍在 in_progress；
2. 同一场景加 `--force` → 照旧可关（那是明确知情后的手动动作）；
3. 探活为 False（进程已退出/权限不足）→ 放行，别让僵尸记录卡死队列。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import queue as q  # noqa: E402

TASK = "q-999"


def _seed(tmp_path: Path, monkeypatch, *, pid: int) -> Path:
    store = tmp_path / "queue.json"
    store.write_text(json.dumps({
        "version": 1, "seq": 1, "meta": {},
        "items": [{
            "id": TASK, "title": "t", "status": "in_progress", "priority": 3,
            "files": ["a.py"], "claimed_by": "tick:q-999",
            "claimed_at": "2026-12-07T07:00:00", "holder_pid": pid, "note": "",
        }],
    }, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(q, "STORE", store)
    monkeypatch.setattr(q, "jlog", lambda *a, **k: None)
    monkeypatch.setattr(q, "board_leave", lambda *a, **k: None)
    monkeypatch.setattr(q, "wake_dispatcher", lambda *a, **k: None)
    return store


def _status(store: Path) -> str:
    return json.loads(store.read_text(encoding="utf-8"))["items"][0]["status"]


def _run(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["queue.py", *argv])
    return q.main()


def test_live_holder_refuses_fail_with_rc3(tmp_path, monkeypatch, capsys):
    """pid 用当前测试进程（真的活着），走真实 pid_alive 路径。"""
    store = _seed(tmp_path, monkeypatch, pid=os.getpid())
    rc = _run(monkeypatch, "fail", "--id", TASK, "--note", "误关")
    assert rc == 3
    assert _status(store) == "in_progress"
    out = capsys.readouterr().out
    assert "REFUSE" in out and str(os.getpid()) in out and "--force" in out


def test_force_closes_even_if_holder_alive(tmp_path, monkeypatch):
    store = _seed(tmp_path, monkeypatch, pid=os.getpid())
    rc = _run(monkeypatch, "fail", "--id", TASK, "--note", "确认收了工", "--force")
    assert rc == 0
    data = json.loads(store.read_text(encoding="utf-8"))
    assert data["items"][0]["status"] == "failed"
    assert data["items"][0]["holder_pid"] is None


def test_dead_or_unknown_pid_still_closes(tmp_path, monkeypatch):
    store = _seed(tmp_path, monkeypatch, pid=os.getpid())
    monkeypatch.setattr(q, "pid_alive", lambda pid: False)   # 进程已退出/探活失败
    rc = _run(monkeypatch, "fail", "--id", TASK, "--note", "僵死回收")
    assert rc == 0
    assert _status(store) == "failed"
