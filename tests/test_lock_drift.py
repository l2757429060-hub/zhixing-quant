"""tests/test_lock_drift.py — 锁归属漂移巡检（q-516）

验收口径（抄队列，不放宽）：
    残留锁的 owner 与 journal 最近一次 gitlock/gitunlock 不一致 → 报 RED（退出码 2）；
    两者对得上 → OK（0）；只有证据缺口（journal 漏写一边）→ WARN（1）。

全程只写 tmp_path 下的锁和 journal，绝不碰真实 `ops/.git_write.lock` 与
`data/logs/journal.jsonl`：真实锁被测试动一下，正在提交的 tick 立刻撞 `.git/index.lock`。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ops_lock_drift_under_test", ROOT / "ops" / "lock_drift.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ld = _load()
NOW = datetime(2026, 12, 7, 13, 30, 0)


def _lock(tmp_path: Path, *, pid: int = 4242, owner: str = "", ago: int = 30,
          epoch: float | None = 1796621226.326, at: str | None = None) -> Path:
    """造一个锁文件（默认新四字段格式）。"""
    at = at or (NOW - timedelta(seconds=ago)).isoformat(timespec="seconds")
    fields = [str(pid)]
    if epoch is not None:
        fields.append(f"{epoch:.3f}")
    fields.append(at)
    if owner:
        fields.append(owner)
    path = tmp_path / ".git_write.lock"
    path.write_text(" ".join(fields), encoding="utf-8")
    return path


def _journal(tmp_path: Path, events: list[dict]) -> Path:
    path = tmp_path / "journal.jsonl"
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    return path


def _ev(action: str, *, actor: str = "", ts: str = "2026-12-07T13:28:10",
        detail: str = "", target: str = "ops/.git_write.lock", task: str = "") -> dict:
    return {"ts": ts, "actor": actor, "task": task, "action": action,
            "target": target, "detail": detail}


def _run(tmp_path: Path, lock: Path | None, events: list[dict], **kw) -> dict:
    journal = _journal(tmp_path, events)
    return ld.inspect(lock=lock, journal=journal, now=NOW, **kw)


# --- 一致路径 ---------------------------------------------------------------

def test_consistent_hold_is_ok(tmp_path):
    lock = _lock(tmp_path, pid=17108, owner="q-508")
    rep = _run(tmp_path, lock, [_ev("gitlock", actor="tick:q-508", detail="拿到写锁（holder pid 17108）")])
    assert rep["rc"] == 0 and rep["verdict"] == "OK"
    assert rep["lock"]["held"] and rep["lock"]["owner"] == "q-508"
    assert rep["findings"] == []


def test_free_after_release_is_ok(tmp_path):
    rep = _run(tmp_path, tmp_path / "absent.lock", [_ev("gitlock", actor="tick:q-508"),
                                                    _ev("gitunlock", actor="tick:q-508", ts="2026-12-07T13:28:11")])
    assert rep["rc"] == 0 and not rep["lock"]["held"]


def test_non_lock_target_events_are_ignored(tmp_path):
    lock = _lock(tmp_path, owner="q-508")
    rep = _run(tmp_path, lock, [
        _ev("gitlock", actor="tick:q-500", target="ops/other.lock"),
        _ev("gitlock", actor="tick:q-508", detail="拿到写锁（holder pid 4242）"),
    ])
    assert rep["rc"] == 0


# --- 红：归属对不上 ---------------------------------------------------------

def test_owner_mismatch_is_red(tmp_path):
    lock = _lock(tmp_path, owner="q-508")
    rep = _run(tmp_path, lock, [_ev("gitlock", actor="tick:q-509", detail="拿到写锁（holder pid 4242）")])
    assert rep["rc"] == 2
    codes = [f["code"] for f in rep["findings"]]
    assert "owner_mismatch" in codes
    assert "q-508" in rep["findings"][0]["message"] and "q-509" in rep["findings"][0]["message"]


def test_lock_without_owner_vs_journal_owner_is_red(tmp_path):
    lock = _lock(tmp_path, owner="")          # 旧两/三字段锁：没有 owner 列
    rep = _run(tmp_path, lock, [_ev("gitlock", actor="tick:q-509", detail="拿到写锁（holder pid 4242）")])
    assert rep["rc"] == 2
    assert [f["code"] for f in rep["findings"]] == ["lock_owner_missing"]


def test_residual_after_release_is_red(tmp_path):
    lock = _lock(tmp_path, owner="q-508", ago=60)          # 锁 @13:29:00
    rep = _run(tmp_path, lock, [_ev("gitlock", actor="tick:q-508", detail="拿到写锁（holder pid 4242）"),
                                _ev("gitunlock", actor="tick:q-508", ts="2026-12-07T13:29:30",
                                    detail="释放写锁（代放者 pid 4242 → 9999，owner q-508）")])
    assert rep["rc"] == 2
    assert [f["code"] for f in rep["findings"]] == ["residual_after_release"]


def test_residual_after_reclaim_is_red(tmp_path):
    lock = _lock(tmp_path, owner="q-508", ago=60)
    rep = _run(tmp_path, lock, [_ev("gitlock_reclaim", actor="tick:q-509", ts="2026-12-07T13:29:20",
                                    detail="强制回收写锁（pid 4242，持锁 700s 超过强制回收线）")])
    assert rep["rc"] == 2 and rep["findings"][0]["code"] == "residual_after_release"


def test_residual_by_owner_mention_without_pid(tmp_path):
    """reclaim 事件只写了 owner、没写被放的 pid：仍按归属判残留。"""
    lock = _lock(tmp_path, owner="q-508", ago=60)
    rep = _run(tmp_path, lock, [_ev("gitunlock", actor="tick:q-509", ts="2026-12-07T13:29:30",
                                    detail="释放写锁（owner q-508）")])
    assert rep["rc"] == 2 and rep["findings"][0]["code"] == "residual_after_release"


# --- 黄：证据缺口，不阻塞但审计链断了 ---------------------------------------

def test_journal_dangling_is_warn(tmp_path):
    """journal 说拿到了、锁却没了：release 的 journal 漏写（acquire 已 110s，过了秒级持有的噪声区）。"""
    rep = _run(tmp_path, tmp_path / "absent.lock",
               [_ev("gitlock", actor="tick:q-508", detail="拿到写锁（holder pid 4242）")])
    assert rep["rc"] == 1 and rep["findings"][0]["code"] == "journal_dangling"


def test_fresh_unmatched_acquire_is_ok(tmp_path):
    """刚拿下、还没释放的 acquire（10s 内）不算漏记 release——那是正常的秒级持有。"""
    ts = (NOW - timedelta(seconds=10)).isoformat(timespec="seconds")
    rep = _run(tmp_path, tmp_path / "absent.lock",
               [_ev("gitlock", actor="tick:q-508", ts=ts, detail="拿到写锁（holder pid 4242）")])
    assert rep["rc"] == 0


def test_nearby_other_pid_acquire_does_not_fake_owner_mismatch(tmp_path):
    """12:10 之后 journal 里混进过压测的成批 gitlock（actor=tick、pid 各不同）：
    同刻附近有别人的 acquire 不能判归属漂移，只能当「本锁的 acquire 没记上」告警。"""
    lock = _lock(tmp_path, owner="q-508")
    rep = _run(tmp_path, lock, [
        _ev("decision", actor="tick:q-500", ts="2026-12-07T13:20:00", target="", detail="fill"),
        _ev("gitlock", actor="tick", ts="2026-12-07T13:29:59", detail="拿到写锁（holder pid 9999）"),
    ])
    assert rep["rc"] == 1 and rep["findings"][0]["code"] == "no_journal_evidence"


def test_lock_older_than_journal_window_is_warn(tmp_path):
    lock = _lock(tmp_path, owner="q-508", ago=3600)
    rep = _run(tmp_path, lock, [_ev("gitlock", actor="tick:q-509",
                                    detail="拿到写锁（holder pid 9999）")])
    assert rep["rc"] == 1 and rep["findings"][0]["code"] == "evidence_out_of_window"
def test_hold_without_any_journal_evidence_is_warn(tmp_path):
    lock = _lock(tmp_path, owner="q-508")
    rep = _run(tmp_path, lock, [])
    assert rep["rc"] == 1 and rep["findings"][0]["code"] == "no_journal_evidence"


def test_unsigned_journal_is_warn_not_red(tmp_path):
    lock = _lock(tmp_path, owner="q-508")
    rep = _run(tmp_path, lock, [_ev("gitlock", actor="manual", detail="拿到写锁（holder pid 4242）")])
    assert rep["rc"] == 1 and rep["findings"][0]["code"] == "journal_owner_unlogged"


def test_pid_mismatch_same_owner_is_warn(tmp_path):
    lock = _lock(tmp_path, pid=4242, owner="q-508")
    rep = _run(tmp_path, lock, [_ev("gitlock", actor="tick:q-508", detail="拿到写锁（holder pid 9999）")])
    assert rep["rc"] == 1 and rep["findings"][0]["code"] == "pid_mismatch"


# --- 格式兼容 / 尾部截断 ---------------------------------------------------

def test_legacy_two_field_lock_parses(tmp_path):
    at = (NOW - timedelta(seconds=30)).isoformat(timespec="seconds")
    path = tmp_path / ".git_write.lock"
    path.write_text(f"4242 {at}", encoding="utf-8")     # 旧格式：无 epoch、无 owner
    rep = _run(tmp_path, path, [_ev("gitlock", actor="tick:q-508", detail="拿到写锁（holder pid 4242）")])
    assert rep["lock"]["held"] and rep["lock"]["owner"] == ""
    assert rep["rc"] == 2 and rep["findings"][0]["code"] == "lock_owner_missing"


def test_bom_lock_parses(tmp_path):
    lock = _lock(tmp_path, pid=4242, owner="q-508")
    lock.write_text("\ufeff" + lock.read_text(encoding="utf-8"), encoding="utf-8")
    rep = _run(tmp_path, lock, [_ev("gitlock", actor="tick:q-508", detail="拿到写锁（holder pid 4242）")])
    assert rep["lock"]["pid"] == 4242 and rep["rc"] == 0


def test_truncated_tail_still_finds_last_event(tmp_path):
    """journal 大于 max_bytes 时只读尾部：截断标记为真，但最后一条事件照样要找到。"""
    filler = [_ev("decision", actor="tick:q-1", target="", detail="x" * 400) for _ in range(30)]
    events = filler + [_ev("gitlock", actor="tick:q-508", detail="拿到写锁（holder pid 4242）")]
    lock = _lock(tmp_path, owner="q-508")
    rep = _run(tmp_path, lock, events, max_bytes=500)
    assert rep["journal"]["truncated"] is True
    assert rep["journal"]["last"]["action"] == "gitlock"
    assert rep["rc"] == 0


def test_truncated_tail_without_evidence_is_warn(tmp_path):
    lock = _lock(tmp_path, owner="q-508")
    events = [_ev("decision", actor="tick:q-1", target="", detail="x" * 400) for _ in range(30)]
    rep = _run(tmp_path, lock, events, max_bytes=500)
    assert rep["rc"] == 1 and "截断" in rep["findings"][0]["message"]


# --- CLI ---------------------------------------------------------------

def test_cli_json_and_exit_codes(tmp_path, capsys):
    lock = _lock(tmp_path, owner="q-508")
    journal = _journal(tmp_path, [_ev("gitlock", actor="tick:q-509", detail="拿到写锁（holder pid 4242）")])
    rc = ld.main(["--lock", str(lock), "--journal", str(journal), "--json"])
    out = capsys.readouterr().out
    assert rc == 2
    payload = json.loads(out)
    assert payload["verdict"] == "RED" and payload["findings"][0]["code"] == "owner_mismatch"


def test_cli_render_text(tmp_path, capsys):
    lock = _lock(tmp_path, owner="q-508")
    journal = _journal(tmp_path, [_ev("gitlock", actor="tick:q-508", detail="拿到写锁（holder pid 4242）")])
    rc = ld.main(["--lock", str(lock), "--journal", str(journal)])
    text = capsys.readouterr().out
    assert rc == 0 and "结论     OK" in text and "q-508" in text


def test_cli_missing_files_do_not_crash(tmp_path, capsys):
    rc = ld.main(["--lock", str(tmp_path / "none.lock"), "--journal", str(tmp_path / "none.jsonl")])
    assert rc == 0 and "空闲" in capsys.readouterr().out
