"""scripts/claim_reconcile.py 的契约测试（q-382）。

三方对账的全部价值在「只报不改」：把三本账里只有一处登记的条目挑出来，
说清它卡在谁身上（队列/黑板/槽位、pid 活没活），但绝不顺手 release / 摘黑板。
这里钉住四件事：三类幽灵各能认出来、pid 交叉占用能被识破、双处登记不算幽灵、
输入缺文件时 rc=2 而不是静默 rc=0。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("claim_reconcile", ROOT / "scripts" / "claim_reconcile.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _queue(*items: dict) -> dict:
    return {"version": 1, "seq": 1, "items": list(items), "meta": {}}


def _item(tid: str, status: str, holder: int | None = None, by: str | None = None) -> dict:
    return {
        "id": tid,
        "title": tid,
        "status": status,
        "claimed_by": by,
        "claimed_at": "2026-12-07T08:00:00",
        "holder_pid": holder,
    }


def _board(*tasks: tuple[str, str]) -> dict:
    return {
        "version": 1,
        "agents": {
            tid: {"task": tid, "files": ["x.py"], "since": seen, "last_seen": seen, "note": ""}
            for tid, seen in tasks
        },
    }


def _slots(*rows: tuple[int, str, str]) -> list:
    return [{"pid": pid, "task": tid, "ts_start": start, "log": "l.log"} for pid, tid, start in rows]


def _write(tmp_path: Path, queue: dict, board: dict, slots: list) -> tuple[str, str, str]:
    paths = []
    for name, payload in (("q.json", queue), ("b.json", board), ("s.json", slots)):
        p = tmp_path / name
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        paths.append(str(p))
    return tuple(paths)  # type: ignore[return-value]


def _run(mod, tmp_path, queue, board, slots, monkeypatch=None, alive=None, extra=()):
    q, b, s = _write(tmp_path, queue, board, slots)
    if alive is not None:
        monkeypatch.setattr(mod, "pid_alive", alive)
    return mod.main(["--queue", q, "--board", b, "--slots", s, *extra])


def test_three_sources_agree_rc0(tmp_path, monkeypatch, capsys):
    mod = _load()
    rc = _run(
        mod, tmp_path,
        _queue(_item("q-1", "in_progress", 111, "q-1")),
        _board(("q-1", "2026-12-07T08:01:00")),
        _slots((111, "q-1", "2026-12-07T08:00:00")),
        monkeypatch, lambda pid: True,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "三方一致" in out
    report = _run_json(mod, tmp_path, _queue(_item("q-1", "in_progress", 111, "q-1")),
                       _board(("q-1", "2026-12-07T08:01:00")),
                       _slots((111, "q-1", "2026-12-07T08:00:00")), monkeypatch, lambda pid: True)
    assert report["counts"]["ghosts"] == 0
    assert [r["class"] for r in report["rows"]] == ["OK"]


def _run_json(mod, tmp_path, queue, board, slots, monkeypatch, alive):
    import io
    import contextlib

    buf = io.StringIO()
    q, b, s = _write(tmp_path, queue, board, slots)
    monkeypatch.setattr(mod, "pid_alive", alive)
    with contextlib.redirect_stdout(buf):
        mod.main(["--json", "--queue", q, "--board", b, "--slots", s])
    return json.loads(buf.getvalue())


def test_slot_only_residue_rc1(tmp_path, monkeypatch, capsys):
    mod = _load()
    rc = _run(
        mod, tmp_path,
        _queue(_item("q-7", "done", 222, "q-7")),
        _board(),
        _slots((222, "q-7", "2026-12-07T07:00:00")),
        monkeypatch, lambda pid: False,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "SLOT_ONLY" in out
    assert "已退出" in out
    assert "槽位仍登记该任务号" in out


def test_queue_only_dead_holder_is_dead_claim(tmp_path, monkeypatch, capsys):
    mod = _load()
    rc = _run(
        mod, tmp_path,
        _queue(_item("q-9", "in_progress", 333, "q-9")),
        _board(),
        _slots(),
        monkeypatch, lambda pid: False,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "QUEUE_ONLY" in out
    assert "死认领" in out


def test_slot_pid_alive_without_claim_is_idle_residue(tmp_path, monkeypatch, capsys):
    mod = _load()
    rc = _run(
        mod, tmp_path,
        _queue(_item("q-5", "done", 777, "q-5")),
        _board(),
        _slots((888, "q-5", "2026-12-07T07:30:00")),
        monkeypatch, lambda pid: True,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "活着但没持任何在跑任务" in out


def test_queue_only_live_holder_suspects_bypass(tmp_path, monkeypatch, capsys):
    mod = _load()
    rc = _run(
        mod, tmp_path,
        _queue(_item("q-9", "in_progress", 333, "q-9")),
        _board(),
        _slots(),
        monkeypatch, lambda pid: True,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "绕过派工器" in out


def test_board_only_stale_entry(tmp_path, monkeypatch, capsys):
    mod = _load()
    rc = _run(
        mod, tmp_path,
        _queue(_item("q-3", "done", 444, "q-3")),
        _board(("q-3", "2020-01-01T00:00:00")),
        _slots(),
        monkeypatch, lambda pid: None, extra=("--stale-min", "30"),
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "BOARD_ONLY" in out
    assert "黑板没摘" in out
    assert "30 分钟未更新" in out or "未更新" in out


def test_slot_pid_busy_on_other_task_is_exposed(tmp_path, monkeypatch, capsys):
    mod = _load()
    rc = _run(
        mod, tmp_path,
        _queue(_item("q-2", "in_progress", 555, "q-2")),
        _board(("q-2", "2026-12-07T08:01:00")),
        _slots((555, "q-1", "2026-12-07T07:00:00")),
        monkeypatch, lambda pid: True,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "SLOT_ONLY" in out
    assert "实际在跑 q-2" in out


def test_two_sources_without_slot_is_partial_not_ghost(tmp_path, monkeypatch, capsys):
    mod = _load()
    rc = _run(
        mod, tmp_path,
        _queue(_item("q-4", "in_progress", 666, "q-4")),
        _board(("q-4", "2026-12-07T08:01:00")),
        _slots(),
        monkeypatch, lambda pid: True,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "PARTIAL" in out
    assert "缺槽位登记" in out


def test_dispatcher_reconcile_matches_queue_count():
    """B1 线：派工器槽位对账后，条数恒等于队列 in_progress 条数（少记被纠正）。"""
    spec = importlib.util.spec_from_file_location(
        "dp_reconcile_under_test", ROOT / "ops" / "dispatcher.py")
    dp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp_mod)
    items = [{"id": f"q-{n}", "status": "in_progress"} for n in range(1, 9)]
    slots = [{"pid": 100 + i, "task": f"q-{n}"} for i, n in enumerate(range(1, 7))]
    new_slots, _ = dp_mod.reconcile_slots(slots, items, alive_check=lambda pid, s: True)
    assert len(new_slots) == 8
    assert [s["task"] for s in new_slots] == [f"q-{n}" for n in range(1, 9)]


def test_missing_input_is_rc2(tmp_path, monkeypatch, capsys):
    mod = _load()
    monkeypatch.setattr(mod, "pid_alive", lambda pid: True)
    q, _, _ = _write(tmp_path, _queue(), {}, [])
    rc = mod.main(["--queue", q, "--board", str(tmp_path / "nope.json"), "--slots", str(tmp_path / "nope2.json")])
    out = capsys.readouterr().out
    assert rc == 2
    assert "缺文件" in out
    assert "无法判定" in out


def test_json_report_is_machine_readable(tmp_path, monkeypatch):
    mod = _load()
    report = _run_json(
        mod, tmp_path,
        _queue(_item("q-1", "in_progress", 111, "q-1")),
        _board(("q-1", "2026-12-07T08:01:00")),
        _slots((999, "q-8", "2026-12-07T07:30:00")),
        monkeypatch, lambda pid: False,
    )
    assert report["counts"]["queue_in_progress"] == 1
    assert report["counts"]["ghosts"] == 1
    ghost = [r for r in report["rows"] if r["class"] == "SLOT_ONLY"][0]
    assert ghost["task"] == "q-8"
    assert ghost["slots"][0]["pid_alive"] is False
    assert report["errors"] == []
