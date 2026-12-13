"""ops/handoff.py 的单测：归档追加、槽位配对、简报拼装。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("handoff_under_test", ROOT / "ops" / "handoff.py")
handoff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(handoff)


def _rec(event, pid, ts_start="2026-12-06T19:00:00", **kw):
    return {"event": event, "pid": pid, "ts_start": ts_start, **kw}


def test_record_appends_jsonl(tmp_path):
    archive = tmp_path / "handoff.jsonl"
    handoff.record({"event": "start", "pid": 1}, path=archive)
    handoff.record({"event": "finish", "pid": 1, "rc": 0}, path=archive)
    rows = handoff.load(archive)
    assert [r["event"] for r in rows] == ["start", "finish"]
    assert rows[0]["ts"]  # 自动补时间戳


def test_load_skips_broken_lines(tmp_path):
    archive = tmp_path / "handoff.jsonl"
    archive.write_text('{"event": "start", "pid": 1}\n不是 json\n\n', encoding="utf-8")
    assert len(handoff.load(archive)) == 1
    assert handoff.load(tmp_path / "missing.jsonl") == []


def test_open_slots_pairs_start_and_finish():
    rows = [_rec("start", 11), _rec("start", 22), _rec("finish", 11)]
    assert [r["pid"] for r in handoff.open_slots(rows)] == [22]


def test_last_of_returns_latest():
    rows = [_rec("finish", 1, ts_start="a"), _rec("finish", 2, ts_start="b")]
    assert handoff.last_of(rows, "finish")["pid"] == 2
    assert handoff.last_of(rows, "start") is None


def test_queue_snapshot_counts_defer_and_next(tmp_path):
    queue = tmp_path / "queue.json"
    queue.write_text(
        json.dumps(
            {
                "items": [
                    {"id": "q-1", "status": "done", "priority": 1},
                    {"id": "q-2", "status": "in_progress", "priority": 2, "title": "在跑"},
                    {"id": "q-3", "status": "pending", "priority": 5, "title": "低优先"},
                    {"id": "q-4", "status": "pending", "priority": 1, "title": "高优先"},
                    {"id": "q-5", "status": "pending", "priority": 0, "defer_until": "2026-12-31T00:00:00"},
                ]
            }
        ),
        encoding="utf-8",
    )
    snap = handoff.queue_snapshot(queue, now=__import__("datetime").datetime(2026, 12, 6, 20, 0))
    assert snap["done"] == 1
    assert snap["pending"] == 3
    assert snap["deferred"] == 1
    assert snap["claimable"] == 2
    assert snap["next"]["id"] == "q-4"   # q-5 被 defer 顶掉，q-4 才是下一件
    assert snap["in_progress"]["id"] == "q-2"


def test_queue_snapshot_missing_file_is_soft(tmp_path):
    snap = handoff.queue_snapshot(tmp_path / "nope.json")
    assert snap["error"]


def test_closed_in_window_filters(tmp_path):
    queue = tmp_path / "queue.json"
    queue.write_text(
        json.dumps({"items": [
            {"id": "a", "status": "done", "closed_at": "2026-12-06T19:30:00"},
            {"id": "b", "status": "done", "closed_at": "2026-12-06T10:00:00"},
            {"id": "c", "status": "pending"},
        ]}),
        encoding="utf-8",
    )
    got = handoff.closed_in_window("2026-12-06T19:00:00", "2026-12-06T20:00:00", queue)
    assert [x["id"] for x in got] == ["a"]


def test_brief_builds_from_sources(tmp_path, monkeypatch):
    (tmp_path / "data" / "logs").mkdir(parents=True)
    (tmp_path / "ops").mkdir()
    (tmp_path / "reports").mkdir()
    archive = tmp_path / "data" / "logs" / "handoff.jsonl"
    archive.write_text(
        "\n".join([
            json.dumps(_rec("start", 101, log="a.log")),
            json.dumps({
                "event": "finish", "pid": 101, "ts_start": "2026-12-06T19:00:00",
                "ts_end": "2026-12-06T19:20:00", "rc": 0, "log": "a.log",
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "ops" / "queue.json").write_text(
        json.dumps({"items": [{"id": "q-9", "status": "pending", "priority": 2, "title": "下一件"}]}),
        encoding="utf-8",
    )
    (tmp_path / "reports" / "decisions_log.md").write_text("### 19:10 某决策\n正文\n", encoding="utf-8")

    monkeypatch.setattr(handoff, "git_commits", lambda since, until=None, root=None: [
        {"sha": "abc1234", "time": "19:15", "subject": "feat: 交接存档"}
    ])
    monkeypatch.setattr(handoff, "closed_in_window", lambda since, until=None, path=None: [
        {"id": "q-7", "status": "done", "title": "旧任务"}
    ])

    payload = handoff.brief(root=tmp_path)
    assert payload["last_finish"]["pid"] == 101
    assert payload["commits"][0]["sha"] == "abc1234"
    assert payload["closed"][0]["id"] == "q-7"
    assert payload["queue"]["next"]["id"] == "q-9"

    text = handoff.render(payload)
    assert "上一位" in text
    assert "abc1234" in text
    assert "q-9" in text


def _dump(root, rel, obj):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return p


def test_slot_snapshot_merges_slots_queue_and_board(tmp_path):
    _dump(tmp_path, "ops/.dispatcher_slots.json", [
        {"task": "q-a", "pid": 11, "files": ["x.py"], "ts_start": "2026-12-07T09:00:00"},
    ])
    _dump(tmp_path, "ops/queue.json", {"items": [
        {"id": "q-b", "status": "in_progress", "files": ["y.py"], "claimed_at": "2026-12-07T09:10:00"},
        {"id": "q-c", "status": "pending"},
    ]})
    _dump(tmp_path, "ops/.collab_state.json", {"lanes": {
        "q-a": {"task": "q-a", "files": ["z.py"], "since": "2026-12-07T09:00:00"},
    }})
    snap = handoff.slot_snapshot(tmp_path)
    rows = {r["task"]: r for r in snap["rows"]}
    assert set(rows) == {"q-a", "q-b"}
    assert rows["q-a"]["files"] == ["x.py", "z.py"]           # 槽位与黑板取并集
    assert set(rows["q-a"]["sources"]) == {"slots", "board"}
    assert rows["q-b"]["files"] == ["y.py"]
    assert rows["q-b"]["sources"] == ["queue"]
    assert snap["counts"] == {"slots": 1, "queue": 1, "board": 1}
    assert snap["unknown"] == []


def test_slot_snapshot_survives_missing_slots(tmp_path):
    _dump(tmp_path, "ops/queue.json", {"items": [
        {"id": "q-b", "status": "in_progress", "files": ["y.py"], "claimed_at": "2026-12-07T09:10:00"},
    ]})
    snap = handoff.slot_snapshot(tmp_path)
    assert "缺失" in snap["error"]                             # 降级说明，不假装 0 路
    assert [r["task"] for r in snap["rows"]] == ["q-b"]
    assert snap["consistent"] is False
    assert "未声明" not in "".join(r["task"] for r in snap["rows"])


def test_slot_snapshot_empty_sources_is_unknown(tmp_path):
    snap = handoff.slot_snapshot(tmp_path)
    assert snap["rows"] == []
    text = handoff.render(handoff.brief(root=tmp_path))
    assert "查不到在跑的任务" in text


def test_slot_snapshot_row_without_files_is_flagged(tmp_path):
    _dump(tmp_path, "ops/.dispatcher_slots.json", [{"task": "q-x", "pid": 7}])
    snap = handoff.slot_snapshot(tmp_path)
    assert snap["unknown"] == ["q-x"]
    text = handoff.render(handoff.brief(root=tmp_path))
    assert "文件未知" in text and "字段不全" in text


def test_journal_recent_filters_window_and_alerts(tmp_path):
    now = __import__("datetime").datetime(2026, 12, 7, 10, 0, 0)
    rows = [
        {"ts": "2026-12-07T09:55:00", "actor": "tick:q-1", "action": "error", "detail": "炸了"},
        {"ts": "2026-12-07T09:40:00", "actor": "dispatcher", "action": "warn", "detail": "槽位对不上"},
        {"ts": "2026-12-07T09:58:00", "actor": "tick:q-2", "action": "done", "detail": "收口"},
        {"ts": "2026-12-07T08:50:00", "actor": "tick:q-3", "action": "error", "detail": "窗口外"},
    ]
    p = tmp_path / "data" / "logs" / "journal.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n坏行\n", encoding="utf-8")
    jr = handoff.journal_recent(tmp_path, minutes=30, now=now)
    assert jr["window_minutes"] == 30
    assert jr["total"] == 3
    assert jr["alert_total"] == 2
    assert [a["action"] for a in jr["alerts"]] == ["warn", "error"]   # 保持时间顺序
    assert jr["since"] == "2026-12-07T09:30:00"


def test_render_shows_slots_and_journal_sections(tmp_path, monkeypatch):
    monkeypatch.setattr(handoff, "git_commits", lambda *a, **k: [])
    monkeypatch.setattr(handoff, "closed_in_window", lambda *a, **k: [])
    _dump(tmp_path, "ops/queue.json", {"items": [
        {"id": "q-run", "status": "in_progress", "title": "在跑", "files": ["a.py"],
         "claimed_at": "2026-12-07T09:40:00"},
    ]})
    p = tmp_path / "data" / "logs" / "journal.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"ts": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
                             "actor": "dispatcher", "action": "warn", "detail": "slot_task_mismatch"},
                            ensure_ascii=False), encoding="utf-8")
    text = handoff.render(handoff.brief(root=tmp_path))
    assert "在跑每一路" in text and "q-run" in text
    assert "最近 30 分钟 journal" in text and "slot_task_mismatch" in text


def test_brief_without_records_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(handoff, "git_commits", lambda *a, **k: [])
    monkeypatch.setattr(handoff, "closed_in_window", lambda *a, **k: [])
    payload = handoff.brief(root=tmp_path)
    assert payload["last_finish"] is None
    assert "没有 finish 记录" in handoff.render(payload)


# ── 五段式线路交接简报 ──────────────────────────────────────────────────


def _line_fixture(tmp_path):
    _dump(tmp_path, "ops/queue.json", {"items": [
        {"id": "q-run", "status": "in_progress", "title": "在跑", "files": ["a.py"],
         "claimed_by": "tick:q-run", "claimed_at": "2026-12-07T09:40:00",
         "progress": [{"ts": "2026-12-07T09:50:00", "note": "等 q-200 的对账结果"}]},
    ]})
    _dump(tmp_path, "ops/.collab_state.json", {"lanes": {
        "q-run": {"task": "q-run", "owner": "tick:q-run", "files": ["a.py"],
                  "since": "2026-12-07T09:40:00", "note": "进度"},
    }})


def test_line_brief_has_all_five_sections(tmp_path, monkeypatch):
    _line_fixture(tmp_path)
    monkeypatch.setattr(handoff, "git_commits", lambda since, until=None, root=None: [
        {"sha": "abc1234", "time": "09:45", "subject": "feat: 线路简报"}
    ])
    payload = handoff.line_brief(tmp_path, task="q-run")
    assert handoff.validate_line_brief(payload) == []
    sec = payload["sections"]
    for label in handoff.LINE_SECTIONS:
        assert label in sec
    text = handoff.render_line_brief(payload)
    for title in handoff.SECTION_TITLES.values():
        assert title in text
    # ① 文件 + 提交号；④ 卡点与等待
    assert "a.py" in text and "abc1234" in text
    assert "q-200" in text and "等 q-200" in text


def test_line_brief_missing_section_errors_not_silent(tmp_path, monkeypatch):
    _line_fixture(tmp_path)
    monkeypatch.setattr(handoff, "git_commits", lambda *a, **k: [])
    payload = handoff.line_brief(tmp_path, task="q-run")
    del payload["sections"]["locks"]          # 故意缺一段
    assert handoff.validate_line_brief(payload) == ["locks"]
    try:
        handoff.render_line_brief(payload)
        raise AssertionError("缺段必须抛 BriefIncompleteError，不能静默出稿")
    except handoff.BriefIncompleteError as exc:
        assert "锁" in str(exc)


def test_line_brief_uncommitted_and_ahead_from_git(tmp_path, monkeypatch):
    _line_fixture(tmp_path)
    monkeypatch.setattr(handoff, "git_commits", lambda *a, **k: [])
    payload = handoff.line_brief(tmp_path, by="tick:q-run")
    un = payload["sections"]["uncommitted"]
    assert "entries" in un and "ahead" in un
    text = handoff.render_line_brief(payload)
    assert "未推送" in text
