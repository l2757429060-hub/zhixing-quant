"""q-848：queue done 收口提醒（弱证据只喊不改）单测。

守四条契约：

1. `done --note` 复用 `scripts/queue_evidence_scan.judge`：len<80 或五类证据全无时
   往 stderr 打一行 WARN，并记一条 journal `warn`（含 id/len/缺类）；
2. 不阻断：done 的 rc 仍是 0，队列状态仍是 done，写进去的 note 原样保留；
3. 长且五类齐的 note 不喊；短但五类齐仍喊（长度闸门独立于关键词）；
4. 历史 note 一个字节不改：只动本条，同队列里别的条目（done/in_progress 都算）
   的 note 与状态保持原样。

测试不碰真实 `ops/queue.json`：队列/锁/唤醒文件全部走 tmp，jlog 换成内存捕获。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ops import queue

#: 长且五类证据齐（>80 字）：不应触发
GOOD_NOTE = (
    "commit 7b31695；rc=0；单测 42 passed；证据见 reports/queue_done_note_warn_2026.md；"
    "换手率降 12.3%，t=1.2。这条收口把改了什么、跑到什么结果、去哪儿复核都写清了，"
    "供下一位接手直接顺着看。"
)

#: 短但五类齐（<80 字）：长度闸门独立，仍应触发 why=short
SHORT_KEYED_NOTE = "commit 7b31695；rc=0；单测 42 passed；证据；t=1.2"

#: 长而无五类关键词（>80 字）：why=no_keyword
LONG_NO_KEYWORD_NOTE = (
    "今天把这一路的收口提醒接上，先把原来那套流程重新看了一遍，确认不会影响队列本身，"
    "也不会动到以前记下的东西；后面继续按顺序推进，遇到不确定的地方先停下核对，"
    "不额外扩大改动范围，保持克制谨慎，把该做的做完就好。"
)


def _item(iid: str, *, status: str = "pending", note: str = "", files=None) -> dict:
    return {
        "id": iid,
        "title": f"标题{iid}",
        "priority": 2,
        "files": files if files is not None else ["x.txt"],
        "accept": ["x"],
        "status": status,
        "created_at": "2026-12-08T00:00:00",
        "claimed_by": "tick:q-848" if status == "in_progress" else None,
        "claimed_at": None,
        "note": note,
    }


@pytest.fixture()
def store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    slots = tmp_path / "slots.json"
    slots.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "SLOTS", slots)
    monkeypatch.setattr(queue, "WAKE_FILE", tmp_path / "wake")
    monkeypatch.setattr(queue, "board_leave", lambda *a, **k: None)
    calls: list[tuple] = []
    monkeypatch.setattr(
        queue, "jlog",
        lambda action, detail, target="", by="": calls.append((action, detail, target, by)),
    )

    def write(items):
        p.write_text(
            json.dumps({"version": 1, "seq": len(items), "items": items, "meta": {}},
                       ensure_ascii=False),
            encoding="utf-8",
        )
        return p

    write.calls = calls
    return write


def _done(iid: str, note: str, by: str = "tick:q-848") -> int:
    return queue.cmd_done(queue.argparse.Namespace(id=iid, note=note, by=by))


def _read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _item_by_id(data: dict, iid: str) -> dict:
    return next(it for it in data["items"] if it["id"] == iid)


def test_good_note_no_warn_runs_clean(store, capsys):
    p = store([_item("q-good")])
    rc = _done("q-good", GOOD_NOTE)
    captured = capsys.readouterr()

    assert rc == 0
    assert captured.err == ""
    assert [c[0] for c in store.calls] == ["done"]
    after = _item_by_id(_read(p), "q-good")
    assert after["status"] == "done" and after["note"] == GOOD_NOTE


def test_short_note_warns_but_still_closes(store, capsys):
    p = store([_item("q-short")])
    rc = _done("q-short", "改了两行，完事")
    captured = capsys.readouterr()

    assert rc == 0, "提醒不阻断"
    assert "WARN q-short" in captured.err
    assert "len=7" in captured.err and "缺类=" in captured.err
    after = _item_by_id(_read(p), "q-short")
    assert after["status"] == "done"
    assert after["note"] == "改了两行，完事", "note 原样保留，不做任何改写"

    warn = [c for c in store.calls if c[0] == "warn"]
    assert len(warn) == 1
    _, detail, target, by = warn[0]
    assert target == "q-short" and by == "tick:q-848"
    assert "id=q-short" in detail and "len=7" in detail and "missing=" in detail


def test_short_but_all_five_classes_still_warns(store, capsys):
    store([_item("q-keyed")])
    assert len(SHORT_KEYED_NOTE) < 80, "样例必须真的短"
    rc = _done("q-keyed", SHORT_KEYED_NOTE)
    captured = capsys.readouterr()

    assert rc == 0
    assert "why=short" in captured.err
    assert "缺类=-" in captured.err, "五类齐时缺类应为空，不该编造缺失"
    warn = [c for c in store.calls if c[0] == "warn"]
    assert len(warn) == 1 and "why=short" in warn[0][1]


def test_long_but_no_keyword_warns(store, capsys):
    store([_item("q-plain")])
    assert len(LONG_NO_KEYWORD_NOTE) >= 80, "样例必须真的长"
    rc = _done("q-plain", LONG_NO_KEYWORD_NOTE)
    captured = capsys.readouterr()

    assert rc == 0
    assert "why=no_keyword" in captured.err
    warn = [c for c in store.calls if c[0] == "warn"]
    assert len(warn) == 1 and "id=q-plain" in warn[0][1]
    assert "commit" in warn[0][1] and "test" in warn[0][1], "五类全缺要逐类打出来"


def test_empty_note_warns(store, capsys):
    p = store([_item("q-empty")])
    rc = _done("q-empty", "")
    captured = capsys.readouterr()

    assert rc == 0
    assert "WARN q-empty" in captured.err and "why=empty" in captured.err
    after = _item_by_id(_read(p), "q-empty")
    assert after["status"] == "done" and after["note"] == ""
    warn = [c for c in store.calls if c[0] == "warn"]
    assert len(warn) == 1 and "why=empty" in warn[0][1]


def test_history_notes_untouched(store, capsys):
    """实跑一条临时队列：只动本条，别人的 note（含以前 done 的）一个字节不改。"""
    p = store([
        _item("q-old", status="done", note=GOOD_NOTE),
        _item("q-running", status="in_progress", note="旧进度：已跑到一半，下一棒接着算"),
        _item("q-target"),
    ])
    before = _read(p)
    before_old = _item_by_id(before, "q-old")
    before_running = _item_by_id(before, "q-running")

    rc = _done("q-target", "顺手关了")
    captured = capsys.readouterr()

    assert rc == 0
    assert "WARN q-target" in captured.err

    after = _read(p)
    after_old = _item_by_id(after, "q-old")
    after_running = _item_by_id(after, "q-running")
    assert after_old["note"] == before_old["note"]
    assert after_old["status"] == before_old["status"]
    assert after_running["note"] == before_running["note"]
    assert after_running["status"] == before_running["status"]
    target = _item_by_id(after, "q-target")
    assert target["status"] == "done" and target["note"] == "顺手关了"

    # 只给本条留 warn，不许给历史条目补 warn
    warn_targets = {c[2] for c in store.calls if c[0] == "warn"}
    assert warn_targets == {"q-target"}


def test_finish_alias_also_warns(store, capsys):
    """协议 v2 的 finish 与 done 同路径，提醒口径一致。"""
    store([_item("q-fin")])
    rc = queue.cmd_finish(queue.argparse.Namespace(id="q-fin", note="做完了", by="tick:q-848"))
    captured = capsys.readouterr()

    assert rc == 0
    assert "WARN q-fin" in captured.err
    assert [c[0] for c in store.calls if c[2] == "q-fin"] == ["done", "warn"]
