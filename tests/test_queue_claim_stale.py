"""q-548：认领前先校验任务对象——登记的 files 全没了就不是活，是幽灵。

背景（q-536 复盘）：refill 13:59 把 8 个 tmp 探针脚本登记成一条任务，14:03 认领时
其中 6 个已被写它的那一路自己删掉（tmp_* 从未入库，git 也查不出）。此后每次
`next` 都把这条发出去，tick 认领→发现文件不在→回落，一个来回白烧一次日预算。

本文件守六件事：
1. 首见时文件还在、现在全缺 → rc=3 STALE_OBJECT，**不置 in_progress**，
   stale_log 落证据并自动回落到下一条可认领任务（不用 --fallback）；
2. 首见即全缺 = 本任务要新建的产物（scripts+tests+reports 三件套）→ 正常放行，
   否则准备件永远发不出去；
3. 部分缺 → 放行（还够跑）；
4. 纯通配 files（`ops/*`、`reports/*.md`）不参与存在性判定；
5. q-536 的 8 文件快照可复现 rc=3（`--stale-no-next` 时不回落）；
6. 标 stale 后 pick/next 跳过它，文件恢复或被 --force 认领后自动复活。

全部走 tmp store + tmp ROOT，不碰真实 ops/queue.json、不读真实黑板。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ops import queue


@pytest.fixture()
def store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    repo = tmp_path / "repo"

    def mk(paths=()):
        repo.mkdir(exist_ok=True)
        for rel in paths:
            full = repo / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text("x", encoding="utf-8")

    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "ROOT", repo)
    monkeypatch.setattr(queue, "board_join", lambda *a, **k: None)
    monkeypatch.setattr(queue, "_print_board_hint", lambda *a, **k: None)
    monkeypatch.setattr(queue, "jlog", lambda *a, **k: None)
    monkeypatch.setattr(queue, "evt_log", lambda *a, **k: None)

    def write(items, files=()):
        mk(files)
        p.write_text(json.dumps({"version": 1, "seq": len(items), "items": items,
                                 "meta": {}}, ensure_ascii=False), encoding="utf-8")
        return p

    write.mk = mk
    return write


def _item(iid, files, *, sight=None, status="pending", prio=5):
    it = {"id": iid, "title": f"标题{iid}", "priority": prio, "files": list(files),
          "accept": ["x"], "status": status, "created_at": "2026-12-07T00:00:00",
          "claimed_by": None, "claimed_at": None, "note": ""}
    if sight is not None:
        it["files_at_first_sight"] = {"at": "2026-12-07T00:00:00",
                                      "present": list(sight),
                                      "missing": [f for f in files if f not in sight]}
    return it


def _ns(iid, *, files="", by="q-548", force=False, dry=False, no_next=False):
    return queue.argparse.Namespace(id=iid, by=by, files=files, force=force,
                                    dry_run=dry, stale_no_next=no_next,
                                    no_check_board=True, fallback=False)


def _items(p: Path) -> list[dict]:
    return json.loads(p.read_text(encoding="utf-8"))["items"]


def _by_id(p: Path) -> dict[str, dict]:
    return {i["id"]: i for i in _items(p)}


# --- 1. 全缺 + 首见有记录 → rc=3，标 stale，自动回落 -------------------------
def test_all_missing_with_sight_marks_stale_and_falls_to_next(store, capsys):
    p = store([_item("q-001", ["a.py", "b.py", "c.py"], sight=["a.py", "b.py", "c.py"]),
               _item("q-002", ["scripts/new_tool.py"], prio=6)])   # 全缺但从没在过盘
    rc = queue.cmd_claim(_ns("q-001"))
    out = capsys.readouterr().out
    assert rc == 0, out                        # 回落成功，tick 拿到的是真活
    assert "STALE_OBJECT q-001" in out
    assert "STALE_OBJECT_FALLBACK: q-002" in out
    items = _by_id(p)
    assert items["q-001"]["status"] == "pending", "对象不存在绝不能置 in_progress"
    assert items["q-001"]["object_stale_at"]
    assert items["q-001"]["stale_log"][-1]["reason"] == "object_missing"
    assert items["q-001"]["object_stale_files"] == ["a.py", "b.py", "c.py"]
    assert int(items["q-001"]["stale"]) == 1
    assert items["q-002"]["status"] == "in_progress"
    assert items["q-002"].get("files_at_first_sight", {}).get("present") == []


# --- 2. 首见即全缺（新建产物）→ 正常认领 ------------------------------------
def test_first_sight_all_missing_is_new_output_and_claim_ok(store, capsys):
    p = store([_item("q-001", ["scripts/prep.py", "tests/test_prep.py", "reports/prep_2026.md"])])
    rc = queue.cmd_claim(_ns("q-001"))
    out = capsys.readouterr().out
    assert rc == 0 and "CLAIMED q-001" in out, out
    it = _by_id(p)["q-001"]
    assert it["status"] == "in_progress"
    assert it["files_at_first_sight"]["present"] == []
    assert "object_stale_at" not in it and int(it.get("stale", 0)) == 0


# --- 3. 部分缺 → 放行 -------------------------------------------------------
def test_partial_missing_claims_ok(store, capsys):
    p = store([_item("q-001", ["scripts/keep.py", "reports/gone.md"],
                     sight=["scripts/keep.py", "reports/gone.md"])],
              files=["scripts/keep.py"])
    rc = queue.cmd_claim(_ns("q-001"))
    out = capsys.readouterr().out
    assert rc == 0 and "CLAIMED q-001" in out, out
    assert "object_stale_at" not in _by_id(p)["q-001"]


# --- 4. 纯通配 → 不参与判定 --------------------------------------------------
def test_glob_files_do_not_trigger(store, capsys):
    p = store([_item("q-001", ["ops/*", "reports/*.md"])])       # 通配 + 全不存在
    rc = queue.cmd_claim(_ns("q-001"))
    out = capsys.readouterr().out
    assert rc == 0 and "CLAIMED q-001" in out, out
    assert "files_at_first_sight" not in _by_id(p)["q-001"]


# --- 5. q-536 的 8 文件快照 → rc=3 ------------------------------------------
Q536_FILES = ["tmp_e.py", "tmp_h.py", "tmp_peek.py", "tmp_pm.py",
              "tmp_probe.py", "tmp_q444_probe.py", "tmp_r.py", "tmp_w.py"]


def test_q536_eight_file_snapshot_reproduces_rc3(store, tmp_path, capsys):
    # 13:59 登记时 8 个都在 → 14:03 认领时已被写它的那一路删光（q-536 实证）。
    p = store([_item("q-536", Q536_FILES, sight=Q536_FILES)])
    assert not any((tmp_path / "repo" / f).exists() for f in Q536_FILES)
    rc = queue.cmd_claim(_ns("q-536", no_next=True))
    out = capsys.readouterr().out
    assert rc == 3, out
    assert "STALE_OBJECT:q-536" in out and "8 个文件现在全部不在盘上" in out
    it = _by_id(p)["q-536"]
    assert it["status"] == "pending"
    assert it["stale_log"][-1]["reason"] == "object_missing"
    assert len(it["object_stale_files"]) == 8


# --- 6. 标记后 pick 跳过；恢复文件 / --force 复活 -------------------------
def test_next_skips_marked_and_revives_after_restore(store, tmp_path):
    p = store([_item("q-001", ["a.py"], sight=["a.py"]),
               _item("q-002", ["b.py"], prio=6)],
              files=["b.py"])
    data = json.loads(p.read_text(encoding="utf-8"))
    queue.mark_object_stale(data["items"][0], {"missing": ["a.py"]})
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert queue.pick(json.loads(p.read_text(encoding="utf-8")))["id"] == "q-002"
    # 文件恢复：pick 立刻重新放它出来（不用手工清标记）
    (tmp_path / "repo" / "a.py").write_text("x", encoding="utf-8")
    assert queue.pick(json.loads(p.read_text(encoding="utf-8")))["id"] == "q-001"


def test_force_bypasses_object_check_and_clears_marker(store, tmp_path, capsys):
    p = store([_item("q-001", ["a.py"], sight=["a.py"])])
    data = json.loads(p.read_text(encoding="utf-8"))
    queue.mark_object_stale(data["items"][0], {"missing": ["a.py"]})
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    rc = queue.cmd_claim(_ns("q-001", force=True))
    out = capsys.readouterr().out
    assert rc == 0 and "CLAIMED q-001" in out, out
    assert "越过对象不存在" in out
    it = _by_id(p)["q-001"]
    assert it["status"] == "in_progress"
    assert "object_stale_at" not in it and "object_stale_files" not in it


# --- 7. dry-run 不写盘 ------------------------------------------------------
def test_dry_run_does_not_persist_stale_mark(store, capsys):
    p = store([_item("q-001", ["a.py"], sight=["a.py"])])
    before = p.read_text(encoding="utf-8")
    rc = queue.cmd_claim(_ns("q-001", dry=True))
    out = capsys.readouterr().out
    assert rc == 3 and "STALE_OBJECT" in out, out
    assert p.read_text(encoding="utf-8") == before
