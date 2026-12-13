"""共享黑板（ops/board.py）的契约测试。

黑板的职责只有一个：让并行的几路 tick 互相看得见对方在改什么。
判定冲突的权威仍在 queue.py，所以这里的用例只钉三件事——
写入/读取不丢、目录前缀算撞、队列说收工了黑板要跟着摘。
"""

from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_board():
    spec = importlib.util.spec_from_file_location("board_under_test", ROOT / "ops" / "board.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _root(tmp_path: Path) -> Path:
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _queue(root: Path, items: list[dict]) -> None:
    (root / "ops" / "queue.json").write_text(
        json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")


def test_join_list_leave_roundtrip(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-100", "status": "in_progress"}])

    board.join("q-100", ["ops/queue.py", "tests/test_x.py"], "开工", root)
    rows = board.active(root)
    assert [r["task"] for r in rows] == ["q-100"]
    assert rows[0]["files"] == ["ops/queue.py", "tests/test_x.py"]

    assert board.leave("q-100", root) is True
    assert board.active(root) == []


def test_join_is_idempotent_and_keeps_since(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-101", "status": "in_progress"}])

    first = board.join("q-101", ["a.py"], "开工", root)
    second = board.join("q-101", ["a.py", "b.py"], "又改了点", root)
    assert second["since"] == first["since"]      # 起点不变
    assert second["files"] == ["a.py", "b.py"]    # 文件可以补


def test_step_records_and_caps_at_eight(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-102", "status": "in_progress"}])
    board.join("q-102", ["x.py"], "开工", root)

    for n in range(12):
        board.step("q-102", f"第 {n} 步", root)

    info = next(r for r in board.active(root) if r["task"] == "q-102")
    assert info["note"] == "第 11 步"
    assert len(info["steps"]) == 8              # 只留最近 8 步，别把黑板写胖


def test_step_on_unknown_task_is_none(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    assert board.step("q-999", "没人认领过", root) is None


def test_check_detects_overlap_and_directory_prefix(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-103", "status": "in_progress"}])
    board.join("q-103", ["strategy_lab/e01_score_ema/"], "实验分支", root)

    hits = board.conflicts(["strategy_lab/e01_score_ema/base_strategy.py"], root)
    assert [h["task"] for h in hits] == ["q-103"]

    ok = board.conflicts(["ops/journal.py"], root)
    assert ok == []


def test_check_undeclared_lane_no_longer_blocks(tmp_path):
    """b-529：对方没声明 files 不再算撞车（旧口径一条空声明就把全队锁死）。

    严格口径还在（`strict_undeclared=True`），留给诊断/演练用；日常 check 与 claim 闸
    只看**真实路径重叠**——否则 2026-12-07 那种「q-483 忘声明 + 槽位幽灵 q-451/q-641
    文件未知」会让每一条新 claim 都判 board_clash，8 路全空转。
    """
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-104", "status": "in_progress"}])
    board.join("q-104", [], "没声明", root)

    assert board.conflicts(["ops/plan.py"], root) == []
    hits = board.conflicts(["ops/plan.py"], root, strict_undeclared=True)
    assert [h["task"] for h in hits] == ["q-104"]
    assert "独占" in hits[0]["reason"]


def test_check_declared_overlap_still_blocks_next_to_undeclared(tmp_path):
    """降级不许放过真撞车：已声明线之间路径重叠照样报（与空声明那条混在一起也一样）。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-106", "status": "in_progress"},
                  {"id": "q-107", "status": "in_progress"}])
    board.join("q-106", [], "没声明", root)
    board.join("q-107", ["ops/plan.py"], "", root)

    hits = board.conflicts(["ops/plan.py"], root)
    assert [h["task"] for h in hits] == ["q-107"]
    assert hits[0]["reason"] == "文件重叠"


def test_reap_drops_tasks_queue_says_closed(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-105", "status": "done"}])
    board.join("q-105", ["a.py"], "", root)

    rows = board.active(root)
    assert rows == []                            # 队列说收工了，黑板跟着摘
    assert not (root / "ops" / ".collab_state.json").read_text(encoding="utf-8").count("q-105")


def test_broken_board_file_degrades_to_empty(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    (root / "ops" / ".agents_board.json").write_text("{ 这不是 json", encoding="utf-8")
    assert board.active(root) == []
    board.join("q-106", ["a.py"], "", root)     # 还能继续写，不抛
    assert [r["task"] for r in board.active(root)] == ["q-106"]


def test_only_in_progress_survives_reap(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [
        {"id": "q-107", "status": "in_progress"},
        {"id": "q-108", "status": "pending"},
    ])
    board.join("q-107", ["a.py"], "", root)
    board.join("q-108", ["b.py"], "", root)

    assert [r["task"] for r in board.active(root)] == ["q-107"]


# ── 孤儿 lane：last_seen 超 30 分钟 + 宿主 pid 已退出（q-256）─────────────────


def _lane(task: str, minutes_ago: int) -> dict:
    ts = (datetime.now() - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")
    return {"task": task, "files": ["a.py"], "note": "", "since": ts, "last_seen": ts}


def test_reap_keeps_lane_when_holder_pid_is_alive(tmp_path, monkeypatch):
    """超过 30 分钟但宿主进程还在（长任务）：保留，不算孤儿。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-110", "status": "in_progress", "holder_pid": 1234}])
    data = {"version": 1, "lanes": {"q-110": _lane("q-110", 40)}}
    monkeypatch.setattr(board, "_pid_state", lambda pid: True)

    assert board.reap(data, root) == []
    assert "q-110" in data["lanes"]


def test_reap_drops_lane_when_holder_pid_is_dead(tmp_path, monkeypatch):
    """超过 30 分钟且宿主进程确认没了：崩溃的 tick 不会自己 leave，自动摘。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-111", "status": "in_progress", "holder_pid": 4321}])
    data = {"version": 1, "lanes": {"q-111": _lane("q-111", 40)}}
    monkeypatch.setattr(board, "_pid_state", lambda pid: False)

    assert board.reap(data, root) == ["q-111"]
    assert data["lanes"] == {}


def test_reap_keeps_lane_and_marks_unknown_when_pid_query_fails(tmp_path, monkeypatch):
    """查询失败 != 进程已死：不删，只标 unknown（宁可留着别误摘正在跑的那路）。"""
    board = _load_board()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-112", "status": "in_progress", "holder_pid": 9876}])
    data = {"version": 1, "lanes": {"q-112": _lane("q-112", 40)}}
    monkeypatch.setattr(board, "_pid_state", lambda pid: None)

    assert board.reap(data, root) == []
    assert data["lanes"]["q-112"]["pid_state"] == "unknown"


# ── 锁路径：用例不许抢生产 ops/.board.lock（q-309）──────────────────────────


def test_default_lock_path_stays_on_real_repo_lock():
    """默认（root=仓库根/不传 root）必须还是真正的 ops/.board.lock——线上行为不许变。"""
    board = _load_board()
    assert board.lock_path() == board.LOCK
    assert board.lock_path(ROOT) == board.LOCK
    assert board.lock().path == board.LOCK


def test_lock_path_follows_root(tmp_path):
    """传 tmp root 时锁跟着落到 tmp，不再指生产锁。"""
    board = _load_board()
    root = _root(tmp_path)
    assert board.lock_path(root) == tmp_path / "ops" / ".board.lock"


def test_tmp_root_operations_never_touch_real_lock(tmp_path, monkeypatch):
    """把模块级 LOCK 钉成一个哨兵文件：tmp root 的读写全程都不该创建它。

    旧实现 `with lock():` 直接读模块常量，8 路并行时 4 条用例各等 20 秒超时；
    这条用例在旧实现上会创建哨兵文件而失败。
    """
    board = _load_board()
    root = _root(tmp_path)
    sentinel = tmp_path / "real_board.lock"
    monkeypatch.setattr(board, "LOCK", sentinel)
    _queue(root, [{"id": "q-113", "status": "in_progress"}])

    board.join("q-113", ["a.py"], "开工", root)
    assert board.step("q-113", "第二步", root)["note"] == "第二步"
    assert [r["task"] for r in board.active(root)] == ["q-113"]
    assert board.leave("q-113", root) is True

    assert not sentinel.exists()                          # 生产锁一次都没被碰
    assert not (tmp_path / "ops" / ".board.lock").exists()  # tmp 锁用完即删


def test_lock_is_per_root_not_global(tmp_path, monkeypatch):
    """A 根上的锁被占着，不影响 B 根上的读写（旧实现会互相卡住）。"""
    board = _load_board()
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    for root in (root_a, root_b):
        (root / "ops").mkdir(parents=True, exist_ok=True)
        _queue(root, [{"id": "q-114", "status": "in_progress"}])
    monkeypatch.setattr(board, "LOCK", tmp_path / "sentinel.lock")
    (root_a / "ops" / ".board.lock").write_text("other-tick", encoding="utf-8")

    board.join("q-114", ["a.py"], "B 根开工", root_b)
    assert [r["task"] for r in board.active(root_b)] == ["q-114"]


# ── 单一事实源：登记 / 冲突 / 漏声明 / 僵尸 ──────────────────────────────


def test_claim_line_persists_owner_and_files(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    info = board.claim_line("A", ["ops/plan.py", "ops/queue.py"], "q-201", "改冲突闸", root)
    assert info["owner"] == "A"
    assert info["task_ref"] == "q-201"
    rows = board.active(root)
    assert rows[0]["files"] == ["ops/plan.py", "ops/queue.py"]

    assert board.release_line(by="A", root=root) is True
    assert board.active(root) == []


def test_find_conflicts_detects_same_file_pair(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    board.claim_line("A", ["ops/plan.py"], "q-202", "", root)
    board.claim_line("B1", ["ops/plan.py", "ops/dispatcher.py"], "q-203", "", root)
    conflicts = board.find_conflicts(board.active(root))
    assert len(conflicts) == 1
    pair = conflicts[0]
    assert set([pair["a"], pair["b"]]) == {"q-202", "q-203"}
    assert pair["file"] == "ops/plan.py"
    assert pair["a_since"] and pair["b_since"]


def test_find_undeclared_lists_changed_without_claim(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    board.claim_line("A", ["ops/queue.py"], "q-204", "", root)
    changed = [
        {"status": "M", "path": "ops/queue.py"},       # 已声明
        {"status": "??", "path": "research/secret.py"},  # 漏声明
    ]
    undeclared = board.find_undeclared(changed, board.active(root))
    assert [u["path"] for u in undeclared] == ["research/secret.py"]


def test_find_undeclared_skips_reproducible_lab_copy_only_when_hash_matches(tmp_path):
    """实验副本按设计不入库：登记且逐字节一致才跳过；手改一个字节照样报漏声明。"""
    board = _load_board()
    root = _root(tmp_path)
    lab = root / "strategy_lab" / "e01"
    lab.mkdir(parents=True)
    copy = lab / "base_strategy.py"
    copy.write_text("# 逐字节拷贝\n", encoding="utf-8", newline="\n")
    digest = hashlib.sha256(copy.read_bytes()).hexdigest()
    (lab / "GENERATED.json").write_text(
        json.dumps({"exp_id": "e01", "files": {"base_strategy.py": {"sha256": digest}}}),
        encoding="utf-8")

    changed = [
        {"status": "??", "path": "strategy_lab/e01/base_strategy.py"},   # 副本：跳过
        {"status": "??", "path": "strategy_lab/e01/ema_score.py"},       # 没登记：漏声明
    ]
    assert board.find_undeclared(changed, board.active(root), root=root) == [changed[1]]

    copy.write_text("# 手改过\n", encoding="utf-8", newline="\n")
    assert board.find_undeclared(changed, board.active(root), root=root) == changed


def test_find_zombie_flags_stale_but_does_not_clear(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    board.claim_line("A", ["a.py"], "q-205", "", root)
    # 手动把登记时间拨到 4 小时前
    data = board.load_state(root)
    old = (datetime.now() - timedelta(hours=4)).isoformat(timespec="seconds")
    data["lanes"]["q-205"]["since"] = old
    data["lanes"]["q-205"]["last_seen"] = old
    board.save_state(data, root)

    zombies = board.find_zombies(board.active(root))
    assert len(zombies) == 1
    assert zombies[0]["task"] == "q-205"
    assert zombies[0]["age_hours"] >= 3
    # 只提示复核：僵尸声明不自动清
    assert board.active(root) and "q-205" in board.active(root)[0]["task"]


def test_assemble_state_merges_queue_slots_board(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    (root / "ops" / "queue.json").write_text(json.dumps({"items": [
        {"id": "q-206", "status": "in_progress", "files": ["y.py"],
         "claimed_by": "tick:q-206", "claimed_at": "2026-12-07T09:10:00"},
    ]}), encoding="utf-8")
    (root / "ops" / ".dispatcher_slots.json").write_text(json.dumps([
        {"task": "q-206", "pid": 11, "files": ["x.py"], "ts_start": "2026-12-07T09:00:00"},
    ]), encoding="utf-8")
    board.claim_line("tick:q-206", ["z.py"], "q-206", "进度", root)

    state = board.assemble_state(root)
    rows = {r["task"]: r for r in state["lanes"]}
    assert set(rows) == {"q-206"}
    assert sorted(rows["q-206"]["files"]) == ["x.py", "y.py", "z.py"]
    assert set(rows["q-206"]["sources"]) == {"queue", "slots", "board"}


def test_status_render_has_four_blocks_and_marks_red(tmp_path):
    board = _load_board()
    root = _root(tmp_path)
    board.claim_line("A", ["ops/plan.py"], "q-207", "", root)
    board.claim_line("B1", ["ops/plan.py"], "q-208", "", root)
    state = board.assemble_state(root)
    text = board.render_status(state)
    for heading in ("== 线清单", "== 冲突与漏声明", "== 锁状态", "== 卡点与待谁"):
        assert heading in text
    assert "!! 冲突" in text                       # 红行用 !! 前缀
    assert "plan.py" in text
