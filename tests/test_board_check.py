"""board check --by 契约（q-588）：自检自己的文件，不许把自己算成冲突。

2026-12-07 实测：q-572 按流程 `board.py check --files ops/push_guard.py` 自检，
结果报 `CONFLICT q-572`——就是它自己。每路一开工 check 都恒 rc=1，工具退化成噪声。
这里钉死：--by 排除自己的线；别人的重叠一条都不许漏。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("board_check_under_test", ROOT / "ops" / "board.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _root(tmp_path: Path) -> Path:
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _queue(root: Path, items: list[dict]) -> None:
    (root / "ops" / "queue.json").write_text(
        json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")


def test_self_line_counts_without_by(tmp_path):
    """不带 --by 时保持旧语义（check 是纯文件重叠查询），不能悄悄改掉别人的用法。"""
    board = _load()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    assert [h["task"] for h in board.conflicts(["ops/board.py"], root)] == ["q-588"]


def test_by_excludes_own_line_in_both_spellings(tmp_path):
    """owner 是 tick:q-588、task 是 q-588，两种写法都要认自己。"""
    board = _load()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    assert board.conflicts(["ops/board.py"], root, exclude="tick:q-588") == []
    assert board.conflicts(["ops/board.py"], root, exclude="q-588") == []


def test_by_still_reports_the_other_line(tmp_path):
    """排除自己以后，另一路占同一文件必须照报。"""
    board = _load()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"},
                  {"id": "q-577", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    board.join("q-577", ["ops/board.py", "reports/x.md"], "认领", root)
    hits = board.conflicts(["ops/board.py"], root, exclude="tick:q-588")
    assert [h["task"] for h in hits] == ["q-577"]
    assert hits[0]["files"] == ["ops/board.py"]


def test_cmd_check_rc0_when_only_self(tmp_path):
    board = _load()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    args = argparse.Namespace(files="ops/board.py", by="tick:q-588", root=str(root))
    assert board.cmd_check(args) == 0


def test_cmd_check_rc1_and_prints_other_line(tmp_path, capsys):
    board = _load()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"},
                  {"id": "q-577", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    board.join("q-577", ["ops/board.py"], "认领", root)
    args = argparse.Namespace(files="ops/board.py", by="tick:q-588", root=str(root))
    assert board.cmd_check(args) == 1
    assert "CONFLICT q-577" in capsys.readouterr().out


def test_cmd_check_without_by_field_defaults_to_empty(tmp_path):
    """旧调用方（没有 by 属性）不许炸：getattr 兜底为空 = 不排除任何线。"""
    board = _load()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    args = argparse.Namespace(files="ops/board.py", root=str(root))
    assert board.cmd_check(args) == 1


# ── q-665：开工 check 检出同文件双写时，journal 必须留下 EVT=edit_collision ──


def test_cmd_check_writes_edit_collision_event(tmp_path):
    """撞车态：rc=1 之外，journal 记 files/by/loser，事后能查出谁被谁挡下。"""
    board = _load()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"},
                  {"id": "q-577", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    board.join("q-577", ["ops/board.py"], "认领", root)
    args = argparse.Namespace(files="ops/board.py", by="tick:q-588", root=str(root))
    assert board.cmd_check(args) == 1

    journal = (root / "data" / "logs" / "journal.jsonl").read_text(encoding="utf-8")
    assert "EVT=edit_collision" in journal
    assert "files=ops/board.py" in journal
    assert "by=tick:q-588" in journal and "loser=tick:q-588" in journal
    assert "peers=q-577" in journal


def test_cmd_check_clean_writes_no_edit_collision(tmp_path):
    """放行态：只撞自己（被 --by 排除）时不写 edit_collision，避免噪音。"""
    board = _load()
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    args = argparse.Namespace(files="ops/board.py", by="tick:q-588", root=str(root))
    assert board.cmd_check(args) == 0

    journal = root / "data" / "logs" / "journal.jsonl"
    assert not journal.exists() or "EVT=edit_collision" not in journal.read_text(encoding="utf-8")


# ── q-856：预检不带 --by 也要落痕，actor 记 unowned:precheck ────────────────


def _journal_text(root: Path) -> str:
    journal = root / "data" / "logs" / "journal.jsonl"
    return journal.read_text(encoding="utf-8") if journal.exists() else ""


def test_cmd_check_without_by_still_logs_collision(tmp_path, monkeypatch, capsys):
    """没有 --by、也没有宿主身份时，撞车事实不许消失：actor 记 unowned:precheck。"""
    board = _load()
    monkeypatch.delenv("DOUBAO_TICK", raising=False)
    monkeypatch.delenv("ASTOCK_TASK", raising=False)
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"},
                  {"id": "q-577", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    board.join("q-577", ["ops/board.py"], "认领", root)
    args = argparse.Namespace(files="ops/board.py", root=str(root))
    assert board.cmd_check(args) == 1
    assert "CONFLICT q-577" in capsys.readouterr().out

    text = _journal_text(root)
    assert "EVT=edit_collision" in text
    assert "by=unowned:precheck" in text and "loser=unowned:precheck" in text
    assert "peers=q-588,q-577" in text   # 预检不排除任何线，两条都点名
    assert "files=ops/board.py" in text


def test_cmd_check_uses_dispatch_identity_when_by_absent(tmp_path, monkeypatch):
    """无 --by 但派工器注入了 DOUBAO_TICK → 按 tick:<task> 自报，不落成无主。"""
    board = _load()
    monkeypatch.setenv("DOUBAO_TICK", "q-856")
    monkeypatch.delenv("ASTOCK_TASK", raising=False)
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"},
                  {"id": "q-577", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    board.join("q-577", ["ops/board.py"], "认领", root)
    args = argparse.Namespace(files="ops/board.py", root=str(root))
    assert board.cmd_check(args) == 1

    text = _journal_text(root)
    assert "by=tick:q-856" in text
    assert "unowned" not in text


def test_cmd_check_with_by_keeps_old_actor(tmp_path, monkeypatch):
    """给了 --by 行为不变：日志 actor 就是 --by，不出现 unowned。"""
    board = _load()
    monkeypatch.setenv("DOUBAO_TICK", "q-999")     # 环境里有身份也不许顶掉显式 --by
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"},
                  {"id": "q-577", "status": "in_progress"}])
    board.join("q-588", ["ops/board.py"], "认领", root)
    board.join("q-577", ["ops/board.py"], "认领", root)
    args = argparse.Namespace(files="ops/board.py", by="tick:q-588", root=str(root))
    assert board.cmd_check(args) == 1

    text = _journal_text(root)
    assert "by=tick:q-588" in text
    assert "unowned" not in text and "q-999" not in text


def test_cmd_check_rc_unchanged_without_by(tmp_path, monkeypatch):
    """只加落痕，不改判定与 rc：没撞车仍 rc=0 且不写事件。"""
    board = _load()
    monkeypatch.delenv("DOUBAO_TICK", raising=False)
    monkeypatch.delenv("ASTOCK_TASK", raising=False)
    root = _root(tmp_path)
    _queue(root, [{"id": "q-588", "status": "in_progress"}])
    args = argparse.Namespace(files="ops/board.py", root=str(root))
    assert board.cmd_check(args) == 0
    assert "EVT=edit_collision" not in _journal_text(root)


def test_precheck_actor_normalizes_and_falls_back():
    board = _load()
    assert board.precheck_actor({}) == "unowned:precheck"
    assert board.precheck_actor({"DOUBAO_TICK": "q-856"}) == "tick:q-856"
    assert board.precheck_actor({"DOUBAO_TICK": "tick:q-856"}) == "tick:q-856"
    assert board.precheck_actor({"ASTOCK_TASK": " q-848 "}) == "tick:q-848"
    # DOUBAO_TICK 优先于 ASTOCK_TASK
    assert board.precheck_actor({"DOUBAO_TICK": "q-1", "ASTOCK_TASK": "q-2"}) == "tick:q-1"
