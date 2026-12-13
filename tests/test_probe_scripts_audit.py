"""tests/test_probe_scripts_audit.py — 临时探针归源/过期判定口径（q-536）

钉住的四件事：
1. 扫到的集合与 .gitignore 口径一致（含 `.q*dump.py` 这种旧规则漏掉的形状）；
2. 处置口径的优先级：in_progress > pending > done > 未归源；
3. 「声明的文件全没了」才算过期任务，部分缺失只提示、不判 stale；
4. 只读红线：脚本里没有删/移文件的操作。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import probe_scripts_audit as T  # noqa: E402


def _touch(root: Path, *names: str, body: str = "print('probe')\n") -> None:
    for name in names:
        (root / name).write_text(body, encoding="utf-8")


def _queue(root: Path, items: list[dict]) -> Path:
    path = root / "queue.json"
    path.write_text(json.dumps({"version": 1, "seq": 0, "items": items, "meta": {}},
                               ensure_ascii=False), encoding="utf-8")
    return path


# --- 扫描口径 ---------------------------------------------------------------

def test_scan_matches_tmp_families_and_ignores_noise(tmp_path):
    _touch(tmp_path, "tmp_a.py", "tmp_teh.json", "tmp_note.md", "tmp_out.txt", "tmp_x.log")
    _touch(tmp_path, "temple.py", "notes.md", "_q531_diff.py")
    names = [e["name"] for e in T.scan_junk(tmp_path)]
    # 同秒落盘时按文件名排序，保证同一目录两次扫描输出稳定（报告可 diff）
    assert names == ["tmp_a.py", "tmp_note.md", "tmp_out.txt", "tmp_teh.json", "tmp_x.log"]


def test_scan_catches_dot_q_dump_without_underscore(tmp_path):
    """`.q215dump.py` 逃过旧规则 `.q*_dump.py`，新规则必须抓到（q-536 实测残留）。"""
    _touch(tmp_path, ".q215dump.py", ".q081_move.py")
    names = [e["name"] for e in T.scan_junk(tmp_path)]
    assert names == [".q215dump.py"]  # .q081_move.py 不是 dump 产物，不算


def test_scan_dedupes_file_matched_by_two_globs(tmp_path):
    _touch(tmp_path, ".q1_dump.py")
    names = [e["name"] for e in T.scan_junk(tmp_path)]
    assert names == [".q1_dump.py"]


def test_scan_skips_subdirectories(tmp_path):
    sub = tmp_path / "automation_tmp"
    sub.mkdir()
    _touch(sub, "tmp_moved.py")
    _touch(tmp_path, "tmp_root.py")
    assert [e["name"] for e in T.scan_junk(tmp_path)] == ["tmp_root.py"]


def test_scan_reads_head_for_attribution(tmp_path):
    _touch(tmp_path, "tmp_q536.py", body='"""q-536 探针：只读队列"""\n')
    entry = T.scan_junk(tmp_path)[0]
    # 首行只用来认人，去掉脚本常见的引号包装（docstring 也是来源线索）
    assert entry["head"] == "q-536 探针：只读队列"


# --- 归源口径 ---------------------------------------------------------------

def _task(tid, status, files, title="t"):
    return {"id": tid, "status": status, "files": list(files), "title": title}


def test_declares_ignores_wildcard_files():
    tasks = [_task("q-531", "in_progress", ["ops/*", "reports/*"])]
    assert T.declares(tasks, "tmp_a.py") == []


def test_declares_lists_each_task_status():
    tasks = [
        _task("q-453", "done", ["tmp_peek.py"]),
        _task("q-536", "pending", ["tmp_peek.py"]),
    ]
    hits = T.declares(tasks, "tmp_peek.py")
    assert [h["id"] for h in hits] == ["q-453", "q-536"]


def test_classify_priority_in_progress_over_pending_over_done():
    done = [_task("q-1", "done", [])]
    pending = [_task("q-2", "pending", [])] + done
    inprog = [_task("q-3", "in_progress", [])] + pending
    assert T.classify(done) == "covered"
    assert T.classify(pending) == "pending"
    assert T.classify(inprog) == "claimed"
    assert T.classify([]) == "unowned"


# --- 过期任务判定 -----------------------------------------------------------

def test_task_existence_all_gone_is_stale(tmp_path):
    task = _task("q-536", "in_progress", ["tmp_e.py", "tmp_w.py"])
    info = T.task_existence(task, tmp_path)
    assert info["missing"] == ["tmp_e.py", "tmp_w.py"]
    assert info["stale"] is True


def test_task_existence_partial_missing_is_not_stale(tmp_path):
    _touch(tmp_path, "tmp_peek.py")
    task = _task("q-536", "in_progress", ["tmp_peek.py", "tmp_e.py"])
    info = T.task_existence(task, tmp_path)
    assert info["stale"] is False
    assert info["partially_missing"] is True
    assert info["present"] == ["tmp_peek.py"]


def test_task_existence_wildcard_only_is_not_stale(tmp_path):
    """通配符声明（ops/*）无法逐文件判在不在，不能当成过期。"""
    info = T.task_existence(_task("q-531", "in_progress", ["ops/*"]), tmp_path)
    assert (info["declared"], info["stale"]) == (0, False)


# --- CLI 与退出码 -----------------------------------------------------------

def test_main_unowned_file_rc2(tmp_path, capsys):
    _touch(tmp_path, "tmp_orphan.py")
    queue = _queue(tmp_path, [])
    rc = T.main(["--root", str(tmp_path), "--queue", str(queue)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "unowned" in out


def test_main_all_covered_rc0(tmp_path, capsys):
    _touch(tmp_path, "tmp_peek.py")
    queue = _queue(tmp_path, [_task("q-453", "done", ["tmp_peek.py"])])
    rc = T.main(["--root", str(tmp_path), "--queue", str(queue)])
    assert rc == 0
    assert "covered" in capsys.readouterr().out


def test_main_task_flag_reports_gone_and_rc3(tmp_path, capsys):
    queue = _queue(tmp_path, [_task("q-536", "in_progress", ["tmp_e.py", "tmp_w.py"])])
    rc = T.main(["--root", str(tmp_path), "--queue", str(queue), "--task", "q-536"])
    out = capsys.readouterr().out
    assert rc == 3
    assert out.count("GONE") == 2
    assert "在 0 / 缺 2" in out


def test_main_task_flag_present_rc0(tmp_path, capsys):
    _touch(tmp_path, "tmp_peek.py")
    queue = _queue(tmp_path, [_task("q-536", "in_progress", ["tmp_peek.py"])])
    rc = T.main(["--root", str(tmp_path), "--queue", str(queue), "--task", "q-536"])
    assert rc == 0
    assert "PRESENT tmp_peek.py" in capsys.readouterr().out


def test_main_unknown_task_rc1(tmp_path, capsys):
    queue = _queue(tmp_path, [])
    rc = T.main(["--root", str(tmp_path), "--queue", str(queue), "--task", "q-999"])
    assert rc == 1
    assert "NO_TASK" in capsys.readouterr().err


def test_main_all_tasks_flags_stale_open_task(tmp_path, capsys):
    _touch(tmp_path, "tmp_orphan.py")
    queue = _queue(tmp_path, [
        _task("q-536", "pending", ["tmp_e.py"]),
        _task("q-453", "done", ["tmp_gone.py"]),   # done 不算过期
    ])
    rc = T.main(["--root", str(tmp_path), "--queue", str(queue), "--all-tasks"])
    out = capsys.readouterr().out
    assert rc == 3
    assert "q-536(pending)" in out
    assert "q-453" not in out


def test_main_json_is_parsable(tmp_path, capsys):
    _touch(tmp_path, "tmp_a.py")
    queue = _queue(tmp_path, [])
    T.main(["--root", str(tmp_path), "--queue", str(queue), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["files"][0]["name"] == "tmp_a.py"
    assert payload["unowned"] == ["tmp_a.py"]


# --- 只读红线 ---------------------------------------------------------------

def test_script_never_deletes_or_moves_files():
    src = (ROOT / "scripts" / "probe_scripts_audit.py").read_text(encoding="utf-8")
    for forbidden in ("os.remove", ".unlink(", "rmtree", "shutil.move", "os.rename"):
        assert forbidden not in src, f"只读脚本里出现了 {forbidden}"


def test_real_repo_scan_finds_nothing_unexpected():
    """对真实根目录跑一遍：只允许出现「已归源」或「未归源」两种，不允许崩。"""
    report = T.audit(ROOT, ROOT / "ops" / "queue.json")
    assert isinstance(report["files"], list)
    for entry in report["files"]:
        assert entry["verdict"] in T.VERDICTS
