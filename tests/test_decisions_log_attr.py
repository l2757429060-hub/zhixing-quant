"""tests/test_decisions_log_attr.py — decisions_log 并发追加归属对账（q-812）

钉死四件事（都在真 git 临时仓里跑，不碰主仓）：

1. 纯单路提交：只有本路 tick 的行 → rc=0、无混入；
2. 混两路：同一提交里既有本路又有别路署名 → rc=1，点名行号与任务号；
3. 无新增行：提交没碰 decisions_log → rc=0 并写明「未改」；
4. 行号是真新文件行号；旧格式（无 `tick:` 前缀）按时间戳后的 q-NNN 认。
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load("decisions_log_attr_under_test", "scripts/decisions_log_attr.py")

HEADER = "# decisions_log（2026）\n\n"


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    assert proc.returncode == 0, proc.stderr
    return proc


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "tick@local")
    _git(repo, "config", "user.name", "tick")
    (repo / "reports").mkdir()
    (repo / "reports" / "decisions_log.md").write_text(HEADER, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def _append(repo: Path, rows, msg: str) -> str:
    path = repo / "reports" / "decisions_log.md"
    path.write_text(path.read_text(encoding="utf-8") + "".join(rows), encoding="utf-8")
    _git(repo, "add", "--", "reports/decisions_log.md")
    _git(repo, "commit", "-q", "-m", msg, "--", "reports/decisions_log.md")
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def test_single_route_commit_is_clean(tmp_path: Path):
    repo = _repo(tmp_path)
    rev = _append(repo, ["2026-12-08T05:20+08:00｜tick:q-798｜q-798 done：只改自己那一路\n"],
                  "feat(q-798): 单路")
    res = mod.attribute(repo, rev)
    assert res["rc"] == 0 and res["mixed_count"] == 0
    assert res["added"] == 1 and res["own_lines"] == 1 and res["author_tick"] == "q-798"
    assert "无混入" in mod.summary_line(res)


def test_mixed_two_routes_rc1_names_line_and_task(tmp_path: Path):
    repo = _repo(tmp_path)
    rev = _append(repo, [
        "2026-12-08T05:20+08:00｜tick:q-798｜q-798 done：自己的行\n",
        "2026-12-08T05:21+08:00｜tick:q-805｜q-805 done：别路顺手被带走的行\n",
    ], "feat(q-798): 并发追加把别路带进来")
    res = mod.attribute(repo, rev)
    assert res["rc"] == 1 and res["mixed_count"] == 1
    assert list(res["mixed"]) == ["q-805"]
    assert res["mixed"]["q-805"][0]["line"] == 4        # HEADER 2 行 + 本路 1 行 + 别路 1 行
    line = mod.summary_line(res)
    assert "混入 1 行（任务 q-805）" in line


def test_commit_not_touching_log_is_rc0(tmp_path: Path):
    repo = _repo(tmp_path)
    (repo / "notes.txt").write_text("别的文件\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "feat(q-798): 不动 decisions_log")
    rev = _git(repo, "rev-parse", "HEAD").stdout.strip()
    res = mod.attribute(repo, rev)
    assert res["rc"] == 0 and res["added"] == 0 and "未改 decisions_log" in res["note"]
    assert "无新增行" in mod.summary_line(res)


def test_legacy_line_without_tick_prefix_is_attributed():
    assert mod.line_tick("2026-12-08T05:08+08:00｜q-804 落地只读巡检") == "q-804"
    assert mod.line_tick("- 2026-12-08T05:05+08:00｜tick:q-801｜q-801 …") == "q-801"
    assert mod.line_tick("没有任务号的一行") is None


def test_author_tick_guessed_from_rows_when_subject_has_none(tmp_path: Path):
    repo = _repo(tmp_path)
    rev = _append(repo, [
        "2026-12-08T05:20+08:00｜tick:q-801｜q-801 第一行\n",
        "2026-12-08T05:21+08:00｜tick:q-801｜q-801 第二行\n",
        "2026-12-08T05:22+08:00｜tick:q-799｜q-799 别路\n",
    ], "docs: 没有任务号的提交")
    res = mod.attribute(repo, rev)
    assert res["author_tick"] == "q-801" and res["author_tick_guessed"] is True
    assert res["rc"] == 1 and list(res["mixed"]) == ["q-799"]


def test_unknown_rev_is_rc2(tmp_path: Path):
    repo = _repo(tmp_path)
    res = mod.attribute(repo, "no-such-rev")
    assert res["rc"] == 2 and "读不到提交" in res["error"]
