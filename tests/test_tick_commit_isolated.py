"""8 路真并发隔离提交实测：独立临时索引，谁也不许带走别人的文件。

起因（2026-12-07 多线协作事故）：
- 共享 `.git/index` 下，别路半成品已 `git add`，本路一条 commit 就顺手带走；
- B2 线两个备好的文件被并发提交 66f4e18 扫入 HEAD，归属与留痕错位。

验收口径（不是单测 mock，是真起子进程并发）：
1. 8 个子进程同时用新隔离入口各自提交自己的 1 个文件；
2. 8 个提交各自只含 1 个文件、文件互不交叉、无失败；
3. 别路预先暂存的文件仍留在共享暂存区，且不进入任何一个提交；
4. 临时索引目录用完即清，不在仓库里残留。
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

N_WAY = 8


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                          text=True, check=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "tick-test")
    (tmp_path / "base.txt").write_text("base\n", encoding="utf-8")
    ops = tmp_path / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    # 规模检查替身：永远放行
    (ops / "commit_scale.py").write_text(
        "import sys\nprint('scale-stub OK')\nsys.exit(0)\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "base")
    return tmp_path


_WORKER = r'''
import json, sys, traceback
sys.path.insert(0, r"__ROOT__")
from ops import tick_commit as tc
try:
    rc = tc.commit(r"__REPO__", paths=[r"__PATH__"], message=r"__MSG__",
                   lock=True, push=False)
    print(json.dumps({"rc": rc, "path": r"__PATH__"}))
except Exception:
    traceback.print_exc()
    print(json.dumps({"rc": 99, "path": r"__PATH__"}))
'''


def _run_workers(repo: Path, n: int) -> list[dict]:
    """起 n 个子进程同时提交各自文件，回收各自返回码与路径。

    锁走 ``ASTOCK_GITLOCK_PATH`` 注入的临时锁（绝不碰生产 ``ops/.git_write.lock``）：
    隔离索引解决暂存区污染，ref 串行仍由 gitlock 保证，二者互补。
    """
    import os
    lock_file = repo / ".test_write.lock"
    env = dict(os.environ)
    env["ASTOCK_GITLOCK_PATH"] = str(lock_file)
    procs = []
    for i in range(n):
        path = f"worker_{i}.txt"
        (repo / path).write_text(f"content from worker {i}\n", encoding="utf-8")
        code = (_WORKER
                .replace("__ROOT__", str(PROJECT_ROOT))
                .replace("__REPO__", str(repo))
                .replace("__PATH__", path)
                .replace("__MSG__", f"isolated commit {i}"))
        procs.append(subprocess.Popen([sys.executable, "-c", code], env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, encoding="utf-8"))
    results: list[dict] = []
    failures: list[dict] = []
    for proc in procs:
        out, err = proc.communicate(timeout=120)
        line = next((ln for ln in reversed(out.splitlines()) if ln.strip().startswith("{")), "")
        if proc.returncode != 0 or not line:
            failures.append({"rc": proc.returncode, "out": out[-400:], "err": err[-400:]})
            continue
        results.append(json.loads(line))
    for f in failures:
        print("WORKER FAIL", f)
    assert not failures, f"工人异常：{failures[:2]}"
    return results


def test_eight_way_concurrent_isolated_commits_disjoint(repo: Path) -> None:
    """8 路并发：全部成功，8 个提交各含 1 个文件，路径互不交叉。"""
    results = _run_workers(repo, N_WAY)
    assert len(results) == N_WAY
    assert all(r["rc"] == 0 for r in results), f"有提交失败：{results}"

    # 提交历史：排除 base 提交后，每个提交恰好 1 个文件，文件集合等于 8 个 worker 文件
    log = _git(repo, "log", "--format=%H", "--name-only").stdout.strip().splitlines()
    commits: list[list[str]] = []
    cur: list[str] = []
    for line in log:
        if len(line) == 40:
            if cur:
                commits.append(cur)
            cur = []
        elif line.strip():
            cur.append(line.strip())
    if cur:
        commits.append(cur)
    # base 提交里是 base.txt 与 ops/commit_scale.py，剔掉
    commits = [c for c in commits if not any(f in ("base.txt", "ops/commit_scale.py") for f in c)]

    assert len(commits) == N_WAY, f"提交数 {len(commits)} ≠ {N_WAY}"
    for files in commits:
        assert len(files) == 1, f"提交带了多个文件：{files}"
    committed = sorted(f for files in commits for f in files)
    expected = sorted(f"worker_{i}.txt" for i in range(N_WAY))
    assert committed == expected, f"提交文件交叉/缺失：{committed}"


def test_other_lines_staged_file_stays_out_of_commits(repo: Path) -> None:
    """别路已暂存的文件：不被任何隔离提交带走，提交后仍留在暂存区。"""
    other = "other_line.txt"
    (repo / other).write_text("other v1\n", encoding="utf-8")
    _git(repo, "add", "--", other)   # 模拟别路 tick 已暂存

    results = _run_workers(repo, N_WAY)
    assert all(r["rc"] == 0 for r in results)

    # 任何提交都不许含 other_line.txt
    show_all = _git(repo, "log", "--format=", "--name-only").stdout
    assert other not in show_all.split(), f"{other} 被某个并发提交扫入了 HEAD"

    # 共享暂存区里它还在（隔离索引没动它）：首列 A/M 即仍处于已暂存状态
    status = _git(repo, "status", "--porcelain").stdout
    staged = [ln for ln in status.splitlines() if ln[2:].strip() == other and ln[0] in ("A", "M")]
    assert staged, f"{other} 暂存状态丢失：\n{status}"


def test_no_temp_index_left_in_repo(repo: Path) -> None:
    """临时索引目录用完即清，仓库工作区/.git 下不留 astock-gitidx-* 残留。"""
    _run_workers(repo, N_WAY)
    leftovers = [p for p in repo.rglob("astock-gitidx-*")]
    assert not leftovers, f"临时索引残留：{leftovers}"
    # 共享索引仍只有一个
    index_locks = list((repo / ".git").glob("index.lock"))
    assert not index_locks
