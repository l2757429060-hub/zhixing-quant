"""tests/test_parallel_claim.py — 真并行派工的两块地基（b-026）

派工器从「单认领」切到「按文件并行」需要两件事同时成立：
1) queue.claim 不再「看到有人跑就 BUSY」，而是按 files 判冲突；
2) git 写操作有跨进程锁，两路 commit 不撞 .git/index.lock。
少任何一件，第二路都是白唤起 + 白烧日预算。
"""

from __future__ import annotations
import pytest

import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


q = _load("ops_queue_parallel_under_test", "ops/queue.py")
gl = _load("ops_gitlock_under_test", "ops/gitlock.py")


def _item(iid: str, files: list[str], status: str = "pending") -> dict:
    return {"id": iid, "title": iid, "priority": 2, "files": files,
            "accept": ["x"], "status": status, "claimed_by": None,
            "claimed_at": "2026-12-06T22:00:00", "note": "", "created_at": "2026-12-06T22:00:00"}


# --- 认领冲突 ---------------------------------------------------------------

def test_disjoint_files_do_not_conflict():
    busy = [_item("q-1", ["ops/a.py", "ops/b.py"], "in_progress")]
    assert q._conflict(_item("q-2", ["reports/c.md"]), busy) is None


def test_overlapping_files_conflict():
    busy = [_item("q-1", ["ops/a.py"], "in_progress")]
    clash = q._conflict(_item("q-2", ["ops/a.py", "ops/z.py"]), busy)
    assert clash is not None and clash["id"] == "q-1"


def test_missing_files_not_treated_as_exclusive():
    """新口径：缺声明 ≠ 全仓独占（q-478 事故回归）。

    已声明在跑不挡未声明候选；未声明在跑也不挡已声明候选。两条都未声明的互踩风险
    由 claim 侧无声明并发上限兜底，不在 _conflict 这里按全仓独占判。
    """
    busy = [_item("q-1", ["ops/a.py"], "in_progress")]
    assert q._conflict(_item("q-2", []), busy) is None
    busy2 = [_item("q-1", [], "in_progress")]
    assert q._conflict(_item("q-2", ["ops/z.py"]), busy2) is None


def test_no_running_never_conflicts():
    assert q._conflict(_item("q-2", []), []) is None


# --- 目录级声明 -------------------------------------------------------------
# 2026-12-06 23:50 实测：q-082 声明 strategy_lab/、q-081 声明 strategy_lab/turnover_decomp/，
# 纯字符串比较判为不冲突，两路同时往一个目录写。目录级声明必须挡住其下所有路径。

def test_dir_claim_blocks_subpath():
    busy = [_item("q-1", ["strategy_lab/"], "in_progress")]
    clash = q._conflict(_item("q-2", ["strategy_lab/e01/base_strategy.py"]), busy)
    assert clash is not None and clash["id"] == "q-1"


def test_subpath_claim_blocks_dir_claim():
    busy = [_item("q-1", ["strategy_lab/e01/base_strategy.py"], "in_progress")]
    clash = q._conflict(_item("q-2", ["strategy_lab/"]), busy)
    assert clash is not None


def test_sibling_subdirs_do_not_conflict():
    busy = [_item("q-1", ["strategy_lab/turnover_decomp/"], "in_progress")]
    assert q._conflict(_item("q-2", ["strategy_lab/e01_score_ema/"]), busy) is None


def test_pick_skips_dir_overlap_but_not_undeclared():
    data = {"items": [
        _item("q-1", ["strategy_lab/"], "in_progress"),
        _item("q-2", ["strategy_lab/e01/x.py"]),
        _item("q-3", []),
        _item("q-4", ["reports/x.md"]),
    ]}
    picked = q.pick(data)["id"]
    assert picked != "q-2", "目录重叠必须跳过"
    assert picked in {"q-3", "q-4"}, "未声明 files 不再被全仓独占连坐"


# --- git 写锁 ---------------------------------------------------------------

def test_gitlock_acquire_release_roundtrip(tmp_path, monkeypatch):
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gl, "LOCK", lock)
    assert not lock.exists()
    assert gl.acquire(0) is True
    assert lock.exists()
    assert gl.acquire(0) is False, "同一把锁不许两人同时拿到"
    assert gl.release() is True
    assert not lock.exists()
    assert gl.release() is True, "没锁时 release 应该幂等成功"


def test_gitlock_steals_stale_lock(tmp_path, monkeypatch):
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gl, "LOCK", lock)
    lock.write_text("999999 2020-01-01T00:00:00", encoding="utf-8")
    assert gl._stale("test") is True
    assert gl.acquire(0) is True, "僵尸锁应该被抢走，而不是让整条流水线卡死"


def test_gitlock_does_not_judge_by_pid(tmp_path, monkeypatch):
    """跨命令持有时拿锁进程早已退出，按 pid 判会把正常锁误当僵尸 → 两路撞车。"""
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gl, "LOCK", lock)
    lock.write_text(f"{10**9} {gl.now_iso()}", encoding="utf-8")
    assert gl._stale("test") is False


@pytest.mark.live
def test_claim_cli_disjoint_ok_overlap_busy(tmp_path, monkeypatch, capsys):
    """验收口径 1：claim 命令本身（不是 _conflict 函数）在 files 不相交时退出 0，
    相交时退出 6（NOT_CLAIMABLE:file_conflict）。只测纯函数会漏掉「调用方把 rc 吞了」这类错误。"""
    store = tmp_path / "queue.json"
    data = {"version": 1, "seq": 3, "meta": {}, "items": [
        _item("q-1", ["ops/a.py", "ops/b.py"], "in_progress"),
        _item("q-2", ["reports/c.md"], "pending"),
        _item("q-3", ["ops/a.py"], "pending"),
    ]}
    data["items"][0]["claimed_at"] = q.now()
    store.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(q, "STORE", store)
    monkeypatch.setattr(q, "LOCK", tmp_path / ".queue.lock")
    monkeypatch.setattr(q, "jlog", lambda *a, **k: None)

    monkeypatch.setattr(sys, "argv", ["queue.py", "claim", "--id", "q-2", "--by", "q-079"])
    assert q.main() == 0, "文件不相交应当认领成功"
    after = json.loads(store.read_text(encoding="utf-8"))
    assert next(i for i in after["items"] if i["id"] == "q-2")["status"] == "in_progress"

    monkeypatch.setattr(sys, "argv", ["queue.py", "claim", "--id", "q-3", "--by", "q-079"])
    assert q.main() == 6, "与在跑任务抢同一个文件必须 NOT_CLAIMABLE"
    out = capsys.readouterr().out
    assert "NOT_CLAIMABLE:file_conflict" in out and "BUSY" in out and "q-1" in out


_WORKER = """
import importlib.util, os, subprocess, sys
from pathlib import Path

root, repo, lock, tag = (Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
spec = importlib.util.spec_from_file_location("gl_worker_under_test", root / "ops" / "gitlock.py")
gl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gl)
gl.LOCK = lock
target = tag + ".txt"
for i in range(3):
    (repo / target).write_text(f"{tag}-{i}\\n", encoding="utf-8")
    if not gl.acquire(wait=90):
        print("LOCK_TIMEOUT")
        sys.exit(9)
    try:
        r1 = subprocess.run(["git", "add", target], cwd=repo, capture_output=True, text=True)
        r2 = subprocess.run(["git", "commit", "-m", f"{tag}-{i}"], cwd=repo, capture_output=True, text=True)
    finally:
        gl.release()
    if r1.returncode or r2.returncode:
        print("GIT_FAIL", r1.stderr, r2.stderr)
        sys.exit(8)
print("OK")
"""


def test_two_processes_commit_under_gitlock(tmp_path):
    """验收口径 2：两路真进程同时 git add/commit，靠 gitlock 串行化，不撞 index.lock。

    只测锁原语不够——要证明「锁真的包住了 git 写」，所以在临时仓库里起两个进程、
    各自 add/commit 自己的文件，三轮。无锁时这里会稳定复现 index.lock 报错。
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
           "GIT_CONFIG_NOSYSTEM": "1"}
    for cmd in (["git", "init", "-q"], ["git", "config", "commit.gpgsign", "false"]):
        sub = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, env=env)
        assert sub.returncode == 0, sub.stderr
    worker = tmp_path / "worker.py"
    worker.write_text(_WORKER, encoding="utf-8")
    lock = tmp_path / ".git_write.lock"

    procs = [subprocess.Popen([sys.executable, str(worker), str(ROOT), str(repo), str(lock), tag],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
             for tag in ("a", "b")]
    outs = [p.communicate(timeout=120) for p in procs]
    for p, (out, err) in zip(procs, outs):
        assert p.returncode == 0, f"rc={p.returncode} out={out} err={err}"
        assert "index.lock" not in (out + err), "git 写没被锁串行化"
    log = subprocess.run(["git", "log", "--oneline"], cwd=repo,
                         capture_output=True, text=True, env=env)
    assert len(log.stdout.splitlines()) == 6, "两路各 3 次提交都该落盘"


def test_claim_refused_when_parallel_full(tmp_path, monkeypatch, capsys):
    """容量闸：锁内实时在跑数已达上限时，第 9 条必须被拒（rc 非 0），队列不许被改。"""
    store = tmp_path / "queue.json"
    busy = [_item(f"q-{i}", ["ops/a.py"], "in_progress") for i in range(1, 9)]
    for it in busy:
        it["claimed_at"] = q.now()
        it["holder_pid"] = os.getpid()
    busy.append(_item("q-9", ["reports/x.md"], "pending"))
    store.write_text(json.dumps({"version": 1, "seq": 9, "meta": {}, "items": busy},
                                ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(q, "STORE", store)
    monkeypatch.setattr(q, "LOCK", tmp_path / ".queue.lock")
    monkeypatch.setattr(q, "jlog", lambda *a, **k: None)
    monkeypatch.setattr(q, "max_parallel", lambda: 8)

    monkeypatch.setattr(sys, "argv", ["queue.py", "claim", "--id", "q-9", "--by", "q-079"])
    rc = q.main()
    assert rc == 7, f"并发已满必须拒绝，rc={rc}"
    out = capsys.readouterr().out
    assert "REFUSE" in out and "8/8" in out
    after = json.loads(store.read_text(encoding="utf-8"))
    target = next(i for i in after["items"] if i["id"] == "q-9")
    assert target["status"] == "pending", "被拒后队列不许被修改"


def test_max_parallel_reads_config_not_live_slots(tmp_path, monkeypatch):
    """容量来自配置，不来自「现在开了几路」。

    2026-12-07T11:42 实测：slots 账本 5 条、in_progress 5 条 → 旧实现 max_parallel() 返回 5，
    派工器同时按 8 路配置起新路，新路 claim 一律 rc=7 空转（当日已唤起 217 次）。
    """
    slots = tmp_path / ".dispatcher_slots.json"
    state = tmp_path / ".dispatcher_state.json"
    slots.write_text(json.dumps([{"task": f"q-{i}", "pid": i} for i in range(5)]), encoding="utf-8")
    state.write_text(json.dumps({"max_parallel": 8}), encoding="utf-8")
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    monkeypatch.setattr(q, "SLOTS", slots)
    monkeypatch.setattr(q, "DISPATCH_STATE", state)
    assert q.max_parallel() == 8, "配置 8 路时不该被「在跑 5 路」压成 5"

    state.write_text(json.dumps({}), encoding="utf-8")
    assert q.max_parallel() == 8, "状态缺 max_parallel 时按默认 8"

    state.write_text(json.dumps({"max_parallel": 3}), encoding="utf-8")
    assert q.max_parallel() == 3, "派工器按 3 路起时要真按 3 路拦"

    monkeypatch.setenv("AQS_MAX_PARALLEL", "2")
    assert q.max_parallel() == 2, "显式环境变量覆盖状态"


def test_claim_passes_when_config_open_even_if_live_slots_full(tmp_path, monkeypatch, capsys):
    """5 路在跑、slots 也正好 5 条，但配置是 8：第 6 路必须认领成功。

    旧实现把「在跑路数」当上限，这里会稳定 rc=7，等于槽位永远停在首批宽度。
    """
    store = tmp_path / "queue.json"
    busy = [_item(f"q-{i}", [f"ops/f{i}.py"], "in_progress") for i in range(1, 6)]
    for it in busy:
        it["claimed_at"] = q.now()
        it["holder_pid"] = os.getpid()
    busy.append(_item("q-6", ["reports/y.md"], "pending"))
    store.write_text(json.dumps({"version": 1, "seq": 6, "meta": {}, "items": busy},
                                ensure_ascii=False), encoding="utf-8")
    slots = tmp_path / ".dispatcher_slots.json"
    slots.write_text(json.dumps([{"task": it["id"], "pid": os.getpid()} for it in busy[:5]]),
                     encoding="utf-8")
    state = tmp_path / ".dispatcher_state.json"
    state.write_text(json.dumps({"max_parallel": 8}), encoding="utf-8")
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    monkeypatch.setattr(q, "STORE", store)
    monkeypatch.setattr(q, "LOCK", tmp_path / ".queue.lock")
    monkeypatch.setattr(q, "SLOTS", slots)
    monkeypatch.setattr(q, "DISPATCH_STATE", state)
    monkeypatch.setattr(q, "jlog", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["queue.py", "claim", "--id", "q-6", "--by", "tick:q-6",
                                      "--no-check-board"])
    rc = q.main()
    assert rc == 0, f"配置还有空槽时必须放行，rc={rc} out={capsys.readouterr().out}"
    after = json.loads(store.read_text(encoding="utf-8"))
    assert next(i for i in after["items"] if i["id"] == "q-6")["status"] == "in_progress"


def test_two_dispatcher_views_dedupe_same_task():
    """两个派工视角同时算候选：已在跑的 id 两边都被去重闸挡下，不起第二路。"""
    dp_mod = _load("dp_dedupe_under_test", "ops/dispatcher.py")
    running = [{"id": "q-1", "status": "in_progress"}]
    candidate = [{"id": "q-1", "title": "x"}, {"id": "q-2", "title": "y"}]
    taken = {str(i.get("id")) for i in running if i.get("status") == "in_progress"}
    keep1, held1 = dp_mod.dedupe_launch(candidate, taken)
    keep2, held2 = dp_mod.dedupe_launch(candidate, taken)
    assert [j["id"] for j in keep1] == ["q-2"]
    assert [j["id"] for j in keep2] == ["q-2"]
    assert held1[0]["id"] == "q-1" and held2[0]["id"] == "q-1"


def test_gate_fresh_blocks_already_in_progress():
    """起跑前重读队列：已经 in_progress 的条目不许再被第二路唤起。"""
    dp_mod = _load("dp_gate_under_test", "ops/dispatcher.py")
    items = [{"id": "q-1", "status": "in_progress"}, {"id": "q-2", "status": "pending"}]
    keep, held = dp_mod.gate_fresh(
        [{"id": "q-1"}, {"id": "q-2"}], items,
        now=datetime(2026, 12, 7, 10, 0, 0), assigned={}, min_interval=0,
    )
    assert [j["id"] for j in keep] == ["q-2"]
    assert held[0]["id"] == "q-1"


def test_gitlock_cli_cli_contract(tmp_path, monkeypatch):
    """CLI 契约：acquire 退出码 0/1、release 幂等、status 只读。"""
    lock = tmp_path / ".git_write.lock"
    monkeypatch.setattr(gl, "LOCK", lock)
    monkeypatch.setattr(gl, "ROOT", tmp_path)
    assert gl.main(["acquire", "--wait", "0"]) == 0
    assert gl.main(["acquire", "--wait", "0"]) == 1
    assert gl.main(["status"]) == 0
    assert gl.main(["release"]) == 0
    assert gl.main(["release"]) == 0
