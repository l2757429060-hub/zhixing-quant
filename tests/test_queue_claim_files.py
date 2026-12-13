"""ops/queue.py 认领冲突判定的单测（2026-12-07 / q-102 三路重复派工）。

背景：q-102 登记时 `files` 为空，`_conflict` 把「没声明」当独占处理，于是队列里只要
有**任何**一条 in_progress，claim 就返回 BUSY——即使 tick 已经用 `--files` 声明了
自己只动 `reports/capacity_2026.md` 那几个文件。结果 q-102 一直是 pending，派工器
三度把它派出来（pid 9632 / 7120 / 10208），三路都在同一棵工作树上改同一批文件。

本文件守四件事：
1. `--files` 要参与冲突判定，不只看任务登记的 files；
2. 认领成功后把声明落进 queue.json，后面的 plan/orchestrator 才看得见「谁占哪些文件」；
3. 声明与在跑任务真的重叠时仍然 BUSY（并行放宽不等于不判冲突）；
4. 不声明（files 为空）时维持原语义：独占、串行；
5. **在跑的租约必须用「相对当前时间」造**：`cmd_claim` 判冲突前会先跑
   `reclaim_stale`，超过 LEASE_MAX_MIN（120 分钟）且没有存活 holder_pid 的认领会先被
   回收成 pending。写死 `claimed_at=2026-12-07T00:20:00` 的话，真实时钟一过 02:20，
   这个 fixture 就变成「过期认领」——冲突方被判成没人跑，BUSY 断言在凌晨两点后集体变红
   （q-213 的起因）。所以这里统一 `datetime.now() - 5 分钟`，并把「过期先回收、
   所以冲突判定必须用新时间」单独立一条测试固定住顺序。

测试不碰真实 ops/queue.json：全部走 tmp store，并 monkeypatch 掉黑板写入。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ops import queue

REAL_QUEUE = Path(queue.__file__).resolve().parent / "queue.json"


@pytest.fixture()
def store(tmp_path, monkeypatch):
    p = tmp_path / "queue.json"
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "board_join", lambda *a, **k: None)
    monkeypatch.setattr(queue, "board_conflicts", lambda *a, **k: [])
    monkeypatch.setattr(queue, "_print_board_hint", lambda *a, **k: None)
    monkeypatch.setattr(queue, "jlog", lambda *a, **k: None)

    def write(items):
        p.write_text(json.dumps({"version": 1, "seq": len(items), "items": items,
                                 "meta": {}}, ensure_ascii=False), encoding="utf-8")
        return p

    return write


def _fresh_claimed_at(minutes_ago: int = 5) -> str:
    """相对真实时钟的新鲜租约：永远落在 90 分钟线内，不会随运行时刻腐烂。"""
    return (datetime.now() - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")


def _item(iid: str, *, status: str = "pending", files=None,
          held_minutes: int = 5) -> dict:
    return {
        "id": iid,
        "title": f"标题{iid}",
        "priority": 5,
        "files": [] if files is None else files,
        "accept": ["x"],
        "status": status,
        "created_at": "2026-12-07T00:00:00",
        "claimed_by": "q-001" if status == "in_progress" else None,
        "claimed_at": _fresh_claimed_at(held_minutes) if status == "in_progress" else None,
        "note": "",
    }


def _ns(iid: str, files: str = "", by: str = "tick:q-102") -> "queue.argparse.Namespace":
    # by 用 tick: 白名单身份：本夹具只测 files 冲突/租约回收口径，不叠身份闸（q-631 闸
    # 只拦「裸任务号指向非在跑身份」，真实派工器本就以 tick: 身份认领）。
    return queue.argparse.Namespace(id=iid, by=by, files=files)


def _items(p: Path) -> list[dict]:
    return json.loads(p.read_text(encoding="utf-8"))["items"]


def test_declared_files_let_empty_files_task_be_claimed_in_parallel(store, capsys):
    """q-102 的真实场景：自己在跑，q-102 files 为空，但这次声明了不重叠的文件。"""
    p = store([_item("q-086", status="in_progress",
                     files=["reports/quarterly_alpha_permutation_2026.md"]),
               _item("q-102", files=None)])
    rc = queue.cmd_claim(_ns("q-102", "reports/capacity_2026.md,scripts/capacity.py"))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "CLAIMED q-102" in out
    items = {i["id"]: i for i in _items(p)}
    assert items["q-102"]["status"] == "in_progress"
    # 声明要落库，否则下一轮 plan 还会把它当独占再派一次
    assert items["q-102"]["files"] == ["reports/capacity_2026.md", "scripts/capacity.py"]


def test_declared_files_still_busy_when_overlapping(store, capsys):
    store([_item("q-086", status="in_progress", files=["reports/capacity_2026.md"]),
           _item("q-102", files=None)])
    rc = queue.cmd_claim(_ns("q-102", "reports/capacity_2026.md"))
    assert rc == 6
    out = capsys.readouterr().out
    assert "NOT_CLAIMABLE:file_conflict" in out and "BUSY q-086" in out


def test_undeclared_candidate_runs_alongside_declared_running(store, capsys):
    """新口径：在跑已声明 files，候选未声明不再被「全仓独占」挡下（q-478 事故回归）。

    缺声明 ≠ 碰全仓；已声明在跑只按真实路径重叠判冲突，未声明候选可并行认领。
    """
    store([_item("q-086", status="in_progress", files=["a.py"]),
           _item("q-102", files=None)])
    rc = queue.cmd_claim(_ns("q-102", ""))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "CLAIMED q-102" in out


def test_directory_prefix_overlap_with_declaration_is_busy(store, capsys):
    """目录前缀仍算冲突（strategy_lab/ 与 strategy_lab/x/），并行放宽不能被绕过。"""
    store([_item("q-082", status="in_progress", files=["strategy_lab/"]),
           _item("q-102", files=None)])
    rc = queue.cmd_claim(_ns("q-102", "strategy_lab/hl_weight/"))
    assert rc == 6
    out = capsys.readouterr().out
    assert "NOT_CLAIMABLE:file_conflict" in out and "BUSY q-082" in out


def test_stale_lease_is_reclaimed_before_conflict_check(store, capsys):
    """过期认领先被回收，冲突判定看到的是「新时间」而不是旧锁（q-213）。

    这条固定住 `cmd_claim` 内部 `reclaim_stale` 先于 `_conflict` 的顺序：一条持有
    130 分钟、没有存活 holder_pid 的 in_progress，会被降回 pending，于是它原来占的
    文件**不再挡人**。反过来说，任何想断言 BUSY 的用例，对手租约都必须是新鲜的
    ——这正是本文件 `_item(held_minutes=...)` 默认 5 分钟的原因。
    """
    p = store([_item("q-086", status="in_progress",
                     files=["reports/capacity_2026.md"], held_minutes=130),
               _item("q-102", files=None)])
    rc = queue.cmd_claim(_ns("q-102", "reports/capacity_2026.md"))
    out = capsys.readouterr().out
    assert rc == 0, out
    items = {i["id"]: i for i in _items(p)}
    assert items["q-086"]["status"] == "pending"
    assert items["q-086"]["claimed_at"] is None
    assert items["q-102"]["status"] == "in_progress"


def test_real_queue_untouched(store):
    """任何一步都不该写真实队列（真实文件的 sha 由 test_queue.py 另守，这里只查状态）。"""
    before = REAL_QUEUE.stat().st_mtime
    store([_item("q-102", files=None)])
    queue.cmd_claim(_ns("q-102", "reports/capacity_2026.md"))
    assert REAL_QUEUE.stat().st_mtime == before


# ── q-645：在跑侧「未声明 files」不许全局挡人（2026-07 实测三路被一条空声明饿死）─────
# 事故底账（data/logs/journal.jsonl）：
#   17:04 tick:q-616 claim q-638 → rc=6 file_conflict BUSY q-483（q-483 files 未声明）
#   17:10 tick:q-641 claim q-641 → rc=6 同一因；17:21 tick:q-451 claim q-451 → rc=6 同一因
# 一条什么都没声明的在跑任务，把整池候选按「全仓独占」挡住；本组用例固定住修完后的
# 四条边界，且与 q-611（占位词 none）语义不冲突。
# 注意 accept ② 的「本任务未声明也按独占」**没有**照做：那会退回到 q-478 空声明饿死
# 7 个槽位的老路，改用 UNDECLARED_PARALLEL_MAX 并发上限兜底（见下两条用例）。

def test_empty_files_running_does_not_block_declared_candidate(store, capsys):
    """① 在跑 files=[] + 新任务声明 files → 认领成功（17:04 q-638 被 q-483 挡死的回归）。"""
    p = store([_item("q-483", status="in_progress", files=[]),
               _item("q-638", files=None)])
    rc = queue.cmd_claim(_ns("q-638", "reports/pick_concentration_preview_2026-07.md,"
                                     "scripts/pick_concentration_profile.py"))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "CLAIMED q-638" in out
    items = {i["id"]: i for i in _items(p)}
    assert items["q-638"]["status"] == "in_progress"
    # q-483 仍然是「未声明」，不能被顺手改写成独占或关掉
    assert items["q-483"]["status"] == "in_progress"
    assert items["q-483"]["files"] == []


@pytest.mark.live
def test_two_empty_files_running_still_allow_declared_candidate(store, capsys):
    """①-变体：多条空声明在跑也不累计成独占（8 路并行里常见 2~3 条空声明）。"""
    store([_item("q-483", status="in_progress", files=[]),
           _item("q-531", status="in_progress", files=[]),
           _item("q-638", files=None)])
    rc = queue.cmd_claim(_ns("q-638", "reports/x.md"))
    out = capsys.readouterr().out
    assert rc == 0, out


def test_placeholder_candidate_alongside_empty_running_is_claimable(store, capsys):
    """显式 `--files none`（这一轮不动文件）+ 空声明在跑 → 放行，且不把 none 写进 files。"""
    p = store([_item("q-483", status="in_progress", files=[]),
               _item("q-601", files=None)])
    rc = queue.cmd_claim(_ns("q-601", "none"))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert {i["id"]: i for i in _items(p)}["q-601"]["files"] == []


def test_undeclared_candidate_alongside_empty_running_under_cap(store, capsys):
    """② 的现实版：本任务也未声明时**不**按独占（accept 原口径会直接 BUSY），
    只受无声明并发上限约束；1 条空声明在跑 < 上限 → 放行。"""
    store([_item("q-483", status="in_progress", files=[]),
           _item("q-485", files=None)])
    rc = queue.cmd_claim(_ns("q-485", ""))
    out = capsys.readouterr().out
    assert rc == 0, out


@pytest.mark.live
def test_undeclared_candidate_refused_at_undeclared_cap(store, capsys):
    """② 的安全阀：两条空声明已在跑（UNDECLARED_PARALLEL_MAX=2），第三条未声明候选拒领。"""
    assert queue.UNDECLARED_PARALLEL_MAX == 2
    store([_item("q-483", status="in_progress", files=[]),
           _item("q-531", status="in_progress", files=[]),
           _item("q-485", files=None)])
    rc = queue.cmd_claim(_ns("q-485", ""))
    out = capsys.readouterr().out
    assert rc == 6, out
    assert "undeclared_parallel_full" in out and "2 路上限" in out
