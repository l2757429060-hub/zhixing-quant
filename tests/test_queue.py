"""ops/queue.py 的 defer 入口单测（q-111 / backlog b-068）。

背景：q-106「12-08 开盘后才有真数据」、q-101「等 12-07 22:30 快照落盘」这类**纯等待**
的任务本身没法做，却因为 priority/created_at 排在前面，每个 tick 都被 next 顶出来，
把能做的活全挡掉。`progress --defer-until` 只服务长作业（它强制写一条进展），
等待中的活需要独立入口。

本文件守三件事：
1. 未到期不发放（next/pick 跳过），到期放行；
2. 入口把时间归一化成 `YYYY-MM-DDTHH:MM:SS`——下游 pick / handoff / orchestrator /
   plan / dispatcher 五处都按字符串比大小，格式不统一就会静默比错；
3. 测试不碰真实的 `ops/queue.json`：全部走 tmp store，并按字节校验真文件没变。

（与 test_queue_progress.py 的分工：那边守 progress 记进展不关单，这边守纯延期入口。）
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ops import queue

REAL_QUEUE = Path(queue.__file__).resolve().parent / "queue.json"


class _FakeDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 7, 0, 30)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """把队列/锁/时钟/日志全部换成临时物，测试不产生任何仓库副作用。"""
    p = tmp_path / "queue.json"
    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".lock")
    monkeypatch.setattr(queue, "datetime", _FakeDatetime)
    calls: list[tuple] = []
    monkeypatch.setattr(
        queue, "jlog",
        lambda action, detail, target="", by="": calls.append((action, detail, target, by)),
    )
    # q-665：evt_log 还会往主 journal 追加明文 EVT 行；单测一律换静默替身，
    # 否则 claim_fail/edit_collision 会写进生产 data/logs/journal.jsonl。
    monkeypatch.setattr(queue, "_JOURNAL", _QuietJournal())

    def write(items):
        p.write_text(
            json.dumps({"version": 1, "seq": len(items), "items": items, "meta": {}},
                       ensure_ascii=False),
            encoding="utf-8",
        )
        return p

    write.calls = calls
    return write


def _item(iid: str, *, priority=2, status="pending", defer_until=None, files=None) -> dict:
    item = {
        "id": iid,
        "title": f"标题{iid}",
        "priority": priority,
        "files": ["x.txt"] if files is None else files,
        "accept": ["x"],
        "status": status,
        "created_at": "2026-12-07T00:00:00",
        "claimed_by": "q-001" if status == "in_progress" else None,
        # 认领时间跟着真实时钟走（q-601）：写死某个时刻的话，用例跑过 120 分钟硬线之后，
        # 这些「在跑」的夹具会被 lease_death 的 hard_line 判成超时租约，红灯全是时钟造成的。
        "claimed_at": ((datetime.now() - timedelta(minutes=10)).isoformat(timespec="seconds")
                       if status == "in_progress" else None),
        "note": "",
    }
    if defer_until:
        item["defer_until"] = defer_until
    return item


def _read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _ns(iid: str, until: str, by: str = "q-111") -> "queue.argparse.Namespace":
    return queue.argparse.Namespace(id=iid, until=until, by=by)


# ── 1. 未到期不发放 / 到期放行 ─────────────────────────────────────────────

def test_defer_blocks_next_until_due(store, capsys):
    store([_item("q-106")])
    assert queue.cmd_defer(_ns("q-106", "2099-01-01T00:00")) == 0
    capsys.readouterr()

    assert queue.pick(queue.load()) is None
    assert queue.cmd_next(queue.argparse.Namespace()) == 0
    assert capsys.readouterr().out.strip() == "EMPTY"


def test_deferred_item_does_not_shadow_lower_priority_work(store):
    """延期的活让位，后面的活才能被 next 拿到——这正是 q-106 挡住 q-113 的那个毛病。"""
    store([_item("q-106", priority=2), _item("q-113", priority=3)])
    assert queue.cmd_defer(_ns("q-106", "2026-12-08T09:40", by="")) == 0
    got = queue.pick(queue.load())
    assert got is not None and got["id"] == "q-113"


def test_defer_lets_item_through_once_due(store):
    store([_item("q-106")])
    assert queue.cmd_defer(_ns("q-106", "2026-12-07T00:30")) == 0   # 与假时钟同一秒：不算未到期
    got = queue.pick(queue.load())
    assert got is not None and got["id"] == "q-106"


def test_defer_into_past_is_immediately_available(store, capsys):
    store([_item("q-106")])
    assert queue.cmd_defer(_ns("q-106", "2026-12-01T09:40")) == 0
    assert "该时刻已过" in capsys.readouterr().out
    assert queue.pick(queue.load())["id"] == "q-106"


# ── 2. 时间归一化（下游按字符串比大小，格式必须统一）────────────────────────

@pytest.mark.parametrize(
    "raw, want",
    [
        ("2026-12-08T09:40", "2026-12-08T09:40:00"),
        ("2026-12-08 09:40", "2026-12-08T09:40:00"),
        ("2026/12/08 09:40", "2026-12-08T09:40:00"),
        ("2026-12-08", "2026-12-08T00:00:00"),
        ("2026-12-07T22:40:30", "2026-12-07T22:40:30"),
    ],
)
def test_defer_normalizes_formats(store, raw, want):
    p = store([_item("q-101")])
    assert queue.cmd_defer(_ns("q-101", raw)) == 0
    assert _read(p)["items"][0]["defer_until"] == want


def test_defer_tz_aware_is_converted_to_local_naive(store):
    p = store([_item("q-101")])
    assert queue.cmd_defer(_ns("q-101", "2026-12-08T01:40:00+00:00")) == 0
    stored = _read(p)["items"][0]["defer_until"]
    assert "+" not in stored and stored.endswith(":00")
    assert datetime.fromisoformat(stored).tzinfo is None


# ── 3. 覆盖、留痕、拒绝 ────────────────────────────────────────────────────

def test_defer_overwrites_and_records_previous(store):
    p = store([_item("q-106", defer_until="2026-12-08T09:00:00")])
    assert queue.cmd_defer(_ns("q-106", "2026-12-08T09:40")) == 0
    item = _read(p)["items"][0]
    assert item["defer_until"] == "2026-12-08T09:40:00"
    assert item["defer_log"][-1]["prev"] == "2026-12-08T09:00:00"
    assert item["defer_log"][-1]["by"] == "q-111"
    assert store.calls and store.calls[-1][0] == "defer" and store.calls[-1][2] == "q-106"


def test_defer_real_queue_untouched(store):
    """真实 queue.json 一个字节都不许被测试改动；同时证明 store 指向临时文件。"""
    assert queue.STORE != REAL_QUEUE
    before = _sha(REAL_QUEUE) if REAL_QUEUE.exists() else ""
    store([_item("q-106")])
    assert queue.cmd_defer(_ns("q-106", "2026-12-08T09:40")) == 0
    assert queue.cmd_undefer(queue.argparse.Namespace(id="q-106", by="q-111")) == 0
    after = _sha(REAL_QUEUE) if REAL_QUEUE.exists() else ""
    assert before == after


@pytest.mark.parametrize("bad", ["", "明天早上", "2026-13-01T09:40", "09:40"])
def test_defer_rejects_unparsable_time_without_touching_queue(store, bad):
    p = store([_item("q-106")])
    before = _sha(p)
    assert queue.cmd_defer(_ns("q-106", bad)) == 2
    assert _sha(p) == before and store.calls == []
    assert "defer_until" not in _read(p)["items"][0]


@pytest.mark.parametrize("status", ["done", "failed"])
def test_defer_rejects_closed_item(store, status):
    p = store([_item("q-106", status=status)])
    before = _sha(p)
    assert queue.cmd_defer(_ns("q-106", "2026-12-08T09:40")) == 5
    assert _sha(p) == before


def test_defer_reports_missing_id(store):
    store([_item("q-106")])
    assert queue.cmd_defer(_ns("q-999", "2026-12-08T09:40")) == 4


# ── 4. 在跑的任务：只约束下次发放，不动锁 ──────────────────────────────────

def test_defer_on_running_item_keeps_lock_and_warns(store, capsys):
    p = store([_item("q-106", status="in_progress")])
    assert queue.cmd_defer(_ns("q-106", "2026-12-08T09:40")) == 0
    out = capsys.readouterr().out
    assert "锁还没放" in out
    item = _read(p)["items"][0]
    assert item["status"] == "in_progress" and item["claimed_by"] == "q-001"
    assert item["defer_until"] == "2026-12-08T09:40:00"


# ── 5. undefer 解禁 ───────────────────────────────────────────────────────

def test_undefer_clears_and_returns_to_pick(store):
    p = store([_item("q-106")])
    assert queue.cmd_defer(_ns("q-106", "2099-01-01T00:00")) == 0
    assert queue.pick(queue.load()) is None
    assert queue.cmd_undefer(queue.argparse.Namespace(id="q-106", by="q-111")) == 0
    assert "defer_until" not in _read(p)["items"][0]
    assert queue.pick(queue.load())["id"] == "q-106"
    assert ("undefer", "解除延期（原 2099-01-01T00:00:00）", "q-106", "q-111") in store.calls


def test_undefer_missing_id(store):
    store([])
    assert queue.cmd_undefer(queue.argparse.Namespace(id="q-999", by="")) == 4


# ── 6. CLI 层：子命令真的注册了、参数真的接得上 ───────────────────────────

def test_defer_cli_end_to_end(store, monkeypatch):
    p = store([_item("q-106")])
    monkeypatch.setattr(
        queue.sys, "argv",
        ["queue.py", "defer", "--id", "q-106", "--until", "2026-12-08T09:40", "--by", "q-111"],
    )
    assert queue.main() == 0
    item = _read(p)["items"][0]
    assert item["defer_until"] == "2026-12-08T09:40:00"
    assert queue.pick(queue.load()) is None


# ── 7. 22:35 快照验收接进 refill（q-128）──────────────────────────────────
# 背景：首条 A 级证据 12-07 22:30 才开张，验收此前是三行手工命令。脚本有了（q-127），
# 但「谁来跑、谁记过」没人管：漏一晚没人知道，补任务补到天亮也没人管。

@pytest.fixture()
def fwd_state(tmp_path, monkeypatch):
    """判定记录写到 tmp，绝不让测试碰真实的 ops/.forward_chain_state.json。"""
    p = tmp_path / ".forward_chain_state.json"
    monkeypatch.setenv("ASTOCK_FORWARD_STATE", str(p))
    return p


def test_forward_check_not_before_2235(fwd_state):
    """22:34 快照还没跑完，补了也只能拿到 PENDING；且探测器只读、不落盘。"""
    assert queue.forward_check_candidate(at=datetime(2026, 12, 7, 22, 34)) is None
    assert not fwd_state.exists()


def test_forward_check_added_after_2235(fwd_state):
    cand = queue.forward_check_candidate(at=datetime(2026, 12, 7, 22, 36))
    assert cand is not None
    assert cand["key"] == "forward-check:2026-12-07"
    assert cand["priority"] == 1
    assert cand["accept"] == [queue.FORWARD_CHECK_ACCEPT]
    assert "ops/.forward_chain_state.json" in cand["files"]
    assert not fwd_state.exists(), "探测器不许替执行者记账"


def test_forward_check_skipped_once_recorded(fwd_state):
    queue.record_forward_check("2026-12-07", "FAIL", 0, reason="record_rc=3")
    assert queue.forward_check_candidate(at=datetime(2026, 12, 7, 23, 0)) is None


def test_forward_check_skipped_on_non_trading_day(fwd_state):
    """周六 22:36：22:30 链路本来就没有当日 END 行，补一条只会天天判 FAIL。"""
    assert queue.forward_check_candidate(at=datetime(2026, 12, 5, 22, 36)) is None


def test_record_forward_check_merges_days_and_passes_state_through(fwd_state):
    assert queue.record_forward_check("2026-12-07", "PASS", 3, "p")["forward"] == 3
    assert queue.record_forward_check("2026-12-08", "FAIL", 0, "f")["state"] == "FAIL"
    data = queue.load_forward_state()
    assert set(data) == {"2026-12-07", "2026-12-08"}
    assert data["2026-12-07"]["state"] == "PASS" and data["2026-12-07"]["forward"] == 3
    with pytest.raises(ValueError):
        queue.record_forward_check("2026-12-09", "MAYBE")


def test_refill_adds_forward_check_only_once_per_day(store, fwd_state, monkeypatch, capsys):
    p = store([])
    monkeypatch.setattr(queue, "refill_candidates", lambda *a, **k: [])
    monkeypatch.setattr(queue, "forward_chain_candidates",
                        lambda at=None: [queue.forward_check_candidate(at=datetime(2026, 12, 7, 22, 36))])

    def _boom():
        raise RuntimeError("plan 侧不参与本测试")

    monkeypatch.setattr(queue, "_load_plan", _boom)
    assert queue.cmd_refill(queue.argparse.Namespace()) == 0
    items = _read(p)["items"]
    assert [i["refill_key"] for i in items] == ["forward-check:2026-12-07"]
    assert items[0]["status"] == "pending" and items[0]["priority"] == 1

    # 同一晚再跑一次：已有 pending 同日同键任务，不许再补；状态文件仍未被写
    assert queue.cmd_refill(queue.argparse.Namespace()) == 0
    assert len(_read(p)["items"]) == 1
    assert not fwd_state.exists()
    assert "WARN backlog" in capsys.readouterr().err


def test_forward_record_cli_closes_the_loop(store, fwd_state, monkeypatch):
    monkeypatch.setattr(
        queue.sys, "argv",
        ["queue.py", "forward-record", "--date", "2026-12-07", "--state", "PASS",
         "--forward", "4", "--by", "q-128"],
    )
    assert queue.main() == 0
    assert queue.load_forward_state()["2026-12-07"]["forward"] == 4
    assert store.calls[-1][0] == "forward-record"
    assert queue.forward_check_candidate(at=datetime(2026, 12, 7, 23, 0)) is None


def test_forward_check_skipped_on_exchange_holiday(fwd_state):
    """休市日（2026 国庆 10-05 周一）也不补：那天 22:30 链路本来就没有当日 END 行。

    这条守的是 `is_trading_day` 真的被 import 到了——只在周末判工作日而不读交易所
    假日历时，节假日会天天补一条注定 FAIL 的任务。
    """
    assert queue.forward_check_candidate(at=datetime(2026, 10, 5, 22, 36)) is None


def test_checker_record_feeds_queue_detector(fwd_state):
    """`scripts/check_forward_chain.py --record` 的落盘口径必须被探测器认出。

    两处各写一份 JSON 又不校对键结构时，最坏的形态是"每晚都记了账，每晚都再补
    一条验收"——探测器把嵌套的 {"records": {...}} 当成没记过。这里直接拿脚本的
    record() 写文件，再让探测器读，口径不一致会红。
    """
    spec = importlib.util.spec_from_file_location(
        "check_forward_chain_for_queue_test", Path(queue.ROOT) / "scripts" / "check_forward_chain.py")
    cfc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfc)
    cfc.record({"date": "2026-12-07", "state": "PASS", "rc": 0, "reason": "ok",
                "archive": True, "forward": 2, "forward_total": 3,
                "rcs": {"record": 0}, "check_at": "2026-12-07T22:36:00"}, fwd_state)
    assert queue.forward_check_candidate(at=datetime(2026, 12, 7, 23, 0)) is None
    assert queue.load_forward_state()["2026-12-07"]["forward"] == 2


# ── 8. 新增入口的时点闸（q-294）────────────────────────────────────────────
# 背景：q-275 的 accept 写「12-07 17:30 链跑完后…」却没 not_before，07:17 被派工器
# 派人、07:21 才判前置未到点延后，白烧一次唤起。排期只活在验收文字里，机器读不到。

def _add_ns(**kw):
    base = dict(title="普通任务", priority=3, files="", accept=["能验证"],
                not_before=None, allow_early=False)
    base.update(kw)
    return queue.argparse.Namespace(**base)


def test_add_rejects_time_hint_without_not_before(store, capsys):
    p = store([])
    before = _sha(p)
    rc = queue.cmd_add(_add_ns(title="核对 12-07 17:30 链跑完后归档", accept=["三处对账"]))
    out = capsys.readouterr().out
    assert rc == 2 and "时点闸" in out and "not-before" in out
    assert _sha(p) == before, "拒写不许改队列文件"
    assert _read(p)["items"] == []


def test_add_gates_time_hint_in_accept_too(store):
    """时点词写在 accept 里一样拦——q-275 的时点就只出现在验收口径里。"""
    p = store([])
    assert queue.cmd_add(_add_ns(title="首条快照核对",
                                 accept=["22:30 落盘后检查 backfill=0"])) == 2
    assert _read(p)["items"] == []


def test_add_allows_time_hint_with_not_before(store):
    p = store([])
    rc = queue.cmd_add(_add_ns(title="核对 17:30 链", accept=["x"],
                               not_before="2026-12-07 17:35"))
    items = _read(p)["items"]
    assert rc == 0 and len(items) == 1
    assert items[0]["not_before"] == "2026-12-07T17:35:00", "入口必须归一化成下游能字符串比较的格式"
    assert items[0]["note"] == ""


def test_add_plain_task_not_affected(store):
    p = store([])
    rc = queue.cmd_add(_add_ns(title="补单测：queue 时点闸", accept=["pytest 绿"]))
    items = _read(p)["items"]
    assert rc == 0 and len(items) == 1 and "not_before" not in items[0]


def test_add_allow_early_is_recorded(store, capsys):
    """确属误判（时点词只是描述）时可以知情放行，但必须在条目上留痕。"""
    p = store([])
    rc = queue.cmd_add(_add_ns(title="盘后对账口径文档", allow_early=True))
    items = _read(p)["items"]
    assert rc == 0 and len(items) == 1
    assert "allow_early" in items[0]["note"] and "盘后" in items[0]["note"]
    assert "WARN" in capsys.readouterr().out


# ── 7. claim 前的黑板撞车闸（q-406）────────────────────────────────────────

class _StubBoard:
    """黑板替身：只回放注入的冲突，不碰真实 .agents_board.json。"""

    def __init__(self, hits=None):
        self.hits = list(hits or [])
        self.calls = []

    def conflicts(self, files):
        self.calls.append(list(files))
        return list(self.hits)

    def join(self, *_a, **_k):
        pass

    def leave(self, *_a, **_k):
        pass

    def active(self):
        return []


def _claim_ns(iid: str, files: str = "a.py", by: str = "q-001", **kw):
    ns = queue.argparse.Namespace(id=iid, by=by, files=files, force=False)
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def test_claim_blocks_on_board_overlap(store, monkeypatch, capsys):
    p = store([_item("q-406", files=["a.py"])])
    stub = _StubBoard([{"task": "q-777", "files": ["a.py"], "reason": "文件重叠"}])
    monkeypatch.setattr(queue, "board", lambda: stub)
    rc = queue.cmd_claim(_claim_ns("q-406", files="a.py"))
    out = capsys.readouterr().out
    assert rc == 6
    assert "NOT_CLAIMABLE:board_clash" in out and "BUSY_BOARD" in out and "q-777" in out
    item = _read(p)["items"][0]
    assert item["status"] == "pending" and not item.get("claimed_by")


def test_claim_proceeds_when_board_clear(store, monkeypatch, capsys):
    p = store([_item("q-406", files=["a.py"])])
    stub = _StubBoard()
    monkeypatch.setattr(queue, "board", lambda: stub)
    assert queue.cmd_claim(_claim_ns("q-406", files="a.py")) == 0
    assert stub.calls == [["a.py"]]           # 查了一次黑板
    assert _read(p)["items"][0]["status"] == "in_progress"


def test_claim_without_declared_files_skips_board(store, monkeypatch, capsys):
    """未声明 files 时无从比较：保持旧行为（不查黑板、按独占处理）。"""
    p = store([_item("q-406", files=[])])
    stub = _StubBoard([{"task": "q-777", "files": ["a.py"], "reason": "文件重叠"}])
    monkeypatch.setattr(queue, "board", lambda: stub)
    assert queue.cmd_claim(_claim_ns("q-406", files="")) == 0
    assert stub.calls == []
    assert _read(p)["items"][0]["status"] == "in_progress"


def test_claim_no_check_board_keeps_old_behavior(store, monkeypatch, capsys):
    p = store([_item("q-406", files=["a.py"])])
    stub = _StubBoard([{"task": "q-777", "files": ["a.py"], "reason": "文件重叠"}])
    monkeypatch.setattr(queue, "board", lambda: stub)
    assert queue.cmd_claim(_claim_ns("q-406", files="a.py", no_check_board=True)) == 0
    assert stub.calls == []
    assert _read(p)["items"][0]["status"] == "in_progress"


def test_board_conflicts_ignores_own_task_and_swallows_errors(monkeypatch):
    stub = _StubBoard([{"task": "q-406", "files": ["a.py"], "reason": "文件重叠"},
                       {"task": "q-777", "files": ["a.py"], "reason": "文件重叠"}])
    monkeypatch.setattr(queue, "board", lambda: stub)
    assert [h["task"] for h in queue.board_conflicts(["a.py"], "q-406")] == ["q-777"]

    def boom():
        raise RuntimeError("board 坏了")
    monkeypatch.setattr(queue, "board", boom)
    assert queue.board_conflicts(["a.py"], "q-406") == []


# ── 7b. q-665：files 审计/硬闸 + 同文件双写留痕 ─────────────────────────────

class _QuietJournal:
    """evt_log 会把 EVT 行写进主 journal；单测里换成不落盘的替身。"""

    def log(self, *_a, **_k):
        pass

    def append_plaintext(self, *_a, **_k):
        pass


def _quiet_journal(monkeypatch):
    monkeypatch.setattr(queue, "_JOURNAL", _QuietJournal())


def test_claim_records_files_at_claim_audit(store, monkeypatch):
    """默认 audit：没带 --files 也放行，但 files_at_claim 必须留下痕迹。"""
    _quiet_journal(monkeypatch)
    p = store([_item("q-665a", files=["x.txt"])])
    monkeypatch.delenv("AQS_CLAIM_FILES_MODE", raising=False)
    monkeypatch.setattr(queue, "board", lambda: _StubBoard())

    assert queue.cmd_claim(_claim_ns("q-665a", files="")) == 0
    item = _read(p)["items"][0]
    audit = item["files_at_claim"]
    assert audit["declared"] == ["x.txt"] and audit["source"] == "task"
    assert audit["cli_raw"] == "" and audit["by"] == "q-001" and audit["at"]


def test_claim_require_mode_refuses_missing_files(store, monkeypatch, capsys):
    """AQS_CLAIM_FILES_MODE=require：没带 --files 直接 rc=2 MISSING_FILES，不动队列。"""
    _quiet_journal(monkeypatch)
    p = store([_item("q-665b", files=["x.txt"])])
    monkeypatch.setenv("AQS_CLAIM_FILES_MODE", "require")
    stub = _StubBoard()
    monkeypatch.setattr(queue, "board", lambda: stub)

    rc = queue.cmd_claim(_claim_ns("q-665b", files=""))
    out = capsys.readouterr().out
    assert rc == queue.RC_MISSING_FILES == 2
    assert "MISSING_FILES" in out
    assert stub.calls == []                       # 没声明就别查黑板
    item = _read(p)["items"][0]
    assert item["status"] == "pending" and "files_at_claim" not in item


def test_claim_collision_writes_edit_collision(store, monkeypatch, capsys):
    """黑板撞车：拒认领之外还要在 journal 记 EVT=edit_collision files/by/loser。"""
    _quiet_journal(monkeypatch)
    p = store([_item("q-665c", files=["a.py"])])
    monkeypatch.delenv("AQS_CLAIM_FILES_MODE", raising=False)
    stub = _StubBoard([{"task": "q-777", "files": ["a.py"], "reason": "文件重叠"}])
    monkeypatch.setattr(queue, "board", lambda: stub)

    rc = queue.cmd_claim(_claim_ns("q-665c", files="a.py", by="q-666"))
    capsys.readouterr()
    assert rc == 6
    events = [c for c in store.calls if c[0] == "edit_collision"]
    assert len(events) == 1
    detail = events[0][1]
    assert "files=a.py" in detail and "by=q-666" in detail and "loser=q-665c" in detail
    assert "winner=q-777" in detail
    assert _read(p)["items"][0]["status"] == "pending"


def test_claim_queue_file_conflict_writes_edit_collision(store, monkeypatch, capsys):
    """队列内在跑任务已占同一文件：rc=6 file_conflict，同样记 edit_collision。"""
    _quiet_journal(monkeypatch)
    store([_item("q-665d", files=["a.py"], status="in_progress"),
           _item("q-665e", files=["a.py"])])
    monkeypatch.delenv("AQS_CLAIM_FILES_MODE", raising=False)
    monkeypatch.setattr(queue, "board", lambda: _StubBoard())

    rc = queue.cmd_claim(_claim_ns("q-665e", files="a.py", by="q-002"))
    capsys.readouterr()
    assert rc == 6
    events = [c for c in store.calls if c[0] == "edit_collision"]
    assert events and "winner=q-665d" in events[0][1] and "loser=q-665e" in events[0][1]


def test_claim_clear_board_writes_no_edit_collision(store, monkeypatch):
    """放行态：黑板无冲突，不应出现 edit_collision 噪音。"""
    _quiet_journal(monkeypatch)
    p = store([_item("q-665f", files=["a.py"])])
    monkeypatch.delenv("AQS_CLAIM_FILES_MODE", raising=False)
    monkeypatch.setattr(queue, "board", lambda: _StubBoard())

    assert queue.cmd_claim(_claim_ns("q-665f", files="a.py")) == 0
    assert not [c for c in store.calls if c[0] == "edit_collision"]
    item = _read(p)["items"][0]
    assert item["files_at_claim"]["source"] == "cli"
    assert item["files_at_claim"]["declared"] == ["a.py"]


# ── 8. drop 改软删除（q-461）：条目留下，closed_at 留给 refill 冷却 ──────────

def _drop_ns(iid: str, reason: str = "重复补货", by: str = "q-461"):
    return queue.argparse.Namespace(id=iid, reason=reason, by=by)


def _quiet_collab(monkeypatch):
    """drop 现在会摘黑板 + 踢派工器；单测里换成空实现，不碰真实状态文件。"""
    monkeypatch.setattr(queue, "board_leave", lambda *a, **k: None)
    monkeypatch.setattr(queue, "wake_dispatcher", lambda *a, **k: None)


def test_drop_keeps_item_with_closed_metadata(store, monkeypatch):
    """硬删除会把 closed_at 一起删掉，refill 于是看不见「刚剔过」——这是复燃的根。"""
    p = store([_item("q-448")])
    _quiet_collab(monkeypatch)
    assert queue.cmd_drop(_drop_ns("q-448")) == 0
    items = _read(p)["items"]
    assert [i["id"] for i in items] == ["q-448"]      # 条目仍在 items 里
    it = items[0]
    assert it["status"] == "dropped"
    assert it["closed_at"] == "2026-12-07T00:30:00"   # 假时钟：冷却从这一刻起算
    assert it["closed_reason"] == "重复补货"
    assert it["dropped_by"] == "q-461"
    assert store.calls and store.calls[-1][0] == "drop"


def test_dropped_item_is_not_pickable(store, monkeypatch):
    store([_item("q-448"), _item("q-449", priority=3)])
    _quiet_collab(monkeypatch)
    assert queue.cmd_drop(_drop_ns("q-448")) == 0
    assert queue.pick(queue.load())["id"] == "q-449"


def test_drop_on_running_item_releases_slot(store, monkeypatch):
    p = store([_item("q-448", status="in_progress", files=["a.py"])])
    _quiet_collab(monkeypatch)
    assert queue.cmd_drop(_drop_ns("q-448")) == 0
    it = _read(p)["items"][0]
    assert it["status"] == "dropped"
    assert it["claimed_by"] is None and it["claimed_at"] is None and it["holder_pid"] is None
    assert queue.running_files(queue.load()) == set()


def test_drop_twice_is_refused_without_rewriting(store, monkeypatch):
    p = store([_item("q-448")])
    _quiet_collab(monkeypatch)
    assert queue.cmd_drop(_drop_ns("q-448")) == 0
    before = _sha(p)
    assert queue.cmd_drop(_drop_ns("q-448", reason="再来一次")) == 5
    assert _sha(p) == before


def test_drop_missing_id(store):
    store([_item("q-448")])
    assert queue.cmd_drop(_drop_ns("q-999")) == 4


def test_stats_and_list_show_dropped_record(store, monkeypatch, capsys):
    store([_item("q-448")])
    _quiet_collab(monkeypatch)
    assert queue.cmd_drop(_drop_ns("q-448", reason="同一批 tmp 探针四连")) == 0
    capsys.readouterr()
    assert queue.cmd_stats(queue.argparse.Namespace()) == 0
    out = capsys.readouterr().out
    assert "剔除：1" in out
    assert queue.cmd_list(queue.argparse.Namespace(all=False)) == 0
    out = capsys.readouterr().out
    assert "⌫ q-448" in out and "四连" in out


# ── 9. 抢单防护（q-469）：派给我的号被别人先 claim 走 → rc=8 ─────────────────

def _slots(tmp_path, rows, monkeypatch):
    """把槽位表指到临时文件（AQS_SLOTS_PATH 注入），绝不碰生产那份。"""
    p = tmp_path / "dispatcher_slots.json"
    p.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv(queue.SLOTS_ENV, str(p))
    monkeypatch.delenv("ASTOCK_HOLDER_PID", raising=False)
    monkeypatch.delenv("ASTOCK_TASK", raising=False)
    return p


def _alive(monkeypatch, alive_pids):
    """固定 pid 存活口径，测试不依赖本机真实进程。"""
    monkeypatch.setattr(queue, "pid_alive", lambda pid: pid in set(alive_pids))


def _claim_ready(monkeypatch):
    monkeypatch.setattr(queue, "board", lambda: _StubBoard())


def test_claim_refuses_task_reserved_by_other_lane(store, monkeypatch, capsys, tmp_path):
    """存活 pid 已把 q-406 登记成派定额度：别路认领必须 rc=5（TAKEN_BY），且不落任何租约字段。"""
    p = store([_item("q-406", files=["a.py"])])
    _slots(tmp_path, [{"task": "q-406", "pid": 4242, "source": "handle"}], monkeypatch)
    _alive(monkeypatch, {4242})
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-406", by="q-999")) == 5
    out = capsys.readouterr().out
    assert "TAKEN_BY:pid:4242" in out
    assert "RESERVED_BY task=q-406 pid=4242" in out
    it = _read(p)["items"][0]
    assert it["status"] == "pending"
    assert not it.get("claimed_by") and not it.get("claimed_at") and not it.get("holder_pid")


def test_claim_allows_when_reserver_pid_dead(store, monkeypatch, tmp_path):
    """占位 pid 已死 = 没人干活：与 dispatcher 同口径放行，别把活卡在死人手里。"""
    p = store([_item("q-406", files=["a.py"])])
    _slots(tmp_path, [{"task": "q-406", "pid": 4242, "source": "handle"}], monkeypatch)
    _alive(monkeypatch, set())
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-406", by="q-999")) == 0
    it = _read(p)["items"][0]
    assert it["status"] == "in_progress" and it["claimed_by"] == "q-999"


def test_claim_allows_when_claimer_is_the_reserved_pid(store, monkeypatch, tmp_path):
    """派给自己的那条（本路 = 槽位 pid）：正常路径必须放行，否则自己都领不了自己的活。"""
    p = store([_item("q-406", files=["a.py"])])
    _slots(tmp_path, [{"task": "q-999", "pid": 4242, "source": "handle"},
                      {"task": "q-406", "pid": 4242, "source": "handle"}], monkeypatch)
    _alive(monkeypatch, {4242})
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-406", by="tick:q-999")) == 0
    assert _read(p)["items"][0]["status"] == "in_progress"


def test_claim_allows_when_slots_missing(store, monkeypatch, tmp_path):
    """槽位表缺失 / 没有这个任务号：派工器没落账，保持旧行为照常认领。"""
    p = store([_item("q-406", files=["a.py"])])
    monkeypatch.setattr(queue, "SLOTS", tmp_path / "nope.json")
    monkeypatch.delenv(queue.SLOTS_ENV, raising=False)
    monkeypatch.delenv("ASTOCK_HOLDER_PID", raising=False)
    monkeypatch.delenv("ASTOCK_TASK", raising=False)
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-406", by="q-999")) == 0
    assert _read(p)["items"][0]["status"] == "in_progress"


def test_claim_force_overrides_reservation_with_warn(store, monkeypatch, capsys, tmp_path):
    """--force 能越过，但必须留一条 warn，而且租约得记自己的 pid（不是被抢那路的）。"""
    p = store([_item("q-406", files=["a.py"])])
    _slots(tmp_path, [{"task": "q-999", "pid": 5555, "source": "handle"},
                      {"task": "q-406", "pid": 4242, "source": "handle"}], monkeypatch)
    _alive(monkeypatch, {4242, 5555})
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-406", by="q-999", force=True)) == 0
    out = capsys.readouterr().out
    assert "WARN 越过 RESERVED_BY q-406 pid=4242" in out
    it = _read(p)["items"][0]
    assert it["status"] == "in_progress"
    assert it["holder_pid"] == 5555          # 记自己那条槽位，别把受害那路的 pid 当自己
    assert [c[0] for c in store.calls] == ["claim", "warn"]
    assert "越过 RESERVED_BY" in store.calls[-1][1]


def test_claim_does_not_treat_other_lanes_lease_as_own(store, monkeypatch, capsys, tmp_path):
    """别人已经认领且在跑：别路不能靠「目标号的槽位 pid」冒充同一条租约拿到 ALREADY 0。

    实跑留证时抓到的洞：q-A 那一路刚 claim 完，q-B 拿自己的身份去 claim q-A，
    resolve_holder_pid 退到 q-A 的槽位 pid，与记录里的 holder_pid 相等 →
    被当成同一条租约，rc=0「ALREADY」，抢单方白捡一条在跑的任务。
    """
    p = store([_item("q-406", status="in_progress", files=["a.py"])])
    _slots(tmp_path, [{"task": "q-406", "pid": 4242, "source": "handle"},
                      {"task": "q-999", "pid": 5555, "source": "handle"}], monkeypatch)
    _alive(monkeypatch, {4242, 5555})
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-406", by="q-999")) == 5
    out = capsys.readouterr().out
    assert "TAKEN_BY:pid:4242" in out
    assert "RESERVED_BY task=q-406 pid=4242" in out and "ALREADY" not in out
    assert _read(p)["items"][0]["claimed_by"] == "q-001"   # 原租约字段一个都没被改写


# ── 10. 被拒留痕（q-475）：并发满 / 文件冲突 / 黑板撞车都要写一行 claim_refused ──

def _refused(calls):
    """只挑 store.calls 里的 claim_refused 行（action/detail/target/by）。"""
    return [c for c in calls if c[0] == "claim_refused"]


def test_claim_capacity_refusal_leaves_claim_refused_row(store, monkeypatch, capsys, tmp_path):
    """8/8 满槽被拒：rc 仍是 7，但 journal 必须留下「哪条、为什么、谁」。

    这是本路自己踩过的坑（q-475 12:37）：claim 撞 8/8 只打了一行 stdout 就退出，
    journal 里一个字都没有，事后只能靠 reap 猜「这一路到底干了什么」。
    """
    p = store([*[_item(f"q-9{i}", status="in_progress", files=[f"f{i}.py"]) for i in range(8)],
               _item("q-475", files=["a.py"])])
    monkeypatch.setattr(queue, "max_parallel", lambda: 8)
    _slots(tmp_path, [], monkeypatch)
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-475", files="a.py", by="tick:q-475")) == 7
    out = capsys.readouterr().out
    assert "REFUSE: 并发已满 8/8" in out
    rows = _refused(store.calls)
    assert len(rows) == 1
    assert rows[0][2] == "q-475"                       # task 进 target 字段
    assert "并发已满 8/8" in rows[0][1]                 # 原因
    assert "caller=tick:q-475" in rows[0][1]           # caller 进 detail
    assert rows[0][3] == "tick:q-475"                   # by 原样传给 jlog
    assert _read(p)["items"][-1]["status"] == "pending"  # 被拒不改任务状态


def test_claim_file_conflict_leaves_claim_refused_row(store, monkeypatch, capsys, tmp_path):
    p = store([_item("q-160", status="in_progress", files=["a.py"]),
               _item("q-475", files=["a.py"])])
    _slots(tmp_path, [], monkeypatch)
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-475", files="a.py", by="tick:q-475")) == 6
    out = capsys.readouterr().out
    assert "NOT_CLAIMABLE:file_conflict" in out and "BUSY q-160" in out
    rows = _refused(store.calls)
    assert len(rows) == 1 and "BUSY q-160" in rows[0][1]


def test_claim_board_clash_leaves_claim_refused_row(store, monkeypatch, capsys):
    store([_item("q-475", files=["a.py"])])
    stub = _StubBoard([{"task": "q-777", "files": ["a.py"], "reason": "文件重叠"}])
    monkeypatch.setattr(queue, "board", lambda: stub)
    assert queue.cmd_claim(_claim_ns("q-475", files="a.py", by="tick:q-475")) == 6
    out = capsys.readouterr().out
    assert "NOT_CLAIMABLE:board_clash" in out and "BUSY_BOARD q-475" in out
    rows = _refused(store.calls)
    assert len(rows) == 1 and "board_clash q-777" in rows[0][1]


def test_claim_success_never_writes_claim_refused(store, monkeypatch, tmp_path):
    """留痕只挂在拒绝路径上：正常认领仍只有一条 claim，别把成功也算成白干。"""
    store([_item("q-475", files=["a.py"])])
    _slots(tmp_path, [], monkeypatch)
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-475", by="tick:q-475")) == 0
    assert [c[0] for c in store.calls] == ["claim"]
    assert _refused(store.calls) == []


# ── 11. 判死口径统一（q-504）：holder_pid=0 的在跑租约不许被当死租约重置 ─────────
#
# 真症状（2026-12-07 12:43）：q-477 正在做，巡检/reconcile 看到一个 pid=null 的占位槽，
# 把「无宿主」当成「已死」，queue.release_dead_lease 里「claimed_by 自报本任务」那一条
# 直接放行：条目被清成 pending、槽位被抢，认领者收工只能对 pending 写 done，留痕断链。
# 口径：只有「时间硬线（120 分钟）」和「有 pid 且探死」是死亡证据；holder_pid=0 永远
# 不是——它只说明认领时探不到宿主。

def _lease_item(iid: str, *, minutes_ago: float, holder_pid=None, claimed_by=None) -> dict:
    item = _item(iid, status="in_progress")
    item["claimed_by"] = claimed_by or f"tick:{iid}"
    item["claimed_at"] = (_FakeDatetime.now() - timedelta(minutes=minutes_ago)) \
        .isoformat(timespec="seconds")
    item["holder_pid"] = holder_pid
    return item


def _reclaim_rows(store) -> list[tuple]:
    return [c for c in store.calls if c[0] == "reclaim"]


def test_holder_pid_zero_inside_lease_is_never_reset(store):
    """验收①：in_progress、claimed_by=tick:X、holder_pid=0、20 分钟内 → 两条路都不动。"""
    p = store([_lease_item("q-477", minutes_ago=20, holder_pid=0,
                           claimed_by="tick:q-477")])
    data = queue.load()

    assert queue.release_dead_lease(data, "q-477") is False      # 事件线：不还锁
    assert queue.reclaim_stale(data) == []                       # 时间线：不回收
    after = {i["id"]: i for i in _read(p)["items"]}["q-477"]
    assert after["status"] == "in_progress"
    assert after["claimed_by"] == "tick:q-477"
    assert after["claimed_at"] == (_FakeDatetime.now() - timedelta(minutes=20)) \
        .isoformat(timespec="seconds")                            # 计时起点没被重置
    assert not after.get("stale")                                 # 没被回收过
    assert _reclaim_rows(store) == []                            # 没有回收就不该有留痕


def test_holder_pid_zero_survives_reclaim_apply_cli(store, capsys):
    """验收① CLI 侧：reclaim --apply 的 rc 不变、条目仍在跑。"""
    p = store([_lease_item("q-477", minutes_ago=20, holder_pid=0)])
    assert queue.cmd_reclaim(
        queue.argparse.Namespace(apply=True, dry_run=False, by="tick:q-504")) == 0
    assert _read(p)["items"][0]["status"] == "in_progress"
    assert "RECLAIM none" in capsys.readouterr().out


def test_holder_pid_zero_reclaimed_only_at_hard_line(store):
    """验收②③：无宿主只等 120 分钟硬线；到线才回收，并记 actor+原因。"""
    item = lambda: _lease_item("q-477", minutes_ago=121, holder_pid=0,
                               claimed_by="tick:q-477")
    p = store([item()])
    data = queue.load()
    assert queue.lease_death(data["items"][0]) == "hard_line"
    assert queue.reclaim_stale(data, by="tick:q-504") == ["q-477"]
    queue.save(data)
    after = {i["id"]: i for i in _read(p)["items"]}["q-477"]
    assert after["status"] == "pending" and after["claimed_by"] is None
    assert after["stale_log"][-1]["reason"] == "reclaim"
    rows = [c for c in _reclaim_rows(store) if c[2] == "q-477"]
    assert len(rows) == 1
    assert rows[0][3] == "tick:q-504"                            # who
    assert "原 claimed_by=tick:q-477" in rows[0][1]              # 清的是谁
    assert "超过 120 分钟硬线" in rows[0][1]                      # 凭什么

    # 事件线也认时间硬线（活着也放，防僵尸永久占位），但 stale_log 要写 death 证据
    p = store([item()])
    data = queue.load()
    assert queue.release_dead_lease(data, "q-477", by="tick:q-504") is True
    queue.save(data)
    after = {i["id"]: i for i in _read(p)["items"]}["q-477"]
    assert after["status"] == "pending"
    assert after["stale_log"][-1]["death"] == "hard_line"
    assert any("hard_line" in c[1] and c[2] == "q-477" and c[3] == "tick:q-504"
               for c in _reclaim_rows(store))


def test_live_pid_keeps_lease_on_both_paths(store):
    """验收③：pid 活着 → 时间线与事件线都不动（事件线也不许拿别人的活充容量）。"""
    store([_lease_item("q-477", minutes_ago=20, holder_pid=5151)])
    data = queue.load()
    assert queue.lease_death(data["items"][0], alive=lambda pid: True) is None
    assert queue.release_dead_lease(data, "q-477", alive=lambda pid: True) is False
    assert queue.reclaim_stale(data, alive=lambda pid: True) == []


def test_dead_pid_is_released_with_reason_and_actor(store):
    """验收②④：有 pid 且探死 → 两张路都认；事件线还锁必须写清 death 证据与 actor。"""
    p = store([_lease_item("q-477", minutes_ago=20, holder_pid=4242)])
    data = queue.load()
    assert queue.lease_death(data["items"][0], alive=lambda pid: False) == "pid_dead"
    assert queue.release_dead_lease(data, "q-477", alive=lambda pid: False,
                                    by="tick:q-504") is True
    queue.save(data)
    after = {i["id"]: i for i in _read(p)["items"]}["q-477"]
    assert after["status"] == "pending"
    assert after["stale_log"][-1]["death"] == "pid_dead"
    rows = _reclaim_rows(store)
    assert len(rows) == 1 and rows[0][3] == "tick:q-504"
    assert "pid_dead" in rows[0][1] and "holder_pid=4242" in rows[0][1]


def test_reap_slot_pid_equal_holder_still_releases(store):
    """reap 已二次确认同一 pid 死了（expect_pid == holder_pid）：证据成立，仍然还锁。"""
    store([_lease_item("q-477", minutes_ago=20, holder_pid=4242)])
    data = queue.load()
    assert queue.release_dead_lease(data, "q-477", expect_pid=4242,
                                    alive=lambda pid: True) is True
    assert data["items"][0]["status"] == "pending"


def test_pending_item_is_never_touched_by_release(store):
    """挂在 pending 上的条目本来就没有租约：事件线不许碰（上面 12:43 抢单的另一种形态）。"""
    store([_item("q-477", status="pending")])
    data = queue.load()
    assert queue.release_dead_lease(data, "q-477", expect_pid=0) is False
    assert data["items"][0]["status"] == "pending"


# ── 12. 裸任务号不许自我认领（q-555）────────────────────────────────────────
#
# 真症状（2026-12-07 14:2x）：任务记着 claimed_by=tick:q-A，有人用 `--by q-A`
# （不带 tick: 前缀）来认领，_same_lease 的 pid 兜底会拿「目标号自己的槽位 pid」
# （正是真持有者的 pid）去比 holder_pid，判成同一条租约 → ALREADY rc=0，白捡。
# 口径：裸任务号 ≠ 合法持有身份；只有与 claimed_by **逐字相同**（tick:q-A），或
# 别路自己的 pid 命中 holder_pid，才算同租约。三种情形都要守住。

def _leased(iid: str, *, holder_pid: int = 4242, claimed_by: str | None = None) -> dict:
    item = _item(iid, status="in_progress")
    item["claimed_by"] = claimed_by or f"tick:{iid}"
    item["holder_pid"] = holder_pid
    return item


def test_claim_bare_task_number_is_not_self_lease(store, monkeypatch, capsys, tmp_path):
    """验收：--by q-406（裸号）认领 claimed_by=tick:q-406 → rc=5 TAKEN_BY + 落拒绝行。"""
    p = store([_leased("q-406")])
    _slots(tmp_path, [{"task": "q-406", "pid": 4242, "source": "handle"}], monkeypatch)
    _alive(monkeypatch, {4242})
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-406", by="q-406")) == 5
    out = capsys.readouterr().out
    assert "TAKEN_BY" in out and "ALREADY" not in out
    rows = _refused(store.calls)
    assert len(rows) == 1 and "already_in_progress" in rows[0][1]
    assert _read(p)["items"][0]["claimed_by"] == "tick:q-406"   # 原租约没被改写


def test_claim_tick_prefixed_same_lane_stays_idempotent(store, monkeypatch, capsys, tmp_path):
    """验收：--by tick:q-406 与 claimed_by=tick:q-406 逐字相同 → ALREADY rc=0，租约不重写。"""
    p = store([_leased("q-406")])
    _slots(tmp_path, [{"task": "q-406", "pid": 4242, "source": "handle"}], monkeypatch)
    _alive(monkeypatch, {4242})
    _claim_ready(monkeypatch)
    before = _read(p)["items"][0]
    assert queue.cmd_claim(_claim_ns("q-406", by="tick:q-406")) == 0
    out = capsys.readouterr().out
    assert "ALREADY q-406" in out and "未重写" in out
    after = _read(p)["items"][0]
    assert after["claimed_by"] == before["claimed_by"]
    assert after["claimed_at"] == before["claimed_at"]           # 计时起点没被重置
    assert after["holder_pid"] == before["holder_pid"] == 4242


def test_claim_other_number_is_taken(store, monkeypatch, capsys, tmp_path):
    """验收：--by q-999（别的号）认领 q-406 → rc=5 TAKEN_BY，不落租约字段。"""
    p = store([_leased("q-406")])
    _slots(tmp_path, [{"task": "q-406", "pid": 4242, "source": "handle"},
                      {"task": "q-999", "pid": 5555, "source": "handle"}], monkeypatch)
    _alive(monkeypatch, {4242, 5555})
    _claim_ready(monkeypatch)
    assert queue.cmd_claim(_claim_ns("q-406", by="q-999")) == 5
    out = capsys.readouterr().out
    assert "TAKEN_BY" in out and "ALREADY" not in out
    assert _read(p)["items"][0]["claimed_by"] == "tick:q-406"


# ── q-871：`stats --json` 机器可读口径 ────────────────────────────────────────

def test_stats_json_fields_complete(store, capsys):
    """JSON 必须给出 done/failed/pending/in_progress/claimable 与在跑名单。

    `claimable` 走 `pick` 同一套过滤，不是 pending 总数的别名——q-b 能发，
    和它共享文件的在跑条目 q-c 占着 b.txt，所以只有 1 条可干。
    """
    store([
        _item("q-a", status="done"),
        _item("q-b", files=["a.txt"]),
        _item("q-c", files=["b.txt"], status="in_progress"),
    ])
    assert queue.cmd_stats(queue.argparse.Namespace(json=True)) == 0
    out = json.loads(capsys.readouterr().out)

    for key in ("done", "failed", "pending", "in_progress", "claimable"):
        assert key in out, key
    assert out["done"] == 1
    assert out["failed"] == 0
    assert out["pending"] == 1
    assert out["in_progress"] == 1
    assert out["claimable"] == 1
    assert out["claimable_ids"] == ["q-b"]

    running = out["in_progress_tasks"]
    assert [r["id"] for r in running] == ["q-c"]
    assert running[0]["owner"] == "q-001"
    assert running[0]["since"]                      # 认领时间是真实时钟，只要求非空
    # 全量口径照旧带上 dropped 等文本分支不显示的字段，供对账使用
    assert out["counts"]["in_progress"] == 1


def test_stats_text_output_unchanged_without_json(store, capsys):
    """不加 --json 时三行文本必须一字不差——这是防回归的锚。

    期望串在这里独立拼出（不复用被测代码），口径变了这条就红。
    """
    items = [
        _item("q-a", status="done"),
        _item("q-b", files=["a.txt"]),
        _item("q-c", files=["b.txt"], status="in_progress"),
    ]
    store(items)
    assert queue.cmd_stats(queue.argparse.Namespace(json=False)) == 0
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == "队列：{'done': 1, 'pending': 1, 'in_progress': 1}"
    assert lines[1] == (f"在跑：q-c 标题q-c（q-001 @ {items[2]['claimed_at']}）")
    assert lines[2] == "已完成：1｜待办：1｜失败：0"
    assert len(lines) == 3
    assert "{" not in lines[1] and "claimable" not in "\n".join(lines)

