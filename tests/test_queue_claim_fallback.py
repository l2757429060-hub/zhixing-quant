"""q-705 [准备件] queue claim 冲突回归：TAKEN_BY 必须走显式 --fallback 并留痕。

背景（2026-12-07 实测）：三路同起时 q-175 被 q-176 抢走、q-176 又被 q-169 抢走，
本路 next=EMPTY 白烧一次日预算。根因是 tick 不先认领自己那条，被 TAKEN_BY 之后
又偷偷 next 拿别家的活——没有显式回落，也没有留痕，事后查不出是谁干的。

本文件守三件事：
1. claim 他人已占任务 → rc=5 `TAKEN_BY:<holder>`，且**不改归属**（status /
   claimed_by / claimed_at 原样）；
2. 同一条命令显式带 `--fallback` → 打印 `FALLBACK_CLAIMED: <id>`，并落一条
   `EVT=fallback`（journal action=fallback，reason 里带 primary 与 rc）；被占那条
   仍不动，回落那条才置 in_progress；
3. 不带 `--fallback` → 只报 TAKEN_BY，**不自动 next**：回落候选保持 pending，
   journal 里没有 fallback 行。

全部走临时 queue.json + 临时槽位表 + 临时 ROOT；journal 用内存 stub 接住，
不碰生产 ops/queue.json、不写生产 data/logs/journal.jsonl、不读真实黑板。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ops import queue


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """临时队列库 + 临时槽位表 + journal 内存桩。"""
    repo = tmp_path / "repo"
    repo.mkdir()
    p = tmp_path / "queue.json"
    slots = tmp_path / "slots.json"
    slots.write_text("[]", encoding="utf-8")

    monkeypatch.setattr(queue, "STORE", p)
    monkeypatch.setattr(queue, "LOCK", tmp_path / ".queue.lock")
    monkeypatch.setattr(queue, "ROOT", repo)
    monkeypatch.setattr(queue, "SLOTS", slots)
    monkeypatch.setattr(queue, "DISPATCH_STATE", tmp_path / "no_state.json")
    # 环境注入可能来自 CI/别的 tick，测试里一律清掉，走临时路径。
    monkeypatch.delenv(queue.SLOTS_ENV, raising=False)
    monkeypatch.delenv("AQS_MAX_PARALLEL", raising=False)
    monkeypatch.delenv("AQS_CLAIM_FILES_MODE", raising=False)
    monkeypatch.setattr(queue, "board_join", lambda *a, **k: None)
    monkeypatch.setattr(queue, "_print_board_hint", lambda *a, **k: None)

    # jlog 是 queue 写 journal 的唯一入口：换成内存记录，evt_log 照常跑。
    calls: list[dict] = []

    def fake_jlog(action, detail, target="", by=""):
        calls.append({"action": action, "detail": detail,
                      "target": target, "by": by})

    monkeypatch.setattr(queue, "jlog", fake_jlog)

    # evt_log 还会向 journal 追加明文 EVT 行；这里也接住，别写进生产日志。
    plain: list[str] = []
    monkeypatch.setattr(queue, "journal",
                        lambda: SimpleNamespace(append_plaintext=plain.append))

    def write(items):
        p.write_text(json.dumps({"version": 1, "seq": len(items), "items": items,
                                 "meta": {}}, ensure_ascii=False), encoding="utf-8")
        return p

    write.calls = calls
    write.plain = plain
    write.path = p
    return write


def _item(iid, files, *, status="pending", prio=5, claimed_by=None,
          claimed_at=None, holder_pid=None):
    # in_progress 且 claimed_at 缺省 → 记「刚刚」；否则 cmd_claim 开头的
    # reclaim_stale 会按 120 分钟硬线把它当僵尸回收，TAKEN_BY 永远测不到
    # （首版实跑就是这样直接 CLAIMED 的）。
    if status == "in_progress" and claimed_at is None:
        claimed_at = queue.now()
    return {"id": iid, "title": f"标题{iid}", "priority": prio, "files": list(files),
            "accept": ["x"], "status": status, "created_at": "2026-12-07T00:00:00",
            "claimed_by": claimed_by, "claimed_at": claimed_at,
            "holder_pid": holder_pid, "note": ""}


# 他人已占：claimed_by 是另一路的合法身份（tick:q-900），不是本次的 tick:q-705。
TAKEN = dict(status="in_progress", claimed_by="tick:q-900")


def _ns(iid, *, by="tick:q-705", fallback=False, files=""):
    return queue.argparse.Namespace(id=iid, by=by, files=files, force=False,
                                    dry_run=False, stale_no_next=False,
                                    no_check_board=True, fallback=fallback)


def _by_id(p: Path) -> dict[str, dict]:
    return {i["id"]: i for i in json.loads(p.read_text(encoding="utf-8"))["items"]}


def _fallback_calls(calls: list[dict]) -> list[dict]:
    return [c for c in calls if c["action"] == "fallback"]


# --- 1. claim 他人已占任务 → TAKEN_BY，且不改归属 ---------------------------
def test_taken_by_leaves_ownership_untouched(env, capsys):
    p = env([_item("q-701", ["ops/alpha.py"], **TAKEN),
             _item("q-702", ["scripts/beta.py"], prio=6)])
    before = _by_id(p)
    rc = queue.cmd_claim(_ns("q-701"))
    out = capsys.readouterr().out

    assert rc == queue.RC_TAKEN == 5, out
    assert "TAKEN_BY:tick:q-900" in out

    items = _by_id(p)
    got = items["q-701"]
    assert got["status"] == "in_progress"
    assert got["claimed_by"] == "tick:q-900", "认领失败绝不能改写归属"
    assert got["claimed_at"] == before["q-701"]["claimed_at"], "认领失败绝不能重写 claimed_at"
    assert items["q-702"]["status"] == "pending", "不带 --fallback 不许顺手拿走 q-702"
    assert items["q-702"]["claimed_by"] is None

    assert _fallback_calls(env.calls) == []
    refused = [c for c in env.calls if c["action"] == "claim_refused"]
    assert len(refused) == 1 and refused[0]["target"] == "q-701"
    assert "EVT=claim_fail" in refused[0]["detail"] and "rc=5" in refused[0]["detail"]
    assert env.plain == [] or all("EVT=fallback" not in line for line in env.plain)


# --- 2. 显式 --fallback → FALLBACK_CLAIMED + journal fallback 痕 -------------
def test_explicit_fallback_claims_next_and_logs(env, capsys):
    p = env([_item("q-701", ["ops/alpha.py"], **TAKEN),
             _item("q-702", ["scripts/beta.py"], prio=6)])
    before = _by_id(p)
    rc = queue.cmd_claim(_ns("q-701", fallback=True))
    out = capsys.readouterr().out

    assert rc == queue.RC_OK == 0, out
    assert "FALLBACK_CLAIMED: q-702" in out

    items = _by_id(p)
    assert items["q-701"]["status"] == "in_progress"
    assert items["q-701"]["claimed_by"] == "tick:q-900", "回落不许动被占那条的归属"
    assert items["q-701"]["claimed_at"] == before["q-701"]["claimed_at"]

    got = items["q-702"]
    assert got["status"] == "in_progress"
    assert got["claimed_by"] == "tick:q-705"
    assert got["files_at_claim"]["declared"] == ["scripts/beta.py"]

    fb = _fallback_calls(env.calls)
    assert len(fb) == 1, f"fallback 必须且只留一条痕：{env.calls}"
    assert fb[0]["target"] == "q-702"
    assert fb[0]["by"] == "tick:q-705"
    assert fb[0]["detail"].startswith("EVT=fallback by=tick:q-705 id=q-702 rc=0")
    assert "primary=q-701" in fb[0]["detail"] and "rc=5" in fb[0]["detail"]

    # 明文 EVT 行同样进 journal（board / collab_health 按这条前缀反查）。
    assert any(line.startswith("EVT=fallback by=tick:q-705 id=q-702 rc=0")
               for line in env.plain), env.plain


# --- 3. 不带 --fallback → 不自动 next，也不留 fallback 痕 --------------------
def test_no_fallback_does_not_auto_next(env, capsys):
    p = env([_item("q-701", ["ops/alpha.py"], **TAKEN),
             _item("q-702", ["scripts/beta.py"], prio=6)])
    before = _by_id(p)
    rc = queue.cmd_claim(_ns("q-701"))
    out = capsys.readouterr().out

    assert rc == 5, out
    assert "FALLBACK_CLAIMED" not in out
    assert "TAKEN_BY:tick:q-900" in out

    items = _by_id(p)
    for iid in ("q-701", "q-702"):
        assert items[iid]["status"] == before[iid]["status"], "无 --fallback 时状态原样"
        assert items[iid]["claimed_by"] == before[iid]["claimed_by"]
        assert items[iid]["claimed_at"] == before[iid]["claimed_at"]
    assert _fallback_calls(env.calls) == []
    assert all("EVT=fallback" not in line for line in env.plain)
