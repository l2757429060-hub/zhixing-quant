"""ops/refill.py 的单测：不读写真队列、不联网、不跑测试。

覆盖：7 天冷却（做完的事不重复补货）、单次补货上限、连续编号、
服务端口探测、蒸馏停滞判定、无测试模块挑选、探测器抛异常不拖垮整次补货。
末尾两条是 `queue.cmd_refill` 的生产路径集成测试（第二遍不得二次灌同题
backlog、队列已有同题时 backlog 被收口），全部指向 tmp 文件，不碰真实
`ops/queue.json` / `ops/backlog.json`。
"""
from __future__ import annotations

import importlib.util
import json
import os
import socket
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_queue():
    spec = importlib.util.spec_from_file_location("ops_refill_under_test", ROOT / "ops" / "refill.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


q = _load_queue()


def _item(title, status="done", closed_at=None):
    return {"id": "q-001", "title": title, "status": status, "closed_at": closed_at}


def _bind(port=0):
    srv = socket.socket()
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    return srv, srv.getsockname()[1]


# --- 冷却期 ---------------------------------------------------------------

def test_closed_recently_true_within_window():
    data = {"items": [_item("A", closed_at=(datetime.now() - timedelta(days=1)).isoformat())]}
    assert q._closed_recently(data, "A") is True


def test_closed_recently_false_after_window():
    data = {"items": [_item("A", closed_at=(datetime.now() - timedelta(days=30)).isoformat())]}
    assert q._closed_recently(data, "A") is False


def test_closed_recently_ignores_open_items():
    data = {"items": [_item("A", status="pending", closed_at=None)]}
    assert q._closed_recently(data, "A") is False


def test_closed_recently_bad_timestamp_counts_as_recent():
    data = {"items": [_item("A", closed_at="not-a-time")]}
    assert q._closed_recently(data, "A") is True


# --- 补货上限与编号 ---------------------------------------------------------

def test_apply_candidates_respects_cooldown_and_cap():
    data = {
        "version": 1,
        "seq": 0,
        "items": [
            _item("已做过", closed_at=datetime.now().isoformat()),
            _item("在队列里", status="pending"),
        ],
        "meta": {},
    }
    cands = [
        {"title": "已做过", "priority": 1},
        {"title": "在队列里", "priority": 2},
        {"title": "新活A", "priority": 3},
        {"title": "新活B", "priority": 3},
        {"title": "新活C", "priority": 4},
    ]
    assert q.apply_candidates(data, cands, max_add=2) == 2
    titles = [i["title"] for i in data["items"]]
    assert "新活A" in titles and "新活B" in titles and "新活C" not in titles
    assert data["seq"] == 2


def test_apply_candidates_assigns_sequential_ids():
    data = {"version": 1, "seq": 40, "items": [], "meta": {}}
    q.apply_candidates(data, [{"title": "X", "priority": 3}, {"title": "Y", "priority": 3}])
    assert [i["id"] for i in data["items"]] == ["q-041", "q-042"]
    assert all(i["status"] == "pending" for i in data["items"])


def test_volatile_title_dedupes_by_stable_key():
    """标题里带"35 条""停滞 30h"这类波动数字时，必须按 refill_key 去重，否则每小时补一条。"""
    data = {
        "version": 1,
        "seq": 0,
        "items": [_item("蒸馏失败样本归因（33 条待分析）", closed_at=datetime.now().isoformat())],
        "meta": {},
    }
    data["items"][0]["refill_key"] = "distill-failures"
    cands = [{"title": "蒸馏失败样本归因（35 条待分析）", "priority": 2, "key": "distill-failures"}]
    assert q.apply_candidates(data, cands, max_add=3) == 0


def test_apply_candidates_stores_refill_key():
    data = {"version": 1, "seq": 0, "items": [], "meta": {}}
    q.apply_candidates(data, [{"title": "X（3 条）", "priority": 2, "key": "stable"}])
    assert data["items"][0]["refill_key"] == "stable"


# --- 服务探测 ---------------------------------------------------------------

def test_service_detector_silent_when_port_listening(tmp_path):
    srv, port = _bind()
    try:
        assert q._d_service_down(tmp_path, port=port) is None
    finally:
        srv.close()


def test_service_detector_fires_on_closed_port(tmp_path):
    srv, port = _bind()
    srv.close()  # 关掉后该端口不再有人监听
    cand = q._d_service_down(tmp_path, port=port)
    assert cand is not None
    assert "掉线" in cand["title"]
    assert cand["priority"] == 1


# --- 蒸馏停滞 ---------------------------------------------------------------

def _distill_fixture(tmp_path, done, target, ts):
    d = tmp_path / "data/reports/qwen_tuning/distill_batch"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"done": done, "target": target}), encoding="utf-8")
    log = tmp_path / "data/logs"
    log.mkdir(parents=True)
    (log / "distill_window_runs.jsonl").write_text(json.dumps({"ts": ts}) + "\n", encoding="utf-8")


def test_distill_pace_silent_when_recent(tmp_path):
    _distill_fixture(tmp_path, 100, 2000, datetime.now().isoformat(timespec="seconds"))
    assert q._d_distill_pace(tmp_path) is None


def test_distill_pace_fires_when_stale(tmp_path):
    ts = (datetime.now() - timedelta(hours=30)).isoformat(timespec="seconds")
    _distill_fixture(tmp_path, 100, 2000, ts)
    cand = q._d_distill_pace(tmp_path)
    assert cand is not None
    assert "100/2000" in cand["title"]


def test_distill_pace_silent_when_target_reached(tmp_path):
    _distill_fixture(tmp_path, 2000, 2000, (datetime.now() - timedelta(hours=48)).isoformat(timespec="seconds"))
    assert q._d_distill_pace(tmp_path) is None


def test_distill_pace_fires_without_manifest(tmp_path):
    cand = q._d_distill_pace(tmp_path)
    assert cand is not None and "manifest.json" in cand["title"]


def test_distill_pace_silent_when_session_in_flight(tmp_path):
    """台账最后一行的 ts 很旧，但样本文件刚被写过 -> 窗口在跑，不许再补一条。"""
    ts = (datetime.now() - timedelta(hours=30)).isoformat(timespec="seconds")
    _distill_fixture(tmp_path, 100, 2000, ts)
    samples = tmp_path / "data/reports/qwen_tuning/distill_batch/samples.jsonl"
    samples.write_text("{}\n", encoding="utf-8")  # mtime = 现在
    assert q._d_distill_pace(tmp_path) is None


def test_distill_pace_done_counts_hashes_not_stale_manifest(tmp_path):
    """manifest 停在 100，hashes.jsonl 已有 130 条唯一 hash -> 标题按 130 报。"""
    ts = (datetime.now() - timedelta(hours=30)).isoformat(timespec="seconds")
    _distill_fixture(tmp_path, 100, 2000, ts)
    hashes = tmp_path / "data/reports/qwen_tuning/distill_batch/hashes.jsonl"
    hashes.write_text(
        "".join(json.dumps({"hash": f"h{i}"}) + "\n" for i in range(130)),
        encoding="utf-8",
    )
    # 台账仍是 30h 前；把文件 mtime 打回 30h 前，模拟「收尾后再无活动」
    stamp = (datetime.now() - timedelta(hours=30)).timestamp()
    os.utime(hashes, (stamp, stamp))
    cand = q._d_distill_pace(tmp_path)
    assert cand is not None
    assert "130/2000" in cand["title"]


# --- distill-pace 分支键（q-850） -------------------------------------------

def _stale_ts(hours=30):
    return (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")


def test_distill_pace_three_branches_have_distinct_keys(tmp_path):
    """manifest 缺失 / 解析失败 / 停滞 各用独立 refill_key，不再共用裸键。"""
    missing = q._d_distill_pace(tmp_path / "missing")
    bad = tmp_path / "bad"
    d = bad / "data/reports/qwen_tuning/distill_batch"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text("{not json", encoding="utf-8")
    parsed = q._d_distill_pace(bad)
    stale = tmp_path / "stale"
    _distill_fixture(stale, 100, 2000, _stale_ts())
    paced = q._d_distill_pace(stale)
    cands = [missing, parsed, paced]
    assert all(c is not None for c in cands)
    assert [c["key"] for c in cands] == [
        "distill-pace:manifest", "distill-pace:parse", "distill-pace:stale",
    ]
    assert len({c["key"] for c in cands}) == 3
    assert all(c["key"] != q.DISTILL_PACE_LEGACY_KEY for c in cands)
    assert all(c["alt_keys"] == [q.DISTILL_PACE_LEGACY_KEY] for c in cands)


def test_distill_pace_same_branch_refills_only_once(tmp_path):
    """同一分支两次候选（done 数不同、标题归一化相同）只入队一条。"""
    _distill_fixture(tmp_path, 100, 2000, _stale_ts())
    first = q._d_distill_pace(tmp_path)
    second = dict(first, title=first["title"].replace("100", "130"))
    assert q._norm_title(first["title"]) == q._norm_title(second["title"])
    data = {"seq": 0, "items": []}
    skips: list[dict] = []
    assert q.apply_candidates(data, [first, second], skips=skips) == 1
    assert [i["refill_key"] for i in data["items"]] == ["distill-pace:stale"]
    assert skips[0]["reason"] == "queued"


def test_distill_legacy_bare_key_cools_same_branch_only(tmp_path):
    """老账停在裸键上：同分支仍吃 7 天冷却，别的分支不被它挡住。"""
    closed = {
        "id": "q-278", "title": "蒸馏停滞 20h：补跑一个窗口（1026/2000）",
        "refill_key": "distill-pace", "status": "done",
        "closed_at": (datetime.now() - timedelta(hours=2)).isoformat(timespec="seconds"),
    }
    _distill_fixture(tmp_path, 100, 2000, _stale_ts())
    stale_cand = q._d_distill_pace(tmp_path)
    data = {"seq": 1, "items": [closed]}
    skips: list[dict] = []
    assert q.apply_candidates(data, [stale_cand], skips=skips) == 0
    assert skips[0]["reason"] == "cooldown"
    assert skips[0]["closed_by"] == "q-278"
    # 同一份老账不该挡住 manifest 缺失分支（两件事，不是同一件）
    manifest_cand = q._d_distill_pace(tmp_path / "empty")
    assert q.apply_candidates(data, [manifest_cand]) == 1
    assert data["items"][-1]["refill_key"] == "distill-pace:manifest"


def test_distill_pending_legacy_bare_key_blocks_same_branch(tmp_path):
    """老键上的 pending 条目与新键失联时，同题也不许补第二条。"""
    pending = {
        "id": "q-677", "title": "先跑一次蒸馏窗口，产出 distill_batch/manifest.json",
        "refill_key": "distill-pace", "status": "pending",
    }
    cand = q._d_distill_pace(tmp_path / "empty")
    data = {"seq": 677, "items": [pending]}
    skips: list[dict] = []
    assert q.apply_candidates(data, [cand], skips=skips) == 0
    assert skips[0]["reason"] == "queued" and "别名键" in skips[0]["detail"]


# --- 无测试模块 -------------------------------------------------------------

def test_untested_module_picks_largest_uncovered(tmp_path):
    pkg = tmp_path / "qwen_tuning"
    pkg.mkdir()
    (pkg / "big.py").write_text("\n".join(f"x{i} = {i}" for i in range(200)), encoding="utf-8")
    (pkg / "small.py").write_text("x = 1\n", encoding="utf-8")
    tests = tmp_path / "tests"
    tests.mkdir()
    cand = q._d_untested_module(tmp_path)
    assert cand is not None and "big.py" in cand["title"]
    (tests / "test_big.py").write_text("", encoding="utf-8")
    assert q._d_untested_module(tmp_path) is None


# --- 探测器容错 -------------------------------------------------------------

def test_refill_candidates_survives_broken_detector(tmp_path, monkeypatch):
    def boom(_root):
        raise RuntimeError("boom")

    monkeypatch.setattr(q, "_detectors", lambda: [boom, lambda r: {"title": "活", "priority": 3}])
    assert [c["title"] for c in q.refill_candidates(tmp_path)] == ["活"]


# --- queue.cmd_refill 生产路径（去重集成） ----------------------------------

def _load_module(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _queue_item(item_id, title, status="pending", refill_key=None):
    item = {
        "id": item_id, "title": title, "priority": 4, "files": [], "accept": ["能验收"],
        "status": status, "created_at": "2026-12-06T00:00:00", "note": "",
    }
    if refill_key:
        item["refill_key"] = refill_key
    return item


def _backlog_item(backlog_id, title, status="open"):
    return {
        "id": backlog_id, "title": title, "goal": "t4_infra", "priority": 4,
        "status": status, "created_at": "2026-12-06T00:00:00",
        "accept": ["能验收"], "files": [], "note": "",
    }


def _wire_refill_env(tmp_path, monkeypatch, queue_items, backlog_items):
    """把 cmd_refill 的外部依赖（队列文件、锁、待办池）全部指到 tmp。

    探测器也打成空：这条测的是 backlog→队列的去重，不被 8091/蒸馏等真实状态干扰。
    """
    qfile = tmp_path / "queue.json"
    qfile.write_text(json.dumps({"version": 1, "seq": len(queue_items), "items": queue_items,
                                 "meta": {}}, ensure_ascii=False), encoding="utf-8")
    bfile = tmp_path / "backlog.json"
    bfile.write_text(json.dumps({"version": 1, "items": backlog_items},
                                ensure_ascii=False), encoding="utf-8")

    qmod = _load_module("queue_under_test", Path("ops/queue.py"))
    pmod = _load_module("plan_under_test", Path("ops/plan.py"))
    monkeypatch.setattr(qmod, "STORE", qfile)
    monkeypatch.setattr(qmod, "LOCK", tmp_path / ".queue.lock")
    monkeypatch.setattr(qmod, "refill_candidates", lambda: [])
    monkeypatch.setattr(qmod, "_load_plan", lambda: pmod)
    monkeypatch.setattr(pmod, "BACKLOG", bfile)
    return qmod, qfile, bfile


def test_cmd_refill_second_pass_adds_no_duplicate(tmp_path, monkeypatch, capsys):
    """第一遍把 open backlog 灌成 pending；第二遍拿同一份 backlog 再跑必须 +0。"""
    qmod, qfile, bfile = _wire_refill_env(
        tmp_path, monkeypatch, [], [_backlog_item("b-001", "同题任务")])

    assert qmod.cmd_refill(None) == 0
    first = json.loads(qfile.read_text(encoding="utf-8"))
    assert [i["refill_key"] for i in first["items"]] == ["backlog:b-001"]
    assert json.loads(bfile.read_text(encoding="utf-8"))["items"][0]["status"] == "queued"

    capsys.readouterr()  # 清掉第一轮的输出，只看第二轮的
    assert qmod.cmd_refill(None) == 0
    second = json.loads(qfile.read_text(encoding="utf-8"))
    assert len(second["items"]) == 1, "第二遍又灌了一条同题任务"
    assert second["items"][0]["id"] == first["items"][0]["id"]
    assert "REFILL +0" in capsys.readouterr().out


def test_cmd_refill_closes_backlog_when_queue_has_same_title(tmp_path, monkeypatch):
    """队列里已有同题任务（人工/上个 tick 建的，没有 refill_key）时，open backlog
    必须收口为 done 并写明被哪条顶掉——这正是 2026-12-06 三连重复
    （b-031→q-076 与 q-070）的形态；只 skip 不收口会一直 open，既是假供给
    又会在下一轮继续被灌。标题两侧多空格也要靠归一认出同题。
    """
    qmod, qfile, bfile = _wire_refill_env(
        tmp_path, monkeypatch,
        [_queue_item("q-007", "同题任务  ")],
        [_backlog_item("b-002", " 同题任务")],
    )

    assert qmod.cmd_refill(None) == 0
    qdata = json.loads(qfile.read_text(encoding="utf-8"))
    assert len(qdata["items"]) == 1, "队列已有同题任务，却又灌了一条"
    bl = json.loads(bfile.read_text(encoding="utf-8"))["items"][0]
    assert bl["status"] == "done"
    assert "q-007" in bl["note"]
    assert "重复登记" in bl["note"]

    note_before = bl["note"]
    assert qmod.cmd_refill(None) == 0
    again = json.loads(bfile.read_text(encoding="utf-8"))["items"][0]
    assert again["status"] == "done"
    assert again["note"] == note_before, "已收口的条目被重复登记，note 越滚越长"


def test_cmd_refill_wakes_dispatcher(tmp_path, monkeypatch):
    """refill 灌进可认领条目后必须 touch .dispatcher_wake；否则新活在队列里躺着，
    派工器要等下一个完整体检周期才看见（2026-12-07 11:08 实测空等 10 分钟以上）。
    """
    qmod, _, _ = _wire_refill_env(
        tmp_path, monkeypatch, [], [_backlog_item("b-003", "唤醒新活")])
    wake = tmp_path / ".dispatcher_wake"
    wake.write_text("", encoding="utf-8")
    old_ts = wake.stat().st_mtime - 3600
    os.utime(wake, (old_ts, old_ts))
    monkeypatch.setattr(qmod, "WAKE_FILE", wake)

    assert qmod.cmd_refill(None) == 0
    assert wake.exists(), "refill 落盘后没踢派工器"
    assert wake.stat().st_mtime > old_ts, "wake 文件 mtime 没被刷新"

    # 第二遍 +0（无新活）不应重踢；mtime 保持第一遍的值
    m1 = wake.stat().st_mtime
    assert qmod.cmd_refill(None) == 0
    assert wake.stat().st_mtime == m1, "没有新活也重复唤醒派工器"


# --- q-441：refill 生成条目的优先级按 goal 分层 ------------------------------

def _bl_with_goal(backlog_id, title, goal, priority=None):
    """按 goal 造一条 backlog；priority=None 表示「没写」，走 backlog add 的缺省值路径。"""
    item = _backlog_item(backlog_id, title)
    item["goal"] = goal
    if priority is None:
        item.pop("priority", None)
    else:
        item["priority"] = priority
    return item


def _only_queue_item(qfile):
    items = json.loads(qfile.read_text(encoding="utf-8"))["items"]
    assert len(items) == 1, f"应只灌进一条，实际 {len(items)} 条"
    return items[0]


def test_refill_research_default_priority_is_p3(tmp_path, monkeypatch):
    """backlog 没写 priority 的研究条目，灌进队列不能再是缺省 P5。

    2026-12-07 的形态：backlog 里研究条目 `plan.py add` 缺省 5 → 队列 P5 →
    orchestrator 白天只给 P5 留 1~2 个补位槽，研究线整天排不上。
    """
    qmod, qfile, _ = _wire_refill_env(
        tmp_path, monkeypatch, [],
        [_bl_with_goal("b-101", "研究条目", "t2_alpha")])
    assert qmod.cmd_refill(None) == 0
    assert _only_queue_item(qfile)["priority"] == 3


def test_refill_infra_default_priority_is_p3(tmp_path, monkeypatch):
    """运维条目同样落到 P3，别被当成边角料压在最底层。"""
    qmod, qfile, _ = _wire_refill_env(
        tmp_path, monkeypatch, [],
        [_bl_with_goal("b-102", "运维条目", "t4_infra")])
    assert qmod.cmd_refill(None) == 0
    assert _only_queue_item(qfile)["priority"] == 3


def test_refill_evidence_tier_is_p2(tmp_path, monkeypatch):
    """t1 证据链比其余 tier 高一档（P2），但仍不压过显式故障级 P1。"""
    qmod, qfile, _ = _wire_refill_env(
        tmp_path, monkeypatch, [],
        [_bl_with_goal("b-103", "证据链条目", "t1_evidence")])
    assert qmod.cmd_refill(None) == 0
    assert _only_queue_item(qfile)["priority"] == 2


def test_refill_keeps_explicit_high_priority(tmp_path, monkeypatch):
    """分层只封顶不压低：显式写 P1 的条目灌进队列还是 P1。"""
    qmod, qfile, _ = _wire_refill_env(
        tmp_path, monkeypatch, [],
        [_bl_with_goal("b-104", "硬时点条目", "t2_alpha", priority=1)])
    assert qmod.cmd_refill(None) == 0
    assert _only_queue_item(qfile)["priority"] == 1


def test_refill_unknown_goal_falls_back_to_p3(tmp_path, monkeypatch):
    """goal 缺失按普通任务（P3）算——与 orchestrator「老条目按 3 算」同口径。"""
    qmod, qfile, _ = _wire_refill_env(
        tmp_path, monkeypatch, [],
        [_bl_with_goal("b-105", "无 goal 条目", "")])
    assert qmod.cmd_refill(None) == 0
    assert _only_queue_item(qfile)["priority"] == 3


def test_refill_batch_never_emits_p5(tmp_path, monkeypatch):
    """四条混合 goal 一次性灌进来：一条 P5 都不许出现（P5 只留给探测器补的边角料）。"""
    qmod, qfile, _ = _wire_refill_env(
        tmp_path, monkeypatch, [],
        [_bl_with_goal("b-106", "证据", "t1_evidence"),
         _bl_with_goal("b-107", "研究", "t2_alpha"),
         _bl_with_goal("b-108", "模型", "t3_model"),
         _bl_with_goal("b-109", "运维", "t4_infra")])
    assert qmod.cmd_refill(None) == 0
    prios = [i["priority"] for i in json.loads(qfile.read_text(encoding="utf-8"))["items"]]
    assert len(prios) == 4, f"应灌进 4 条，实际 {prios}"
    assert prios.count(5) == 0, f"refill 仍在生成 P5：{prios}"
    assert sorted(prios) == [2, 3, 3, 3]


# --- tmp 探针补货幂等（q-442）------------------------------------------------

def _qdata(items=None):
    return {"version": 1, "seq": 0, "items": list(items or []), "meta": {}}


def _touch(root: Path, *names: str, age_s: float = 900) -> None:
    """造探针文件，默认把 mtime 往回拨 15 分钟。

    q-536 之后 `_d_tmp_scripts` 加了「活过 10 分钟才算遗留」的年龄门槛：
    刚落盘的探针多为当场用完就删的一次性件，扫它们只会补出对着空气开工的任务。
    这几例要测的是补货幂等，不是年龄门槛，所以统一设成老文件。
    """
    stamp = time.time() - age_s
    for name in names:
        path = root / name
        path.write_text("print('probe')\n", encoding="utf-8")
        os.utime(path, (stamp, stamp))


def test_tmp_detector_ignores_fresh_probe(tmp_path):
    """刚落盘（1 分钟前）的探针不补货：大概率是当路当场用完就删的一次性件。"""
    _touch(tmp_path, "tmp_fresh.py", age_s=60)
    assert q._d_tmp_scripts(tmp_path) is None


def test_tmp_detector_picks_probe_older_than_threshold(tmp_path):
    _touch(tmp_path, "tmp_old.py", age_s=q.TMP_SCRIPTS_MIN_AGE_S + 60)
    cand = q._d_tmp_scripts(tmp_path)
    assert cand["files"] == ["tmp_old.py"]


def test_tmp_detector_age_threshold_is_10_minutes():
    assert q.TMP_SCRIPTS_MIN_AGE_S == 600


def test_tmp_detector_silent_without_tmp_py(tmp_path):
    _touch(tmp_path, "tmp_notes.md")  # 非 .py 不触发
    assert q._d_tmp_scripts(tmp_path) is None


def test_tmp_detector_key_tracks_file_set_not_title(tmp_path):
    """同一集合换顺序仍是同一 key；增减文件才换 key。"""
    _touch(tmp_path, "tmp_a.py", "tmp_b.py")
    first = q._d_tmp_scripts(tmp_path)
    second = q._d_tmp_scripts(tmp_path)
    assert first["key"] == second["key"]
    assert first["key"].startswith("tmp-scripts:")
    _touch(tmp_path, "tmp_c.py")
    third = q._d_tmp_scripts(tmp_path)
    assert third["key"] != first["key"]
    assert third["files"] == ["tmp_a.py", "tmp_b.py", "tmp_c.py"]


def test_tmp_detector_declares_24h_cooldown(tmp_path):
    _touch(tmp_path, "tmp_a.py")
    cand = q._d_tmp_scripts(tmp_path)
    assert cand["cooldown_days"] == q.TMP_SCRIPTS_COOLDOWN_DAYS == 1


def test_tmp_detector_two_consecutive_refills_add_only_one(tmp_path):
    """验收口径「连续两次 refill 只出一条」：第二遍必须 0 条。"""
    _touch(tmp_path, "tmp_a.py", "tmp_b.py")
    data = _qdata()
    cand = q._d_tmp_scripts(tmp_path)
    assert q.apply_candidates(data, [cand]) == 1
    assert q.apply_candidates(data, [q._d_tmp_scripts(tmp_path)]) == 0
    assert len(data["items"]) == 1


def test_tmp_detector_new_file_set_adds_again(tmp_path):
    """集合变化才新增：旧集合还在队列里，新集合是另一件事，允许再补一条。"""
    _touch(tmp_path, "tmp_a.py")
    data = _qdata()
    assert q.apply_candidates(data, [q._d_tmp_scripts(tmp_path)]) == 1
    _touch(tmp_path, "tmp_b.py")
    assert q.apply_candidates(data, [q._d_tmp_scripts(tmp_path)]) == 1
    assert len(data["items"]) == 2


def test_tmp_detector_repeats_after_24h_not_before(tmp_path):
    """同一集合做完后：2 小时内再扫不出条，25 小时后才允许补一次。"""
    _touch(tmp_path, "tmp_a.py")
    data = _qdata()
    assert q.apply_candidates(data, [q._d_tmp_scripts(tmp_path)]) == 1
    item = data["items"][0]
    item["status"] = "done"
    item["closed_at"] = (datetime.now() - timedelta(hours=2)).isoformat()
    assert q.apply_candidates(data, [q._d_tmp_scripts(tmp_path)]) == 0
    item["closed_at"] = (datetime.now() - timedelta(hours=25)).isoformat()
    assert q.apply_candidates(data, [q._d_tmp_scripts(tmp_path)]) == 1


def test_apply_candidates_per_candidate_cooldown_overrides_global():
    """候选自带冷却优先：cooldown_days=0 表示刚关也允许再补；缺省仍走全局 7 天。"""
    closed = (datetime.now() - timedelta(minutes=5)).isoformat()
    data = _qdata([dict(_item("按 24h 冷却的事", closed_at=closed), refill_key="fast")])
    assert q.apply_candidates(data, [{"title": "按 24h 冷却的事", "key": "fast", "cooldown_days": 0}]) == 1
    data2 = _qdata([dict(_item("按全局冷却的事", closed_at=closed), refill_key="slow")])
    assert q.apply_candidates(data2, [{"title": "按全局冷却的事", "key": "slow"}]) == 0


def test_apply_candidates_bad_cooldown_falls_back_to_global():
    """冷却值写坏（非数字）时退回全局 7 天，不能让补货整体抛异常。"""
    closed = (datetime.now() - timedelta(hours=3)).isoformat()
    data = _qdata([dict(_item("坏配置", closed_at=closed), refill_key="bad-cd")])
    assert q.apply_candidates(data, [{"title": "坏配置", "key": "bad-cd", "cooldown_days": "24h"}]) == 0


# ── drop 软删除后的冷却（q-461）：剔除≠没补过 ─────────────────────────────────

def test_dropped_item_blocks_refill_within_cooldown():
    """queue.drop 现在是软删除：条目留在 items 里、closed_at 在，refill 必须看得见它。

    复燃现场：q-448→q-453→q-454→q-459 20 分钟内四连，就是因为硬删除把 closed_at
    一并删掉，`_closed_recently` 只能判「从来没有这条」。
    """
    closed = (datetime.now() - timedelta(minutes=20)).isoformat()
    data = _qdata([{"id": "q-448", "title": "tmp 探针处置", "status": "dropped",
                    "closed_at": closed, "closed_reason": "重复补货",
                    "refill_key": "tmp-scripts:abcd1234"}])
    cand = {"title": "tmp 探针处置", "key": "tmp-scripts:abcd1234", "cooldown_days": 1}
    assert q.apply_candidates(data, [cand]) == 0
    assert len(data["items"]) == 1              # 也没有新条目被灌进来


def test_dropped_item_allows_refill_after_cooldown():
    """冷却过了还得能补回来：软删除不能把同一件事永久封死。"""
    closed = (datetime.now() - timedelta(hours=25)).isoformat()
    data = _qdata([{"id": "q-448", "title": "tmp 探针处置", "status": "dropped",
                    "closed_at": closed, "refill_key": "tmp-scripts:abcd1234"}])
    cand = {"title": "tmp 探针处置", "key": "tmp-scripts:abcd1234", "cooldown_days": 1}
    assert q.apply_candidates(data, [cand]) == 1

# --- q-814：落库闸逐条留痕 ---------------------------------------------------

def test_apply_candidates_records_queued_skip():
    """候选同 key 已在队列 → 不落库，且 skips 里写明是同题（不是冷却）。"""
    data = _qdata([{"id": "q-010", "title": "已有同题", "status": "pending",
                    "refill_key": "backlog:b-900"}])
    skips: list[dict] = []
    added = q.apply_candidates(data, [{"title": "已有同题", "key": "backlog:b-900"}], skips=skips)
    assert added == 0
    assert len(skips) == 1
    assert skips[0]["reason"] == "queued"
    assert skips[0]["key"] == "backlog:b-900"
    assert "pending/in_progress" in skips[0]["detail"]


def test_apply_candidates_records_cooldown_skip_with_old_account():
    """冷却挡下时要把「挡它的那条旧账」带出来（id + closed_at），摘要才能说清为什么。"""
    closed = (datetime.now() - timedelta(hours=2)).isoformat()
    data = _qdata([{"id": "q-448", "title": "tmp 探针处置", "status": "dropped",
                    "closed_at": closed, "refill_key": "tmp-scripts:abcd1234"}])
    skips: list[dict] = []
    added = q.apply_candidates(data, [{"title": "tmp 探针处置", "key": "tmp-scripts:abcd1234",
                                       "cooldown_days": 1}], skips=skips)
    assert added == 0
    assert skips[0]["reason"] == "cooldown"
    assert skips[0]["closed_by"] == "q-448"
    assert skips[0]["closed_at"] == closed


def test_apply_candidates_without_skips_keeps_old_signature():
    """不传 skips 的老调用方行为不变：只返回条数，不因新参数多出副作用。"""
    data = _qdata([{"id": "q-010", "title": "已有同题", "status": "pending"}])
    assert q.apply_candidates(data, [{"title": "已有同题"}]) == 0
    assert q.apply_candidates(data, [{"title": "新活"}]) == 1
    assert [i["title"] for i in data["items"]][-1] == "新活"
