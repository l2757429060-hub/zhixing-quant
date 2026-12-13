"""q-762 tests：失败任务复燃复盘（分类 / 缺字段 / 空集合 / 三次停手 / 真实文件端到端）。

全部离线：纯函数单测 + 临时小夹具 + 只读真实 `ops/queue.json` / `data/logs/journal.jsonl`。
不写队列、不写 `data/`、不碰 `strategy/`。
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import failed_task_review as f  # noqa: E402


def _item(tid="q-1", status="failed", note="", closed_at="2026-12-07T00:00:00", **kw):
    item = {
        "id": tid,
        "title": kw.pop("title", f"任务 {tid}"),
        "priority": kw.pop("priority", 3),
        "status": status,
        "note": note,
        "closed_at": closed_at,
    }
    item.update(kw)
    return item


def _ev(ts, target="q-1", actor="tick:q-1", action="failed", detail=""):
    return {"ts": ts, "actor": actor, "target": target, "action": action, "detail": detail}


def _write(tmp_path, items, events):
    q = tmp_path / "queue.json"
    q.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")
    j = tmp_path / "journal.jsonl"
    j.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8")
    return q, j


# ---------- 1. 五类死因分类 ----------

@pytest.mark.parametrize(
    "text,expect",
    [
        ("写 D:/Tools/wechat-bridge/cmd_bot.py 的提权被用户拒绝，无法完成", f.DEP),
        ("阻塞为外因：wecom errcode=60020（ip 未加白，push_config 无 bot_key）", f.DEP),
        ("卡在验收自相矛盾：要求值 −0.031234 但实测 +0.022313", f.CRIT),
        ("『每条 ≤3 次』与『不改 target=2000』互相咬死", f.CRIT),
        ("41.5min > 本 tick 预算，窗口外不跑", f.TO),
        ("卡「请允许写入」60+ 分钟；进程已清理", f.TO),
        ("并入 q-471（同一件事被两路领走）", f.PRE),
        ("", f.UNKNOWN),
        ("随手写的一段没有关键词的话", f.UNKNOWN),
    ],
)
def test_classify_five_categories(text, expect):
    primary, ranked, evidence, scores = f.classify(text)
    assert primary == expect
    if expect != f.UNKNOWN:
        assert ranked[0] == expect and evidence and scores[expect] > 0


def test_classify_keeps_multicause_and_orders_by_weight():
    """多因并存时主因取最高分，另一类仍留在命中序列里（q-456 实测 判据 8 > 超时 5）。"""
    text = "本 tick 剩余窗口（约 30 分钟）不够，『每条 ≤3 次』与『不改 target=2000』互相咬死，不是做不了而是说不清"
    primary, ranked, evidence, scores = f.classify(text)
    assert primary == f.CRIT
    assert scores[f.CRIT] > scores[f.TO]
    assert f.TO in ranked


# ---------- 2. 缺字段 / 空集合 ----------

def test_review_task_missing_fields_degrades_to_unknown():
    item = {"id": "q-x"}
    r = f.review_task(item, [])
    assert r.primary == f.UNKNOWN
    assert r.reopen is False
    assert r.fail_count == 0 and r.has_fail_event is False
    assert r.stop is False
    assert "证据不足" in r.reopen_precondition


def test_build_report_empty_collections(tmp_path):
    q, j = _write(tmp_path, [], [])
    rep = f.build_report(q, j)
    assert rep["summary"]["failed"] == 0
    assert rep["summary"]["reburned"] == 0
    assert rep["rows"] == []
    assert rep["journal_stats"]["parsed"] == 0
    md = f.render_markdown(rep)
    assert "`failed` **0 条**" in md


def test_load_queue_rejects_broken_structure(tmp_path):
    bad = tmp_path / "queue.json"
    bad.write_text(json.dumps({"items": "not-a-list"}), encoding="utf-8")
    with pytest.raises(ValueError):
        f.load_queue(bad)


def test_load_journal_counts_non_json_lines_and_missing_file(tmp_path):
    j = tmp_path / "journal.jsonl"
    j.write_text(
        'EVT=claim by=q-542 id=q-557 rc=7 at=2026-12-07T14:33:09\n'
        't": "DESKTOP-XXXXXXX"}\n'
        + json.dumps(_ev("2026-12-07T00:00:00"), ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    rows, stats = f.load_journal(j)
    assert len(rows) == 1 and stats["non_json"] == 2
    rows2, stats2 = f.load_journal(tmp_path / "nope.jsonl")
    assert rows2 == [] and stats2["lines"] == 0


# ---------- 3. 重复留痕合并 / 三次停手 ----------

def test_duplicate_fail_pair_collapses_to_one_failure(tmp_path):
    """q-089 实测：00:02:41 failed + 00:02:51 fail 是同一 actor 的同一次停手。"""
    items = [_item("q-089", note="提权被用户拒绝")]
    events = [
        _ev("2026-12-07T00:02:41", target="q-089", actor="tick:q-089", action="failed", detail="提权被拒"),
        _ev("2026-12-07T00:02:51", target="q-089", actor="tick:q-089", action="fail", detail="提权被拒"),
    ]
    rep = f.build_report(*_write(tmp_path, items, events))
    row = rep["rows"][0]
    assert row["fail_event_count"] == 2
    assert row["fail_count"] == 1
    assert row["stop"] is False


def test_three_fails_within_window_mark_stop_and_block_reopen(tmp_path):
    items = [_item("q-403", note="超时")]
    events = [
        _ev("2026-12-07T10:00:00", target="q-403", actor="tick:q-403", action="failed", detail="超时"),
        _ev("2026-12-07T10:10:00", target="q-403", actor="tick:q-403", action="failed", detail="超时"),
        _ev("2026-12-07T10:20:00", target="q-403", actor="tick:q-403", action="failed", detail="超时"),
    ]
    rep = f.build_report(*_write(tmp_path, items, events))
    row = rep["rows"][0]
    assert row["fail_count"] == 3
    assert row["stop"] is True
    assert row["reopen"] is False
    assert "AUTONOMY §4" in row["reopen_precondition"]
    assert rep["summary"]["stop"] == 1


def test_reopen_policy_per_category():
    assert f.REOPEN_POLICY[f.DEP][0] and f.REOPEN_POLICY[f.CRIT][0] and f.REOPEN_POLICY[f.TO][0]
    assert f.REOPEN_POLICY[f.PRE][0] is False
    assert f.REOPEN_POLICY[f.UNKNOWN][0] is False


def test_extract_preconditions_pulls_note_sentences():
    note = "代码已交付。解除条件：窗口结束后单开一段无训练时段跑，或把批次拆到多日凌晨。不阻塞其它任务"
    got = f.extract_preconditions(note)
    assert got and "解除条件" in got[0]


# ---------- 4. 真实文件端到端 ----------

@pytest.mark.skipif(
    not (ROOT / "ops" / "queue.json").exists() or not (ROOT / "data" / "logs" / "journal.jsonl").exists(),
    reason="真实账本不在",
)
def test_real_ledgers_end_to_end(tmp_path):
    rep = f.build_report(ROOT / "ops" / "queue.json", ROOT / "data" / "logs" / "journal.jsonl")
    by_id = {r["task_id"]: r for r in rep["rows"]}

    # 2026-12-08 快照里已知的 5 条 failed 必须都在（后续新 fail 允许追加，故用子集判定）
    known = {"q-014": f.DEP, "q-053": f.DEP, "q-075": f.TO, "q-456": f.CRIT, "q-693": f.CRIT}
    assert set(known) <= set(by_id)
    for tid, cat in known.items():
        assert by_id[tid]["primary"] == cat, f"{tid} 期望 {cat} 实得 {by_id[tid]['primary']}"
        assert by_id[tid]["fail_count"] <= 1  # 各只失败一次

    # 早于 journal 起点的 q-014 只有 queue note、没有 fail 事件
    assert by_id["q-014"]["has_fail_event"] is False
    assert "q-014" in rep["summary"]["no_fail_event"]

    # 已复燃的三条
    reb_ids = {r["task_id"] for r in rep["reburned"]}
    assert {"q-089", "q-268", "q-430"} <= reb_ids
    for r in rep["reburned"]:
        if r["task_id"] == "q-089":
            assert r["latency_sec"] == 660 and r["re_claim_after_fail"] == 1
    # journal 坏行被计数而不是炸掉
    assert rep["journal_stats"]["non_json"] > 0
    assert rep["journal_stats"]["fail_events"] >= 8

    out = tmp_path / "report.md"
    code = f.main(["--queue", str(ROOT / "ops" / "queue.json"),
                   "--journal", str(ROOT / "data" / "logs" / "journal.jsonl"),
                   "--out", str(out)])
    assert code == 0 and out.exists()
    md = out.read_text(encoding="utf-8")
    assert "## 二、逐条死因" in md and "q-693" in md and "判据不成立" in md
    assert "已复燃" in md and "AUTONOMY §4" in md


def test_main_returns_2_on_missing_input(tmp_path):
    assert f.main(["--queue", str(tmp_path / "missing.json"),
                   "--journal", str(tmp_path / "missing.jsonl")]) == 2
