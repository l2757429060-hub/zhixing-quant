"""tests/test_collab_metrics_reconcile.py — 六指标口径对账的单测（q-451）

单测的对象不是数字对不对，而是**对账机制本身**：
- 偏差必须出现在读数旁边（D1/D1b/D4/D5/D6），不能悄悄被平滑掉；
- 结构恒等式破了要 rc=3，不许把「拼不回总数」当成正常；
- 文档 §2 被改掉要 rc=3（登记表腐烂）；
- 输入读不到要 rc=2，不许冒充达标。

全部用合成夹具，不读生产 queue.json/journal，也不写任何生产文件。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MOD = ROOT / "scripts" / "collab_metrics_reconcile.py"


def _load():
    spec = importlib.util.spec_from_file_location("cmr_under_test", MOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cmr = _load()
DAY = "2026-12-07"


def _write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _fixture(tmp_path: Path, *, items, journal, slots=None, dispatcher=None, doc=None):
    q = tmp_path / "queue.json"
    _write_json(q, {"version": 1, "items": items})
    j = tmp_path / "journal.jsonl"
    _write_jsonl(j, journal)
    s = tmp_path / "slots.json"
    if slots is not None:
        _write_json(s, slots)
    d = tmp_path / "dispatcher.jsonl"
    _write_jsonl(d, dispatcher or [])
    dc = tmp_path / "agent_collab.md"
    dc.write_text(doc if doc is not None else (ROOT / "ops" / "agent_collab.md")
                  .read_text(encoding="utf-8"), encoding="utf-8")
    return dict(queue_path=q, journal_path=j, slots_path=s, dispatcher_path=d, doc_path=dc)


# ---------------------------------------------------------------- D1 两侧都空


def test_both_empty_doc_zero_impl_hundred(tmp_path):
    """原文按 0/1 得 0%；实现给 100%。差异必须在场并挂 D1，且不判 FAIL。"""
    paths = _fixture(tmp_path, items=[], journal=[], slots=[])
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    m = out["metrics"]["slot_accuracy"]
    assert m["doc_value"] == 0.0
    assert m["impl_value"] == 100.0
    assert "D1" in m["codes"]
    assert out["rc"] == 0


def test_slots_missing_is_unknown_not_zero(tmp_path):
    """槽位文件缺失 → impl unknown；doc 不给数（0 会被读成坏账）。"""
    paths = _fixture(tmp_path, items=[], journal=[], slots=None)
    (tmp_path / "slots.json").unlink(missing_ok=True)
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    m = out["metrics"]["slot_accuracy"]
    assert m["impl_value"] is None
    assert m["doc_value"] is None
    assert out["rc"] == 0


# ---------------------------------------------------------------- D1b 虚占槽位


def test_ghost_slot_scores_100_but_is_flagged(tmp_path):
    """槽位多记一条时 pct 仍 100（原文公式如此），但要 WARN 并点出那一条。"""
    items = [{"id": "q-1", "status": "in_progress", "claimed_by": "tick:q-1",
              "claimed_at": "2026-12-07T10:00:00"}]
    slots = [{"task": "q-1"}, {"task": "q-2"}]       # q-2 队列里没有
    journal = [{"ts": "2026-12-07T10:00:00", "action": "launch", "actor": "dispatcher:1",
                "task": "q-1"},
               {"ts": "2026-12-07T10:01:00", "action": "claim", "actor": "tick:q-1", "task": "q-1"},
               {"ts": "2026-12-07T10:30:00", "action": "done", "actor": "tick:q-1", "task": "q-1"}]
    paths = _fixture(tmp_path, items=items, journal=journal, slots=slots)
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    m = out["metrics"]["slot_accuracy"]
    assert m["doc_value"] == 100.0
    assert m["counts"]["ghost"] == ["q-2"]
    assert "D1b" in m["codes"]
    check = next(c for c in out["checks"] if c["id"] == "R_slot")
    assert check["status"] == "WARN"
    assert "q-2" in check["detail"]


# ---------------------------------------------------------------- D4 白干加项


def test_wasted_work_counts_claim_refused_as_delta(tmp_path):
    """原文只认 mismatch+撞车；实现多算 claim_refused。差值必须等于 refused。"""
    journal = [
        {"ts": "2026-12-07T10:00:00", "action": "warn", "actor": "dispatcher:1",
         "detail": "slot_task_mismatch｜派出 q-9，实际认领 无"},
        {"ts": "2026-12-07T10:01:00", "action": "warn", "actor": "dispatcher:1",
         "detail": "slot_task_mismatch｜派出 q-8，实际认领 无"},
        {"ts": "2026-12-07T10:02:00", "action": "warn", "actor": "tick:q-3",
         "detail": "board check 撞车，放弃 q-4"},
        {"ts": "2026-12-07T10:03:00", "action": "claim_refused", "actor": "tick:q-5",
         "detail": "文件冲突"},
    ]
    items = [{"id": "q-1", "status": "pending"}]
    paths = _fixture(tmp_path, items=items, journal=journal, slots=[])
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    m = out["metrics"]["wasted_work"]
    assert m["counts"]["mismatch"] == 2
    assert m["counts"]["conflict"] == 1
    assert m["counts"]["claim_refused"] == 1
    assert m["doc_value"] == 3
    assert m["impl_value"] == 4
    assert m["counts"]["delta_vs_doc"] == 1
    assert "D4" in m["codes"]
    assert next(c for c in out["checks"] if c["id"] == "R_wasted_work")["status"] == "PASS"


# ---------------------------------------------------------------- D5 吞吐三读数


def test_throughput_three_readings_and_identity(tmp_path):
    """done 行 = 空任务行 + 去重任务 + 重复行；队列关闭数另算。"""
    items = [
        {"id": "q-1", "status": "done", "closed_at": "2026-12-07T10:00:00", "claimed_by": None},
        {"id": "q-2", "status": "done", "closed_at": "2026-12-07T11:00:00", "claimed_by": None},
        {"id": "q-3", "status": "pending"},
    ]
    journal = [
        {"ts": "2026-12-07T10:00:00", "action": "done", "actor": "tick:q-1", "task": "q-1"},
        {"ts": "2026-12-07T10:05:00", "action": "done", "actor": "tick:q-1", "task": "q-1"},
        {"ts": "2026-12-07T10:10:00", "action": "done", "actor": "manual", "task": ""},
        {"ts": "2026-12-07T10:20:00", "action": "done", "actor": "manual", "task": ""},
        {"ts": "2026-12-07T10:30:00", "action": "done", "actor": "tick:q-2", "task": "q-2"},
    ]
    paths = _fixture(tmp_path, items=items, journal=journal, slots=[])
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    m = out["metrics"]["throughput"]
    c = m["counts"]
    assert c["done_lines"] == 5
    assert c["empty_task_lines"] == 2
    assert c["unique_tasks"] == 2
    assert c["duplicate_lines"] == 1
    assert c["closed_today"] == 2
    assert m["identity_ok"] is True
    assert m["impl_value"] == 5 and m["doc_value"] == 2
    assert "D5" in m["codes"]


def test_throughput_counts_reap_closed_without_done_event(tmp_path):
    """队列关了、连 target 都没有任何 done 行 → 真·无事件，单独报出来。"""
    items = [{"id": "q-1", "status": "done", "closed_at": "2026-12-07T08:00:00"}]
    journal = [{"ts": "2026-12-07T08:00:00", "action": "reap", "actor": "dispatcher:1", "task": "q-1"}]
    paths = _fixture(tmp_path, items=items, journal=journal, slots=[])
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    c = out["metrics"]["throughput"]["counts"]
    assert c["closed_today"] == 1
    assert c["closed_not_in_done"] == 1
    assert c["closed_no_event_at_all"] == 1
    assert c["closed_attributed_to_other"] == 0
    assert c["done_lines"] == 0


def test_throughput_separates_foreign_attribution_from_missing_event(tmp_path):
    """关闭事件记在别家 task 名下（target 指回本任务）→ 归属丢了但事件在场，不能算成「没事件」。"""
    items = [{"id": "q-9", "status": "done", "closed_at": "2026-12-07T09:00:00"}]
    journal = [{"ts": "2026-12-07T09:00:00", "action": "done", "actor": "tick:q-1",
                "task": "q-1", "target": "q-9", "detail": "顺手收口 q-9"}]
    paths = _fixture(tmp_path, items=items, journal=journal, slots=[])
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    c = out["metrics"]["throughput"]["counts"]
    assert c["closed_not_in_done"] == 1
    assert c["closed_attributed_to_other"] == 1
    assert c["closed_no_event_at_all"] == 0
    text = cmr.render_markdown(out)
    assert "连 target 都没有" in text


# ---------------------------------------------------------------- D6 复燃双口径


def test_reopen_gap_surfaces_as_warn(tmp_path):
    """ops 报 0、备选实现报 1 → 必须 WARN 并显示缺口，不能只报达标。"""
    items = [
        {"id": "q-a", "status": "open", "title": "槽位存活判定", "created_at": "2026-12-07T09:00:00"},
        {"id": "q-b", "status": "pending", "title": "槽位存活判定（q-a）",
         "created_at": "2026-12-07T11:00:00"},
    ]
    # 注意 status=open 不在实现的开着集合里，用来模拟「实现看不见、备选看得见」
    journal = [{"ts": "2026-12-07T09:00:00", "action": "warn", "actor": "x", "detail": "别的东西"}]
    paths = _fixture(tmp_path, items=items, journal=journal, slots=[])
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    alt = {"events": [{"reborn": "q-b", "from": "q-a"}], "multi_clusters": 1, "abandoned": 1}
    m = cmr.reconcile_reopen(items, out["metrics"]["reopen"] and {"value": 0, "display": "0"},
                             alt, 0.30)
    assert m["impl_value"] == 0
    assert m["alt_value"] == 1
    assert m["counts"]["gap"] == 1
    assert "D6" in m["codes"]
    assert "D6" in m["note"]


# ---------------------------------------------------------------- 登记腐烂 / 输入缺失


def test_doc_drift_makes_rc_3(tmp_path):
    """文档 §2 少了「复燃率」→ rc=3，不许继续按旧口径出报告。"""
    doc = (ROOT / "ops" / "agent_collab.md").read_text(encoding="utf-8")
    broken = doc.replace("6. **复燃率**", "6. **别的什么**")
    paths = _fixture(tmp_path, items=[], journal=[], slots=[], doc=broken)
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    assert out["rc"] == 3
    check = next(c for c in out["checks"] if c["id"] == "R0")
    assert check["status"] == "FAIL"
    assert "复燃" in check["detail"]


def test_unregistered_code_makes_rc_3(tmp_path, monkeypatch):
    """出现登记表里没有的偏差码 → rc=3（先补登记再谈读数）。"""
    items = [{"id": "q-1", "status": "pending"}]
    paths = _fixture(tmp_path, items=items, journal=[], slots=[])
    real = cmr.reconcile_slot

    def fake(slots, it, impl):
        out = real(slots, it, impl)
        out["codes"] = ["D9_NOT_REGISTERED"]
        return out

    monkeypatch.setattr(cmr, "reconcile_slot", fake)
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    assert out["unregistered"] == ["D9_NOT_REGISTERED"]
    assert out["rc"] == 3


def test_missing_inputs_rc_2(tmp_path):
    """queue 读不到 → rc=2，不冒充健康。"""
    p = tmp_path / "queue.json"
    p.write_text("{ broken json", encoding="utf-8")
    j = tmp_path / "journal.jsonl"
    j.write_text("", encoding="utf-8")
    out = cmr.build(day=DAY, skip_alt=True, queue_path=p, journal_path=j)
    assert out["rc"] == 2
    assert next(c for c in out["checks"] if c["id"] == "R_input")["status"] == "FAIL"


# ---------------------------------------------------------------- 渲染 / 只读


def test_render_escapes_pipes_and_lists_definitions(tmp_path):
    """公式里的竖线不能把表格劈开；六个指标与偏差码都要出现在报告里。"""
    paths = _fixture(tmp_path, items=[], journal=[], slots=[])
    out = cmr.build(day=DAY, skip_alt=True, **paths)
    text = cmr.render_markdown(out)
    assert "\\|slots ∩ queue.in_progress\\|" in text
    for label in ("1. 槽位准确率", "2. 有效工时率", "3. 日供断时长",
                  "4. 冲突白干", "5. 日吞吐", "6. 复燃率"):
        assert label in text
    for code in cmr.DEVIATIONS:
        assert f"| {code} |" in text
    # 表格行的列数必须一致：6 列（以定义表为例）
    table_rows = [l for l in text.splitlines() if l.startswith("| 1. 槽位准确率")]
    assert len(table_rows) == 1
    assert table_rows[0].count("|") - table_rows[0].count("\\|") == 7


def test_script_never_writes_queue_or_slots(tmp_path):
    """对账脚本是只读：跑完 queue/slots 的字节内容不变。"""
    items = [{"id": "q-1", "status": "in_progress", "claimed_by": "tick:q-1"}]
    paths = _fixture(tmp_path, items=items, journal=[], slots=[{"task": "q-1"}])
    before = {p: p.read_bytes() for p in (paths["queue_path"], paths["slots_path"])}
    cmr.build(day=DAY, skip_alt=True, **paths)
    cmr.render_markdown(cmr.build(day=DAY, skip_alt=True, **paths))
    after = {p: p.read_bytes() for p in (paths["queue_path"], paths["slots_path"])}
    assert before == after
