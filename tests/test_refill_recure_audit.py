"""tests/test_refill_recure_audit.py — 补货复燃审计（scripts/refill_recure_audit.py）

锁住 q-839 的验收口径：
- 三类样本：同 key 一次 / 同 key 两次（7 天内）/ 两个不同 key —— 只有「两次」被点名；
- 窗口边界：同一 key 两次间隔 > 7 天不算复燃；
- 原因分类按可核对事实：backlog 序号复用（标题不同）/ 同一 backlog 补两次（标题同）/
  tmp-scripts 无指纹 / 指纹相同 / 日切键同日 / 其余粗键 / backlog 源条目已删；
- 读不出 queue/backlog 返回 rc=4 并打印 READ_FAILED，不输出全 0 报告；
- 坏 created_at 跳过并计数；没有 refill_key 的条目只计数不当事件；
- --json-out 是唯一落盘，schema 稳定；--fail-on-recurrence 才返回 1。
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from scripts import refill_recure_audit as aud

T0 = datetime(2026, 12, 7, 1, 0, 0)


def _item(qid: str, key: str, when: datetime | str | None, title: str,
          status: str = "done") -> dict:
    item = {"id": qid, "title": title, "status": status}
    if key:
        item["refill_key"] = key
    if when is not None:
        item["created_at"] = when.isoformat(timespec="seconds") if isinstance(when, datetime) else when
    return item


def _write(tmp_path: Path, queue_items: list[dict], backlog_items: list[dict] | None = None,
           raw_queue: str | None = None) -> tuple[Path, Path]:
    q = tmp_path / "queue.json"
    b = tmp_path / "backlog.json"
    if raw_queue is not None:
        q.write_text(raw_queue, encoding="utf-8")
    else:
        q.write_text(json.dumps({"version": 1, "items": queue_items}, ensure_ascii=False),
                     encoding="utf-8")
    b.write_text(json.dumps({"version": 1, "items": backlog_items or []}, ensure_ascii=False),
                 encoding="utf-8")
    return q, b


def _run(qp: Path, bp: Path, *args: str) -> tuple[int, str]:
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = aud.main(["--queue", str(qp), "--backlog", str(bp), *args])
    return rc, buf.getvalue()


# ---------------------------------------------------------------- 三类样本


def test_single_refill_not_flagged():
    items = [_item("q-001", "k-once", T0, "只补过一次的活")]
    res = aud.audit(items, {})
    assert res["summary"]["events"] == 1
    assert res["summary"]["keys"] == 1
    assert res["incidents"] == []
    assert "没有被补两次以上" in aud.render(res)


def test_same_key_twice_within_window_flagged_with_ids_and_reason():
    items = [
        _item("q-101", "k-twice", T0, "同一件事补了两次"),
        _item("q-102", "k-twice", T0 + timedelta(hours=6), "同一件事补了两次"),
    ]
    res = aud.audit(items, {})
    assert len(res["incidents"]) == 1
    inc = res["incidents"][0]
    assert inc["key"] == "k-twice"
    assert inc["count"] == 2
    assert inc["ids"] == ["q-101", "q-102"]
    assert inc["first_at"].startswith("2026-12-07T01:00")
    assert inc["last_at"].startswith("2026-12-07T07:00")
    assert inc["span_hours"] == 6.0
    assert inc["reason"] == "shared_coarse_key"
    assert inc["distinct_titles"] == 1
    assert res["summary"]["extra_refills"] == 1


def test_different_keys_not_flagged():
    items = [
        _item("q-201", "k-a", T0, "A 事"),
        _item("q-202", "k-b", T0 + timedelta(minutes=1), "B 事"),
    ]
    res = aud.audit(items, {})
    assert res["incidents"] == []
    assert res["summary"]["keys"] == 2


# ---------------------------------------------------------------- 窗口边界


def test_gap_beyond_window_breaks_chain():
    items = [
        _item("q-301", "k-old", T0, "老账"),
        _item("q-302", "k-old", T0 + timedelta(days=9), "老账"),
    ]
    res = aud.audit(items, {}, window_days=7)
    assert res["incidents"] == []
    # 窗口放到 10 天就该看见它——说明是窗口在起作用，不是没算
    res2 = aud.audit(items, {}, window_days=10)
    assert len(res2["incidents"]) == 1


def test_chain_uses_adjacent_gap_not_total_span():
    """三天各补一次、首末跨度 8 天：相邻都 ≤7 天，仍算一条 3 次复燃链。"""
    items = [
        _item("q-401", "k-three", T0, "同一件活"),
        _item("q-402", "k-three", T0 + timedelta(days=4), "同一件活"),
        _item("q-403", "k-three", T0 + timedelta(days=8, hours=1), "同一件活"),
    ]
    res = aud.audit(items, {})
    inc = res["incidents"][0]
    assert inc["count"] == 3
    assert inc["span_hours"] > 24 * 7  # 总跨度超窗，但相邻间隔都在窗内
    assert res["summary"]["keys_ge3"] == 1


def test_min_count_three_filters_two_time_incidents():
    items = [
        _item("q-501", "k-two", T0, "两次的"),
        _item("q-502", "k-two", T0 + timedelta(hours=1), "两次的"),
        _item("q-503", "k-three", T0 + timedelta(minutes=2), "三次的"),
        _item("q-504", "k-three", T0 + timedelta(hours=2), "三次的"),
        _item("q-505", "k-three", T0 + timedelta(hours=3), "三次的"),
    ]
    res = aud.audit(items, {}, min_count=3)
    assert [i["key"] for i in res["incidents"]] == ["k-three"]


# ---------------------------------------------------------------- 原因分类


def test_backlog_id_reuse_by_title():
    items = [
        _item("q-161", "backlog:b-117", T0, "22:35 forward 验收链接入端到端审计"),
        _item("q-413", "backlog:b-117", T0 + timedelta(hours=8), "因子 IC 衰减与半衰期"),
    ]
    res = aud.audit(items, {"b-117": {"id": "b-117", "status": "done", "queued_as": "q-413"}})
    inc = res["incidents"][0]
    assert inc["reason"] == "backlog_id_reuse"
    assert inc["distinct_titles"] == 2
    assert inc["backlog"]["backlog_status"] == "done"
    assert inc["backlog"]["backlog_queued_as"] == "q-413"


def test_backlog_same_task_repeat_when_titles_match_after_digit_normalisation():
    items = [
        _item("q-601", "backlog:b-200", T0, "蒸馏失败归因（33 条）"),
        _item("q-602", "backlog:b-200", T0 + timedelta(hours=2), "蒸馏失败归因（35 条）"),
    ]
    res = aud.audit(items, {"b-200": {"id": "b-200", "status": "done"}})
    assert res["incidents"][0]["reason"] == "backlog_repeat_same_task"


def test_backlog_orphan_when_source_item_missing():
    items = [
        _item("q-701", "backlog:b-999", T0, "源条目被删的活"),
        _item("q-702", "backlog:b-999", T0 + timedelta(hours=1), "源条目被删的活"),
    ]
    res = aud.audit(items, {})
    assert res["incidents"][0]["reason"] == "backlog_orphan"


def test_tmp_scripts_without_fingerprint():
    items = [
        _item("q-225", "tmp-scripts", T0, "核查临时脚本（tmp_load.py）"),
        _item("q-439", "tmp-scripts", T0 + timedelta(hours=8), "核查临时脚本（tmp_divergence.py）"),
    ]
    res = aud.audit(items, {})
    assert res["incidents"][0]["reason"] == "tmp_scripts_no_fingerprint"


def test_tmp_scripts_same_fingerprint():
    items = [
        _item("q-801", "tmp-scripts:deadbeef", T0, "核查临时脚本（同一集合）"),
        _item("q-802", "tmp-scripts:deadbeef", T0 + timedelta(hours=1), "核查临时脚本（同一集合）"),
    ]
    res = aud.audit(items, {})
    inc = res["incidents"][0]
    assert inc["reason"] == "tmp_scripts_same_fingerprint"
    assert inc["backlog"] == {}


def test_dated_key_same_day_repeat():
    items = [
        _item("q-901", "forward-check:2026-12-07", T0, "22:35 快照验收"),
        _item("q-902", "forward-check:2026-12-07", T0 + timedelta(minutes=30), "22:35 快照验收"),
    ]
    res = aud.audit(items, {})
    assert res["incidents"][0]["reason"] == "dated_key_repeat"


# ---------------------------------------------------------------- 已收口键（q-850）


def _distill_items():
    return [
        _item("q-278", "distill-pace", T0, "蒸馏停滞 20h：补跑一个窗口（1026/2000）"),
        _item("q-677", "distill-pace", T0 + timedelta(hours=16), "先跑一次蒸馏窗口，产出 distill_batch/manifest.json"),
    ]


def test_resolved_bare_key_becomes_history_not_current_incident():
    reg = {"distill-pace": {
        "key": "distill-pace",
        "resolved_at": (T0 + timedelta(hours=24)).isoformat(timespec="seconds"),
        "by": "q-850",
        "fix": "ops/refill.py 三支改独立键",
        "expect_ids": ["q-278", "q-677"],
    }}
    res = aud.audit(_distill_items(), {}, resolutions=reg)
    assert res["incidents"] == []
    assert res["summary"]["incident_keys"] == 0
    assert res["summary"]["resolved_keys"] == 1
    assert res["summary"]["resolved_events"] == 2
    one = res["resolved"][0]
    assert one["key"] == "distill-pace" and one["ids"] == ["q-278", "q-677"]
    assert one["resolved_at"].startswith("2026-12-08T01:00")
    assert one["resolved_by"] == "q-850"
    text = aud.render(res)
    for needle in ("已收口", "distill-pace", "q-278", "q-677", "历史保留"):
        assert needle in text


def test_event_after_resolved_at_is_still_flagged():
    items = _distill_items() + [
        _item("q-950", "distill-pace", T0 + timedelta(hours=30), "修复后又被补了一条"),
    ]
    reg = {"distill-pace": {
        "key": "distill-pace",
        "resolved_at": (T0 + timedelta(hours=24)).isoformat(timespec="seconds"),
    }}
    res = aud.audit(items, {}, resolutions=reg)
    assert len(res["incidents"]) == 1
    assert res["incidents"][0]["ids"] == ["q-278", "q-677", "q-950"]
    assert res["resolved"] == []


def test_resolution_expect_ids_mismatch_does_not_swallow_incident():
    reg = {"distill-pace": {
        "key": "distill-pace",
        "resolved_at": (T0 + timedelta(hours=24)).isoformat(timespec="seconds"),
        "expect_ids": ["q-999"],
    }}
    res = aud.audit(_distill_items(), {}, resolutions=reg)
    assert len(res["incidents"]) == 1
    assert res["incidents"][0]["resolution_mismatch"] == "expect_ids 未全部命中"
    assert res["resolved"] == []


def test_missing_resolutions_file_is_empty_registry(tmp_path: Path):
    reg, err = aud.load_resolutions(tmp_path / "nope.json")
    assert reg == {} and err is None


def test_broken_resolutions_file_returns_rc4(tmp_path: Path):
    qp, bp = _write(tmp_path, _distill_items())
    rp = tmp_path / "resolutions.json"
    rp.write_text('{"items": [', encoding="utf-8")
    rc, out = _run(qp, bp, "--resolutions", str(rp))
    assert rc == 4
    assert "READ_FAILED" in out
    # 显式关掉注册表就回到全量历史：这条链仍然被点名
    rc2, out2 = _run(qp, bp, "--no-resolutions")
    assert rc2 == 0
    assert "distill-pace" in out2





def test_items_without_key_or_with_bad_ts_are_counted_not_events():
    items = [
        _item("q-aaa", "", T0, "手工条目没有 refill_key"),
        _item("q-bbb", "k-bad", "2026-13-45T99:00:00", "时间坏掉"),
        _item("q-ccc", "k-ok", T0, "正常一条"),
    ]
    res = aud.audit(items, {})
    assert res["summary"]["events"] == 1
    assert res["summary"]["skipped"] == {"no_key": 1, "bad_ts": 1}
    assert res["incidents"] == []


def test_missing_queue_file_returns_rc4_read_failed(tmp_path: Path):
    bp = tmp_path / "backlog.json"
    bp.write_text('{"items": []}', encoding="utf-8")
    rc, out = _run(tmp_path / "nope.json", bp)
    assert rc == 4
    assert "READ_FAILED" in out


def test_broken_queue_json_returns_rc4(tmp_path: Path):
    qp, bp = _write(tmp_path, [], raw_queue='{"items": [')
    rc, out = _run(qp, bp)
    assert rc == 4
    assert "READ_FAILED" in out


def test_cli_json_out_schema_and_fail_on_recurrence(tmp_path: Path):
    qp, bp = _write(
        tmp_path,
        [
            _item("q-111", "k-rec", T0, "复燃的活"),
            _item("q-112", "k-rec", T0 + timedelta(hours=1), "复燃的活"),
            _item("q-113", "k-solo", T0, "只补一次"),
        ],
    )
    out_json = tmp_path / "out" / "recure.json"
    rc, out = _run(qp, bp, "--json-out", str(out_json))
    assert rc == 0  # 默认审计不当闸
    assert "JSON_OUT" in out
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["summary"]["incident_keys"] == 1
    assert data["summary"]["by_reason"] == {"shared_coarse_key": 1}
    assert data["incidents"][0]["ids"] == ["q-111", "q-112"]
    for field in ("key", "count", "ids", "statuses", "first_at", "last_at",
                  "span_hours", "reason", "reason_label", "reason_hint", "titles"):
        assert field in data["incidents"][0]

    rc2, _ = _run(qp, bp, "--fail-on-recurrence")
    assert rc2 == 1


def test_clean_repo_returns_rc0_even_with_fail_flag(tmp_path: Path):
    qp, bp = _write(tmp_path, [_item("q-121", "k-solo", T0, "只补一次")])
    rc, out = _run(qp, bp, "--fail-on-recurrence")
    assert rc == 0
    assert "没有被补两次以上" in out


def test_render_has_enough_columns_for_handoff():
    items = [
        _item("q-131", "backlog:b-300", T0, "A 事"),
        _item("q-132", "backlog:b-300", T0 + timedelta(hours=2), "B 事"),
    ]
    text = aud.render(aud.audit(items, {"b-300": {"id": "b-300", "status": "queued"}}))
    for needle in ("backlog:b-300", "2 次", "q-131,q-132", "backlog_id_reuse", "源条目"):
        assert needle in text
