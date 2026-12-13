"""tests/test_queue_evidence_replay.py — q-878 queue done 弱证据历史回放的单测。

验收口径要求造四类样本：short / 长但无关键词 / 长且五类齐 / 空。这里逐项锁住：

* 四类 why 分布与 ok 计数：只有弱的三类进 warn，五类齐的不进；
* 与 `queue_evidence_scan.judge()` 同源：每条的 why/missing 与 judge 逐字一致；
* 占比按「warn / done」算，边界（0 条 done）不除零；
* rc=0 是硬要求：历史回放不是闸门，warn 再多也 0；读不出/参数非法才 2；
* 只读：不给 --report 时 queue.json 字节不变、journal 不被创建/修改；
* 每类样例有上限，但 `weak_items` 与 --json 保留全量，不静默截断。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import queue_evidence_replay as r  # noqa: E402
from scripts.queue_evidence_scan import judge  # noqa: E402

STRONG = ("新增 tests/test_x.py 12 例，pytest 12 passed/0 failed；真机 rc=0；"
          "证据=测试输出与报告都已落盘、可复现；提交 8f95650 已推送远端")
SHORT = "新增 tests/test_auth.py 37 例；全量 1507 passed/1 skipped"
SHORT_NO_KW = "已修复，自检通过"
LONG_NO_KW = ("这一条把流程捋顺了，顺手把几个历史遗留的口径也对齐了一下，"
              "过程没有遇到阻塞，后面按既定节奏推进即可；"
              "整条链路按计划往前走，没有回滚也没有额外改动，"
              "同事之间的交接也写清楚了，不再重复登记")
EMPTY = ""


def _item(qid: str, note: str | None, status: str = "done",
          closed: str = "2026-12-07T10:00:00") -> dict:
    return {"id": qid, "title": "t", "status": status, "note": note, "closed_at": closed}


def _queue(tmp_path: Path, items: list[dict], name: str = "queue.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    return path


FOUR = [
    _item("q-short", SHORT),
    _item("q-no-kw", LONG_NO_KW),
    _item("q-strong", STRONG),
    _item("q-empty", EMPTY),
]


# ---------------------------------------------------------------- 四类样本
def test_four_categories_why_distribution():
    res = r.replay(FOUR)
    assert res["total_done"] == 4
    assert res["warn"] == 3
    assert res["ok"] == 1
    assert res["why_counts"] == {"empty": 1, "short": 1, "no_keyword": 1, "both": 0}
    assert res["warn_ratio"] == pytest.approx(0.75)


def test_strong_long_note_not_warned_and_no_missing():
    res = r.replay([_item("q-strong", STRONG)])
    assert res["warn"] == 0
    assert res["ok"] == 1


def test_short_with_keywords_is_short_not_both():
    res = r.replay([_item("q", SHORT)])
    row = res["weak_items"][0]
    assert row["why"] == "short"
    assert set(row["missing"]) == {"commit", "rc", "evidence"}


def test_short_without_keywords_is_both():
    res = r.replay([_item("q", SHORT_NO_KW)])
    assert res["weak_items"][0]["why"] == "both"


def test_empty_and_none_both_empty():
    res = r.replay([_item("a", EMPTY), _item("b", None)])
    assert res["why_counts"]["empty"] == 2
    assert all(row["length"] == 0 for row in res["weak_items"])


# ---------------------------------------------------------------- 同源/汇总
def test_every_row_matches_judge_verdict():
    res = r.replay(FOUR)
    by_id = {row["id"]: row for row in res["weak_items"]}
    for item in FOUR:
        verdict = judge(item["note"] or "")
        if not verdict["weak"]:
            assert item["id"] not in by_id
            continue
        assert by_id[item["id"]]["why"] == verdict["why"]
        assert by_id[item["id"]]["missing"] == verdict["missing"]
        assert by_id[item["id"]]["length"] == verdict["length"]


def test_warn_equals_count_of_judge_weak():
    notes = [STRONG, SHORT, SHORT_NO_KW, LONG_NO_KW, EMPTY]
    items = [_item(f"q{i}", n) for i, n in enumerate(notes)]
    expected = sum(1 for n in notes if judge(n)["weak"])
    assert r.replay(items)["warn"] == expected


def test_non_done_items_ignored():
    items = FOUR + [
        _item("q-pending", "待办", status="pending"),
        _item("q-failed", "失败", status="failed"),
    ]
    assert r.replay(items)["total_done"] == 4


def test_empty_queue_ratio_is_zero_not_divide_by_zero():
    res = r.replay([])
    assert res["total_done"] == 0
    assert res["warn"] == 0
    assert res["warn_ratio"] == 0.0


def test_samples_limited_but_full_items_kept():
    items = [_item(f"q{i}", SHORT_NO_KW) for i in range(5)]
    res = r.replay(items, samples=2)
    assert len(res["samples_by_why"]["both"]) == 2
    assert len(res["weak_items"]) == 5


def test_since_filters_by_closed_at():
    items = [
        _item("old", SHORT, closed="2026-12-05T10:00:00"),
        _item("new", SHORT, closed="2026-12-07T10:00:00"),
    ]
    res = r.replay(items, since="2026-12-06")
    assert res["total_done"] == 1
    assert res["weak_items"][0]["id"] == "new"


def test_min_chars_gate_passthrough():
    assert r.replay([_item("q", STRONG)])["warn"] == 0
    assert r.replay([_item("q", STRONG)], min_chars=10_000)["warn"] == 1


# ---------------------------------------------------------------- CLI / rc
def test_main_returns_zero_even_with_warns(tmp_path, capsys):
    q = _queue(tmp_path, FOUR)
    assert r.main(["--queue", str(q)]) == 0
    out = capsys.readouterr().out
    assert "warn=3" in out
    assert "ratio=75.00%" in out


def test_main_json_has_full_items_and_rc_zero(tmp_path, capsys):
    q = _queue(tmp_path, FOUR)
    assert r.main(["--queue", str(q), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rc"] == 0
    assert payload["warn"] == 3
    assert len(payload["weak_items"]) == 3
    assert payload["why_counts"]["empty"] == 1


def test_text_output_has_one_sample_per_category(tmp_path, capsys):
    q = _queue(tmp_path, FOUR)
    r.main(["--queue", str(q)])
    out = capsys.readouterr().out
    for why in ("empty", "short", "no_keyword"):
        assert f"样例 {why}" in out
    assert "样例 both" not in out  # 该类 0 条，不造假样例


def test_unreadable_queue_returns_two(tmp_path, capsys):
    bad = tmp_path / "queue.json"
    bad.write_text("{}", encoding="utf-8")
    assert r.main(["--queue", str(bad)]) == 2
    assert "ERROR rc=2" in capsys.readouterr().err


def test_invalid_args_return_two(tmp_path):
    q = _queue(tmp_path, FOUR)
    assert r.main(["--queue", str(q), "--min-chars", "-1"]) == 2
    assert r.main(["--queue", str(q), "--samples", "-1"]) == 2
    assert r.main(["--queue", str(q), "--since", "2026/12/07"]) == 2


# ---------------------------------------------------------------- 只读
def test_no_report_writes_nothing(tmp_path, capsys):
    q = _queue(tmp_path, FOUR)
    before = q.read_bytes()
    assert r.main(["--queue", str(q)]) == 0
    assert q.read_bytes() == before
    assert list(tmp_path.iterdir()) == [q]  # 没有多出报告/journal


def test_report_is_written_to_requested_path_only(tmp_path, capsys):
    q = _queue(tmp_path, FOUR)
    before = q.read_bytes()
    report = tmp_path / "reports" / "replay.md"
    assert r.main(["--queue", str(q), "--report", str(report)]) == 0
    assert q.read_bytes() == before
    text = report.read_text(encoding="utf-8")
    assert "回放 **4** 条 done 中，会 warn **3** 条" in text
    assert "### empty（1 条）" in text
    assert "### short（1 条）" in text
    assert "### no_keyword（1 条）" in text
