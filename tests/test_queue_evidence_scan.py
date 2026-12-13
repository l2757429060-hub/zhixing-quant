"""tests/test_queue_evidence_scan.py — q-833 queue done 证据强度巡检的单测。

accept 要求三类样本（强证据 / 弱证据 / 空 note），这里覆盖得更细：

* 强证据：提交号 + 测试数 + rc + 证据措辞，四类齐 → 不点名；
* 弱证据：太短、关键词全无、又短又无词三种因分别点名，且打印「缺哪几类」；
* 空 note：len=0 → why=empty；
* 长度闸门：关键词齐但 <--min-chars 也点名，调高阈值后同一条会被点名；
* 退出码：0 无 weak / 1 有 weak / 2 读不出、结构不对、参数非法；
* 不静默截断：weak 多少条就打印多少条，JSON 里带原 note；
* 与 ops.done_evidence_audit.classify 同源：纯日期 20261205 不当提交号。

q-849 追加 `--journal` 反查的用例：

* note 被覆盖：journal detail 更强 → 记「可反查恢复」，不算真弱；
* 无 journal 行 / detail 本身弱 → 记「真弱」；
* 同一 id 多次 done：只认最后一次（早强后弱 → 真弱；早弱后强 → 可恢复）；
* journal 坏行（并发追加半行）：跳过不计数，rc 不受影响；
* journal 与 note 同文 → 标「同文」（反查补不出新证据）；
* `--journal` 不改 rc（weak 仍 1），且不写 journal（跑前后文件字节一致）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import queue_evidence_scan as s  # noqa: E402

STRONG = ("新增 tests/test_x.py 12 例，pytest 12 passed/0 failed；真机 rc=0；"
          "证据=测试输出与报告都已落盘、可复现；提交 8f95650 已推送远端")
WEAK_SHORT = "已修复，自检通过"
WEAK_LONG_NO_KW = ("这一条把流程捋顺了，顺手把几个历史遗留的口径也对齐了一下，"
                   "过程没有遇到阻塞，后面按既定节奏推进即可；"
                   "整条链路按计划往前走，没有回滚也没有额外改动，"
                   "同事之间的交接也写清楚了，不再重复登记")


def _item(qid: str, note: str | None, status: str = "done", closed: str = "2026-12-07T10:00:00") -> dict:
    return {"id": qid, "title": "t", "status": status, "note": note, "closed_at": closed}


def _queue(tmp_path: Path, items: list[dict], name: str = "queue.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    return path


def _journal(tmp_path: Path, rows: list[dict], name: str = "journal.jsonl",
             raw_extra: str = "") -> Path:
    path = tmp_path / name
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + raw_extra
    path.write_text(text, encoding="utf-8")
    return path


def _done_row(qid: str, detail: str, ts: str = "2026-12-07T10:00:00") -> dict:
    return {"ts": ts, "actor": "manual", "task": "", "action": "done",
            "target": qid, "detail": detail}


# ---------------------------------------------------------------- 判定纯函数
def test_strong_note_not_weak_and_no_missing():
    j = s.judge(STRONG)
    assert j["weak"] is False
    assert j["missing"] == []
    for k in s.EVIDENCE_CLASSES:
        assert j["coverage"][k], k


def test_short_conclusion_is_weak_for_two_reasons():
    j = s.judge(WEAK_SHORT)
    assert j["weak"] is True
    assert j["why"] == "both"
    assert j["missing"] == list(s.EVIDENCE_CLASSES)


def test_empty_note_is_weak_empty():
    for note in ("", "   ", None):
        j = s.judge(note)
        assert j["weak"] is True
        assert j["why"] == "empty"
        assert j["length"] == 0


def test_long_but_no_keyword_is_weak_no_keyword():
    j = s.judge(WEAK_LONG_NO_KW)
    assert j["why"] == "no_keyword"
    assert j["missing"] == list(s.EVIDENCE_CLASSES)


def test_short_with_keywords_is_weak_short_only():
    note = "新增 tests/test_auth.py 37 例；全量 1507 passed/1 skipped"
    j = s.judge(note)
    assert j["why"] == "short"
    # 有 test + metric，缺的是提交号/rc/证据措辞
    assert set(j["missing"]) == {"commit", "rc", "evidence"}


def test_field_by_field_coverage():
    cov = s.evidence_coverage("提交 8f95650，rc=0，27 passed，证据在报告里，换手 33.42%")
    assert cov["commit"] and cov["rc"] and cov["test"] and cov["evidence"] and cov["metric"]
    # 没有单位的裸数字不算「数字型指标」
    assert s.evidence_coverage("换手 33.42")["metric"] == []


def test_date_like_token_is_not_commit():
    """与 q-598 classify 同源：20261205 / deadbeef 不算提交号。"""
    assert s.evidence_coverage("20261205 那天的数据")["commit"] == []
    assert s.evidence_coverage("deadbeef 风格")["commit"] == []
    assert s.evidence_coverage("无进程占用、未入库")["commit"] == []


def test_min_chars_gate_is_adjustable():
    note = "新增 tests/test_auth.py 37 例；pytest 37 passed；提交 8f95650"  # 关键词语句，但短
    assert s.judge(note)["why"] == "short"
    assert s.judge(note, min_chars=40)["weak"] is False


def test_q598_grade_column_explains_length_only_gaps():
    """关键词齐但一句话带过：本巡检判 weak，q-598 判 strong —— 差额要能逐条对上。"""
    note = "新增 tests/test_auth.py 37 例；pytest 37 passed；提交 8f95650"
    r = s.scan([_item("q-1", note)])
    row = r["weak_items"][0]
    assert row["q598_grade"] == "strong"
    assert r["q598_grade_counts"] == {"strong": 1}


# ---------------------------------------------------------------- 扫描聚合
def test_scan_names_only_weak_and_counts_each_reason():
    items = [
        _item("q-ok", STRONG),
        _item("q-short", WEAK_SHORT),
        _item("q-empty", ""),
        _item("q-long", WEAK_LONG_NO_KW),
        _item("q-pending", "还没做", status="pending"),
        _item("q-failed", "跑挂了", status="failed"),
    ]
    r = s.scan(items)
    assert r["total_done"] == 4
    assert r["weak"] == 3
    assert [w["id"] for w in r["weak_items"]] == ["q-short", "q-empty", "q-long"]
    assert r["why_counts"] == {"empty": 1, "short": 0, "no_keyword": 1, "both": 1}
    assert r["missing_totals"]["rc"] == 3


def test_since_filter():
    items = [_item("q-old", WEAK_SHORT, closed="2026-12-05T10:00:00"),
             _item("q-new", STRONG, closed="2026-12-07T10:00:00")]
    r = s.scan(items, since="2026-12-07")
    assert r["total_done"] == 1 and r["weak"] == 0


def test_all_weak_listed_no_silent_truncation():
    items = [_item(f"q-{i}", "") for i in range(1, 8)] + [_item("q-ok", STRONG)]
    r = s.scan(items)
    assert r["weak"] == 7
    assert len(r["weak_items"]) == 7
    text = s.format_text(r)
    assert text.count("WEAK q-") == 7


# ---------------------------------------------------------------- CLI 与退出码
def test_main_clean_queue_rc0(tmp_path, capsys):
    path = _queue(tmp_path, [_item("q-1", STRONG)])
    assert s.main(["--queue", str(path)]) == 0
    out = capsys.readouterr().out
    assert "weak=0" in out


def test_main_weak_queue_rc1_and_prints_id(tmp_path, capsys):
    path = _queue(tmp_path, [_item("q-1", WEAK_SHORT), _item("q-2", "")]
                  + [_item("q-3", STRONG)])
    assert s.main(["--queue", str(path)]) == 1
    out = capsys.readouterr().out
    assert "WEAK q-1" in out and "WEAK q-2" in out
    assert "WEAK q-3" not in out
    assert "(空 note)" in out


def test_main_json_payload(tmp_path, capsys):
    path = _queue(tmp_path, [_item("q-1", WEAK_SHORT)])
    assert s.main(["--queue", str(path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["rc"] == 1
    assert payload["weak"] == 1
    assert payload["weak_items"][0]["id"] == "q-1"
    assert payload["weak_items"][0]["note"] == WEAK_SHORT


def test_main_unreadable_queue_rc2(tmp_path, capsys):
    assert s.main(["--queue", str(tmp_path / "nope.json")]) == 2
    assert "rc=2" in capsys.readouterr().err


def test_main_bad_structure_rc2(tmp_path, capsys):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    assert s.main(["--queue", str(path)]) == 2
    assert "rc=2" in capsys.readouterr().err


def test_main_non_object_item_rc2(tmp_path, capsys):
    path = _queue(tmp_path, [{"id": "q-1", "status": "done"}])
    data = json.loads(path.read_text(encoding="utf-8"))
    data["items"].append("oops")
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert s.main(["--queue", str(path)]) == 2


@pytest.mark.parametrize("args", [["--min-chars", "-1"], ["--since", "12-07"]])
def test_main_bad_args_rc2(args, capsys):
    assert s.main(args) == 2
    assert "rc=2" in capsys.readouterr().err


def test_main_writes_report(tmp_path):
    path = _queue(tmp_path, [_item("q-1", WEAK_SHORT)])
    rep = tmp_path / "rep.md"
    assert s.main(["--queue", str(path), "--report", str(rep)]) == 1
    text = rep.read_text(encoding="utf-8")
    assert "weak **1**" in text
    assert "q-1" in text and "已修复" in text


# ---------------------------------------------------------------- q-849 journal 反查
JOURNAL_STRONG = ("新增 tests/test_x.py 12 例，pytest 12 passed；真机 rc=0；"
                  "证据=报告已落盘；提交 8f95650 已推送远端，报告 reports/x.md")


def test_journal_check_off_by_default():
    """没开 --journal：recovery 留空，不猜。"""
    jc = s.journal_check("q-1", None)
    assert jc["recovery"] == "" and jc["journal_grade"] == ""


def test_journal_stronger_detail_recovers():
    """q-833 只留了「已修复」，journal 的 done detail 还有提交号+测试 → 可反查恢复。"""
    details = {"q-1": JOURNAL_STRONG}
    jc = s.journal_check("q-1", details, note=WEAK_SHORT)
    assert jc["recovery"] == "recoverable"
    assert jc["journal_grade"] == "strong"
    assert jc["journal_same_as_note"] is False
    r = s.scan([_item("q-1", WEAK_SHORT)], journal_details=details)
    row = r["weak_items"][0]
    assert row["recovery"] == "recoverable" and row["journal_len"] > row["length"]
    assert r["recovery_counts"]["recoverable"] == 1
    assert r["recovery_counts"]["true_weak"] == 0
    assert r["recovery_counts"]["longer"] == 1


def test_journal_missing_row_is_true_weak():
    r = s.scan([_item("q-1", WEAK_SHORT)], journal_details={})
    row = r["weak_items"][0]
    assert row["recovery"] == "true_weak" and row["journal_grade"] == "none"
    assert r["recovery_counts"]["true_weak"] == 1


def test_journal_detail_also_weak_is_true_weak():
    """journal 记的也是同一句结论 → 不是覆盖丢证据，是真弱。"""
    details = {"q-1": "自检通过：add 已自动落 journal，本条关闭"}
    r = s.scan([_item("q-1", WEAK_SHORT)], journal_details=details)
    row = r["weak_items"][0]
    assert row["recovery"] == "true_weak" and row["journal_grade"] == "weak"


def test_journal_same_text_flagged_not_counted_as_longer():
    """note 只触发长度闸门（原文有提交号），journal 同文 → 可恢复但标「同文」。"""
    note = "新增 tests/test_auth.py 37 例；pytest 37 passed；提交 8f95650"
    r = s.scan([_item("q-1", note)], journal_details={"q-1": note})
    row = r["weak_items"][0]
    assert row["recovery"] == "recoverable"
    assert row["journal_same_as_note"] is True
    assert r["recovery_counts"]["same"] == 1
    assert r["recovery_counts"]["longer"] == 0


def test_journal_last_done_wins_strong_then_weak(tmp_path):
    """同一 id 两次 done：后一次弱 → 真弱（只认最后一次，不能拿早先的强证据充数）。"""
    jp = _journal(tmp_path, [
        _done_row("q-1", JOURNAL_STRONG, ts="2026-12-07T10:00:00"),
        _done_row("q-1", "又改了一版，先这样", ts="2026-12-07T11:00:00"),
    ])
    payload, bad = s._read_jsonl(jp)
    details = s._journal_done_details(payload)
    assert details["q-1"] == "又改了一版，先这样"
    r = s.scan([_item("q-1", WEAK_SHORT)], journal_details=details)
    assert r["weak_items"][0]["recovery"] == "true_weak"


def test_journal_last_done_wins_weak_then_strong(tmp_path):
    jp = _journal(tmp_path, [
        _done_row("q-1", "自检通过", ts="2026-12-07T10:00:00"),
        _done_row("q-1", JOURNAL_STRONG, ts="2026-12-07T11:00:00"),
    ])
    payload, _ = s._read_jsonl(jp)
    details = s._journal_done_details(payload)
    r = s.scan([_item("q-1", WEAK_SHORT)], journal_details=details)
    assert r["weak_items"][0]["recovery"] == "recoverable"
    assert r["weak_items"][0]["journal_grade"] == "strong"


def test_cli_journal_json_counts_and_rc_unchanged(tmp_path, capsys):
    qp = _queue(tmp_path, [_item("q-1", WEAK_SHORT), _item("q-2", "无证据")])
    jp = _journal(tmp_path, [_done_row("q-1", JOURNAL_STRONG)])
    before = jp.read_bytes()
    assert s.main(["--queue", str(qp), "--journal", str(jp), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["rc"] == 1  # 有 weak 仍 rc=1，反查不改 rc
    assert payload["journal_enabled"] is True
    assert payload["recovery_counts"]["recoverable"] == 1
    assert payload["recovery_counts"]["true_weak"] == 1
    assert jp.read_bytes() == before  # 不写 journal


def test_cli_journal_bad_lines_skipped(tmp_path, capsys):
    """并发追加把一行劈成两半：跳过、计数，不影响判定与 rc。"""
    qp = _queue(tmp_path, [_item("q-1", WEAK_SHORT)])
    jp = _journal(tmp_path, [_done_row("q-1", JOURNAL_STRONG)],
                  raw_extra='{"ts": "2026-12-07T10:00:0')
    assert s.main(["--queue", str(qp), "--journal", str(jp), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["journal_bad_lines"] == 1
    assert payload["recovery_counts"]["recoverable"] == 1


def test_cli_journal_missing_file_warns_rc_same(tmp_path, capsys):
    qp = _queue(tmp_path, [_item("q-1", WEAK_SHORT)])
    assert s.main(["--queue", str(qp), "--journal", str(tmp_path / "nope.jsonl")]) == 1
    err = capsys.readouterr().err
    assert "WARN journal 不存在" in err


def test_cli_journal_flag_uses_default_path(tmp_path, capsys, monkeypatch):
    """裸 `--journal` 读默认路径（这里把它指向临时文件，避免读真仓库日志）。"""
    qp = _queue(tmp_path, [_item("q-1", WEAK_SHORT)])
    jp = _journal(tmp_path, [_done_row("q-1", JOURNAL_STRONG)])
    monkeypatch.setattr(s, "JOURNAL_PATH", jp)
    assert s.main(["--queue", str(qp), "--journal"]) == 1
    out = capsys.readouterr().out
    assert "可反查恢复" in out and "真弱=0" in out


def test_cli_journal_text_marks_recovery_and_summary(tmp_path, capsys):
    qp = _queue(tmp_path, [_item("q-1", WEAK_SHORT), _item("q-2", "自检通过")])
    jp = _journal(tmp_path, [_done_row("q-1", JOURNAL_STRONG),
                             _done_row("q-2", "自检通过")])
    assert s.main(["--queue", str(qp), "--journal", str(jp)]) == 1
    out = capsys.readouterr().out
    assert "反查=可反查恢复" in out and "反查=真弱" in out
    assert "真弱=1" in out and "可反查恢复=1" in out


def test_report_two_columns_and_counts(tmp_path):
    qp = _queue(tmp_path, [_item("q-1", WEAK_SHORT), _item("q-2", "自检通过")])
    jp = _journal(tmp_path, [_done_row("q-1", JOURNAL_STRONG),
                             _done_row("q-2", "自检通过")])
    rep = tmp_path / "rep.md"
    assert s.main(["--queue", str(qp), "--journal", str(jp), "--report", str(rep)]) == 1
    text = rep.read_text(encoding="utf-8")
    assert "可反查恢复" in text and "真弱" in text
    assert "可反查恢复 **1**" in text and "真弱 **1**" in text
    assert "| 反查 |" in text
    assert s.main(["--queue", str(qp), "--report", str(rep)]) == 1
    assert "| 反查 |" not in rep.read_text(encoding="utf-8")  # 不开 --journal 不多列
