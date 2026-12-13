"""q-868 journal done detail 与 queue note 逐字一致率：四类分类与占比口径。

覆盖验收要求的四类样本（逐字相同 / journal 更长 / journal 更短 / 无 journal 行），
外加「更短」的两种成因（上限截断前缀回声 vs 真分歧）、last-done 取行规则、
坏行跳过、占比分母口径、独立副本判定与端到端 rc。
"""
from __future__ import annotations

import importlib.util
import json

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "journal_echo_ratio.py"
REAL_QUEUE = ROOT / "ops" / "queue.json"
REAL_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"


def _load():
    spec = importlib.util.spec_from_file_location("journal_echo_ratio_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


jer = _load()


# ---------------------------------------------------------------- 分类

def test_classify_four_kinds():
    note = "证据见 repo，commit abc"
    assert jer.classify(note, note) == jer.K_IDENTICAL
    assert jer.classify(note, note + "，补一句") == jer.K_LONGER
    assert jer.classify(note, note[:-3]) == jer.K_SHORTER
    assert jer.classify(note, None) == jer.K_NONE


def test_classify_empty_note():
    assert jer.classify("", "") == jer.K_IDENTICAL
    assert jer.classify("", "x") == jer.K_LONGER


def test_shorter_subtype_truncated_vs_divergent():
    note = "A" * 500
    assert jer.shorter_subtype(note, note[:400], cap=400) == jer.SUB_TRUNCATED
    # 长度到顶但不是前缀 → 真分歧（不是截断）
    assert jer.shorter_subtype(note, "B" * 400, cap=400) == jer.SUB_DIVERGENT
    # 没到顶 → 真分歧
    assert jer.shorter_subtype(note, note[:120], cap=400) == jer.SUB_DIVERGENT


# ---------------------------------------------------------------- 取行规则

def _row(ts, target, task, detail, action="done"):
    return {"ts": ts, "target": target, "task": task, "action": action, "detail": detail}


def test_index_last_done_prefers_target_and_last_ts():
    rows = [
        _row("2026-12-08T01:00:00", "q-1", "q-1", "first"),
        _row("2026-12-08T02:00:00", "q-1", "q-1", "second"),
        _row("2026-12-08T03:00:00", "q-2", "q-9", "by-target"),   # 本 tick 做了别的号
        _row("2026-12-08T04:00:00", "q-9", "q-9", "by-task"),
        _row("2026-12-08T05:00:00", None, "q-3", "no-target"),
        {"ts": "2026-12-08T06:00:00", "action": "claim", "target": "q-1", "detail": "x"},
        {"ts": "2026-12-08T07:00:00", "action": "done", "target": "q-4", "detail": None},
    ]
    last, seen = jer.index_last_done(rows)
    assert seen == 5      # 只数 action=done 且 detail 是字符串的行

    assert last["q-1"]["detail"] == "second"
    assert last["q-2"]["detail"] == "by-target"
    assert last["q-9"]["detail"] == "by-task"
    assert last["q-3"]["detail"] == "no-target"
    assert "q-4" not in last


# ---------------------------------------------------------------- 合成端到端

def _write_inputs(tmp, notes, details, extra_journal_lines=()):
    items = [{"id": f"q-{i:03d}", "status": "done", "note": note}
             for i, note in enumerate(notes)]
    queue = tmp / "queue.json"
    queue.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")
    journal = tmp / "journal.jsonl"
    lines = []
    for i, detail in enumerate(details):
        if detail is None:
            continue
        lines.append(json.dumps({"ts": f"2026-12-0{i}T00:00:00", "target": f"q-{i:03d}",
                                 "task": f"q-{i:03d}", "action": "done", "detail": detail},
                                ensure_ascii=False))
    lines.extend(extra_journal_lines)
    journal.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return queue, journal


def test_four_kinds_and_shares(tmp_path):
    notes = ["same text", "long enough note for cap", "tiny", "lost"]
    details = ["same text", "long enough note for cap extra", "tin", None]
    queue, journal = _write_inputs(tmp_path, notes, details)
    res = jer.build_analysis(queue, journal)
    c = res["counts"]
    assert c[jer.K_IDENTICAL] == 1
    assert c[jer.K_NONE] == 1      # 只有 dddd 那行没写
    assert c[jer.K_SHORTER] == 1
    assert c[jer.K_LONGER] == 1
    assert sum(res["shares"].values()) == pytest.approx(1.0, abs=1e-9)


def test_share_denominators(tmp_path):
    # 4 条：1 相同 / 1 更长 / 1 更短 / 1 无行 → 有行分母 3
    notes = ["a", "bb", "ccc", "dddd"]
    details = ["a", "bb extra", "c", None]
    queue, journal = _write_inputs(tmp_path, notes, details)
    res = jer.build_analysis(queue, journal)
    assert res["meta"]["queue_done"] == 4
    assert res["metrics"]["with_journal"] == 3
    assert res["shares"][jer.K_NONE] == pytest.approx(0.25)
    assert res["shares_with_journal"][jer.K_IDENTICAL] == pytest.approx(0.3333, abs=1e-4)


def test_truncation_detected_and_verdict_false(tmp_path):
    # detail 最长 = 400，其中一条恰为 400 且是 note 前缀
    note_long = "A" * 500
    notes = [note_long, "short"]
    details = [note_long[:400], "short"]
    queue, journal = _write_inputs(tmp_path, notes, details)
    res = jer.build_analysis(queue, journal)
    assert res["meta"]["detail_cap"] == 400
    assert res["shorter_subtype"]["counts"][jer.SUB_TRUNCATED] == 1
    assert res["verdict"]["independent_copy"] is False
    assert "仅能覆盖" in res["verdict"]["reverse_lookup_scope"] or \
        "只能覆盖" in res["verdict"]["reverse_lookup_scope"]
    assert res["metrics"]["tail_loss_chars"] == 100


def test_all_identical_is_independent(tmp_path):
    notes = ["a", "bb", "ccc"]
    details = ["a", "bb", "ccc"]
    queue, journal = _write_inputs(tmp_path, notes, details)
    res = jer.build_analysis(queue, journal)
    assert res["counts"][jer.K_IDENTICAL] == 3
    assert res["verdict"]["independent_copy"] is True
    assert res["metrics"]["tail_loss_chars"] == 0


def test_bad_journal_lines_are_skipped(tmp_path):
    queue, journal = _write_inputs(tmp_path, ["a"], ["a"],
                                   extra_journal_lines=["{half-line", "not json at all"])
    res = jer.build_analysis(queue, journal)
    assert res["meta"]["journal_bad"] == 2
    assert res["counts"][jer.K_IDENTICAL] == 1


def test_render_contains_verdict(tmp_path):
    queue, journal = _write_inputs(tmp_path, ["a" * 500], ["a" * 400])
    res = jer.build_analysis(queue, journal)
    md = jer.render_md(res)
    assert "journal 不是 note 的独立第二副本" in md
    assert "截断在上限（前缀回声）" in md


def test_input_errors(tmp_path):
    with pytest.raises(jer.InputError):
        jer.build_analysis(tmp_path / "nope.json", tmp_path / "nope.jsonl")


def test_cli_rc_and_no_report(tmp_path):
    queue, journal = _write_inputs(tmp_path, ["a"], ["a"])
    assert jer.main(["--queue", str(queue), "--journal", str(journal), "--no-report"]) == 0
    assert jer.main(["--queue", str(tmp_path / "x.json"), "--journal", str(journal),
                     "--no-report"]) == 2


def test_empty_done_raises(tmp_path):
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps({"items": [{"id": "q-1", "status": "pending", "note": "x"}]},
                                ensure_ascii=False), encoding="utf-8")
    journal = tmp_path / "j.jsonl"
    journal.write_text("", encoding="utf-8")
    with pytest.raises(jer.InputError):
        jer.build_analysis(queue, journal)


# ---------------------------------------------------------------- 真数据

@pytest.mark.skipif(not (REAL_QUEUE.exists() and REAL_JOURNAL.exists()),
                    reason="队列或 journal 不在本机")
def test_real_data_verdict():
    res = jer.build_analysis(REAL_QUEUE, REAL_JOURNAL)
    assert res["meta"]["detail_cap"] == 400
    assert res["counts"][jer.K_LONGER] == 0
    assert sum(res["shares"].values()) == pytest.approx(1.0, abs=1e-9)
    assert res["verdict"]["independent_copy"] is False
    assert res["counts"][jer.K_NONE] > 0
    # 上限截断与真分歧要分开报，不能都记成「更短」
    assert res["shorter_subtype"]["counts"][jer.SUB_TRUNCATED] > 0
