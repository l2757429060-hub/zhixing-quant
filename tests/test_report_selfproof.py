"""tests/test_report_selfproof.py — 生件自证合账（q-780）

钉死四件事：

1. 快照口径：journal 末尾没有换行的半行要被丢掉（并发追加写到一半时也要一致）；
2. 一致：生件由生成器刚产出 → 合账 rc=0；
3. 脱钩：生件数字被改小 / journal 在生件生成后又追加 → rc=1，
   点名文件与落后条数（落后 = 读数 − 报告）；
4. 缺表：删掉一个小标题 → rc=2；registry 为空 → rc=2（无注册件）。
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATOR = ROOT / "scripts" / "journal_push_proof_audit.py"

PUSH_OK = {
    "ts": "2026-12-08T02:00:05", "actor": "push_guard", "task": "",
    "action": "push", "target": "github:main",
    "detail": "直连推送成功 local abc12345 → remote def67890（tree 一致）",
}
PUSH_OK2 = {**PUSH_OK, "ts": "2026-12-08T02:05:05",
            "detail": "直连推送成功 local bcd12345 → remote efg67890（tree 一致）"}
EVT_OK = "EVT=claim by=tick:q-301 id=q-301 rc=0 at=2026-12-08T02:00:00"
TORN = '{"ts": "2026-12-08T02:00:09", "action": "note"'


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod           # dataclass 需要能在 sys.modules 里找到所属模块
    spec.loader.exec_module(mod)
    return mod


mod = _load("report_selfproof_under_test", "ops/report_selfproof.py")
ENTRY = mod.REGISTRY[0]


def _write_journal(path: Path, pushes: int = 1) -> Path:
    rows = [json.dumps(PUSH_OK, ensure_ascii=False)]
    if pushes >= 2:
        rows.append(json.dumps(PUSH_OK2, ensure_ascii=False))
    rows += [EVT_OK, TORN]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _fresh_report(journal: Path, md: Path) -> Path:
    """用真生成器产出与读数一致的生件（验证夹具不是手写的）。"""
    proc = subprocess.run(
        [sys.executable, str(GENERATOR), "--journal", str(journal), "--md-out", str(md)],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    assert md.exists()
    return md


def test_snapshot_journal_drops_partial_tail(tmp_path: Path):
    src = tmp_path / "torn_journal.jsonl"
    src.write_bytes(b'{"a": 1}\n{"b": 2}\n{"c": 3')      # 最后一行写到一半
    out = tmp_path / "snap.jsonl"
    info = mod.snapshot_journal(src, out)
    assert out.read_bytes() == b'{"a": 1}\n{"b": 2}\n'
    assert info["lines"] == 2


def test_snapshot_journal_keeps_complete_lines(tmp_path: Path):
    src = tmp_path / "ok.jsonl"
    src.write_bytes(b'{"a": 1}\n{"b": 2}\n')
    out = tmp_path / "snap.jsonl"
    mod.snapshot_journal(src, out)
    assert out.read_bytes() == b'{"a": 1}\n{"b": 2}\n'


def test_check_entry_ok_on_fresh_report(tmp_path: Path):
    journal = _write_journal(tmp_path / "j.jsonl")
    md = _fresh_report(journal, tmp_path / "report.md")
    res = mod.check_entry(ENTRY, journal, python=sys.executable, root=ROOT, report=md)
    assert res["rc"] == 0 and res["status"] == "ok"
    assert res["issues"] == []


def test_check_entry_detects_tampered_number_and_reports_lag(tmp_path: Path):
    journal = _write_journal(tmp_path / "j.jsonl")
    md = _fresh_report(journal, tmp_path / "report.md")
    text = md.read_text(encoding="utf-8")
    assert "| push 记录 | 1 |" in text
    # 把报告里的 push 记录改大到 2：报告超前读数 1 条（lag = -1）
    md.write_text(text.replace("| push 记录 | 1 |", "| push 记录 | 2 |", 1), encoding="utf-8")
    res = mod.check_entry(ENTRY, journal, python=sys.executable, root=ROOT, report=md)
    assert res["rc"] == 1 and res["status"] == "drift"
    row = next(i for i in res["issues"] if i["row"] == "push 记录")
    assert row["have"] == 2 and row["want"] == 1 and row["lag"] == -1


def test_check_entry_lags_when_journal_appends_after_report(tmp_path: Path):
    """最贴近现场的形态：生件生成后 journal 又追加，报告必然落后。"""
    journal = _write_journal(tmp_path / "j.jsonl", pushes=1)
    md = _fresh_report(journal, tmp_path / "report.md")
    # 生成之后又来了一条 push
    journal.write_text(journal.read_text(encoding="utf-8")
                       + json.dumps(PUSH_OK2, ensure_ascii=False) + "\n", encoding="utf-8")
    res = mod.check_entry(ENTRY, journal, python=sys.executable, root=ROOT, report=md)
    assert res["rc"] == 1
    row = next(i for i in res["issues"] if i["row"] == "push 记录")
    assert row["lag"] == 1                       # 读数 2 / 报告 1 → 落后 1 条
    assert res["lag"] == row["lag"]


def test_check_entry_missing_table_is_rc2(tmp_path: Path):
    journal = _write_journal(tmp_path / "j.jsonl")
    md = _fresh_report(journal, tmp_path / "report.md")
    text = md.read_text(encoding="utf-8")
    md.write_text(text.replace("## 总数", "## （表被删了）", 1), encoding="utf-8")
    res = mod.check_entry(ENTRY, journal, python=sys.executable, root=ROOT, report=md)
    assert res["rc"] == 2 and res["status"] == "unjudgeable"
    assert any("总数" in m for m in res["missing"])


def test_check_entry_missing_report_is_rc2(tmp_path: Path):
    journal = _write_journal(tmp_path / "j.jsonl")
    res = mod.check_entry(ENTRY, journal, python=sys.executable, root=ROOT,
                          report=tmp_path / "nope.md")
    assert res["rc"] == 2
    assert any("报告不存在" in m for m in res["missing"])


def test_aggregate_empty_registry_is_rc2():
    out = mod.aggregate([], "data/logs/journal.jsonl", python=sys.executable, root=ROOT)
    assert out["rc"] == 2
    assert "无注册件" in out["reason"]


def test_aggregate_rc1_names_report_and_lag(tmp_path: Path):
    journal = _write_journal(tmp_path / "j.jsonl", pushes=1)
    md = _fresh_report(journal, tmp_path / "report.md")
    text = md.read_text(encoding="utf-8")
    md.write_text(text.replace("| push 记录 | 1 |", "| push 记录 | 0 |", 1), encoding="utf-8")
    entry = dataclasses.replace(ENTRY, report=str(md))
    out = mod.aggregate([entry], journal, python=sys.executable, root=ROOT)
    assert out["rc"] == 1 and out["reason"] == "有生件脱钩"
    line = mod._entry_one_liner(out["results"][0])
    assert "report.md" in line and "落后 1 条" in line


def test_parse_verify_output_extracts_lag():
    text = ("VERIFY MISMATCH：总数｜push 记录：报告 992 ≠ 读数 997\n"
            "VERIFY MISSING：缺表：总数（找不到小标题 ## 总数）\n")
    issues, missing = mod.parse_verify_output(text)
    assert issues[0]["row"] == "push 记录" and issues[0]["lag"] == 5
    assert missing and "缺表" in missing[0]


# ---------------------------------------------------------------- q-798：stale / drift


def test_stale_when_only_journal_appends_names_lag_from_snapshot_row(tmp_path: Path):
    """仅追加（空白行）→ 表格数字不变，只是那一帧之后账本又长了 → stale，点名落后 N 行。"""
    journal = _write_journal(tmp_path / "j.jsonl")
    md = _fresh_report(journal, tmp_path / "report.md")
    journal.write_text(journal.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    res = mod.check_entry(ENTRY, journal, python=sys.executable, root=ROOT, report=md)
    assert res["rc"] == 1 and res["status"] == "stale"
    assert res["lag"] == 2 and res["lag_row"] == "journal 总行"
    assert res["tables_consistent"] is True and res["replayed_frame"] == 3
    line = mod._entry_one_liner(res)
    assert "报告过期" in line and "落后 2 条" in line and "重跑生成器" in line
    assert "被改" not in line


def test_drift_when_table_number_tampered_even_if_frame_is_current(tmp_path: Path):
    """帧没落后，但按自报帧重放出来的数字与生件不同 → drift，不能算过期。"""
    journal = _write_journal(tmp_path / "j.jsonl")
    md = _fresh_report(journal, tmp_path / "report.md")
    text = md.read_text(encoding="utf-8")
    md.write_text(text.replace("| push 记录 | 1 |", "| push 记录 | 3 |", 1), encoding="utf-8")
    res = mod.check_entry(ENTRY, journal, python=sys.executable, root=ROOT, report=md)
    assert res["rc"] == 1 and res["status"] == "drift"
    assert res["lag"] == 0 and res["tables_consistent"] is False
    line = mod._entry_one_liner(res)
    assert "表格数字被改" in line and "报告过期" not in line


def test_stale_and_drift_both_reported(tmp_path: Path):
    """落后 + 数字被改 → 双报：既点名落后 N 行，也点名哪一行数字对不上。"""
    journal = _write_journal(tmp_path / "j.jsonl")
    md = _fresh_report(journal, tmp_path / "report.md")
    text = md.read_text(encoding="utf-8")
    md.write_text(text.replace("| push 记录 | 1 |", "| push 记录 | 3 |", 1), encoding="utf-8")
    journal.write_text(journal.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    res = mod.check_entry(ENTRY, journal, python=sys.executable, root=ROOT, report=md)
    assert res["rc"] == 1 and res["status"] == "stale_drift"
    assert res["lag"] == 2 and res["tables_consistent"] is False
    line = mod._entry_one_liner(res)
    assert "两处都坏" in line and "落后 2 条" in line and "push 记录" in line


def test_lag_prefers_snapshot_row_then_falls_back_to_push_row():
    issues = [
        {"table": "读数快照", "row": "journal 总行", "have": 10, "want": 12, "lag": 2},
        {"table": "总数", "row": "push 记录", "have": 5, "want": 6, "lag": 1},
    ]
    assert mod.pick_lag(issues, ENTRY) == (2, "journal 总行")
    # 有快照行但没有 journal 总行（例如只有有效行/字节不一致）→ 回退 push 记录
    only_push = [issues[1]]
    assert mod.pick_lag(only_push, ENTRY) == (1, "push 记录")


def test_frame_missing_uses_issue_rows(tmp_path: Path):
    """生件没有自报帧（旧格式）→ 落后条数退回 verify 吐出的行（快照行优先），
    纯「无快照行才回退 push 记录」由 test_lag_prefers_snapshot_row_then_falls_back_to_push_row 钉住。"""
    journal = _write_journal(tmp_path / "j.jsonl", pushes=1)
    md = _fresh_report(journal, tmp_path / "report.md")
    journal.write_text(journal.read_text(encoding="utf-8")
                       + json.dumps(PUSH_OK2, ensure_ascii=False) + "\n", encoding="utf-8")
    entry = dataclasses.replace(ENTRY, frame_rx=None)
    res = mod.check_entry(entry, journal, python=sys.executable, root=ROOT, report=md)
    assert res["rc"] == 1 and res["lag_row"] == "journal 总行" and res["lag"] == 1
    assert res["replayed_frame"] is None


def test_parse_table_ints_reads_section_labels(tmp_path: Path):
    text = ("## 总数\n\n| 项 | 条数 |\n|---|---|\n| push 记录 | 1 | 100% |\n"
            "| **无 sha** | 0 | 0.0% |\n\n## 附录\n\n| 写法 | 条数 |\n|---|---|\n| v1 | — |\n")
    got = mod.parse_table_ints(text)
    assert got[("总数", "push 记录")] == 1
    assert got[("总数", "无 sha")] == 0
    assert ("附录", "v1") not in got
