"""tests/test_cost_column_audit.py — 成本列口径巡检（q-217）。

守四件事：

1. 硬证据优先：文件里写着 `0.00272` 才算「未重跑」；只有表头「27.2bp 后」是「待确认」
   ——新报告也用它表示「27.2bp/轮买卖 = 13.615bp/单位」，硬判会误伤。
2. 同一张表里出现 `13.615`/`13.6bp` 列时，27.2 列是对照列，不算该表还在用旧乘子。
3. json 里 cost 常量 0.00272 → 未重跑、0.0013615 → 已重跑、两者都有 → 混用。
4. CLI `--report` 产出六个分区；`--strict` 有未重跑时 rc=1。

全部走 tmp 目录，不读真实 reports/（并发 tick 正在改它）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cost_column_audit_under_test",
                                               ROOT / "ops" / "cost_column_audit.py")
cca = importlib.util.module_from_spec(_spec)
# dataclass 在 3.14 上要能在 sys.modules 里找到自己的 __dict__ 才能解析注解
sys.modules["cost_column_audit_under_test"] = cca
_spec.loader.exec_module(cca)


def _md(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


OLD_TABLE = """# 旧报告

| 窗口 | 双边换手 | 27.2bp 后 | 16bp 后 |
|---|---|---|---|
| 参照窗 | 33.42 | +0.83% | +3.27% |
"""

NEW_TABLE = """# 新报告

| 窗口 | 13.615bp 后 | 打平点 bp |
|---|---|---|
| 参照窗 | +3.79% | 26.1 |
"""

BOTH_TABLE = """# 对照表

| 窗口 | 13.6bp 后 | 27.2bp 后（旧双计） |
|---|---|---|
| 参照窗 | +3.79% | +0.83% |
"""


def test_header_only_is_ambiguous_not_stale(tmp_path: Path):
    path = _md(tmp_path / "old.md", OLD_TABLE)
    verdict = cca.audit_markdown(path)
    assert verdict.verdict == "待确认"
    assert verdict.old == 0 and verdict.confirm == 1
    assert any(h.verdict == "待确认" and "27.2bp" in h.column for h in verdict.hits)


def test_00272_in_body_is_hard_stale(tmp_path: Path):
    path = _md(tmp_path / "old.md", OLD_TABLE + "\n> 成本常量 0.00272/单位\n")
    verdict = cca.audit_markdown(path)
    assert verdict.verdict == "未重跑"
    assert verdict.old == 1 and verdict.confirm == 0


def test_new_unit_column_wins(tmp_path: Path):
    path = _md(tmp_path / "new.md", NEW_TABLE)
    verdict = cca.audit_markdown(path)
    assert verdict.verdict == "已重跑"
    assert verdict.new == 1 and verdict.old == 0


def test_old_column_kept_as_reference_when_new_column_present(tmp_path: Path):
    path = _md(tmp_path / "both.md", BOTH_TABLE)
    verdict = cca.audit_markdown(path)
    assert verdict.verdict == "已重跑"
    assert any(h.verdict == "对照" for h in verdict.hits)


def test_json_old_constant_is_stale(tmp_path: Path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"unit_cost": 0.00272, "nav": 1.0}), encoding="utf-8")
    verdict = cca.audit_json(path)
    assert verdict.verdict == "未重跑" and verdict.old == 1
    assert "0.00272" in verdict.hits[0].evidence


def test_json_new_constant_is_rerun(tmp_path: Path):
    path = tmp_path / "new.json"
    path.write_text(json.dumps({"unit_cost": 0.0013615}), encoding="utf-8")
    verdict = cca.audit_json(path)
    assert verdict.verdict == "已重跑" and verdict.new == 1


def test_json_both_constants_is_mixed(tmp_path: Path):
    path = tmp_path / "mix.json"
    path.write_text(json.dumps({"old": 0.00272, "new": 0.0013615}), encoding="utf-8")
    verdict = cca.audit_json(path)
    assert verdict.verdict == "混用"
    assert {h.verdict for h in verdict.hits} == {"混用", "已重跑"}


def test_report_has_all_sections_and_strict_rc(tmp_path: Path):
    reports = tmp_path / "reports"
    reports.mkdir()
    _md(reports / "a_old.md", OLD_TABLE)
    _md(reports / "b_new.md", NEW_TABLE)
    (reports / "c_old.json").write_text(json.dumps({"unit_cost": 0.00272}), encoding="utf-8")
    out = tmp_path / "audit.md"
    rc = cca.main(["--reports", str(reports), "--report", str(out), "--strict"])
    text = out.read_text(encoding="utf-8")
    assert rc == 1
    for section in ("## 结论", "## 逐表判定", "## 未重跑清单", "## 待确认清单", "## 判据与边界"):
        assert section in text
    assert "`c_old.json`" in text


NEW_NOTE = (
    "\n> 口径注记（q-226）：本表 27.2bp/轮买卖 = 13.615bp/单位 Σ|Δw|"
    "（0.0013615，q-190 现状口径）。\n"
)
OLD_NOTE = (
    "\n> 口径注记（q-226）：本表 27.2bp 是旧乘子口径——0.00272 直接乘在双边 Σ|Δw| 上"
    "（实收 54.4bp/轮买卖，翻倍），需重跑。\n"
)
REF_NOTE = (
    "\n> 口径注记（q-226）：本表 27.2bp 是对照基准的旧单位口径"
    "（0.00272/单位 Σ|Δw| = 54.4bp/轮买卖），只做差值对比。\n"
)


def test_note_new_resolves_ambiguous_column(tmp_path: Path):
    path = _md(tmp_path / "n.md", OLD_TABLE + NEW_NOTE)
    verdict = cca.audit_markdown(path)
    assert verdict.note == "已重跑"
    assert verdict.verdict == "已重跑" and verdict.confirm == 0 and verdict.new == 1


def test_note_old_charged_is_stale(tmp_path: Path):
    path = _md(tmp_path / "o.md", OLD_TABLE + OLD_NOTE)
    verdict = cca.audit_markdown(path)
    assert verdict.note == "未重跑" and verdict.verdict == "未重跑"
    assert verdict.old == 1 and verdict.confirm == 0


def test_note_old_ref_beats_hard_00272(tmp_path: Path):
    """注记写「对照基准」时，正文的 0.00272 字面不能把它打成未重跑。"""
    path = _md(tmp_path / "r.md", OLD_TABLE + REF_NOTE)
    verdict = cca.audit_markdown(path)
    assert verdict.note == "对照" and verdict.verdict == "仅对照"
    assert verdict.old == 0 and verdict.confirm == 0
    assert any(h.verdict == "对照" for h in verdict.hits)


def test_note_absent_keeps_ambiguous(tmp_path: Path):
    path = _md(tmp_path / "a.md", OLD_TABLE + "\n> 与成本无关的脚注 27.2bp 口径不同\n")
    verdict = cca.audit_markdown(path)
    assert verdict.note == "" and verdict.verdict == "待确认"


def test_report_lists_notes_and_zero_confirm(tmp_path: Path):
    reports = tmp_path / "reports"
    reports.mkdir()
    _md(reports / "a.md", OLD_TABLE + NEW_NOTE)
    _md(reports / "b.md", OLD_TABLE + OLD_NOTE)
    out = tmp_path / "audit.md"
    assert cca.main(["--reports", str(reports), "--report", str(out), "--strict"]) == 1
    text = out.read_text(encoding="utf-8")
    assert "## 口径注记（q-NNN，表头 27.2 的一句话定性）" in text
    assert "| — | 无 | — | 没有歧义列 |" in text
    assert text.count("`a.md`") >= 1 and "`b.md`" in text


NORERUN_NOTE = (
    "\n> 口径注记（q-301，定性）：本文件本轮不重跑、不新增 13.615bp 列（无生成器）；"
    "本表 27.2bp 列只作**旧乘子·对照**读，不可当现状成本。\n"
)


def test_note_unrerunnable_counts_as_reference(tmp_path: Path):
    """没有生成器、只能「不重跑」的表判对照，而不是继续挂在未重跑清单上（q-302）。"""
    path = _md(tmp_path / "ng.md", OLD_TABLE + NORERUN_NOTE)
    verdict = cca.audit_markdown(path)
    assert verdict.note == cca.NOTE_NOGEN
    assert verdict.verdict == "仅对照" and verdict.old == 0 and verdict.confirm == 0
    assert any(h.verdict in ("对照", cca.NOTE_NOGEN) for h in verdict.hits)


def test_later_note_overrides_earlier_charged_note(tmp_path: Path):
    """同一文件里 q-226 判过「未重跑」，后来 q-301 补「不重跑」→ 以后写的为准。"""
    path = _md(tmp_path / "late.md", OLD_TABLE + OLD_NOTE + NORERUN_NOTE)
    verdict = cca.audit_markdown(path)
    assert verdict.note == cca.NOTE_NOGEN and verdict.verdict == "仅对照"


def test_note_sentinel_is_not_fixed_to_q226(tmp_path: Path):
    """注记不一定由 q-226 写；别的批次补的 `口径注记（q-NNN）` 一样要认。"""
    path = _md(tmp_path / "any.md", OLD_TABLE + "\n> 口径注记（q-310）：本表 13.615bp/单位，已重跑。\n")
    verdict = cca.audit_markdown(path)
    assert verdict.note == "已重跑" and verdict.new == 1 and verdict.confirm == 0
