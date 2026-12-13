"""tests/test_cost_tier_label_audit.py — 成本口径资金档位审计（q-484）

守两件事：
1. **判据本身**：把 13.6bp 当「现状」写、全文没有资金档位前提 → 红；写了 ≥50 万/小资金 → 不红；
   只提 16bp（成本假设）不算违规——它本来就不需要本金档位。
2. **不改历史**：审计只读，扫过的正文逐字节不变；`--strict` 才是闸门，默认 rc=0。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "cost_tier_label_audit_under_test", ROOT / "scripts" / "cost_tier_label_audit.py")
co = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(co)

CURRENT_NO_PREMISE = "> 主口径 13.6bp/单位 Σ|Δw|（现状 = 27.2bp/轮买卖）。\n"
CURRENT_WITH_PREMISE = (
    "> 主口径 13.6bp/单位 Σ|Δw|（现状 = 27.2bp/轮买卖）；仅适用于 ≥50 万本金（单笔 ≥16,667 元）。\n"
)
ASSUMPTION_ONLY = "> 成本假设 16bp（alpha_power 口径，折 32bp/轮买卖），与资金档位无关。\n"


def _write(dirp: Path, name: str, body: str) -> Path:
    p = dirp / name
    p.write_text(body, encoding="utf-8")
    return p


def test_flags_current_claim_without_capital_premise(tmp_path: Path):
    _write(tmp_path, "a.md", CURRENT_NO_PREMISE)
    rows = co.scan(tmp_path)
    summary = co.summarize(rows)
    assert summary["files_declare_current"] == 1
    assert summary["files_declare_current_without_premise"] == 1
    assert summary["red_files"] == ["a.md"]


def test_premise_line_clears_the_red_flag(tmp_path: Path):
    _write(tmp_path, "b.md", CURRENT_WITH_PREMISE)
    summary = co.summarize(co.scan(tmp_path))
    assert summary["files_declare_current"] == 1
    assert summary["files_declare_current_without_premise"] == 0


def test_small_capital_wording_also_counts_as_premise(tmp_path: Path):
    _write(tmp_path, "c.md", "现状 13.6bp/单位；小资金按最低 5 元佣金要重算。\n")
    summary = co.summarize(co.scan(tmp_path))
    assert summary["files_declare_current_without_premise"] == 0


def test_16bp_assumption_is_counted_but_not_red(tmp_path: Path):
    """16bp 是预算假设，不需要本金档位——只统计，不判红。"""
    _write(tmp_path, "d.md", ASSUMPTION_ONLY)
    rows = co.scan(tmp_path)
    summary = co.summarize(rows)
    assert summary["files_mention_16bp"] == 1
    assert summary["files_mention_13_6"] == 0
    assert summary["files_declare_current_without_premise"] == 0


def test_file_level_not_line_level(tmp_path: Path):
    """表头里的「13.6bp 后」列名算「当现状用」，但前提只要在文件里出现一次就清红。"""
    _write(tmp_path, "e.md",
           "| 频率 | 16bp 后 | 13.6bp 后 |\n|---|---|---|\n\n"
           "> 13.615bp/单位只在 ≥50 万本金下成立，小资金重算见 small_capital_breakeven。\n")
    summary = co.summarize(co.scan(tmp_path))
    assert summary["files_declare_current"] == 1
    assert summary["files_declare_current_without_premise"] == 0


def test_report_renders_list_and_template(tmp_path: Path):
    _write(tmp_path, "f.md", CURRENT_NO_PREMISE)
    rows = co.scan(tmp_path)
    text = co.build_report(co.summarize(rows), rows, tmp_path)
    assert "红名单" in text
    assert "`f.md`" in text
    assert "≥50 万" in text          # 模板本身就把前提写死
    assert co.TEMPLATE in text


def test_cli_strict_and_default_rc(tmp_path: Path):
    _write(tmp_path, "g.md", CURRENT_NO_PREMISE)
    json_out = tmp_path / "out.json"
    md_out = tmp_path / "out.md"
    assert co.main(["--reports", str(tmp_path), "--json", str(json_out), "--report", str(md_out)]) == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["summary"]["files_declare_current_without_premise"] == 1
    assert md_out.exists()
    # 闸门形态：新报告引用现状口径却没写前提 → rc=1
    assert co.main(["--reports", str(tmp_path), "--strict"]) == 1


def test_audit_is_read_only(tmp_path: Path):
    p = _write(tmp_path, "h.md", CURRENT_NO_PREMISE)
    before = p.read_bytes()
    co.main(["--reports", str(tmp_path)])
    assert p.read_bytes() == before, "审计不许改历史正文"


def test_missing_reports_dir_returns_two(tmp_path: Path):
    assert co.main(["--reports", str(tmp_path / "nope")]) == 2


def test_real_reports_smoke():
    """生产 reports/ 上是只读冒烟：扫得动、能出清单，且确实扫到 13.6bp 口径。"""
    rows = co.scan(co.DEFAULT_REPORTS)
    summary = co.summarize(rows)
    assert summary["files_scanned"] > 0
    assert summary["files_mention_13_6"] > 0
    assert summary["files_declare_current_without_premise"] <= summary["files_declare_current"]
