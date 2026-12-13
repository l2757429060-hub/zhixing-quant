"""tests/test_breakeven_claim_lint.py — 打平点/安全边际 引用规范 lint（q-584）

守三件事：
1. **判据**：正文裸写 `打平点 63.2bp` → 红；同句带区间 / 带出处 / 前后成对 → 不红；
   标题、表格行、对账容差行只统计不判红。
2. **豁免标记**：`<!-- breakeven-lint:ignore -->` 单独一行 → 豁免下一条非空行；行尾 → 只豁免本行。
3. **不改历史 + 三处口径**：扫过的正文逐字节不变；25.8 / 26.1 / 20.2 给出 q-569 的区间改写建议；
   `--strict` 才是闸门，默认 rc=0。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "breakeven_claim_lint_under_test", ROOT / "scripts" / "breakeven_claim_lint.py")
lint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lint)

NAKED = "- 不设上限（基线）：换手 10.43、打平点 63.2bp、强制换出 0 票·次。\n"
WITH_INTERVAL = "- 打平点 63.2bp（同构造 p25~p75 -20.0~+1.7bp）。\n"
WITH_SOURCE = "- 打平点 63.2bp（季度路径，见 `reports/quarterly_cost_grid_2026.md`）。\n"
WITH_CONTRAST = "- 打平点 58.2bp vs 63.2bp（漂移/等权）。\n"
TABLE_ROW = "| 月度 | 打平点 63.2bp | 13.615bp 后 +3.79% |\n"
HEADING = "## 月度路径：逐档重算（打平点 61.96bp/轮 = 30.98bp/单位）\n"
TOLERANCE = "容差：换手 0.0005、超额 1e-06、打平点 0.1bp。判定：通过对账。\n"
MARKER_ABOVE = f"{lint.MARKER}\n\n{NAKED}"
MARKER_INLINE = "- 打平点 63.2bp（单点，仅该路径）。" + lint.MARKER + "\n"


def _write(dirp: Path, name: str, body: str) -> Path:
    p = dirp / name
    p.write_text(body, encoding="utf-8")
    return p


def _tiers(rows) -> list[str]:
    return [str(r["tier"]) for r in rows]


# ---------- 判据 ----------

def test_naked_single_point_is_red(tmp_path: Path):
    _write(tmp_path, "a.md", NAKED)
    rows = lint.scan_file(tmp_path / "a.md")
    assert _tiers(rows) == ["red"]
    assert rows[0]["claims"][0]["value"] == "63.2"
    assert "无区间" in str(rows[0]["reason"])


def test_interval_or_source_or_contrast_is_not_red(tmp_path: Path):
    for name, body in (("b.md", WITH_INTERVAL), ("c.md", WITH_SOURCE), ("d.md", WITH_CONTRAST)):
        _write(tmp_path, name, body)
        rows = lint.scan_file(tmp_path / name)
        assert _tiers(rows) == ["annotated"], (name, rows)


def test_table_row_heading_and_tolerance_only_count(tmp_path: Path):
    _write(tmp_path, "e.md", TABLE_ROW + HEADING + TOLERANCE)
    rows = lint.scan_file(tmp_path / "e.md")
    assert sorted(_tiers(rows)) == ["heading", "reconcile", "table"]
    assert all(r["tier"] != "red" for r in rows)


def test_negative_safety_margin_also_hits(tmp_path: Path):
    """`安全边际 -1.1bp` 这类负值同样是单点声明，不能因为带负号漏掉。"""
    _write(tmp_path, "f.md", "- 现状 27.2bp，安全边际 -1.1bp。\n")
    rows = lint.scan_file(tmp_path / "f.md")
    assert _tiers(rows) == ["red"]
    assert rows[0]["claims"][0]["value"] == "-1.1"


def test_ratio_phrase_is_not_a_value(tmp_path: Path):
    """「打平点只有 16bp 的三分之一」是比例句，16bp 不是打平点值，不能算命中。"""
    _write(tmp_path, "g.md", "- 参照窗打平点只有 16bp 的三分之一。\n")
    assert lint.scan_file(tmp_path / "g.md") == []


def test_before_after_pair_is_annotated(tmp_path: Path):
    _write(tmp_path, "h.md", "- 扣 20% 后打平点 20.2 → 20.2bp/单位。\n")
    rows = lint.scan_file(tmp_path / "h.md")
    assert _tiers(rows) == ["annotated"]
    assert rows[0]["claims"][0]["pair"] is True


# ---------- 豁免标记 ----------

def test_marker_on_own_line_exempts_next_nonempty_line(tmp_path: Path):
    body = MARKER_ABOVE + "\n" + "- 另一处打平点 63.2bp。\n"
    _write(tmp_path, "i.md", body)
    rows = lint.scan_file(tmp_path / "i.md")
    assert [r["tier"] for r in rows] == ["exempt", "red"]
    assert rows[0]["lineno"] == 3  # 标记行本身不算命中，命中的是被豁免的第 3 行
    assert rows[1]["lineno"] == 5


def test_inline_marker_exempts_only_its_own_line(tmp_path: Path):
    body = MARKER_INLINE + "- 下一行打平点 63.2bp 照常判红。\n"
    _write(tmp_path, "j.md", body)
    rows = lint.scan_file(tmp_path / "j.md")
    assert [r["tier"] for r in rows] == ["exempt", "red"]


# ---------- 三处口径 + 不改历史 + 闸门 ----------

def test_three_confirmed_numbers_carry_interval_suggestions(tmp_path: Path):
    _write(tmp_path, "k.md", "- 打平点 25.8bp。\n- 打平点 26.1bp。\n- 打平点 20.2bp。\n")
    rows = lint.scan_file(tmp_path / "k.md")
    suggestions = [s for r in rows for s in r["suggest"]]
    joined = "\n".join(suggestions)
    assert "相位分布" in joined            # 25.8 / 26.1 的建议都引 q-569 分布
    assert "日历月末" in joined           # 20.2 的建议指出调仓日历
    assert all("reports/" in s for s in suggestions)


def test_scan_is_read_only(tmp_path: Path):
    p = _write(tmp_path, "l.md", NAKED)
    before = p.read_bytes()
    rows, files, mentions = lint.scan(tmp_path)
    summary = lint.summarize(rows, files, mentions)
    lint.build_report(summary, rows, tmp_path)
    assert p.read_bytes() == before
    assert files == 1


def test_strict_is_the_only_gate(tmp_path: Path):
    _write(tmp_path, "m.md", NAKED)
    assert lint.main(["--reports", str(tmp_path)]) == 0
    assert lint.main(["--reports", str(tmp_path), "--strict"]) == 1
    clean = tmp_path / "clean"
    clean.mkdir()
    _write(clean, "n.md", WITH_SOURCE)
    assert lint.main(["--reports", str(clean), "--strict"]) == 0


def test_report_renders_red_list_and_confirmed_section(tmp_path: Path):
    _write(tmp_path, "o.md", NAKED)
    rows, files, mentions = lint.scan(tmp_path)
    text = lint.build_report(lint.summarize(rows, files, mentions), rows, tmp_path)
    assert "红名单" in text
    assert "`o.md:1`" in text
    assert "25.8bp" in text and "26.1bp" in text and "20.2bp" in text


def test_missing_reports_dir_returns_2(tmp_path: Path):
    assert lint.main(["--reports", str(tmp_path / "nope")]) == 2


# ---------- q-621：建议接底稿（值 + 构造名 + 单位 + 84 格区间） ----------

def test_refs_base_is_the_four_row_csv():
    refs = lint.load_refs()
    assert [r["ref_id"] for r in refs] == [
        "be_alpha_power_monthly",
        "be_quarterly_cost_grid_monthly",
        "be_cost_grid_buyhold_zero",
        "cost_measured_current",
    ]
    units = {r["ref_id"]: r["unit"] for r in refs}
    assert units["be_cost_grid_buyhold_zero"] == lint.PER_UNIT
    assert units["cost_measured_current"] == lint.PER_ROUND


def test_refs_fall_back_to_table_module_when_csv_missing(tmp_path: Path):
    """data/ 在 .gitignore：CSV 不在时必须回退 breakeven_refs_table.py 的 REFS，列名还一致。"""
    from_csv = lint.load_refs()
    fallback = lint.load_refs(tmp_path / "nope.csv")
    assert [r["ref_id"] for r in fallback] == [r["ref_id"] for r in from_csv]
    assert [r["citable_form"] for r in fallback] == [r["citable_form"] for r in from_csv]


def test_suggestion_copies_citable_form_and_phase_interval(tmp_path: Path):
    _write(tmp_path, "p.md", "- 打平点 26.1bp。\n")
    rows = lint.scan_file(tmp_path / "p.md")
    sug = str(rows[0]["suggest"][0])
    assert "be_cost_grid_buyhold_zero" in sug
    assert "52.2 bp/轮" in sug                 # 同尺子换算（2×26.1）
    assert "相位分布" in sug                    # 84 格区间
    assert "reports/breakeven_phase_robust_2026.md" in sug
    assert str(rows[0]["ref_ids"][0]) == "be_cost_grid_buyhold_zero"


def test_unit_mismatch_is_called_out_with_same_ruler_value(tmp_path: Path):
    """27.2 底稿原生是 bp/轮买卖；正文按 bp/单位 读 → 必须报错配并给 13.6，不许直接减 26.1。"""
    _write(tmp_path, "q.md", "- 打平点 27.2bp/单位（现状口径）。\n")
    rows = lint.scan_file(tmp_path / "q.md")
    sug = str(rows[0]["suggest"][0])
    assert "单位错配" in sug
    assert "13.6" in sug and "bp/单位" in sug
    assert "成本" in sug


def test_construction_mismatch_lists_base_candidates(tmp_path: Path):
    """63.2 不在底稿；正文说「日历月末」→ 提示底稿里这条构造是 25.8 / 20.2，不是 63.2。"""
    _write(tmp_path, "r.md", "- 打平点 63.2bp，日历月末月度换仓。\n")
    rows = lint.scan_file(tmp_path / "r.md")
    sug = str(rows[0]["suggest"][0])
    assert "构造" in sug and "不是 63.2bp" in sug
    assert "25.8" in sug and "20.2" in sug


def test_construction_absent_from_base_is_refused(tmp_path: Path):
    _write(tmp_path, "s.md", "- 打平点 63.2bp，20 交易日计数器。\n")
    sug = str(lint.scan_file(tmp_path / "s.md")[0]["suggest"][0])
    assert "没有构造" in sug and "breakeven_refs_table.py" in sug
    assert "-34.8" not in sug                    # 底稿没有落盘数就不许编进建议


def test_rank_pctl_agrees_with_pooled_anchor():
    phase = lint.load_phase()
    assert phase is not None and phase["n"] == 84
    assert abs(lint.rank_pctl(phase, 26.1) - 95.2) <= 0.5   # JSON anchor_pctile = 95.238
    out_of_range = lint.phase_text(phase, 63.2)
    assert "百分位" not in out_of_range                      # 63.2 在 84 格外，不许算排名


def test_no_base_degrades_to_generic_advice():
    claim = {"keyword": "打平点", "value": "63.2"}
    sug = lint.suggest(claim, "- 打平点 63.2bp。", refs=[], phase=None)
    assert "补三件事之一" in sug
    assert "底稿" not in sug


def test_cli_reports_the_base_source(tmp_path: Path, capsys):
    _write(tmp_path, "t.md", NAKED)
    rc = lint.main(["--reports", str(tmp_path), "--refs", str(tmp_path / "missing.csv"),
                    "--phase", str(tmp_path / "missing.json"), "--show", "0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "回退" in out and "84 格相位: 无" in out


def test_every_base_number_names_ref_and_both_units(tmp_path: Path):
    """b-505 验收：25.8/20.2/26.1/27.2 任一裸写，建议都要有 ref_id + 两把尺子。"""
    _write(tmp_path, "u.md", "- 打平点 25.8bp。\n- 打平点 20.2bp。\n- 打平点 26.1bp。\n"
                            "- 打平点 27.2bp。\n")
    rows = lint.scan_file(tmp_path / "u.md")
    for row in rows:
        sug = str(row["suggest"][0])
        assert row["ref_ids"][0] in sug
        assert "bp/单位" in sug and "bp/轮" in sug, sug
