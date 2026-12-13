"""tests/test_cost_caliber_guard.py — q-828 成本口径单位护栏的单测。

accept 要求至少三态（命中 / 不命中 / 不可读），这里覆盖得更细：

* 命中：同数不同轴（27.2bp/轮 = 27.2bp/单位）、差 2 倍却写成同一件事而无 ×2
  说明、比值不是 2 的「等式」；
* 不命中：写了 ×2 / ÷2 / 两倍、只在同一句里各自提到两种轴但不相连、
  只有一种轴、豁免标记；
* 不可读：报告目录不存在 → rc=2；文件级 OSError 也归 2；
* 行号/表行/JSON 三种载体都要点名到行。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import cost_caliber_guard as g  # noqa: E402

CANONICAL_CLEAN = [
    "bp/单边（一轮对倒） = bp/双边单位 × 2",
    "现状 13.615bp/双边单位 ×2 = 27.23bp/轮",
    "27.23bp/轮 ÷2 = 13.615bp/单位",
    "两档：16bp/单位（=32bp/轮）与 13.615bp/单位（=27.2bp/轮），都写了换算",
]


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _rules(hits) -> set[str]:
    return {h.rule for h in hits}


# ---------------------------------------------------------------- 纯函数三态
def test_equal_numbers_across_axes_is_hit():
    hits = g.scan_lines(["现状 27.2bp/轮 = 27.2bp/单位"], "x.md")
    assert _rules(hits) == {"EQUAL_AXIS"}
    assert hits[0].lineno == 1
    # 13.6 vs 13.615 也算同数（相对差 0.1%）
    hits2 = g.scan_lines(["13.6bp/轮 对 13.615bp/单位"], "x.md")
    assert "EQUAL_AXIS" in _rules(hits2)


def test_two_to_one_pair_without_x2_is_hit():
    hits = g.scan_lines(["现状 13.615bp/单位 = 27.2bp/轮买卖"], "x.md")
    assert _rules(hits) == {"MISSING_X2"}
    assert "2" in hits[0].detail  # 说明了差 2 倍


def test_x2_or_div2_note_clears_the_pair():
    for line in CANONICAL_CLEAN:
        assert g.scan_lines([line], "x.md") == [], line


def test_bare_cooccurrence_is_not_a_conversion():
    """同一句里两种轴各说各的（中间隔着一大句）不算「写成换算」。"""
    line = ("16bp/单位（旧假设）与 13.615bp/单位（q-190 归一后现状 "
            "= 27.2bp/轮买卖）")
    hits = g.scan_lines([line], "x.md")
    assert "MISSING_X2" not in _rules(hits)


def test_equation_with_wrong_ratio_is_hit():
    hits = g.scan_lines(["27.2bp/轮 = 18.6bp/单位（同一件事）"], "x.md")
    assert _rules(hits) == {"AXIS_EQUATION"}


def test_single_axis_or_plain_bp_is_clean():
    for line in ("27.2bp 后净超额 +3.27%", "13.6bp/单位 一档", "换手 33.42"):
        assert g.scan_lines([line], "x.md") == [], line


def test_ignore_marker_covers_next_line_and_own_line():
    text = (
        "<!-- cost-caliber:ignore -->\n"
        "27.2bp/轮 = 27.2bp/单位\n"          # 被上一行豁免
        "27.2bp/轮 = 27.2bp/单位 <!-- cost-caliber:ignore -->\n"  # 行尾豁免本行
        "13.615bp/单位 = 27.2bp/轮\n"        # 不该被豁免
    )
    hits = g.scan_lines(text.splitlines(), "x.md")
    assert [(h.rule, h.lineno) for h in hits] == [("MISSING_X2", 4)]


# ---------------------------------------------------------------- 载体/行号
def test_table_row_scanned_as_one_segment(tmp_path):
    p = _write(tmp_path, "t.md",
               "| 档位 | 年化超额（13.615bp/单位 = 27.2bp/轮） |\n")
    hits = g.scan_file(p)
    assert _rules(hits) == {"MISSING_X2"}
    assert hits[0].lineno == 1


def test_json_context_line_numbered(tmp_path):
    p = _write(tmp_path, "r.json",
               json.dumps({"a": 1}, ensure_ascii=False) + "\n" +
               json.dumps({"line": "27.2bp/轮 = 27.2bp/单位"}, ensure_ascii=False) + "\n")
    hits = g.scan_file(p)
    assert _rules(hits) == {"EQUAL_AXIS"}
    assert hits[0].lineno == 2


# ---------------------------------------------------------------- CLI 三态
def test_cli_rc1_on_hit_with_file_line(tmp_path, capsys):
    _write(tmp_path, "bad.md", "27.2bp/轮 = 27.2bp/单位\n")
    rc = g.main(["--reports-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "bad.md:1" in out and "EQUAL_AXIS" in out
    assert "SUMMARY scanned=1" in out


def test_cli_rc0_when_clean(tmp_path, capsys):
    _write(tmp_path, "ok.md", "\n".join(CANONICAL_CLEAN) + "\n")
    rc = g.main(["--reports-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert (rc, "hits=0" in out) == (0, True)


def test_cli_rc2_when_reports_dir_missing(tmp_path, capsys):
    rc = g.main(["--reports-dir", str(tmp_path / "nope")])
    err = capsys.readouterr().err
    assert rc == 2 and "rc=2" in err


def test_cli_rc2_when_file_unreadable(tmp_path, monkeypatch, capsys):
    p = _write(tmp_path, "bad.md", "27.2bp/轮\n")

    def boom(self, **_kw):
        raise OSError("拒绝访问")

    monkeypatch.setattr(Path, "read_text", boom)
    rc = g.main(["--reports-dir", str(tmp_path)])
    assert rc == 2
    assert "rc=2" in capsys.readouterr().err


def test_cli_json_shape(tmp_path, capsys):
    _write(tmp_path, "bad.md", "13.615bp/单位 = 27.2bp/轮\n")
    rc = g.main(["--reports-dir", str(tmp_path), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert doc["scanned_files"] == 1 and doc["rc"] == 1
    assert doc["hits"][0]["rule"] == "MISSING_X2"
    assert doc["hits"][0]["path"] == "bad.md"


# ---------------------------------------------------------------- 真仓库冒烟
def test_real_reports_corpus_runs():
    """真仓库必须能扫完并给出确定 rc（0/1），不许崩。"""
    if not g.DEFAULT_REPORTS.is_dir():
        pytest.skip("仓库里没有 reports/")
    hits, scanned = g.scan(g.DEFAULT_REPORTS)
    assert scanned > 100
    assert g.main(["--reports-dir", str(g.DEFAULT_REPORTS), "--json"]) in (0, 1)
