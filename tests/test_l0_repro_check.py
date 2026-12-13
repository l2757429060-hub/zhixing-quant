"""tests/test_l0_repro_check.py — L0 逐位复现核验器（q-759）的单测。

守九件事：1 全一致 rc=0；2 名单缺一只 rc=1 且点名方向；3 分数超差 rc=1（容差边界也管）；
4 空文件 rc=2；5 日期不一致 rc=2；6 换手不等 rc=1 / 一侧没报 rc=2；
7 键口径不同（一侧 code、一侧只有 name）rc=2，两侧都没 code 时按 name 能配；
8 条数不符 --expect-n rc=2；9 真实落盘两份（生产 portfolio_picks_latest vs lab _baseline）
   ——schema 别名（trade_date/picks vs top）必须认得，且只读不写。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import l0_repro_check as l0

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "l0_repro_check.py"
REAL_PROD = ROOT / "reports" / "portfolio_picks_latest.json"
REAL_LAB = ROOT / "reports" / "strategy_lab" / "sidechain" / "_baseline" / "picks_20261204.json"


def _picks(n: int = 30, start: float = 1.0, step: float = 0.01) -> list[dict]:
    return [
        {"rank": i + 1, "code": f"{i:06d}", "name": f"票{i}", "score": round(start - i * step, 8)}
        for i in range(n)
    ]


def _prod(path: Path, rows=None, date: str = "2026-12-04", turnover: float | None = 0.1,
          **extra) -> Path:
    doc = {"signal_date": date, "picks": _picks() if rows is None else rows}
    if turnover is not None:
        doc["turnover"] = turnover
    doc.update(extra)
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _lab(path: Path, rows=None, date: str = "2026-12-04", turnover=0.1, **extra) -> Path:
    """lab 口径：trade_date + top + reconciliation.turnover_vs_prev。"""
    doc = {
        "schema": "sidechain_picks/v1",
        "status": "ok",
        "trade_date": date,
        "top": _picks() if rows is None else rows,
        "reconciliation": {"turnover_vs_prev": turnover},
    }
    doc.update(extra)
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _run(tmp: Path, prod_path: Path, lab_path: Path, *args: str) -> tuple[int, str, str]:
    """不带 --md-out/--json 时什么也不写；要写就由调用方给 --md-out。"""
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--prod", str(prod_path), "--lab", str(lab_path), *args],
        capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT),
    )
    return proc.returncode, proc.stdout, proc.stderr


# 1 ── 全一致
def test_all_identical_passes(tmp_path: Path):
    same = _picks()
    p = _prod(tmp_path / "p.json", rows=same, turnover=0.1)
    l = _lab(tmp_path / "l.json", rows=same, turnover=0.1)
    rc, out, _ = _run(tmp_path, p, l)
    assert rc == 0, out
    assert "PASS" in out and "名单 30/30" in out


# 2 ── 名单缺一只（lab 少第 17 只）：集合不同＝已证差异 rc=1，不是「条数不符」
def test_one_name_missing_is_diff(tmp_path: Path):
    prod_rows = _picks()
    lab_rows = [r for r in prod_rows if r["code"] != "000016"]
    p = _prod(tmp_path / "p.json", rows=prod_rows, turnover=0.1)
    l = _lab(tmp_path / "l.json", rows=lab_rows, turnover=0.1)
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l))
    assert cmp_["rc"] == 1 and cmp_["verdict"] == "DIFF", cmp_["reasons"]
    assert cmp_["names"]["only_prod"] == ["000016"]
    assert cmp_["names"]["only_lab"] == []
    assert cmp_["names"]["overlap"] == 29
    assert any("NAMES_MISSING" in r for r in cmp_["reasons"])
    # 集合不同时不该再拿「30 条」去拦——那是口径 2，会把真差异读成判不了
    assert not any("N_MISMATCH" in r for r in cmp_["reasons"])


def test_one_name_extra_is_diff(tmp_path: Path):
    prod_rows = _picks(30)
    lab_rows = _picks(29) + [{"rank": 30, "code": "999999", "name": "外来票", "score": 0.01}]
    p = _prod(tmp_path / "p.json", rows=prod_rows, turnover=0.1)
    l = _lab(tmp_path / "l.json", rows=lab_rows, turnover=0.1)
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l))
    assert cmp_["rc"] == 1
    assert cmp_["names"]["only_lab"] == ["999999"]


# 3 ── 分数超差 + 容差边界
def test_score_over_tolerance(tmp_path: Path):
    prod_rows = _picks()
    lab_rows = [dict(r) for r in prod_rows]
    lab_rows[3]["score"] = prod_rows[3]["score"] + 2e-12  # 超 1e-12
    p = _prod(tmp_path / "p.json", rows=prod_rows, turnover=0.1)
    l = _lab(tmp_path / "l.json", rows=lab_rows, turnover=0.1)
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l))
    assert cmp_["rc"] == 1
    assert [r["key"] for r in cmp_["scores"]["over"]] == ["000003"]
    assert cmp_["names"]["ok"] is True  # 名单本身没坏，坏在分数


def test_score_inside_tolerance_passes(tmp_path: Path):
    prod_rows = _picks()
    lab_rows = [dict(r) for r in prod_rows]
    lab_rows[3]["score"] = prod_rows[3]["score"] + 1e-13  # 容差内
    p = _prod(tmp_path / "p.json", rows=prod_rows, turnover=0.1)
    l = _lab(tmp_path / "l.json", rows=lab_rows, turnover=0.1)
    rc, out, _ = _run(tmp_path, p, l)
    assert rc == 0, out


# 4 ── 空文件
def test_empty_file_is_undecidable(tmp_path: Path):
    p = tmp_path / "p.json"
    p.write_text("", encoding="utf-8")
    l = _lab(tmp_path / "l.json")
    rc, _, err = _run(tmp_path, p, l)
    assert rc == 2
    assert "EMPTY_FILE" in err


# 5 ── 日期不一致
def test_date_mismatch_is_undecidable(tmp_path: Path):
    p = _prod(tmp_path / "p.json", date="2026-12-04")
    l = _lab(tmp_path / "l.json", date="2026-12-03")
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l))
    assert cmp_["rc"] == 2 and cmp_["verdict"] == "INCONCLUSIVE"
    assert any("DATE_MISMATCH" in r for r in cmp_["reasons"])


# 6 ── 换手
def test_turnover_diff_is_diff(tmp_path: Path):
    p = _prod(tmp_path / "p.json", turnover=0.2857)
    l = _lab(tmp_path / "l.json", turnover=0.28570001)
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l))
    assert cmp_["rc"] == 1
    assert cmp_["turnover"]["status"] == "DIFF"
    assert any("TURNOVER_DIFF" in r for r in cmp_["reasons"])


def test_turnover_absent_on_one_side_is_undecidable(tmp_path: Path):
    p = _prod(tmp_path / "p.json", turnover=None)   # 生产侧没有换手字段
    l = _lab(tmp_path / "l.json", turnover=0.1)
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l))
    assert cmp_["rc"] == 2 and cmp_["verdict"] == "INCONCLUSIVE"
    assert cmp_["turnover"]["status"] == "UNAVAILABLE"
    assert cmp_["names"]["ok"] is True and cmp_["scores"]["ok"] is True
    assert any("TURNOVER_UNAVAILABLE" in r for r in cmp_["reasons"])


def test_turnover_null_counts_as_absent(tmp_path: Path):
    """lab 的 blocked 文件里 turnover_vs_prev 是 null——不能当 0.0 比。"""
    p = _prod(tmp_path / "p.json", turnover=0.0)
    l = _lab(tmp_path / "l.json", turnover=None)
    ps, ls = l0.load_picks(p), l0.load_picks(l)
    assert ls.turnover is None and ls.turnover_source == ""
    assert l0.compare(ps, ls)["turnover"]["status"] == "UNAVAILABLE"


# 7 ── 键口径
def test_key_kind_mismatch_is_undecidable(tmp_path: Path):
    prod_rows = _picks()
    lab_rows = [{"name": r["name"], "score": r["score"]} for r in prod_rows]  # 只有 name
    p = _prod(tmp_path / "p.json", rows=prod_rows, turnover=0.1)
    l = _lab(tmp_path / "l.json", rows=lab_rows, turnover=0.1)
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l))
    assert cmp_["rc"] == 2
    assert any("KEY_MISMATCH" in r for r in cmp_["reasons"])


def test_name_only_both_sides_matches_by_name(tmp_path: Path):
    rows = [{"name": f"票{i}", "score": round(1.0 - i * 0.01, 8)} for i in range(30)]
    p = _prod(tmp_path / "p.json", rows=rows, turnover=0.2)
    l = _lab(tmp_path / "l.json", rows=[dict(r) for r in rows], turnover=0.2)
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l))
    assert cmp_["rc"] == 0, cmp_["reasons"]
    assert cmp_["prod"]["key_kind"] == cmp_["lab"]["key_kind"] == "name"


# 8 ── 条数不符
def test_expect_n_mismatch_is_undecidable(tmp_path: Path):
    rows = _picks(5)
    p = _prod(tmp_path / "p.json", rows=rows, turnover=0.0)
    l = _lab(tmp_path / "l.json", rows=[dict(r) for r in rows], turnover=0.0)
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l), expect_n=30)
    assert cmp_["rc"] == 2
    assert sum("N_MISMATCH" in r for r in cmp_["reasons"]) == 2  # 两侧都点名
    # 少只票但 --expect-n 5 时不因条数拦，补上换手就能判 PASS
    assert l0.compare(l0.load_picks(p), l0.load_picks(l), expect_n=5)["rc"] == 0


def test_lab_status_blocked_is_undecidable(tmp_path: Path):
    p = _prod(tmp_path / "p.json", turnover=0.1)
    l = _lab(tmp_path / "l.json", status="blocked", turnover=0.1)
    cmp_ = l0.compare(l0.load_picks(p), l0.load_picks(l))
    assert cmp_["rc"] == 2
    assert any("STATUS_NOT_OK" in r for r in cmp_["reasons"])


# 9 ── 真实落盘两份：schema 别名必须认得，且只读
@pytest.mark.skipif(not (REAL_PROD.exists() and REAL_LAB.exists()), reason="真实 picks 不在仓里")
def test_real_artifacts_are_readable(tmp_path: Path):
    before = {p: p.stat().st_mtime_ns for p in (REAL_PROD, REAL_LAB)}
    prod, lab = l0.load_picks(REAL_PROD), l0.load_picks(REAL_LAB)
    assert prod.date == lab.date == "2026-12-04"     # signal_date / trade_date 同名同日
    assert prod.key_kind == "code" and lab.key_kind == "code"
    assert len(prod.items) >= 1 and len(lab.items) >= 1
    assert lab.turnover is not None and lab.turnover_source.endswith("turnover_vs_prev")
    assert prod.turnover is None                     # 生产这份不自报换手 → 换手判不了
    md = tmp_path / "r.md"
    rc, out, _ = _run(tmp_path, REAL_PROD, REAL_LAB, "--md-out", str(md))
    # 30 名 vs 5 名是**已证差异**（rc=1），同时换手一侧缺失也照列
    assert rc == 1, out
    assert "NAMES_MISSING" in out and "TURNOVER_UNAVAILABLE" in out
    assert md.exists() and "判定：**DIFF**" in md.read_text(encoding="utf-8")
    after = {p: p.stat().st_mtime_ns for p in (REAL_PROD, REAL_LAB)}
    assert after == before                            # 只读：两份输入一个字节不动
