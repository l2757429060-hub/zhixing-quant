"""tests/test_picks_turnover.py — q-782 picks 双边换手可推导器单测。

守九件事：
1 相符（2/7=0.2857 自报同值）rc=0，且输出分子/分母；
2 不符（自报 0.4）rc=1，点名推导值与自报值；
3 缺上期文件 rc=2（MISSING_FILE），不当成"不符"；
4 分母口径不同：同一对称差，分母 prev=7 与 cur=5 各得 0.2857/0.4，
  报告必须写明用了哪个——用错分母就是 rc=1；
5 exp 不同源 rc=2；
6 本期自报 prev_picks_date 与上期 trade_date 不一致 rc=2；
7 自报值为 null（闸门未过）rc=2，不按 0 处理；
8 顶部名单为空 rc=2；
9 CLI 真跑真实落盘两份 picks（_baseline 12-03 → 12-04）rc=0，且只读不改文件。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ops import picks_turnover as pt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ops" / "picks_turnover.py"
REAL_PREV = ROOT / "reports" / "strategy_lab" / "sidechain" / "_baseline" / "picks_20261203.json"
REAL_CUR = ROOT / "reports" / "strategy_lab" / "sidechain" / "_baseline" / "picks_20261204.json"


def _rows(codes: list[str]) -> list[dict]:
    return [{"code": c, "name": c, "score": 1.0} for c in codes]


def _write(path: Path, codes: list[str], date: str, reported=None, prev_date: str | None = None,
           exp: str = "_baseline", status: str = "ok", **extra) -> Path:
    doc = {
        "schema": "sidechain_picks/v1",
        "exp": exp,
        "stage": "lab",
        "trade_date": date,
        "status": status,
        "top": _rows(codes),
        "reconciliation": {
            "baseline_top_n": len(codes),
            "turnover_vs_prev": reported,
            "prev_picks_date": prev_date,
        },
    }
    doc.update(extra)
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture()
def pair(tmp_path: Path) -> tuple[Path, Path]:
    prev = _write(tmp_path / "picks_20261203.json",
                  ["600025", "601838", "600801", "603338", "600007", "002841", "688139"],
                  "2026-12-03", reported=0.0, prev_date=None)
    cur = _write(tmp_path / "picks_20261204.json",
                 ["600025", "601838", "603338", "600801", "688139"],
                 "2026-12-04", reported=0.2857, prev_date="2026-12-03")
    return prev, cur


def test_match_derives_two_over_seven(pair):
    prev, cur = pair
    res = pt.verify_pair(prev, cur)
    assert res["rc"] == 0
    d = res["derived"]
    assert d["numerator"] == 2 and d["denominator"] == 7
    assert d["denominator_mode"] == "prev"
    assert d["entered"] == [] and d["left"] == ["002841", "600007"]
    assert res["reported"] == pytest.approx(0.2857)
    assert abs(res["diff"]) < 1e-4


def test_mismatch_names_both_values(pair, tmp_path):
    prev, _ = pair
    cur = _write(tmp_path / "picks_bad.json",
                 ["600025", "601838", "603338", "600801", "688139"],
                 "2026-12-04", reported=0.4, prev_date="2026-12-03")
    res = pt.verify_pair(prev, cur)
    assert res["rc"] == 1
    assert "0.2857" in res["reason"] and "0.4000" in res["reason"]
    assert res["diff"] == pytest.approx(-0.1142857, abs=1e-6)


def test_missing_prev_file_is_undecidable(pair, tmp_path):
    _, cur = pair
    res = pt.verify_pair(tmp_path / "nope.json", cur)
    assert res["rc"] == 2
    assert res["code"] == "MISSING_FILE"


def test_denominator_prev_vs_cur_flips_verdict(pair, tmp_path):
    prev, _ = pair
    # 同一份名单，自报按「本期名单数」算：2/5 = 0.4
    cur_curden = _write(tmp_path / "picks_curden.json",
                        ["600025", "601838", "603338", "600801", "688139"],
                        "2026-12-04", reported=0.4, prev_date="2026-12-03")
    assert pt.verify_pair(prev, cur_curden, denominator="cur")["rc"] == 0
    res = pt.verify_pair(prev, cur_curden, denominator="prev")
    assert res["rc"] == 1
    assert res["derived"]["denominator"] == 7

    # parity 口径 top_n=30 会让 2/30=0.0667，与自报 0.2857 相差更远
    res_topn = pt.verify_pair(prev, cur_curden, denominator="top_n", top_n=30)
    assert res_topn["derived"]["denominator"] == 30
    assert round(res_topn["derived"]["value"], 4) == 0.0667


def test_exp_mismatch_is_different_source(pair, tmp_path):
    prev, _ = pair
    cur = _write(tmp_path / "picks_other_exp.json",
                 ["600025", "601838", "603338", "600801", "688139"],
                 "2026-12-04", reported=0.2857, prev_date="2026-12-03", exp="e01_score_ema")
    res = pt.verify_pair(prev, cur)
    assert res["rc"] == 2
    assert "不同源" in res["reason"]


def test_prev_picks_date_disagrees(pair, tmp_path):
    prev, _ = pair
    cur = _write(tmp_path / "picks_skipped.json",
                 ["600025", "601838", "603338", "600801", "688139"],
                 "2026-12-04", reported=0.2857, prev_date="2026-12-02")
    res = pt.verify_pair(prev, cur)
    assert res["rc"] == 2
    assert "prev_picks_date" in res["reason"]


def test_null_self_report_is_undecidable(pair, tmp_path):
    prev, _ = pair
    cur = _write(tmp_path / "picks_blocked.json",
                 ["600025", "601838", "603338", "600801", "688139"],
                 "2026-12-04", reported=None, prev_date="2026-12-03")
    res = pt.verify_pair(prev, cur)
    assert res["rc"] == 2
    assert res["code"] == "NO_SELF_REPORT"


def test_empty_list_is_undecidable(tmp_path):
    prev = _write(tmp_path / "picks_prev.json", ["600025"], "2026-12-03", reported=None)
    cur = tmp_path / "picks_empty.json"
    cur.write_text(json.dumps({"schema": "sidechain_picks/v1", "exp": "_baseline",
                               "trade_date": "2026-12-04", "status": "ok", "top": []}),
                   encoding="utf-8")
    res = pt.verify_pair(prev, cur)
    assert res["rc"] == 2 and res["code"] == "EMPTY_LIST"


@pytest.mark.skipif(not (REAL_PREV.exists() and REAL_CUR.exists()),
                    reason="真实落盘 picks 不在本机")
def test_real_pair_cli_readonly():
    before = {p: p.stat().st_mtime_ns for p in (REAL_PREV, REAL_CUR)}
    proc = subprocess.run([sys.executable, str(SCRIPT), "--prev", str(REAL_PREV),
                           "--cur", str(REAL_CUR)], capture_output=True, text=True,
                          encoding="utf-8", cwd=str(ROOT))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0.2857" in proc.stdout and "分母=prev" in proc.stdout
    after = {p: p.stat().st_mtime_ns for p in (REAL_PREV, REAL_CUR)}
    assert before == after, "只读核验不许改落盘 picks"
