"""q-495 同日多档归档 consensus 可复现性——口径单测（手造 selection.json，不碰生产归档）。"""
import json
from pathlib import Path

import pytest

import research.archive_roster_stability as ars


def _write(root: Path, run_id: str, rows, *, signal_date="2026-12-04",
           guards_skipped=False, valid=4984, flags=None) -> Path:
    """rows: [(code, composite_score, ranking_score), ...]，按顺序即 consensus 顺序。

    flags: {code: {"ai_veto": True, ...}}，写进对应 consensus 记录。
    """
    d = root / "reports" / "selections" / run_id
    d.mkdir(parents=True)
    payload = {
        "evaluation_metadata": {"signal_date": signal_date, "ranking_version": "consensus-v2-tiebreak",
                                "ranking_frozen_on": "2026-09-04"},
        "stats": {"guards_skipped": guards_skipped, "valid": valid},
        "consensus": [{"code": c, "composite_score": s, "ranking_score": r, **(flags or {}).get(c, {})}
                      for c, s, r in rows],
    }
    (d / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def _rows(n=40, tie_after=10, tie_score=12.4):
    """前 tie_after 只高分，后面一大段同分（模拟 12-04 的 12.4 并列段）。"""
    rows = [(f"{i:06d}", 20.0 - i, 90.0 - i) for i in range(tie_after)]
    for i in range(tie_after, n):
        rows.append((f"{i:06d}", tie_score, 50.0 - i))
    return rows


def test_identical_archives_are_reproducible(tmp_path):
    rows = _rows()
    _write(tmp_path, "2026-12-04_100000", rows)
    _write(tmp_path, "2026-12-04_110000", rows)
    p = ars.analyze(tmp_path, "2026-12-04")
    s, r = p["summary"], p["comparisons"][0]
    assert s["n_production"] == 2 and s["distinct_top_k_rosters"] == 1
    assert r["top_k_equal"] and r["stable_prefix"] == len(rows) and r["first_diff_idx"] is None
    assert p["verdict"]["code"] == "top_k_reproducible"


def test_tie_block_reorder_breaks_top_k_but_not_scores(tmp_path):
    base = _rows()
    other = base[:12] + [base[14], base[12], base[13]] + base[15:]   # 同分段内换位，分数不变
    _write(tmp_path, "2026-12-04_100000", base)
    _write(tmp_path, "2026-12-04_110000", other)
    p = ars.analyze(tmp_path, "2026-12-04", top_k=30)
    r = p["comparisons"][0]
    assert r["first_diff_idx"] == 12                  # 并列段第一处换位
    assert r["max_abs_score_delta"] == 0.0             # 分数没变，只是排序抖动
    # 段内换位：集合没变（重合 30/30），但顺序变了 → 仍然「逐位不一致」
    assert not r["top_k_equal"] and r["top_k_overlap"] == 30
    assert p["verdict"]["code"] == "top_k_not_reproducible"
    blk = p["tied_blocks"][0]
    assert blk["score"] == 12.4 and blk["block_lo"] == 10 and blk["covers_first_diff"]


def test_boundary_swap_changes_top_k_set(tmp_path):
    """第 30/31 名互换：名单边界上换人，集合真的变了（这才是「篮子取决于取哪档」）。"""
    base = _rows(n=40)
    other = list(base)
    other[29], other[30] = base[30], base[29]
    _write(tmp_path, "2026-12-04_100000", base)
    _write(tmp_path, "2026-12-04_110000", other)
    r = ars.analyze(tmp_path, "2026-12-04", top_k=30)["comparisons"][0]
    assert r["first_diff_idx"] == 29
    assert not r["top_k_equal"] and r["top_k_overlap"] == 29


def test_fixture_and_stale_archives_are_excluded(tmp_path):
    rows = _rows()
    _write(tmp_path, "2026-12-04_100000", rows)
    _write(tmp_path, "2026-12-04_220000", rows[:1], guards_skipped=True, valid=38)   # 夹具
    _write(tmp_path, "2026-12-04_080000", rows[:4], signal_date="2026-12-03")        # 日期不符
    p = ars.analyze(tmp_path, "2026-12-04")
    assert p["groups"]["production"] == ["2026-12-04_100000"]
    assert p["groups"]["fixture"] == ["2026-12-04_220000"]
    assert p["groups"]["stale"] == ["2026-12-04_080000"]
    assert p["comparisons"] == [] and p["distinct_top_k_rosters"] == 1


def test_no_production_archive_returns_explicit_status(tmp_path):
    _write(tmp_path, "2026-12-04_220000", _rows()[:1], guards_skipped=True, valid=38)
    p = ars.analyze(tmp_path, "2026-12-04")
    assert p["verdict"]["code"] == "no_production_archive"
    assert "summary" not in p


def test_score_change_is_reported_as_delta(tmp_path):
    base = _rows()
    other = list(base)
    other[5] = (other[5][0], other[5][1] - 1.5, other[5][2])   # 第 6 位分数变了
    _write(tmp_path, "2026-12-04_100000", base)
    _write(tmp_path, "2026-12-04_110000", other)
    r = ars.analyze(tmp_path, "2026-12-04")["comparisons"][0]
    assert r["first_diff_idx"] == 5
    assert r["max_abs_score_delta"] == pytest.approx(1.5)
    assert r["n_code_diff_positions"] == 0


def test_render_contains_verdict_and_warning(tmp_path):
    rows = _rows()
    _write(tmp_path, "2026-12-04_100000", rows)
    _write(tmp_path, "2026-12-04_110000", rows[:12] + [rows[14], rows[12], rows[13]] + rows[15:])
    md = ars.render(ars.analyze(tmp_path, "2026-12-04"))
    assert "不可复现" in md and "12.40 分并列段" in md
    assert "promotion_allowed=false" in md
    assert "| 2026-12-04_110000 |" in md


# ---------------------------------------------------------------- 分数漂移归因（q-495 主发现）
def test_ai_veto_score_drift_is_attributed(tmp_path):
    """同一 code 在不同档被 AI 否决（×0.3）：分数漂移要被检出并归因到 ai_veto。"""
    rows = _rows()
    _write(tmp_path, "2026-12-04_100000", rows)
    # 生产档里被否决的票会被重排到末尾——这里也按排序后的真实形态写，避免只改分数不改顺序
    vetoed = [(c, s, r) for c, s, r in rows if c != "000005"]
    vetoed.append(("000005", round(15.0 * 0.3, 4), 85.0))
    _write(tmp_path, "2026-12-04_110000", vetoed, flags={"000005": {"ai_veto": True}})
    p = ars.analyze(tmp_path, "2026-12-04")
    d = {x["code"]: x for x in p["score_drift"]}
    assert "000005" in d and d["000005"]["ratio"] == pytest.approx(0.3)
    attr = p["drift_attribution"]
    assert attr["all_explained"] and attr["n_matched"] == 1
    assert attr["by_flag"]["ai_veto"] == 1
    assert p["verdict"]["text"].count("不可复现") == 1
    assert "ai_veto" in p["verdict"]["text"]


def test_score_change_without_flag_is_unexplained(tmp_path):
    """分数变了但没有任何折算旗标 → 标为未归因，不硬猜。"""
    rows = _rows()
    other = [(c, s - 2.0 if c == "000003" else s, r) for c, s, r in rows]
    _write(tmp_path, "2026-12-04_100000", rows)
    _write(tmp_path, "2026-12-04_110000", other)
    p = ars.analyze(tmp_path, "2026-12-04")
    assert p["score_drift"][0]["code"] == "000003"
    assert p["drift_attribution"]["all_explained"] is False
    assert p["drift_attribution"]["unexplained"] == ["000003"]
    assert "未归因" in p["verdict"]["text"]


def test_veto_counts_per_archive(tmp_path):
    rows = _rows()
    _write(tmp_path, "2026-12-04_100000", rows)
    _write(tmp_path, "2026-12-04_110000", rows, flags={"000002": {"ai_veto": True},
                                                       "000004": {"industry_overweight": True}})
    vc = {v["run_id"]: v for v in ars.analyze(tmp_path, "2026-12-04")["veto_counts"]}
    assert vc["2026-12-04_100000"] == {"run_id": "2026-12-04_100000", "ai_veto": 0,
                                       "ai_boost": 0, "industry_overweight": 0}
    assert vc["2026-12-04_110000"]["ai_veto"] == 1 and vc["2026-12-04_110000"]["industry_overweight"] == 1


def test_boundary_swaps_list_names(tmp_path):
    """最新档 vs 最早档在 top30 边界换了一个名字 → 换人清单要写明是谁。"""
    rows = _rows(n=40)
    other = list(rows)
    other[29], other[30] = rows[30], rows[29]
    _write(tmp_path, "2026-12-04_100000", rows)
    _write(tmp_path, "2026-12-04_110000", other)
    p = ars.analyze(tmp_path, "2026-12-04", top_k=30)
    sw = p["last_vs_base"]
    assert sw["overlap"] == 29
    assert sw["only_in_first"] == ["000029"] and sw["only_in_second"] == ["000030"]
    md = ars.render(p)
    assert "只在最早档" in md and "只在最新档" in md

