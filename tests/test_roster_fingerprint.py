"""q-506 名单指纹：同输入两次 sha 一致、名单/折算一变指纹就变（手造 selection.json，只读）。"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import roster_fingerprint as rf  # noqa: E402


def _rows(n=40, tie_after=10, tie=12.4):
    """前 tie_after 只高分，其余一大段同分（模拟 12-04 的 12.4 并列段）。"""
    rows = [(f"{i:06d}", 20.0 - i) for i in range(tie_after)]
    rows += [(f"{i:06d}", tie) for i in range(tie_after, n)]
    return rows


def _write(root: Path, run_id: str, rows, *, signal_date="2026-12-04",
           guards_skipped=False, synthetic=False, flags=None) -> Path:
    """rows: [(code, composite_score), ...]（顺序即 consensus 顺序）。

    flags: {code: {"ai_veto": True, ...}}，写进对应 consensus 记录。
    """
    d = Path(root) / "reports" / "selections" / run_id
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_metadata": {"signal_date": signal_date},
        "stats": {"guards_skipped": guards_skipped, "valid": 4984},
        "consensus": [{"code": c, "composite_score": s, **(flags or {}).get(c, {})}
                      for c, s in rows],
    }
    if synthetic:
        payload["synthetic_data"] = True
    (d / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def _fps(directory: Path, source="2026-12-04_100000") -> dict[str, str]:
    """把 source_archive 固定成同一个，单独比「内容变化是否进指纹」。"""
    components = dict(rf.build_components(rf.load_archive(directory)),
                      source_archive=source, signal_date="2026-12-04")
    return rf.fingerprints(components)


def test_same_input_twice_same_sha(tmp_path):
    d = _write(tmp_path, "2026-12-04_100000", _rows())
    first = rf.fingerprints(rf.build_components(rf.load_archive(d)))
    second = rf.fingerprints(rf.build_components(rf.load_archive(d)))
    assert first == second
    assert len(first["archive_sha256"]) == 64 and len(first["roster_sha256"]) == 64

    p1 = rf.analyze(tmp_path, "2026-12-04")
    p2 = rf.analyze(tmp_path, "2026-12-04")
    strip = lambda p: [(a["run_id"], a["archive_sha256"], a["roster_sha256"]) for a in p["archives"]]  # noqa: E731
    assert strip(p1) == strip(p2)
    assert p1["checks"]["deterministic"] is True


def test_top_k_order_and_score_changes_change_sha(tmp_path):
    rows = _rows()
    a = _write(tmp_path, "2026-12-04_100000", rows)
    swapped = list(rows)
    swapped[10], swapped[11] = rows[11], rows[10]          # 同分段换位：分数不变、顺序变
    b = _write(tmp_path, "2026-12-04_110000", swapped)
    fa, fb = _fps(a), _fps(b)
    assert fa["roster_sha256"] != fb["roster_sha256"]
    assert fa["archive_sha256"] != fb["archive_sha256"]

    rescored = list(rows)
    rescored[5] = (rows[5][0], rows[5][1] - 0.01)          # 第 6 名分差 0.01
    c = _write(tmp_path, "2026-12-04_120000", rescored)
    assert _fps(a)["roster_sha256"] != _fps(c)["roster_sha256"]


def test_below_top_k_changes_do_not_move_roster_sha(tmp_path):
    rows = _rows(n=40)
    a = _write(tmp_path, "2026-12-04_100000", rows)
    tail = list(rows)
    tail[30], tail[31] = rows[31], rows[30]                # 31/32 名互换：top30 没动
    b = _write(tmp_path, "2026-12-04_110000", tail)
    assert _fps(a)["roster_sha256"] == _fps(b)["roster_sha256"]


def test_fold_flags_enter_archive_fingerprint(tmp_path):
    rows = _rows()
    a = _write(tmp_path, "2026-12-04_100000", rows)
    b = _write(tmp_path, "2026-12-04_110000", rows,
               flags={rows[0][0]: {"ai_veto": True},
                      rows[-1][0]: {"industry_overweight": True}})  # 一只在榜、一只在榜外
    fa, fb = _fps(a), _fps(b)
    assert fa["roster_sha256"] == fb["roster_sha256"]        # 名单本体没动
    assert fa["archive_sha256"] != fb["archive_sha256"]      # 折算集合进了指纹
    comps = rf.build_components(rf.load_archive(b))
    assert comps["folds"]["ai_veto"] == [rows[0][0]]
    assert comps["folds"]["industry_overweight"] == [rows[-1][0]]


def test_int_and_float_scores_normalise_the_same(tmp_path):
    rows = [(f"{i:06d}", 20) for i in range(5)] + [(f"{i:06d}", 12.4) for i in range(5, 35)]
    a = _write(tmp_path, "2026-12-04_100000", rows)
    as_float = [(c, float(s)) for c, s in rows]
    b = _write(tmp_path, "2026-12-04_110000", as_float)
    assert _fps(a)["roster_sha256"] == _fps(b)["roster_sha256"]


def test_fixture_synthetic_and_stale_archives_are_excluded(tmp_path):
    rows = _rows()
    _write(tmp_path, "2026-12-04_100000", rows)
    _write(tmp_path, "2026-12-04_220000", rows[:1], guards_skipped=True)   # 夹具
    _write(tmp_path, "2026-12-04_230000", rows[:1], synthetic=True)        # 合成
    _write(tmp_path, "2026-12-03_090000", rows[:4], signal_date="2026-12-03")  # 日期不符
    p = rf.analyze(tmp_path, "2026-12-04")
    assert p["groups"]["production"] == ["2026-12-04_100000"]
    assert dict(p["groups"]["skipped"])["2026-12-04_220000"] == "guards_skipped"
    assert dict(p["groups"]["skipped"])["2026-12-04_230000"] == "synthetic"
    assert p["pick"]["run_id"] == "2026-12-04_100000"
    assert p["checks"]["n_production"] == 1


def test_unreadable_archive_counts_as_skipped(tmp_path):
    d = _write(tmp_path, "2026-12-04_220000", _rows()[:2])
    (d / "selection.json").write_text("{not json", encoding="utf-8")
    _write(tmp_path, "2026-12-04_100000", _rows())
    p = rf.analyze(tmp_path, "2026-12-04")
    assert p["groups"]["production"] == ["2026-12-04_100000"]
    assert any(name == "2026-12-04_220000" and reason.startswith("unreadable")
               for name, reason in p["groups"]["skipped"])


def test_local_scan_matches_forward_ledger(tmp_path):
    pytest.importorskip("pipeline.forward_ledger", reason="需要 pandas")
    rows = _rows()
    _write(tmp_path, "2026-12-04_100000", rows)
    _write(tmp_path, "2026-12-04_110000", rows[:2], guards_skipped=True)
    prod, skipped = rf.scan_archives(tmp_path, "2026-12-04")
    assert [p.name for p in prod] == ["2026-12-04_100000"]
    from pipeline.forward_ledger import find_source_archive, scan_source_archives
    fp, fs = scan_source_archives(tmp_path / "reports" / "selections", "2026-12-04")
    assert [p.name for p in fp] == [p.name for p in prod]
    assert sorted(n for n, _ in fs) == sorted(n for n, _ in skipped)
    assert find_source_archive(tmp_path / "reports" / "selections", "2026-12-04").name == prod[0].name


def test_boundary_reports_tie_block(tmp_path):
    rows = _rows(n=40, tie_after=10, tie=12.4)   # 12.4 从第 11 名铺到第 40 名，跨过第 30 名
    d = _write(tmp_path, "2026-12-04_100000", rows)
    bd = rf.boundary(rf.load_archive(d), 30)
    assert bd["kth_score"] == 12.4
    assert bd["tie_block_size"] == 30 and bd["n_below_in_tie"] == 10


def test_identical_rosters_are_flagged_not_distinct(tmp_path):
    rows = _rows()
    _write(tmp_path, "2026-12-04_100000", rows)
    _write(tmp_path, "2026-12-04_110000", rows)
    p = rf.analyze(tmp_path, "2026-12-04")
    assert p["checks"]["n_distinct_archive"] == 2       # source_archive 不同 → 档指纹不同
    assert p["checks"]["n_distinct_roster"] == 1
    assert p["checks"]["all_same_roster"] is True
    assert p["verdict"]["code"] == "roster_identical"


@pytest.mark.skipif(not (ROOT / "data" / "reports" / "selections" / "2026-12-04_204049_064526").is_dir(),
                    reason="12-04 生产归档不在本机")
def test_real_2026_12_04_nine_distinct_fingerprints():
    p = rf.analyze(ROOT / "data", "2026-12-04", 30)
    assert p["checks"]["n_production"] == 9
    assert p["checks"]["n_distinct_archive"] == 9
    assert p["checks"]["n_distinct_roster"] == 9
    assert p["checks"]["deterministic"] is True
    assert p["pick"]["run_id"] == "2026-12-04_204049_064526"
    assert sum(1 for a in p["archives"] if a["is_pick"]) == 1
    try:
        from pipeline.forward_ledger import find_source_archive
    except Exception:  # noqa: BLE001 — 缺依赖时只核本地口径
        return
    assert find_source_archive(ROOT / "data" / "reports" / "selections",
                               "2026-12-04").name == p["pick"]["run_id"]
