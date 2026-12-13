"""q-509 统计口径索引单测：全部合成 JSON，不读生产报告。
覆盖 字段认领（水平/派生 t、IR、n_months）、三件套自洽判定、区间抽取与 CLI rc。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import stats_provenance_index as spi  # noqa: E402


def write_json(tmp_path: Path, name: str, payload: dict) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return p


CONSISTENT = {
    "meta": {"window": ["2025-07-01", "2026-12-04"]},
    "alpha": {"n_months": 17, "t_stat": 0.309, "info_ratio": 0.26},
}


# ---------------------------------------------------------------- 字段认领

@pytest.mark.parametrize("key,parent,kind", [
    ("t_stat", "", "t"),
    ("t", "", "t"),
    ("t_16", "", "t"),
    ("t_rt", "", "t"),
    ("t_stat_16bp", "", "t"),
    ("delta_t", "", "t_derived"),
    ("paired_t", "", "t_derived"),
    ("t_boot", "", "t_derived"),
    ("t_stat_diff", "", "t_derived"),
    ("t", "spread", "t_derived"),
    ("t", "entered", "t_derived"),
    ("info_ratio", "", "ir"),
    ("ir", "", "ir"),
    ("ir_rt", "", "ir"),
    ("n_months", "", "n_months"),
    ("period_months", "", "n_months"),
    ("months", "", "n_months"),
])
def test_classify_recognised(key, parent, kind):
    assert spi.classify_key(key, parent) == kind


@pytest.mark.parametrize("key", [
    "t_passed", "t_detail", "tiers", "turnover", "turnover_sum", "trials",
    "required_months", "needed_months", "min_months", "n_dates", "value",
])
def test_classify_ignored(key):
    assert spi.classify_key(key) is None


# ---------------------------------------------------------------- 三件套

def _triple(n, t, ir, span=None, n_key="n_months"):
    return spi.build_triple("f.json", "alpha", span, n_key, n, "t_stat", t, "info_ratio", ir)


def test_annualized_ir_is_consistent():
    tr = _triple(17, 0.309, 0.26)
    assert tr.verdict == "annualized"
    assert tr.k == pytest.approx(math.sqrt(12), rel=0.02)
    # t ≈ IR × √(n/12)
    assert tr.t_implied == pytest.approx(0.26 * math.sqrt(17 / 12), rel=1e-9)
    assert tr.rel_diff < 0.01


def test_raw_ir_is_unannualized():
    raw_sr = 0.309 / math.sqrt(17)
    tr = _triple(17, 0.309, raw_sr)
    assert tr.verdict == "raw"
    assert tr.k == pytest.approx(1.0, rel=1e-6)


def test_incomparable_when_frequency_mismatch():
    tr = _triple(17, 0.309, 3.0)
    assert tr.verdict == "incomparable"
    assert tr.k > 10


def test_sign_flip_when_t_and_ir_disagree():
    tr = _triple(17, -0.5, 0.5)
    assert tr.verdict == "sign_flip"


def test_zero_n_degrades():
    assert _triple(0, 0.3, 0.2).verdict == "degenerate"
    assert _triple(17, 0.0, 0.2).verdict == "degenerate"


def test_span_months_inclusive():
    assert spi.month_span(["2025-07-01", "2026-12-04"]) == 18
    assert spi.month_span(["2021-12-01", "2026-12-04"]) == 61
    assert spi.month_span(None) is None
    assert spi.month_span(["", ""]) is None


def test_span_gap_flags_parameter_months():
    # n_months=5 但窗口横跨 18 个月：这是窗口参数，不是样本量
    tr = _triple(5, 0.3, 0.26, span=["2025-07-01", "2026-12-04"])
    assert tr.span_months == 18
    assert tr.span_gap == 13


def test_span_gap_tolerates_edge_partials():
    tr = _triple(17, 0.309, 0.26, span=["2025-07-01", "2026-12-04"])
    assert tr.span_gap == 1          # 首尾不足月，允许 ≤2


def test_span_gap_only_for_canonical_n_key():
    # months/period_months 语义是区间参数，不做窗口核对
    tr = _triple(5, 0.3, 0.26, span=["2025-07-01", "2026-12-04"], n_key="period_months")
    assert tr.span_months == 18
    assert tr.span_gap is None


# ---------------------------------------------------------------- 区间抽取

def test_find_span_from_meta_window():
    root = {"meta": {"window": ["2025-07-01", "2026-12-04"]}, "alpha": {}}
    assert spi.find_span(root["alpha"], [root], "alpha.t_stat", None) == ["2025-07-01", "2026-12-04"]


def test_find_span_prefers_scoped_windows():
    root = {
        "meta": {"window": ["2025-07-01", "2026-12-04"]},
        "windows": {
            "reference": {"window": ["2025-07-01", "2026-12-04"]},
            "under_test": {"window": ["2024-07-01", "2025-06-30"]},
        },
        "results": {"under_test": {"t_stat": 0.1}},
    }
    got = spi.find_span(root["results"]["under_test"], [root, root["results"]],
                        "results.under_test.t_stat", None)
    assert got == ["2024-07-01", "2025-06-30"]


def test_find_span_nearest_wins_over_meta():
    root = {"meta": {"window": ["2021-12-01", "2026-12-04"]},
            "seg": {"window": ["2025-07-01", "2026-12-04"], "t_stat": 0.3}}
    assert spi.find_span(root["seg"], [root], "seg.t_stat", None) == ["2025-07-01", "2026-12-04"]


def test_find_span_file_default_last():
    assert spi.find_span({}, [], "x", ["2024-01-01", "2024-12-31"]) == ["2024-01-01", "2024-12-31"]


def test_find_span_none_when_unlabelled():
    assert spi.find_span({}, [], "x", None) is None


def test_collect_windows_dedupes():
    wins = []
    spi.collect_windows({"meta": {"window": ["2025-07-01", "2026-12-04"]},
                         "a": {"window": ["2025-07-01", "2026-12-04"]}}, wins)
    assert len(wins) == 2 and {tuple(w) for w in wins} == {("2025-07-01", "2026-12-04")}


# ---------------------------------------------------------------- 端到端

def test_load_reports_end_to_end(tmp_path):
    write_json(tmp_path, "a.json", CONSISTENT)
    entries, triples, skipped = spi.load_reports(str(tmp_path))
    assert skipped == []
    assert len(triples) == 1
    tr = triples[0]
    assert tr.verdict == "annualized"
    assert tr.span == ["2025-07-01", "2026-12-04"]
    kinds = {e.kind for e in entries}
    assert kinds == {"t", "ir", "n_months"}


def test_derived_t_not_in_triples(tmp_path):
    write_json(tmp_path, "b.json", {
        "meta": {"window": ["2025-07-01", "2026-12-04"]},
        "variants": [{"t_stat": 0.172, "info_ratio": 0.145, "paired_t": -1.119, "n_months": 17}],
    })
    entries, triples, _ = spi.load_reports(str(tmp_path))
    assert len(triples) == 1
    assert triples[0].t_key == "t_stat"
    derived = [e for e in entries if e.kind == "t_derived"]
    assert [e.key for e in derived] == ["paired_t"]
    assert derived[0].value == pytest.approx(-1.119)


def test_required_months_is_not_sample_size(tmp_path):
    write_json(tmp_path, "c.json", {
        "meta": {"window": ["2025-07-01", "2026-12-04"]},
        "alpha": {"n_months": 17, "t_stat": 0.309, "info_ratio": 0.26, "required_months": 1396},
    })
    entries, triples, _ = spi.load_reports(str(tmp_path))
    n_entries = [e for e in entries if e.kind == "n_months"]
    assert [e.value for e in n_entries] == [17]
    assert triples[0].n == 17


def test_load_reports_skips_own_output(tmp_path):
    write_json(tmp_path, "stats_provenance_2026.json",
               {"generated_by": "scripts/stats_provenance_index.py",
                "triples": [{"t": 0.309, "ir": 0.26, "n": 17}]})
    entries, triples, skipped = spi.load_reports(str(tmp_path))
    assert entries == [] and triples == [] and skipped == []


def test_load_reports_tolerates_broken_json(tmp_path):
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    write_json(tmp_path, "ok.json", CONSISTENT)
    entries, triples, skipped = spi.load_reports(str(tmp_path))
    assert skipped == ["bad.json"]
    assert len(triples) == 1


def test_cross_span_rows_needs_two_spans(tmp_path):
    write_json(tmp_path, "one.json", {
        "meta": {"window": ["2025-07-01", "2026-12-04"]},
        "a": {"t_stat": 0.3, "n_months": 17},
    })
    write_json(tmp_path, "two.json", {
        "meta": {"window": ["2021-12-01", "2026-12-04"]},
        "a": {"t_stat": 1.7, "n_months": 60},
    })
    entries, _, _ = spi.load_reports(str(tmp_path))
    rows = spi.cross_span_rows(entries)
    keys = {r["key"] for r in rows}
    assert {"t_stat", "n_months"} <= keys
    t_row = next(r for r in rows if r["key"] == "t_stat")
    assert t_row["n_spans"] == 2 and t_row["n_files"] == 2


def test_render_md_has_all_sections(tmp_path):
    write_json(tmp_path, "a.json", CONSISTENT)
    entries, triples, skipped = spi.load_reports(str(tmp_path))
    md = spi.render_md(entries, triples, spi.summarize(triples), skipped,
                       spi.cross_span_rows(entries))
    for title in ("口径词典", "口径签名表", "同名指标跨区间", "不可比", "n_months 与声明区间不符", "引用规则"):
        assert title in md


def test_main_writes_json_and_md(tmp_path):
    write_json(tmp_path, "a.json", CONSISTENT)
    out_json = tmp_path / "idx.json"
    out_md = tmp_path / "idx.md"
    rc = spi.main(["--reports-dir", str(tmp_path), "--json-out", str(out_json), "--md-out", str(out_md)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["triple_count"] == 1
    assert payload["incomparable_count"] == 0
    # entries 按文件聚合：[json_path, kind, key, value, span]
    first = payload["entries"]["a.json"][0]
    assert first[0].startswith("alpha.")
    assert len(payload["entries"]) == 1
    assert len(out_json.read_text(encoding="utf-8").splitlines()) < 30   # 一个文件一行，不膨胀
    assert "统计口径索引" in out_md.read_text(encoding="utf-8")


def test_main_check_does_not_write(tmp_path):
    write_json(tmp_path, "a.json", CONSISTENT)
    out_json = tmp_path / "idx.json"
    out_md = tmp_path / "idx.md"
    rc = spi.main(["--reports-dir", str(tmp_path), "--json-out", str(out_json),
                   "--md-out", str(out_md), "--check"])
    assert rc == 0
    assert not out_json.exists() and not out_md.exists()


def test_main_returns_1_on_incomparable(tmp_path):
    write_json(tmp_path, "bad.json", {
        "meta": {"window": ["2025-07-01", "2026-12-04"]},
        "alpha": {"n_months": 17, "t_stat": 0.309, "info_ratio": 3.0},
    })
    rc = spi.main(["--reports-dir", str(tmp_path), "--json-out", str(tmp_path / "i.json"),
                   "--md-out", str(tmp_path / "i.md"), "--check"])
    assert rc == 1


def test_main_returns_2_on_missing_dir(tmp_path):
    rc = spi.main(["--reports-dir", str(tmp_path / "nope")])
    assert rc == 2


def test_summarize_groups_by_signature(tmp_path):
    write_json(tmp_path, "a.json", CONSISTENT)
    write_json(tmp_path, "b.json", {
        "meta": {"window": ["2024-07-01", "2025-06-30"]},
        "alpha": {"n_months": 11, "t_stat": 0.2, "info_ratio": 0.209},  # SR_m*√12
    })
    entries, triples, _ = spi.load_reports(str(tmp_path))
    rows = spi.summarize(triples)
    assert len(rows) == 1
    assert rows[0]["count"] == 2 and rows[0]["n_files"] == 2
    assert rows[0]["signature"]["verdict"] == "annualized"
