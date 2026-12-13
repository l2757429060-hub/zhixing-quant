"""tests/test_cost_grid_index.py — 成本网格结构化索引（q-593）

盯住四件容易错的事：
1. md 8 张表必须解析出 30 格 × 4 口径 = 120 个值，少解析一张表不能静默通过；
2. md↔json 对账容差是「半个末位」，改一个格值必须被抓出来（不靠人眼）；
3. 「未穿越」必须映射成 crossed=false，不许被读成 0 / NaN；
4. 头条口径的派生校验（成本拖累恒等式、余量 12.5bp、−1.1bp 单位错配）要能防住 q-098 那类错读。
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cgi = _load("cost_grid_index_under_test", "scripts/cost_grid_index.py")


@pytest.fixture(scope="module")
def index():
    return cgi.build()


# ---------------------------------------------------------------- 轴与格数

def test_thirty_cells_and_axes(index):
    assert len(index["cells"]) == 30
    assert index["axes"]["stamp_duty_bp"] == [0, 10]
    assert index["axes"]["slippage_bp"] == [0, 5, 10, 20, 30]
    assert index["axes"]["impact_bp"] == [0, 5, 10]
    keys = {(c["stamp_duty_bp"], c["slippage_bp"], c["impact_bp"]) for c in index["cells"]}
    assert len(keys) == 30


def test_every_cell_has_four_metrics(index):
    fields = ("annual_net_pct", "excess_pct", "buyhold_net_pct", "buyhold_excess_pct")
    for c in index["cells"]:
        for f in fields:
            assert isinstance(c[f], float), f"{c['stamp_duty_bp']}/{c['slippage_bp']}/{c['impact_bp']} 缺 {f}"
    # 网格嵌套结构与 cells 一一对应
    assert set(index["grid"]) == {"0", "10"}
    assert sum(len(slip) for slip in index["grid"]["0"].values()) == 15


def test_cell_values_converted_to_percent(index):
    g = cgi.cell_at(index, 10, 10, 10)
    assert g is not None and g["impact_bp"] == 10
    assert g["annual_net_pct"] == pytest.approx(8.32, abs=0.01)
    assert g["buyhold_excess_pct"] == pytest.approx(-0.4492, abs=0.001)
    assert g["turnover_cost_bp"] == pytest.approx(28.0, abs=0.01)


def test_grid_index_points_at_same_cell(index):
    """grid 存的是下标，必须和 cells 指同一个格（防重复结构双份漂移）。"""
    for stamp, slips in index["grid"].items():
        for slip, impacts in slips.items():
            for impact, i in impacts.items():
                c = index["cells"][i]
                assert (str(c["stamp_duty_bp"]), str(c["slippage_bp"]), str(c["impact_bp"])) \
                    == (stamp, slip, impact)


# ---------------------------------------------------------------- md 解析

def test_md_parser_finds_eight_tables():
    md = cgi.parse_md(cgi.GRID_MD)
    assert len(md["grids"]) == 8, "2 印花税档 × 4 口径"
    for (tax, metric), cells in md["grids"].items():
        assert len(cells) == 15, f"{tax}/{metric} 只解析出 {len(cells)} 格"
    assert len(md["boundaries"]) == 6
    assert set(md["anchors"]) == {"reference", "buyhold"}


def test_md_json_consistency_is_clean(index):
    con = index["consistency"]
    assert con["md_cells_checked"] == 120
    assert con["md_vs_json_mismatches"] == []
    assert con["boundary_mismatches"] == []
    assert con["anchor_mismatches"] == []
    assert con["ok"] is True


def test_corrupted_md_cell_is_caught(tmp_path, index):
    """改一个格值（+15.01% → +15.51%），对账必须报出来而不是放过。"""
    bad_md = tmp_path / "cost_grid_bad.md"
    text = cgi.GRID_MD.read_text(encoding="utf-8")
    assert "| 0 | +15.01% |" in text
    bad_md.write_text(text.replace("| 0 | +15.01% |", "| 0 | +15.51% |", 1), encoding="utf-8")
    bad = cgi.build(cgi.GRID_JSON, bad_md)
    assert bad["consistency"]["ok"] is False
    assert len(bad["consistency"]["md_vs_json_mismatches"]) == 1
    mm = bad["consistency"]["md_vs_json_mismatches"][0]
    assert mm["md"] == 15.51 and mm["json"] == pytest.approx(15.01, abs=0.01)


def test_missing_md_table_is_caught(tmp_path):
    """少一整张表（删掉「印花税 10bp：超额矩阵（买入持有口径）」段）→ 格值数不足，ok=False。"""
    bad_md = tmp_path / "cost_grid_missing.md"
    lines = cgi.GRID_MD.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines)
                 if "印花税 10bp：超额矩阵（买入持有口径）" in l)
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
    bad_md.write_text("\n".join(lines[:start] + lines[end:]), encoding="utf-8")
    bad = cgi.build(cgi.GRID_JSON, bad_md)
    assert bad["consistency"]["md_cells_checked"] == 120
    assert bad["consistency"]["ok"] is False
    assert any("缺失" in m.get("problem", "") for m in bad["consistency"]["md_vs_json_mismatches"]), \
        "缺整张表要报「缺失」而不是静默少查 15 格"


# ---------------------------------------------------------------- 归零边界

def test_uncrossed_is_null_and_flagged_not_zero(index):
    rows = {(b["stamp_duty_bp"], b["impact_bp"]): b for b in index["breakeven"]}
    b00 = rows[(0, 0)]
    assert b00["net_zero_slippage_bp"] is None
    assert b00["buyhold_excess_zero_slippage_bp"] == pytest.approx(23.0957, abs=1e-6)
    assert b00["buyhold_excess_zero_cost_bp"] == pytest.approx(26.1, abs=1e-6)
    # 「未穿越」不等于 0：不许出现 0.0 冒充边界
    for b in index["breakeven"]:
        for k in ("net_zero_cost_bp", "excess_zero_cost_bp", "buyhold_net_zero_cost_bp"):
            assert b[k] is None or abs(b[k]) > 5


def test_boundary_crossing_matches_md(index):
    md = cgi.parse_md(cgi.GRID_MD)
    md_rows = {(r["stamp_duty_bp"], r["impact_bp"]): r for r in md["boundaries"]}
    for b in index["breakeven"]:
        m = md_rows[(b["stamp_duty_bp"], b["impact_bp"])]
        assert m["buyhold_excess"]["crossed"] is True
        assert m["buyhold_excess"]["cost_bp"] == pytest.approx(
            b["buyhold_excess_zero_cost_bp"], abs=0.05)


# ---------------------------------------------------------------- 头条口径

def test_claims_identity_and_margin(index):
    claims = {c["id"]: c for c in index["claims"]}
    assert claims["c1"]["verdict"] == "pass"          # 27.23 × 12.0107 / 1e4 = 3.27%
    assert claims["c1"]["computed"] == pytest.approx(3.2706, abs=0.001)
    assert claims["c2"]["verdict"] == "pass"
    assert claims["c3"]["value"] == pytest.approx(26.1, abs=0.05)
    assert claims["c4"]["value"] == pytest.approx(12.485, abs=0.01)
    assert claims["c6"]["value"] == pytest.approx(0.3, abs=0.05)


def test_unit_mismatch_claim_is_flagged(index):
    claims = {c["id"]: c for c in index["claims"]}
    c5 = claims["c5"]
    assert c5["verdict"] == "unit_mismatch"
    assert "双边" in c5["basis"] and "单边" in c5["basis"]
    assert c5["value"] == pytest.approx(1.13, abs=0.02)


# ---------------------------------------------------------------- 落盘不出漂移

def test_committed_index_matches_fresh_build(index):
    tracked = ROOT / "reports" / "cost_grid_index_2026.json"
    assert tracked.exists(), "索引未入库：先跑 python scripts/cost_grid_index.py"
    old = json.loads(tracked.read_text(encoding="utf-8"))
    assert cgi._strip_volatile(old) == cgi._strip_volatile(index), \
        "已落盘索引与重建结果漂移：源 md/json 变了要重跑 build"


def test_mirror_copy_is_byte_identical():
    tracked = ROOT / "reports" / "cost_grid_index_2026.json"
    mirror = ROOT / "data" / "reports" / "cost_grid_index_2026.json"
    assert mirror.exists(), "data/reports 镜像缺失"
    assert tracked.read_bytes() == mirror.read_bytes()


def test_verify_cli_passes(index):
    assert cgi.main(["verify"]) == 0


def test_lookup_cli_and_out_of_grid():
    assert cgi.main(["lookup", "0", "0", "0"]) == 0
    assert cgi.main(["lookup", "0", "7", "0"]) == 2   # 7bp 不在滑点轴上
    assert cgi.cell_at(cgi.build(), 0, 7, 0) is None
