"""tests/test_breakeven_refs_table.py — 打平点/成本四数四单位引用底稿（q-605）

守五件事：
1. **来源真实**：每一行的 `source_json` 文件存在，且字段值等于表里的值（改源不改表要报错）；
2. **单位换算**：26.1 bp/单位 → 52.2 bp/轮；27.2 bp/轮 → 13.6 bp/单位（一轮 = 2 × 每单位 Σ|Δw|）；
3. **逐位重生成**：`render_csv()` 与落盘 CSV 字节相同；
4. **未归一不可相减**：`compare_bp()` 单位不同直接抛 UnitMismatch，27.2 对 26.1 不是 -1.1；
5. **可引用写法自带两个单位**，抄一行不会只剩裸数字。
"""
from __future__ import annotations

import csv
import importlib.util
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "breakeven_refs_table_under_test", ROOT / "scripts" / "breakeven_refs_table.py")
brt = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = brt
_spec.loader.exec_module(brt)


def _rows() -> list[dict[str, str]]:
    """从生成器读行，不依赖 data/ 下的落盘件（data/ 被 .gitignore 整体忽略）。"""
    return list(csv.DictReader(io.StringIO(brt.render_csv())))


def test_four_rows_with_expected_native_values():
    rows = _rows()
    assert [r["ref_id"] for r in rows] == [
        "be_alpha_power_monthly",
        "be_quarterly_cost_grid_monthly",
        "be_cost_grid_buyhold_zero",
        "cost_measured_current",
    ]
    assert [r["value"] for r in rows] == ["25.8", "20.2", "26.1", "27.2"]
    assert [r["unit"] for r in rows] == [brt.PER_UNIT] * 3 + [brt.PER_ROUND]


def test_every_source_file_exists_and_matches():
    assert brt.verify_sources() == []


def test_source_mismatch_is_caught(monkeypatch: pytest.MonkeyPatch):
    """改表里的值而源 JSON 没变，必须报错；否则底稿会静默漂移。"""
    rigged = [dict(r) for r in brt.REFS]
    rigged[0]["value"] = 26.0
    monkeypatch.setattr(brt, "REFS", rigged)
    errors = brt.verify_sources()
    assert len(errors) == 1
    assert "be_alpha_power_monthly" in errors[0]


def test_unit_conversion_26_1_to_52_2_per_round():
    assert brt.to_per_round(26.1, brt.PER_UNIT) == pytest.approx(52.2)
    assert brt.to_per_unit(26.1, brt.PER_UNIT) == pytest.approx(26.1)


def test_unit_conversion_27_2_to_13_6_per_unit():
    assert brt.to_per_unit(27.2, brt.PER_ROUND) == pytest.approx(13.6)
    assert brt.to_per_round(27.2, brt.PER_ROUND) == pytest.approx(27.2)


def test_unknown_unit_raises():
    with pytest.raises(brt.UnitMismatch):
        brt.to_per_round(27.2, "bp/手")
    with pytest.raises(brt.UnitMismatch):
        brt.to_per_unit(27.2, "bp/手")


@pytest.mark.parametrize("row", _rows(), ids=lambda r: r["ref_id"])
def test_normalized_columns_are_consistent(row: dict[str, str]):
    per_unit = float(row["value_per_unit_bp"])
    per_round = float(row["value_per_round_bp"])
    assert per_round == pytest.approx(2 * per_unit)
    assert float(row["value"]) == pytest.approx(
        per_unit if row["unit"] == brt.PER_UNIT else per_round
    )


def test_csv_regeneration_is_byte_identical(tmp_path: Path):
    first = brt.write_csv(tmp_path / "first.csv")
    second = brt.write_csv(tmp_path / "second.csv")
    assert first.read_bytes() == second.read_bytes()
    data = first.read_bytes()
    assert b"\r" not in data  # 跨平台重跑不能变行尾
    assert not data.startswith(b"\xef\xbb\xbf")  # 不能带 BOM
    # data/ 被 .gitignore 整体忽略（约 21GB 原始数据层），干净 clone 上没有这份 CSV；
    # 工作区里有时必须与重生成一致。
    if brt.OUT_CSV.is_file():
        assert brt.OUT_CSV.read_bytes() == data


def test_check_mode_matches_tmp_copy(tmp_path: Path):
    out = tmp_path / "alt.csv"
    brt.write_csv(out)
    assert brt.main(["--check", "--out", str(out)]) == 0
    out.write_text(out.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert brt.main(["--check", "--out", str(out)]) == 1


def test_compare_bp_rejects_mixed_units_but_allows_same_scale():
    # 26.1 与 27.2 单位不同：直接相减是 -1.1，是错的读法
    with pytest.raises(brt.UnitMismatch):
        brt.compare_bp(27.2, brt.PER_ROUND, 26.1, brt.PER_UNIT)
    # 同尺子：52.2 bp/轮 − 27.2 bp/轮 = 余量 +25.0；26.1 − 13.6 每单位 = 余量 +12.5
    assert brt.compare_bp(52.2, brt.PER_ROUND, 27.2, brt.PER_ROUND)["diff_bp"] == pytest.approx(25.0)
    assert brt.compare_bp(26.1, brt.PER_UNIT, 13.6, brt.PER_UNIT)["diff_bp"] == pytest.approx(12.5)


def test_citable_form_carries_both_units():
    for row in _rows():
        form = row["citable_form"]
        assert row["value"] in form
        assert row["value_per_round_bp"] in form
        assert "bp/轮" in form
        assert "bp/单位" in form
