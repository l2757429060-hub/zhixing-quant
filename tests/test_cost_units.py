"""成本常量单一来源（q-240）：值不变、只换引用。

守三件事：
1. `research/cost_units.py` 里两个常量与旧写法**逐位相同**（换引用不许改数）；
2. 五个主力脚本里不再出现裸 ``0.00272``（旧乘子只能经常量引用）；
3. 常量插进报告文案后，印出来的仍是原来的 ``0.00272``（文本输出不变）。
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from research import cost_units as cu
from research import topn_cost_grid as tcg
from research import turnover_budget as tb
from scripts import gap_band as gb
from scripts import hold_band as hb
from scripts import industry_cap as ic

ROOT = Path(__file__).resolve().parents[1]
FIVE_SCRIPTS = (
    ROOT / "scripts" / "hold_band.py",
    ROOT / "scripts" / "gap_band.py",
    ROOT / "scripts" / "industry_cap.py",
    ROOT / "research" / "topn_cost_grid.py",
    ROOT / "research" / "turnover_budget.py",
)
# 用拼接构造，免得本文件自己变成「裸字面量」的反例
LEGACY_TEXT = "0." + "00272"
BARE = re.compile(r"(?<![\d.])" + re.escape(LEGACY_TEXT) + r"(?![\d])")


def test_unit_constants_are_bitwise_identical():
    assert cu.BILATERAL_1TICK == 0.0013615
    assert cu.LEGACY_272 == 0.00272
    assert cu.BASELINE_16BP == 0.0016
    # 旧乘子是「27.2bp/轮买卖」被当成「每单位 Σ|Δw|」，满仓对倒一轮 Σ|Δw|≈2，
    # 所以旧值 ≈ 2× 真实单位成本（实收 54.4bp/轮买卖）
    assert math.isclose(cu.LEGACY_272, 2 * cu.BILATERAL_1TICK, rel_tol=1e-2)


def test_bp_literals_track_units_and_roundtrip_is_float_lossy():
    assert cu.BILATERAL_1TICK_BP == 13.615
    assert cu.LEGACY_272_BP == 27.2
    assert cu.BASELINE_16BP_BP == 16.0
    assert abs(cu.BILATERAL_1TICK_BP / 1e4 - cu.BILATERAL_1TICK) < 1e-15
    assert abs(cu.LEGACY_272_BP / 1e4 - cu.LEGACY_272) < 1e-15
    assert abs(cu.BASELINE_16BP_BP / 1e4 - cu.BASELINE_16BP) < 1e-15
    # 这就是 bp 侧要写字面量、不能互相换算的原因
    assert math.isclose(cu.LEGACY_272 * 1e4, 27.200000000000003, rel_tol=0, abs_tol=0)


@pytest.mark.parametrize("path", FIVE_SCRIPTS, ids=lambda p: p.name)
def test_no_bare_legacy_literal_in_five_scripts(path: Path):
    text = path.read_text(encoding="utf-8")
    assert BARE.findall(text) == [], f"{path.name} 仍有裸 {LEGACY_TEXT}"


@pytest.mark.parametrize("path", FIVE_SCRIPTS, ids=lambda p: p.name)
def test_five_scripts_import_cost_units(path: Path):
    text = path.read_text(encoding="utf-8")
    assert "from research import cost_units as cu" in text


def test_scripts_export_same_values_as_single_source():
    assert hb.CURRENT_COST == cu.BILATERAL_1TICK
    assert hb.LEGACY_COST_272 == cu.LEGACY_272
    assert hb.BASELINE_COST == cu.BASELINE_16BP
    assert gb.COST_136BP == cu.BILATERAL_1TICK
    assert gb.COST_272BP_LEGACY == cu.LEGACY_272
    assert gb.COST_16BP == cu.BASELINE_16BP
    assert ic.CURRENT_COST == cu.BILATERAL_1TICK
    assert ic.LEGACY_COST == cu.LEGACY_272
    assert tcg.CURRENT_COST_BP == cu.BILATERAL_1TICK_BP
    assert tcg.LEGACY_COST_BP == cu.LEGACY_272_BP
    assert tb.CURRENT_COST == cu.BILATERAL_1TICK
    assert tb.LEGACY_COST_272 == cu.LEGACY_272


def test_rendered_doc_text_keeps_old_literal():
    # 报告文案从裸字面量改成插值，印出来的字符必须还是原来那串
    assert f"{cu.LEGACY_272}" == LEGACY_TEXT
    assert f"{cu.BILATERAL_1TICK_BP}" == "13.615"
