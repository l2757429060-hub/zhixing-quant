"""成本四块分解的边际弹性（q-311）：只守分解与场景构造，不重跑回测。

守四件事：
1. 四项加总必须逐位等于 13.615（``research/cost_units.BILATERAL_1TICK_BP``），
   否则整张 ±5bp 表的单位成本就跑了另一档；
2. 单位成本公式必须与 ``scripts.cost_grid.turnover_cost_bp`` 同式（印花除以 2）；
3. 场景构造：三块 1:1 平移 +5bp 都落到 18.615，印花 +5bp 只落到 16.115；
   四块同向 +5bp = 31.115，粗暴 1:1 叠加 = 33.615；
4. 物理档不允许负费率（夹 0），影子档才允许（只做对称性检验）。

净值与超额用 ``scripts.hold_band`` 的既有实现，本文件不复制那套算法。
"""
from __future__ import annotations

import pytest

from research import cost_component_elasticity as cce
from research import cost_units as cu
from scripts import cost_grid as cg
from scripts import oos_validate as ov


def test_decomposition_sums_to_bilateral_1tick():
    base = cce.base_blocks()
    assert base == {"commission": 3.0, "slippage": 10.615, "impact": 0.0, "stamp": 0.0}
    assert abs(cce.unit_cost_bp(base) - cu.BILATERAL_1TICK_BP) < 1e-12


def test_commission_is_oos_validate_contract_rate():
    assert cce.COMMISSION_BP == round(ov.COMMISSION_RATE * 1e4, 6) == 3.0
    assert cce.SLIPPAGE_BP == round(cu.BILATERAL_1TICK_BP - cce.COMMISSION_BP, 6)


@pytest.mark.parametrize(
    "blocks,expected",
    [
        ({"commission": 3.0, "slippage": 10.615, "impact": 0.0, "stamp": 0.0}, 13.615),
        ({"commission": 3.0, "slippage": 0.0, "impact": 0.0, "stamp": 10.0}, 8.0),
    ],
)
def test_unit_cost_uses_cost_grid_formula(blocks, expected):
    got = cce.unit_cost_bp(blocks)
    want = cg.turnover_cost_bp(blocks["slippage"], blocks["stamp"], blocks["impact"],
                               blocks["commission"])
    assert got == want
    assert abs(got - expected) < 1e-12


def test_stamp_rate_enters_unit_cost_at_half():
    stamp_up = cce.shift("stamp", +5.0)
    assert cce.unit_cost_bp(stamp_up) == pytest.approx(cce.CURRENT_BP + 2.5, abs=1e-12)
    for blk in ("commission", "slippage", "impact"):
        assert cce.unit_cost_bp(cce.shift(blk, +5.0)) == pytest.approx(18.615, abs=1e-12)


def test_physical_floor_vs_shadow_negative():
    # 物理档：佣金不能倒找钱、冲击/印花不能为负 → 夹 0
    assert cce.shift("commission", -5.0)["commission"] == 0.0
    assert cce.shift("impact", -5.0)["impact"] == 0.0
    assert cce.unit_cost_bp(cce.shift("impact", -5.0)) == cce.CURRENT_BP
    # 影子档：允许负费率，只是为了 +5 / −5 对称差分
    assert cce.shift("commission", -5.0, floor_at_zero=False)["commission"] == -2.0
    assert cce.unit_cost_bp(cce.shift("impact", -5.0, floor_at_zero=False)) == pytest.approx(8.615)


def test_scenario_unit_costs_and_keys_unique():
    scens = cce.scenarios()
    keys = [s["key"] for s in scens]
    assert len(keys) == len(set(keys))
    by_key = {s["key"]: s for s in scens}
    assert by_key["base"]["unit_bp"] == cce.CURRENT_BP
    for blk in ("commission", "slippage", "impact"):
        assert by_key[f"{blk}_+5"]["unit_bp"] == pytest.approx(18.615)
        assert by_key[f"{blk}_-5_shadow"]["unit_bp"] == pytest.approx(8.615)
    assert by_key["stamp_+5"]["unit_bp"] == pytest.approx(16.115)
    assert by_key["all_+5"]["unit_bp"] == pytest.approx(31.115)
    assert by_key["naive_+20"]["unit_bp"] == pytest.approx(33.615)
    # 四块同向 +5bp 与「整档 +20bp」差的就是印花那 2.5bp
    assert by_key["naive_+20"]["unit_bp"] - by_key["all_+5"]["unit_bp"] == pytest.approx(2.5)


def test_all_plus_five_equals_sum_of_single_block_shifts():
    all_blocks = cce.scenarios()
    all_up = next(s for s in all_blocks if s["key"] == "all_+5")["blocks"]
    for blk in cce.BLOCKS:
        assert all_up[blk] == pytest.approx(cce.base_blocks()[blk] + 5.0)
    # 印花也按费率 +5（进单位成本 +2.5），不是按单位成本 +5
    assert all_up["stamp"] == 5.0


@pytest.mark.parametrize("key,text", [
    ("base", "0"),
    ("all_+5", "+5×4"),
    ("naive_+20", "+5×3 / 印花+10"),
])
def test_rate_text_labels(key, text):
    sc = {s["key"]: s for s in cce.scenarios()}[key]
    assert cce._rate_text(sc) == text


def test_non_physical_scenarios_are_flagged():
    scens = cce.scenarios()
    shadow = {s["key"]: s for s in scens if not s["physical"]}
    assert set(shadow) == {"commission_-5_shadow", "slippage_-5_shadow",
                           "impact_-5_shadow", "naive_+20"}
    for s in shadow.values():
        assert s["note"] or "影子" in s["label"] or "粗暴" in s["label"]
