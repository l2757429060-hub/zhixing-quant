"""strategy_lab/alpha_decompose.py 的单测（q-414）。

锁死四件事：
1. Brinson 恒等式：三因子之和 = R_p − R_b（逐行业、任意权重/收益都不许破）；
2. 单行业持仓：组合与基准同一行业（w_p=w_b=1）→ 配置项=交互项=0，选择项=r_p−r_b；
   组合只压单一行业、基准分散 → 配置项承接全部行业偏离，恒等式仍成立；
3. 全行业持仓：各行业权重与基准一致 → 配置项=0，超额全部来自选择项；
4. 聚合与边界：group_means 权重和为 1、缺价收益记 0、份额分母为 0 时返回 None。
"""
import numpy as np
import pytest

from strategy_lab import alpha_decompose as ad


# ---------------------------------------------------------------- 恒等式 / 单行业
def test_brinson_identity_random():
    rng = np.random.default_rng(11)
    keys = [f"i{k}" for k in range(5)]
    wp = rng.random(5); wp /= wp.sum()
    wb = rng.random(5); wb /= wb.sum()
    rp = rng.normal(0.0, 0.05, 5)
    rb = rng.normal(0.0, 0.05, 5)
    terms = ad.brinson_terms(dict(zip(keys, wp)), dict(zip(keys, wb)),
                             dict(zip(keys, rp)), dict(zip(keys, rb)))
    total = ad.sum_terms(terms)
    expected = float((wp * rp).sum() - (wb * rb).sum())
    assert ad.excess_of(terms) == pytest.approx(expected, abs=1e-12)
    assert sum(total.values()) == pytest.approx(expected, abs=1e-12)


def test_single_industry_portfolio_and_benchmark():
    """组合与基准同处一个行业 → 只有选择项，配置/交互必为 0。"""
    terms = ad.brinson_terms({"银行": 1.0}, {"银行": 1.0},
                             {"银行": 0.04}, {"银行": 0.01})
    assert terms["银行"]["allocation"] == pytest.approx(0.0)
    assert terms["银行"]["interaction"] == pytest.approx(0.0)
    assert terms["银行"]["selection"] == pytest.approx(0.03)
    assert ad.excess_of(terms) == pytest.approx(0.03)


def test_single_industry_holdings_vs_diversified_benchmark():
    """组合只压银行、基准银行/科技各半：配置项承接全部行业偏离，未持有行业的选择项必须为 0。"""
    terms = ad.brinson_terms({"银行": 1.0}, {"银行": 0.5, "科技": 0.5},
                             {"银行": 0.05}, {"银行": 0.01, "科技": 0.02},
                             held_p=["银行"], held_b=["银行", "科技"])
    assert terms["科技"]["selection"] == 0.0          # 没持有一张科技票，不许记「选择」
    assert terms["科技"]["interaction"] == 0.0
    assert terms["银行"]["allocation"] == pytest.approx(0.5 * 0.01)
    assert terms["科技"]["allocation"] == pytest.approx(-0.5 * 0.02)
    assert ad.excess_of(terms) == pytest.approx(0.05 - 0.5 * 0.01 - 0.5 * 0.02)


def test_all_industry_equal_weights_no_allocation():
    """全行业持仓且各行业权重与基准一致 → 配置项为 0，超额全在选择项。"""
    wp = {"银行": 0.5, "科技": 0.5}
    wb = {"银行": 0.5, "科技": 0.5}
    rp = {"银行": 0.06, "科技": 0.02}
    rb = {"银行": 0.03, "科技": 0.01}
    terms = ad.brinson_terms(wp, wb, rp, rb)
    assert ad.sum_terms(terms)["allocation"] == pytest.approx(0.0)
    assert ad.sum_terms(terms)["interaction"] == pytest.approx(0.0)
    assert ad.sum_terms(terms)["selection"] == pytest.approx(0.5 * 0.03 + 0.5 * 0.01)
    assert ad.excess_of(terms) == pytest.approx(0.5 * 0.06 + 0.5 * 0.02
                                               - 0.5 * 0.03 - 0.5 * 0.01)


# ---------------------------------------------------------------- 聚合 / 边界
def test_group_means_weights_and_returns():
    rets = {"000001": 0.02, "000002": 0.04, "600000": -0.01}
    ind = {"000001": "银行", "000002": "银行", "600000": "科技"}
    groups = ad.group_means(["000001", "000002", "600000"], rets, ind)
    assert groups["银行"]["n"] == 2
    assert groups["银行"]["w"] == pytest.approx(2 / 3)
    assert groups["银行"]["r"] == pytest.approx(0.03)
    assert groups["科技"]["w"] == pytest.approx(1 / 3)
    assert sum(g["w"] for g in groups.values()) == pytest.approx(1.0)


def test_group_means_unmapped_goes_to_default_bucket():
    groups = ad.group_means(["999999"], {"999999": 0.01}, {})
    assert groups["未分类"]["n"] == 1 and groups["未分类"]["w"] == pytest.approx(1.0)


def test_period_return_zero_on_missing_or_bad_prices():
    assert ad.period_return(10.0, 11.0) == pytest.approx(0.1)
    assert ad.period_return(np.nan, 11.0) == 0.0
    assert ad.period_return(10.0, np.nan) == 0.0
    assert ad.period_return(0.0, 11.0) == 0.0


def test_shares_none_when_all_zero():
    assert ad.shares({"allocation": 0.0, "selection": 0.0, "interaction": 0.0}) == {
        "allocation": None, "selection": None, "interaction": None}
    sh = ad.shares({"allocation": 0.02, "selection": 0.06, "interaction": -0.02})
    assert sh["allocation"] == pytest.approx(0.2)
    assert sh["selection"] == pytest.approx(0.6)


# ---------------------------------------------------------------- 真数据冒烟
def test_real_decomposition_identity_and_years():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    if not (root / "data").exists() or not (root / "data" / "industry_sw_map.json").exists():
        pytest.skip("没有 data/industry_sw_map.json，跳过真数据冒烟")
    payload = ad.run(str(root / "data"))
    assert payload["identity_ok"], payload["identity_gap_max"]
    assert payload["meta"]["periods"] > 40
    assert abs(payload["total"]["allocation"] + payload["total"]["selection"]
               + payload["total"]["interaction"] - payload["excess_sum"]) <= 1e-9
    assert len(payload["yearly"]) >= 4
