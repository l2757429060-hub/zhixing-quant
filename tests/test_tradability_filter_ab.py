"""strategy_lab/tradability_filter_ab.py 的单测（q-404）。

锁死五件事：
1. 板别涨跌幅：30/68 是 20%，00/60 是 10%；涨停判定用「上一有报价日收盘」且留 0.5pp 容差；
2. 三类状态：停牌=当日无报价（NaN）、涨停=涨幅够上限、ST=名称含 ST（静态回填）；
3. 过滤顺延：不可买的票跳过后按名次补满，不改变持仓数；停牌老仓卖不掉必须留下；
4. 全不可交易日：候选全灭且无老仓 → 不建仓、不交易、净值走平；
5. 不过滤路径必须与官方 `nav_from_picks` 逐位相同（否则 A/B 的差异不是过滤带来的）。
"""
import numpy as np
import pandas as pd
import pytest

from research import quarterly_permutation_test as qp
from scripts import hold_band as hb
from strategy_lab import tradability_filter_ab as tf


def make_market(prices, start="2021-01-04", rankings=None):
    price = np.asarray(prices, dtype=float)
    if price.ndim == 1:
        price = price[:, None]
    n_days, n_codes = price.shape
    codes = [f"{i:06d}" for i in range(n_codes)]
    dates = [pd.Timestamp(start) + pd.Timedelta(days=i) for i in range(n_days)]
    return hb.Market(dates=dates, codes=codes, price=price,
                     rankings=rankings or {}, cidx={c: i for i, c in enumerate(codes)})


def make_flags(n_days, n_codes, suspend=(), limit_up=(), st=()):
    shape = (n_days, n_codes)

    def grid(items):
        m = np.zeros(shape, dtype=bool)
        for i, j in items:
            m[i, j] = True
        return m

    suspend = grid(suspend)
    limit_up = grid(limit_up)
    st = grid(st)
    return {"suspend": suspend, "limit_up": limit_up, "st": st,
            "buy_blocked": suspend | limit_up | st, "sell_blocked": suspend,
            "shares": {}}


# ---------------------------------------------------------------- 1. 板别与涨停判定
@pytest.mark.parametrize("code,expected", [
    ("600000", 0.10), ("000001", 0.10), ("300001", 0.20), ("688001", 0.20),
])
def test_board_limit(code, expected):
    assert tf.board_limit(code) == pytest.approx(expected)


def test_is_limit_up_uses_board_limit_and_tolerance():
    assert tf.is_limit_up("600000", 11.00, 10.00)           # +10% 主板封板
    assert not tf.is_limit_up("600000", 10.90, 10.00)       # +9% 没到
    assert tf.is_limit_up("300001", 12.00, 10.00)           # +20% 创业板封板
    assert not tf.is_limit_up("300001", 11.90, 10.00)       # +19% 没到
    assert tf.is_limit_up("600000", 10.99, 10.00)           # 收盘四舍五入到 9.9% 仍算封板
    assert not tf.is_limit_up("600000", 11.00, 0.0)         # 分母非法
    assert not tf.is_limit_up("600000", float("nan"), 10.0)


def test_is_st_matches_star_prefix():
    assert tf.is_st("*ST美丽")
    assert tf.is_st("ST板块")
    assert not tf.is_st("平安银行")
    assert not tf.is_st("")


# ---------------------------------------------------------------- 2. 三类状态矩阵
def test_build_flags_marks_suspend_limit_up_and_st():
    # 3 天 × 2 只：000000 在第 2 天停牌（无行），000001 在第 3 天涨停
    raw = pd.DataFrame({
        "date": ["2021-01-04", "2021-01-05", "2021-01-06",
                 "2021-01-04", "2021-01-05", "2021-01-06"],
        "code": ["000000"] * 3 + ["000001"] * 3,
        "close": [10.0, 11.0, 12.0, 10.0, 10.5, 11.55],
        "volume": [1] * 6,
    })
    mkt = make_market([[10.0, 10.0], [np.nan, 10.5], [12.0, 11.55]])
    names = {"000000": "*ST样本", "000001": "正常股"}
    flags = tf.build_flags(raw, mkt, names)

    assert flags["suspend"][1, 0] and not flags["suspend"][0, 0]
    assert flags["limit_up"][2, 1] and not flags["limit_up"][0, 1]   # +10% 主板
    assert flags["st"][:, 0].all() and not flags["st"][:, 1].any()
    assert flags["buy_blocked"][2, 1] and flags["buy_blocked"][0, 0]
    assert flags["sell_blocked"][1, 0] and not flags["sell_blocked"][2, 1]


def test_build_flags_growth_board_uses_twenty_percent():
    raw = pd.DataFrame({
        "date": ["2021-01-04", "2021-01-05"],
        "code": ["300001", "300001"],
        "close": [10.0, 11.5],          # +15%：创业板不算涨停
        "volume": [1, 1],
    })
    mkt = make_market([[10.0, 10.0], [11.5, 10.0]])
    mkt.codes = ["300001", "000001"]
    mkt.cidx = {c: i for i, c in enumerate(mkt.codes)}
    flags = tf.build_flags(raw, mkt, {"300001": "创业板股"})
    assert not flags["limit_up"][1, 0]
    assert not flags["suspend"].any()


# ---------------------------------------------------------------- 3. 过滤与顺延
def test_select_picks_skips_blocked_and_fills_from_next_rank():
    mkt = make_market([[10.0] * 4] * 3)
    rankings = ["000000", "000001", "000002", "000003"]
    flags = make_flags(3, 4, limit_up=[(0, 1)])
    stats = {}
    picks = tf.select_picks([], rankings, 0, mkt, flags, top_n=3, filter_on=True, stats=stats)
    assert picks == ["000000", "000002", "000003"]      # 跳过 000001，顺延第 4 名
    assert stats["filtered_buys"] == 1
    assert stats["cells_limit_up"] == 1


def test_select_picks_keeps_suspended_holding_even_below_top_n():
    mkt = make_market([[10.0] * 4] * 3)
    rankings = ["000001", "000002", "000003", "000000"]
    flags = make_flags(3, 4, suspend=[(0, 0)])
    stats = {}
    picks = tf.select_picks(["000000"], rankings, 0, mkt, flags, top_n=2,
                            filter_on=True, stats=stats)
    assert "000000" in picks                 # 停牌卖不掉，强制留下
    assert picks[0] in ("000000", "000001")
    assert stats["forced_kept"] == 1
    assert stats["all_blocked_days"] == 0


def test_select_picks_control_path_is_plain_top_n():
    mkt = make_market([[10.0] * 4] * 3)
    flags = make_flags(3, 4, limit_up=[(0, 2)], st=[(0, 0)])
    picks = tf.select_picks([], ["000003", "000002", "000001", "000000"], 0, mkt,
                            flags, top_n=2, filter_on=False, stats={})
    assert picks == ["000003", "000002"]     # 不过滤：ST/涨停照买（生产口径）


# ---------------------------------------------------------------- 4. 全不可交易日
def test_all_blocked_day_holds_cash_and_never_trades():
    # 全部票挂 ST（后视臂才会出现），候选全灭 → 不建仓、曲线走平、零换手
    prices = [[10.0, 10.0], [10.2, 10.1], [10.4, 10.3]]
    mkt = make_market(prices, rankings={})
    flags = make_flags(3, 2, st=[(0, 0), (0, 1)])
    turns = []
    stats = {}
    curve = tf.nav_with_filter(mkt, flags, top_n=2, unit_cost=0.01, nav_start=0,
                               filter_on=True, turns_out=turns, stats_out=stats)
    assert stats["all_blocked_days"] == 1
    assert all(abs(v - 1.0) < 1e-12 for v in curve)
    assert sum(turns) == 0.0


def test_all_blocked_with_holdings_keeps_positions():
    """调仓日两只持仓全停牌（卖不掉）：强制留下、不换仓、与对照组净值逐位相同。"""
    prices = [[10.0, 10.0], [10.2, 10.1], [10.3, 10.2], [10.4, 10.3], [10.5, 10.4]]
    mkt = make_market(prices, start="2021-01-29")
    mkt.rankings = {d: ["000000", "000001"] for d in mkt.dates}
    flags = make_flags(5, 2)
    control = tf.nav_with_filter(mkt, flags, top_n=2, unit_cost=0.0, nav_start=0, filter_on=False)
    flags["sell_blocked"][3] = True          # 2 月 1 日调仓日两只都停牌
    flags["buy_blocked"][3] = True
    stats, turns = {}, []
    filtered = tf.nav_with_filter(mkt, flags, top_n=2, unit_cost=0.0, nav_start=0,
                                  filter_on=True, turns_out=turns, stats_out=stats)
    assert stats["forced_kept"] == 2
    assert stats["all_blocked_days"] == 0     # 有老仓，不算「空仓等」
    assert filtered == pytest.approx(control, rel=1e-12)
    assert turns[3] < 0.02                    # 只有权重复位，没有换名单


# ---------------------------------------------------------------- 5. 不过滤路径 = 官方实现
def test_control_path_matches_official_nav_from_picks():
    rng = np.random.default_rng(7)
    n_days, n_codes = 70, 6
    prices = 10.0 * np.cumprod(1.0 + rng.normal(0, 0.01, (n_days, n_codes)), axis=0)
    start = "2021-01-04"
    dates = [pd.Timestamp(start) + pd.Timedelta(days=i) for i in range(n_days)]
    mkt = make_market(prices, start=start)
    # 每个月首日给一份排名；其余日期沿用上一份（官方实现只看给定 picks 的日期）
    picks, prev = {}, []
    rankings = {}
    for i, d in enumerate(dates):
        if i == 0 or d.month != dates[i - 1].month:
            prev = [mkt.codes[k] for k in rng.permutation(n_codes)[:2]]
        rankings[d] = list(prev)
        if i == 0 or d.month != dates[i - 1].month:
            picks[d] = list(prev)
    mkt.rankings = rankings
    mine = tf.nav_with_filter(mkt, None, top_n=2, unit_cost=0.0016, nav_start=0, filter_on=False)
    ref_curve, _ = qp.nav_from_picks(mkt, picks, 0.0016)
    assert len(mine) == len(ref_curve)
    assert np.max(np.abs(np.asarray(mine) - np.asarray(ref_curve))) < 1e-12
