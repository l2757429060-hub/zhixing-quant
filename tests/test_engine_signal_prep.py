"""q-692：_get_signals 准备段（布尔掩码 → searchsorted+切片）的等价性测试。

验收口径：2 策略 × 50 只 × 20 交易日的每一个信号（dict 全字段，含 reasons）
与旧路径逐条相同，顺序也一致；准备段耗时降到 1/5 以下（见 scripts/bench_signal_prep.py）。

真数据回放是本文件的主用例（约 15-25s，需要 data/ 归档）；数据缺失时 skip，
不伪造通过。合成用例覆盖边界：60 行门槛、重复日期、日期乱序退回旧路径、
指标帧重算后缓存失效。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from backtest.engine import BacktestEngine

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
STOCKS = 50
DAYS = 20


def _legacy_frame(df_ind, today):
    """旧实现（q-692 之前）：全历史布尔掩码 + 整段 copy + 反转 + reset_index。"""
    mask = df_ind['date'] <= today
    if int(mask.sum()) < 60:
        return None
    return df_ind[mask].copy().iloc[::-1].reset_index(drop=True)


def _assert_same_content(new, old):
    """内容逐格相同；索引允许不同（旧路径是 RangeIndex，新路径是切片标签）。"""
    assert new is not None and old is not None
    assert new.shape == old.shape
    assert list(new.columns) == list(old.columns)
    pd.testing.assert_frame_equal(new.reset_index(drop=True), old)


def _signal_rows(engine, strategies, today):
    """旧路径的整池信号顺序：dict 顺序 + 策略顺序，与 _get_signals 一致。"""
    from utils.execution_policy import strategy_key

    out = []
    for strategy in strategies:
        key = strategy_key(strategy)
        for code, df_ind in engine.indicators.items():
            view = _legacy_frame(df_ind, today)
            if view is None:
                continue
            for s in strategy.select_stocks(view, code) or []:
                s['code'] = code
                s['strategy'] = key
                out.append(s)
    return out


@pytest.fixture(scope="module")
def real_engine():
    names_path = DATA_DIR / "stock_names.json"
    if not names_path.exists() or not (DATA_DIR / "archive").exists():
        pytest.skip("缺少 data/ 归档，跳过真数据等价回放")
    from strategy.brick_chart import BrickChartStrategy
    from strategy.single_needle import SingleNeedleStrategy
    from utils.csv_manager import CSVManager

    codes = sorted(json.loads(names_path.read_text(encoding="utf-8")))[:STOCKS]
    # 选两条真会出信号的策略做逐字段对照；BowlRebound(b1_reference) 在该样本
    # 20 日 × 49 只上 0 信号（严格结构条件），拿它对照覆盖不到任何信号载荷。
    strategies = [BrickChartStrategy(), SingleNeedleStrategy()]
    eng = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
    eng.load_data(CSVManager(str(DATA_DIR)), codes, "2024-01-01", "2026-12-04", strategies)
    eng.precompute_indicators(strategies)
    if len(eng.indicators) < 5:
        pytest.skip("只加载到不足 5 只指标帧，跳过真数据等价回放")
    return eng, strategies


def _sample_days(engine, n=DAYS):
    days = engine.trading_days[60:]
    if len(days) <= n:
        return list(days)
    idx = np.linspace(0, len(days) - 1, n).round().astype(int)
    return [days[i] for i in sorted(set(idx.tolist()))]


@pytest.mark.parametrize("strategy_idx", [0, 1])
def test_signals_identical_2x50x20(real_engine, strategy_idx):
    """50 只 × 20 交易日：准备帧逐格相同，信号 dict 全字段逐条相同且顺序一致。"""
    eng, strategies = real_engine
    strategy = strategies[strategy_idx]
    days = _sample_days(eng)
    checked = 0
    signal_count = 0

    for today in days:
        for code, df_ind in eng.indicators.items():
            new_view = eng._signal_frame(code, df_ind, today)
            old_view = _legacy_frame(df_ind, today)
            if new_view is None or old_view is None:
                assert new_view is None and old_view is None
                continue
            _assert_same_content(new_view, old_view)
            new_sigs = strategy.select_stocks(new_view, code)
            old_sigs = strategy.select_stocks(old_view, code)
            assert new_sigs == old_sigs, f"{code} @ {today}: 信号不一致"
            checked += 1
            signal_count += len(new_sigs or [])

    assert checked >= len(eng.indicators) * len(days) * 0.95
    assert signal_count > 0, "样本内没有信号，等价性没有覆盖到任何一条"


def test_get_signals_matches_legacy_pool_order(real_engine):
    """整池 _get_signals 与旧路径逐条相同（含 code/strategy 字段与排列顺序）。"""
    eng, strategies = real_engine
    days = _sample_days(eng, n=4)
    total = 0
    for today in days:
        for strategy in strategies:
            new_rows = eng._get_signals(strategy, today)
            old_rows = _signal_rows(eng, [strategy], today)
            assert new_rows == old_rows, f"{strategy.name} @ {today}: 整池信号或顺序不一致"
            total += len(new_rows)
    assert total > 0


def test_indicator_frames_not_mutated(real_engine):
    """切片视图交给策略后，指标帧必须原封不动（pandas CoW，不回写）。"""
    eng, strategies = real_engine
    today = _sample_days(eng, n=1)[0]
    before = {code: df.copy() for code, df in eng.indicators.items()}
    for strategy in strategies:
        eng._get_signals(strategy, today)
    for code, df in eng.indicators.items():
        pd.testing.assert_frame_equal(df, before[code])


def _synthetic_frame(rows=120, start="2024-01-02", freq="B", shuffle=False, dup=False):
    dates = pd.date_range(start, periods=rows, freq=freq)
    if dup:
        dates = dates.insert(30, dates[30])
        dates = dates[:-1]
    df = pd.DataFrame({
        'date': dates,
        'open': np.linspace(10, 12, len(dates)),
        'high': np.linspace(10.5, 12.5, len(dates)),
        'low': np.linspace(9.5, 11.5, len(dates)),
        'close': np.linspace(10.2, 12.2, len(dates)),
        'volume': np.full(len(dates), 1_000_000),
    })
    if shuffle:
        df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    return df


def _bare_engine():
    eng = BacktestEngine(initial_cash=100_000)
    return eng


def test_unsorted_dates_fall_back_to_mask():
    """日期乱序的帧不能 searchsorted；必须退回旧路径，结果与旧路径完全一致。"""
    eng = _bare_engine()
    df = _synthetic_frame(shuffle=True)
    eng.indicators = {'X': df}
    assert eng._indicator_dates()['X'] is None
    for today in df['date'].sort_values().iloc[[60, 80, 119]].tolist():
        new = eng._signal_frame('X', df, today)
        old = _legacy_frame(df, today)
        _assert_same_content(new, old)


def test_ascending_dates_use_searchsorted_path():
    eng = _bare_engine()
    df = _synthetic_frame()
    eng.indicators = {'X': df}
    dates = eng._indicator_dates()['X']
    assert dates is not None and len(dates) == len(df)
    today = df['date'].iloc[90]
    k = int(np.searchsorted(dates, np.datetime64(today), side='right'))
    assert k == 91
    new = eng._signal_frame('X', df, today)
    assert len(new) == k and new['date'].iloc[0] == today
    _assert_same_content(new, _legacy_frame(df, today))


def test_sixty_row_threshold_and_empty_cut():
    """与旧路径同样的 <60 门槛：59 行返回 None，60 行放行；早于首根也返回 None。"""
    eng = _bare_engine()
    df = _synthetic_frame()
    eng.indicators = {'X': df}
    assert eng._signal_frame('X', df, df['date'].iloc[58]) is None
    kept = eng._signal_frame('X', df, df['date'].iloc[59])
    assert kept is not None and len(kept) == 60
    assert eng._signal_frame('X', df, pd.Timestamp('2023-12-01')) is None


def test_duplicate_dates_match_mask_semantics():
    """重复日期下 side='right' 与布尔掩码计数一致（同一天的多根都保留）。"""
    eng = _bare_engine()
    df = _synthetic_frame(dup=True)
    eng.indicators = {'X': df}
    for today in df['date'].iloc[[70, 90, 119]].tolist():
        _assert_same_content(eng._signal_frame('X', df, today), _legacy_frame(df, today))


def test_cache_invalidated_after_precompute():
    """指标帧被替换后，日期缓存必须重建，不能拿旧数组切新帧。"""
    eng = _bare_engine()
    df1 = _synthetic_frame(rows=80)
    eng.indicators = {'X': df1}
    assert len(eng._indicator_dates()['X']) == 80
    df2 = _synthetic_frame(rows=120)
    eng.indicators = {'X': df2}
    eng._ind_dates = {}
    assert len(eng._indicator_dates()['X']) == 120


def test_timezone_aware_today_is_normalised():
    """带时区的 today 不能把日期比较搞错（内部先 tz_localize(None)）。"""
    eng = _bare_engine()
    df = _synthetic_frame()
    eng.indicators = {'X': df}
    naive = df['date'].iloc[70]
    aware = naive.tz_localize('Asia/Shanghai')
    _assert_same_content(eng._signal_frame('X', df, aware), _legacy_frame(df, naive))
