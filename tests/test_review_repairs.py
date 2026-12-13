"""2026-09-05 源码审阅缺陷回归；仅使用临时目录、合成行情和打桩服务。"""
import sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from backtest.engine import BacktestEngine
from utils.data_archive import DataArchive
from utils.execution_policy import can_fill
from utils.technical import compute_limit_prices, get_board_from_code
from utils.trading_calendar import is_trading_day

ROOT = Path(__file__).resolve().parent.parent


def _drop_stdlib_queue_shadow() -> list[str]:
    """q-285：spawn 子进程复制父进程 sys.path，`ops/` 一进来就把 ops/queue.py 当标准库 queue。

    哪个测试（实测 test_queue_dupe.py）把 `ops/` 插进 sys.path 不该连累别的用例；
    建池前自己先清一遍，返回被摘掉的条目（单独跑时通常为空）。
    """
    dropped = []
    for p in list(sys.path):
        try:
            pp = Path(p)
            if pp.name == "ops" and (pp / "queue.py").is_file():
                dropped.append(p)
        except OSError:
            continue
    for p in dropped:
        while p in sys.path:
            sys.path.remove(p)
    return dropped


def bars():
    dates = [d for d in pd.date_range('2024-01-01', '2026-06-29') if is_trading_day(d)]
    return pd.DataFrame(dict(date=dates, open=10., high=11., low=9., close=10., volume=100000))


@pytest.mark.parametrize('code', ['920001', '830001', '430001'])
def test_bse_execution_uses_bse_limits(code):
    assert get_board_from_code(code) == 'bse'
    assert compute_limit_prices(code, 10) == (13, 7)
    previous = {'close': 10}
    assert can_fill(code, {'open': 11, 'volume': 1000}, previous, 'buy')
    assert not can_fill(code, {'open': 13, 'volume': 1000}, previous, 'buy')
    assert can_fill(code, {'open': 9, 'volume': 1000}, previous, 'sell', '2026-06-01', '2026-06-02')
    assert not can_fill(code, {'open': 7, 'volume': 1000}, previous, 'sell', '2026-06-01', '2026-06-02')


def test_short_archive_falls_back_to_complete_csv(tmp_path):
    frame = bars()
    engine = BacktestEngine()
    engine.data_dir = tmp_path
    manager = SimpleNamespace(read_stock=lambda code: frame)
    with patch('utils.shared_indicators.SharedIndicators.list_dates', return_value=['2026-06-29']), \
         patch('utils.shared_indicators.SharedIndicators.load_daily', return_value=frame.tail(30)):
        engine.load_data(manager, ['000001'], '2024-01-01', '2026-06-29', [])
    assert len(engine.data['000001']) == len(frame)
    assert '000001' not in engine._from_archive


def test_validation_window_trades_from_first_session_with_prior_warmup(tmp_path):
    frame = bars()
    engine = BacktestEngine(dynamic_exit_enabled=False)
    engine.data_dir = tmp_path
    with patch('utils.shared_indicators.SharedIndicators.list_dates', return_value=[]):
        engine.load_data(SimpleNamespace(read_stock=lambda code: frame), ['000001'],
                         '2024-01-01', '2026-06-29', [], evaluation_start='2026-04-01')
    engine.indicators = engine.data.copy()
    seen = []
    def signals(strategy, day):
        seen.append(day)
        return [{'code': '000001', 'strategy': 'test'}] if day == pd.Timestamp('2026-03-31') else []
    engine._get_signals = signals
    engine.run([object()])
    assert engine.nav_trade_dates[0] == pd.Timestamp('2026-04-01')
    assert len(engine.nav_trade_dates) == 59
    trades = engine.closed_trades + engine.positions
    assert len(trades) == 1
    assert trades[0].entry_date == pd.Timestamp('2026-04-01')
    assert engine.daily_nav[0]['date'] == pd.Timestamp('2026-03-31')
    assert min(seen) == pd.Timestamp('2026-03-31')


def test_year_return_includes_first_session():
    engine = BacktestEngine()
    engine.daily_nav = [dict(date=pd.Timestamp(day), nav=nav) for day, nav in
                        [('2025-12-31', 1000000), ('2026-01-05', 1100000), ('2026-01-06', 1100000)]]
    assert engine.summary()['by_year']['2026'] == '10.00%'


def test_selector_forwards_pattern_parameters():
    from selector import Selector
    registry = SimpleNamespace(auto_register_from_directory=lambda path: None, strategies={'test': object()})
    # 构造签名要求 fetcher 暴露 daily_update（与 main.py / 其它单测注入的桩一致），
    # 传 None 会在 run_selection 取 updater 时触发 AttributeError。
    fetcher = SimpleNamespace(daily_update=lambda **kwargs: None)
    selector = Selector(SimpleNamespace(data_dir='unused'), fetcher, None, registry)
    selector._ctx_data = object()
    ctx = SimpleNamespace(results={}, stock_names={}, matched=[], indicators={})
    with patch('pipeline.pipeline.run_selection', return_value=ctx) as run:
        selector.select_with_b1_match(min_similarity=99, lookback_days=40)
    assert run.call_args.kwargs['min_similarity'] == 99
    assert run.call_args.kwargs['lookback_days'] == 40


@pytest.mark.parametrize('threshold,count', [(99, 0), (80, 1), (0, 1)])
def test_pattern_stage_respects_explicit_parameters(monkeypatch, threshold, count):
    from pipeline.context import PipelineContext
    from pipeline.stages import PatternStage
    class Library:
        cases = [1]
        def __init__(self, csv):
            pass
        def find_best_match(self, code, frame, lookback_days):
            assert lookback_days == 40
            return {'best_match': {'similarity_score': 88}}
    monkeypatch.setattr('strategy.pattern_library.B1PatternLibrary', Library)
    monkeypatch.setattr('pipeline.stages.Selector.validate_bowl_structure', lambda df: True)
    ctx = PipelineContext(data=SimpleNamespace(csv=None), min_similarity=threshold, lookback_days=40,
                          results={'BowlReboundStrategy': [{'code': '000001', 'signals': [{}]}]},
                          stock_data={'000001': bars()})
    PatternStage().run(ctx)
    assert len(ctx.matched) == count


def _write_archive(args):
    path, index = args
    archive = DataArchive(path)
    aid = archive.snapshot(source=str(index))
    archive.link_selection(aid, f'report_{index}')
    return aid


@pytest.mark.parametrize('executor', [ThreadPoolExecutor, ProcessPoolExecutor])
def test_archive_concurrent_writers_preserve_all_records(tmp_path, executor):
    if executor is ProcessPoolExecutor:
        _drop_stdlib_queue_shadow()  # 见函数注释：spawn 会复制父进程 sys.path
    with executor(max_workers=4) as pool:
        ids = list(pool.map(_write_archive, [(str(tmp_path), i) for i in range(12)]))
    archive = DataArchive(tmp_path)
    assert len(set(ids)) == 12
    assert set(archive.get_index()['archives']) == set(ids)
    for i, aid in enumerate(ids):
        assert archive.get(aid)['source'] == str(i)
        assert archive.get_selections_for(aid) == [f'report_{i}']
    assert not list(archive.archive_dir.glob('*.tmp'))


def test_archive_audit_includes_all_updates_inside_window(tmp_path):
    archive = DataArchive(tmp_path)
    for day, count in [(datetime(2026, 8, 29), 1), (datetime(2026, 8, 30), 1),
                       (datetime(2026, 9, 4), 9), (datetime(2026, 9, 5), 1)]:
        with patch('utils.data_archive.shanghai_now', return_value=day):
            for _ in range(count):
                archive.snapshot(updated=10)
    with patch('utils.data_archive.shanghai_now', return_value=datetime(2026, 9, 5)):
        report = archive.audit_summary(7)
    assert report['total_updates'] == 11
    assert report['total_stocks_updated'] == 110


def test_corrupt_index_cannot_be_silently_replaced(tmp_path):
    archive = DataArchive(tmp_path)
    archive.index_file.write_text('{broken', encoding='utf-8')
    with pytest.raises(RuntimeError, match='停止写入'):
        archive.snapshot()
    assert archive.index_file.read_text(encoding='utf-8') == '{broken'
    assert list(archive.archive_dir.glob('*.json')) == [archive.index_file]


@pytest.mark.parametrize('result', [
    {'ai_analyzed': [], 'report_dir': 'reports/empty'},
    {'ai_analyzed': [], 'ai_failed': [{'error': 'timeout'}], 'report_dir': 'reports/failed'},
])
def test_empty_and_failed_ai_reports_are_linked(tmp_path, result):
    from daily_pipeline import _link_ai_report
    archive = DataArchive(tmp_path)
    aid = archive.snapshot()
    _link_ai_report(result, tmp_path)
    assert archive.get_selections_for(aid) == [result['report_dir'].split('/')[-1]]


def test_ai_report_write_failure_propagates(tmp_path):
    from ai_selector.run_ai_analysis import _save_ai_report
    with patch('builtins.open', side_effect=OSError('disk full')):
        with pytest.raises(RuntimeError, match='AI报告存档失败'):
            _save_ai_report(tmp_path, [], 'summary', {})


def test_explicit_pattern_parameters_do_not_reuse_unversioned_archive(tmp_path):
    from ai_selector.selection_archive import get_or_create_selection
    quant = MagicMock()
    quant.select_with_b1_match.return_value = {'matched': [], 'total_selected': 0}
    ready = dict(ready=True, market_status='closed', reference_date='2026-09-04',
                 authenticity_ok=True, freshness_ok=True, issues=[])
    with patch('ai_selector.selection_archive.validate_data_readiness', return_value=ready), \
         patch('ai_selector.selection_archive.find_today_selection') as cached, \
         patch('ai_selector.selection_archive.create_report_dir', return_value=tmp_path):
        get_or_create_selection(quant, min_similarity=99, lookback_days=40)
    cached.assert_not_called()
    assert quant.select_with_b1_match.call_args.kwargs['min_similarity'] == 99
    assert quant.select_with_b1_match.call_args.kwargs['lookback_days'] == 40


def test_optimizer_separates_warmup_from_evaluation(tmp_path):
    from strategy.param_optimizer import ParamOptimizer
    opt = ParamOptimizer(str(tmp_path))
    engine = MagicMock()
    engine.summary.return_value = {'total_trades': 10, 'sharpe_ratio': 1}
    with patch.object(opt, '_build_strategy', return_value=object()), \
         patch('utils.csv_manager.CSVManager') as csv, \
         patch('backtest.BacktestEngine', return_value=engine):
        csv.return_value.list_all_stocks.return_value = ['000001']
        assert opt._evaluate_params('test', {}, 'sharpe_ratio', '2026-04-01', '2026-06-29', None)
    call = engine.load_data.call_args
    assert pd.Timestamp(call.args[2]) < pd.Timestamp('2025-04-01')
    assert call.kwargs['evaluation_start'] == '2026-04-01'
    assert call.args[3] == '2026-06-29'
