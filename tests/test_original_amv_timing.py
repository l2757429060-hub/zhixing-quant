from types import SimpleNamespace
from datetime import date
from utils.amv_timing import OriginalAmvTiming
from backtest.amv_engine import OriginalAmvEngine
from backtest.engine import BacktestEngine


def series(closes):
    days = [20260901,20260902,20260903,20260904,20260907]
    return OriginalAmvTiming([(d,c,c,c,c,0,0) for d,c in zip(days,closes)])


def test_exact_thresholds_and_persistence():
    t = series([100,104,104,101.608,99])
    assert not t.at_close('2026-09-01')['active']
    assert t.at_close('2026-09-02')['active']
    assert t.at_close('2026-09-04')['active']  # exactly -2.3% stays on
    assert not t.at_close('2026-09-07')['active']


def test_next_open_not_same_day_and_missing_closed():
    t = series([100,104])
    assert not t.at_open('2026-09-02')['active']
    assert t.at_open('2026-09-03')['active']
    assert not t.at_open('2026-09-04')['active']


def test_future_changes_do_not_alter_prefix():
    a, b = series([100,104,105]), series([100,104,90])
    assert a.at_open('2026-09-03') == b.at_open('2026-09-03')


def test_closed_gate_cancels_pending_and_queues_exit(monkeypatch):
    engine = OriginalAmvEngine(amv_timing=series([100,99]))
    pos = SimpleNamespace()
    engine.positions=[pos]; engine.pending_orders=[{'code':'x'}]
    monkeypatch.setattr(BacktestEngine,'_before_trading',lambda *a:None)
    engine._before_trading('2026-09-03')
    assert not engine.pending_orders
    assert pos.pending_exit == 'amv_gate_off'
    engine._before_trading('2026-09-04')
    assert pos.pending_exit == 'amv_gate_off'


def test_disabled_overlay_delegates_unchanged(monkeypatch):
    called=[]
    monkeypatch.setattr(BacktestEngine,'_on_bar',lambda *a:called.append(True))
    OriginalAmvEngine()._on_bar(0,'2026-09-02',[])
    assert called == [True]


def test_from_export_delegates_to_manifest_aware_loader(tmp_path, monkeypatch):
    """导出目录不再假定是页式缓存：清单说哪种解析器就用哪种读。"""
    import utils.amv_timing as module
    seen = {}

    def fake_rows(directory, as_of=None):
        seen['dir'] = directory
        return [(20260903, 100., 100., 100., 100., 0., 0.),
                (20260904, 104., 104., 104., 104., 0., 0.)]

    monkeypatch.setattr(module, 'rows_from_export', fake_rows)
    timing = module.OriginalAmvTiming.from_export(tmp_path)
    assert seen['dir'] == tmp_path
    assert timing.at_close('2026-09-04')['active']
