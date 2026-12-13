from types import SimpleNamespace
import pytest
from pipeline.context import PipelineContext
from pipeline.preflight import prepare_selection


@pytest.mark.parametrize('ready,active,expected', [(True,True,True),(True,False,False),(False,True,False)])
def test_update_quality_timing_order(monkeypatch, ready, active, expected):
    calls=[]
    def update(**kwargs):
        calls.append('update')
    def quality(self):
        calls.append('quality')
        return {'trade_ready':ready}
    def timing():
        calls.append('timing')
        return {'status':'validated','allow_new_entries':active}
    monkeypatch.setattr('pipeline.preflight.DataQualityChecker.run_full_check',quality)
    monkeypatch.setattr('pipeline.amv_gate.current_timing',timing)
    ctx=PipelineContext(data=SimpleNamespace(data_dir='unused'))
    assert prepare_selection(ctx,update) is expected
    assert calls == (['update','quality','timing'] if ready else ['update','quality'])
    if not expected:
        assert ctx.stats['trade_ready'] is False


def test_bear_amv_allows_mixed_strategy_run(monkeypatch):
    monkeypatch.setattr('pipeline.preflight.DataQualityChecker.run_full_check', lambda self: {'trade_ready': True})
    monkeypatch.setattr('pipeline.amv_gate.current_timing', lambda: {'status': 'validated', 'allow_new_entries': False})
    ctx = PipelineContext(
        data=SimpleNamespace(data_dir='unused'),
        strategies={'BowlReboundStrategy': object(), 'BrickChartStrategy': object()},
    )
    assert prepare_selection(ctx, lambda **kwargs: None) is True
    assert ctx.stats['market_regime'] == 'bear'


def test_bear_amv_blocks_b1_only_run(monkeypatch):
    monkeypatch.setattr('pipeline.preflight.DataQualityChecker.run_full_check', lambda self: {'trade_ready': True})
    monkeypatch.setattr('pipeline.amv_gate.current_timing', lambda: {'status': 'validated', 'allow_new_entries': False})
    ctx = PipelineContext(
        data=SimpleNamespace(data_dir='unused'),
        strategies={'BowlReboundStrategy': object()},
    )
    assert prepare_selection(ctx, lambda **kwargs: None) is False
    assert ctx.stats['selection_blocked_reason'] == 'amv_b1_entry_blocked'


def test_failed_update_never_selects(monkeypatch):
    from pipeline.pipeline import run_selection
    def fail(**kwargs):
        raise RuntimeError('download failed')
    def forbidden(*args,**kwargs):
        pytest.fail('selection ran after update failed')
    monkeypatch.setattr('pipeline.pipeline.Pipeline.run',forbidden)
    ctx=run_selection(data_context=SimpleNamespace(data_dir='unused'),updater=fail)
    assert ctx.stats['market_regime']=='unknown'
    assert not ctx.results


def test_output_reuses_validated_timing(monkeypatch):
    from pipeline.amv_gate import enforce_amv_gate
    def forbidden():
        pytest.fail('AMV was refreshed twice in one run')
    monkeypatch.setattr('pipeline.amv_gate.current_timing',forbidden)
    ctx=PipelineContext(stats={'amv_timing':{'status':'validated','allow_new_entries':True}})
    enforce_amv_gate(ctx)
