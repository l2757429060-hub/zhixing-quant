from pipeline.context import PipelineContext
from pipeline.amv_gate import enforce_amv_gate


def test_closed_removes_b1_but_preserves_other_strategies(monkeypatch):
    monkeypatch.setattr('pipeline.amv_gate.current_timing',lambda:{'status':'validated','allow_new_entries':False})
    other = [2]
    ctx=PipelineContext(
        strategies={'BowlReboundStrategy': object(), 'BrickChartStrategy': object()},
        results={'BowlReboundStrategy':[1], 'BrickChartStrategy':other},
        matched=[1], consensus=[1], ai_review={'x':1}, ai_suggestions={'x':1},
    )
    enforce_amv_gate(ctx)
    assert ctx.results == {'BrickChartStrategy': other}
    assert not ctx.matched
    assert ctx.consensus == [1]
    assert ctx.ai_review == {'x':1}
    assert ctx.ai_suggestions == {'x':1}
    assert ctx.stats.get('trade_ready', True) is not False


def test_closed_b1_only_fails_closed(monkeypatch):
    monkeypatch.setattr('pipeline.amv_gate.current_timing',lambda:{'status':'validated','allow_new_entries':False})
    ctx=PipelineContext(strategies={'BowlReboundStrategy': object()}, results={'BowlReboundStrategy':[1]})
    enforce_amv_gate(ctx)
    assert ctx.results == {}
    assert ctx.stats['trade_ready'] is False


def test_open_preserves_signals_and_other_veto(monkeypatch):
    monkeypatch.setattr('pipeline.amv_gate.current_timing',lambda:{'status':'validated','allow_new_entries':True})
    results={'BowlReboundStrategy':[1], 'BrickChartStrategy':[2]}
    ctx=PipelineContext(strategies={'BowlReboundStrategy': object(), 'BrickChartStrategy': object()}, results=results,stats={'trade_ready':False})
    enforce_amv_gate(ctx)
    assert ctx.results is results
    assert ctx.stats['trade_ready'] is False


def test_unexpected_error_fails_closed(monkeypatch):
    def fail():
        raise RuntimeError('test failure')
    monkeypatch.setattr('pipeline.amv_gate.current_timing',fail)
    ctx=PipelineContext(strategies={'BowlReboundStrategy': object(), 'BrickChartStrategy': object()}, results={'BowlReboundStrategy':[1], 'BrickChartStrategy':[2]})
    enforce_amv_gate(ctx)
    assert ctx.results == {'BrickChartStrategy':[2]}
    assert ctx.stats['amv_timing']['status']=='blocked'
