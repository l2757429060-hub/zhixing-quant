import json
import pandas as pd
import pytest
from strategy.ranking_validation import snapshot_metadata, validate_snapshots, VERSION


def snapshot(tmp_path, candidates, generated='2026-09-04T17:00:00+08:00'):
    meta = snapshot_metadata(
        {x['code']: pd.DataFrame({'date': ['2026-09-04']}) for x in candidates},
        candidates, pd.Timestamp(generated))
    path = tmp_path / 'selection.json'
    path.write_text(json.dumps(dict(evaluation_metadata=meta, consensus=candidates)), encoding='utf-8')
    return path


def candidates():
    return [dict(code='000001', composite_score=60, ranking_score=10, score_version=VERSION),
            dict(code='000002', composite_score=60, ranking_score=90, score_version=VERSION)]


def test_stale_data_not_certified_as_point_in_time():
    meta = snapshot_metadata({'000001': pd.DataFrame({'date':['2026-09-03']})},
                             candidates()[:1], pd.Timestamp('2026-09-04 17:00'))
    assert not meta['point_in_time_complete']
    assert meta['signal_date'] == '2026-09-04'


def test_old_archives_are_rejected_not_reconstructed(tmp_path):
    path = tmp_path / 'old.json'
    path.write_text(json.dumps({'consensus': candidates()}), encoding='utf-8')
    result = validate_snapshots([path], str(tmp_path), '2026-09-04', top_n=1)
    assert result['status'] == 'insufficient_data'
    assert result['rejected']['missing_point_in_time_metadata'] == 1
    assert result['mean_delta'] is None and not result['promotion_allowed']


def test_real_pair_uses_next_open_fees_and_only_available_labels(tmp_path, monkeypatch):
    from strategy import ranking_validation as module
    path = snapshot(tmp_path, candidates())
    dates = pd.to_datetime(['2026-09-04','2026-09-07','2026-09-08'])
    def read(self, code):
        price = 10.5 if code == '000002' else 10.
        return pd.DataFrame(dict(date=dates, open=[10.,10.,price], close=[10.,10.,price], volume=1e6))
    monkeypatch.setattr(module.CSVManager, 'read_stock', read)
    missing = validate_snapshots([path], str(tmp_path), '2026-09-07', top_n=1, horizon=1, min_days=1)
    assert missing['unresolved_days'] == 1 and missing['mean_delta'] is None
    result = validate_snapshots([path], str(tmp_path), '2026-09-08', top_n=1, horizon=1, min_days=1)
    assert result['status'] == 'diagnostic_only'
    assert result['mean_delta'] > 0
    assert result['changed_top_n_days'] == 1
    assert result['pairs'][0]['baseline_return'] < 0  # 平价也须付费和双边滑点
    assert not result['promotion_allowed']


def test_future_snapshot_cannot_backfill_prior_open(tmp_path):
    path = snapshot(tmp_path, candidates(), generated='2026-09-07T10:00:00+08:00')
    # 生成时仍引用上周五日线；但周一开盘已过去，不能回填周一买入。
    data_dir = tmp_path / '00'
    data_dir.mkdir()
    for code in ['000001','000002']:
        pd.DataFrame(dict(date=['2026-09-04','2026-09-07','2026-09-08'],
                          open=10., close=10., volume=1e6)).to_csv(data_dir / (code+'.csv'), index=False)
    result = validate_snapshots([path], str(tmp_path), '2026-09-08', top_n=1, horizon=1)
    assert result['completed_days'] == 0 and result['unresolved_days'] == 1


def test_output_archive_preserves_full_candidate_set(tmp_path):
    from types import SimpleNamespace
    from pipeline.stages import OutputStage
    rows = [dict(code=str(i).zfill(6), score_version=VERSION, ranking_score=i,
                 composite_score=60) for i in range(25)]
    ctx = SimpleNamespace(data=SimpleNamespace(data_dir=tmp_path), stock_data={},
                          consensus=rows, matched=[], stats={}, ai_suggestions={}, errors=[])
    OutputStage()._archive(ctx, 'test')
    assert not ctx.errors
    payload = json.loads((next((tmp_path / 'reports').rglob('selection.json'))).read_text(encoding='utf-8'))
    assert len(payload['consensus']) == 25
    assert payload['evaluation_metadata']['full_candidate_set']
    assert not payload['evaluation_metadata']['point_in_time_complete']
