import json

from orchestration.agent_handoff import HandoffStore, QuotaStatus


def test_checkpoint_is_atomic_and_resumable(tmp_path):
    store = HandoffStore(tmp_path)
    item = store.create('完善0AMV择时', constraints=['先回测再接入'], agent_id='a1')
    store.update(item.task_id, phase='backtest', completed=['读完战法文档'],
                 pending=['跑500只稳健性回测'], files_touched=['scripts/x.py'],
                 verification=['5 tests passed'], decisions=['原版缓存优先'], agent_id='a1')
    loaded = store.load(item.task_id)
    assert loaded.phase == 'backtest'
    prompt = store.continuation_prompt(item.task_id, next_agent='b2')
    assert '跑500只稳健性回测' in prompt and '不要假设拥有上一段对话' in prompt


def test_quota_exhaustion_is_explicit(tmp_path):
    store = HandoffStore(tmp_path)
    item = store.create('继续验证')
    store.mark_quota_exhausted(item.task_id, retry_after='2026-09-06T09:00:00+08:00', provider='codex')
    loaded = store.load(item.task_id)
    assert loaded.status == 'blocked_quota'
    assert loaded.quota.state == 'exhausted'
    assert '已耗尽' in store.continuation_prompt(item.task_id)


def test_complete_task_does_not_restart(tmp_path):
    store = HandoffStore(tmp_path)
    item = store.create('一次性任务')
    store.update(item.task_id, status='complete', phase='done')
    assert '已完成' in store.continuation_prompt(item.task_id)


def test_schema_rejects_unknown_version(tmp_path):
    store = HandoffStore(tmp_path)
    item = store.create('x')
    path = tmp_path / f'{item.task_id}.json'
    payload = json.loads(path.read_text())
    payload['schema_version'] = 999
    path.write_text(json.dumps(payload))
    try:
        store.load(item.task_id)
    except ValueError as exc:
        assert str(exc) == 'unsupported_schema_version'
    else:
        raise AssertionError('unknown schema accepted')
