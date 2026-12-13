import json
import pytest
from simulation.account import SimAccount
from utils.account_store import AccountIntegrityError
import utils.account_store as store


def test_corrupt_account_never_silently_resets(tmp_path):
    (tmp_path / 'account.json').write_text('{broken', encoding='utf-8')
    with pytest.raises(AccountIntegrityError):
        SimAccount.load_or_create(str(tmp_path))
    assert (tmp_path / 'account.json').read_text() == '{broken'


def test_valid_json_with_missing_financial_fields_is_corrupt(tmp_path):
    (tmp_path / 'account.json').write_text('{}', encoding='utf-8')
    with pytest.raises(AccountIntegrityError):
        SimAccount.load_or_create(str(tmp_path))


def test_backup_recovery_requires_reconciliation(tmp_path):
    account = SimAccount(str(tmp_path), 100000)
    account.save()
    account.open_position('000001', 'test', '2026-09-03', 10., 1000, 'test')
    account.save()
    (tmp_path / 'account.json').write_text('{broken', encoding='utf-8')
    recovered = SimAccount.load_or_create(str(tmp_path))
    assert recovered.cash == 100000 and recovered.recovery_required
    with pytest.raises(AccountIntegrityError):
        recovered.open_position('000002', 'test', '2026-09-04', 10., 100, 'test')
    with pytest.raises(AccountIntegrityError):
        recovered.save()
    recovered.acknowledge_recovery()
    recovered.save()
    assert list(tmp_path.glob('account.corrupt.*.json'))
    assert SimAccount.load_or_create(str(tmp_path)).cash == 100000


def test_failed_atomic_replace_keeps_previous_account(tmp_path, monkeypatch):
    account = SimAccount(str(tmp_path), 100000)
    account.save()
    before = (tmp_path / 'account.json').read_bytes()
    original = store.os.replace
    def fail_primary(source, target):
        if str(target).endswith('account.json'):
            raise OSError('injected write failure')
        return original(source, target)
    monkeypatch.setattr(store.os, 'replace', fail_primary)
    account.cash = 90000
    with pytest.raises(OSError):
        account.save()
    assert (tmp_path / 'account.json').read_bytes() == before
    assert not (tmp_path / 'account.lock').exists()
    assert not list(tmp_path.glob('*.tmp'))


def test_stale_writer_cannot_clobber_account(tmp_path):
    first = SimAccount(str(tmp_path), 100000)
    first.save()
    stale = SimAccount.load_or_create(str(tmp_path))
    first.cash = 90000
    first.save()
    stale.cash = 80000
    with pytest.raises(AccountIntegrityError, match='另一进程'):
        stale.save()
    assert SimAccount.load_or_create(str(tmp_path)).cash == 90000


def test_full_history_retained_and_legacy_account_migrates(tmp_path):
    data = dict(initial_cash=100000, cash=100000, positions={},
                closed_trades=[{'pnl_pct': 1, 'code': '000001'} for _ in range(250)],
                daily_nav=[{'date': str(i), 'nav': 100000} for i in range(400)])
    (tmp_path / 'account.json').write_text(json.dumps(data), encoding='utf-8')
    account = SimAccount.load_or_create(str(tmp_path))
    account.save()
    restored = SimAccount.load_or_create(str(tmp_path))
    assert len(restored.closed_trades) == 250 and len(restored.daily_nav) == 400
    assert len((tmp_path / 'trades.csv').read_text(encoding='utf-8-sig').splitlines()) == 251
