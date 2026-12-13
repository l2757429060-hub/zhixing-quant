"""原子快照、上一有效版本备份、乐观并发检查。JSON 是唯一账本。"""
import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


class AccountIntegrityError(RuntimeError):
    pass


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def validate(data):
    if not isinstance(data, dict):
        raise AccountIntegrityError('账户不是对象')
    for key in ('initial_cash', 'cash'):
        value = data.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise AccountIntegrityError(f'账户字段无效: {key}')
    if not isinstance(data.get('positions'), dict):
        raise AccountIntegrityError('持仓字段缺失/损坏')
    for key in ('closed_trades', 'daily_nav'):
        if not isinstance(data.get(key), list) or not all(isinstance(x, dict) for x in data[key]):
            raise AccountIntegrityError(f'账户字段无效: {key}')
    if not isinstance(data.get('pending_orders', []), list):
        raise AccountIntegrityError('委托字段无效')
    for code, pos in data['positions'].items():
        if not isinstance(pos, dict) or not pos.get('entry_date'):
            raise AccountIntegrityError(f'持仓损坏: {code}')
        for key in ('shares', 'entry_price'):
            value = pos.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise AccountIntegrityError(f'持仓字段损坏: {code}/{key}')
    return data


def read_snapshot(path, with_digest=False):
    try:
        payload = path.read_bytes()
        data = validate(json.loads(payload.decode('utf-8')))
        return (data, hashlib.sha256(payload).hexdigest()) if with_digest else data
    except (OSError, ValueError, TypeError) as exc:
        raise AccountIntegrityError(f'无法读取账户 {path.name}: {exc}') from exc


def atomic_write(path, payload):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def account_lock(directory):
    path = Path(directory) / 'account.lock'
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise AccountIntegrityError('账户正被写入或留有异常退出的锁；核实进程后再处理 account.lock') from exc
    try:
        os.close(fd)
        yield
    finally:
        path.unlink()
