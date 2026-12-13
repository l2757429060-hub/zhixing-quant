"""策略研究日记：每轮一个原子JSON，公共回测入口自动记录，不改变成交逻辑。"""
from datetime import datetime
from functools import wraps
from hashlib import sha256
import inspect
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / 'reports' / 'research_journal'
logger = logging.getLogger(__name__)


def clean(value):
    if isinstance(value, dict):
        return {str(k): ('[redacted]' if any(t in str(k).lower() for t in
                ('secret', 'token', 'password', 'api_key', 'webhook')) else clean(v))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, 'item'):
        return clean(value.item())
    return str(value)


def atomic_write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         suffix='.tmp', delete=False) as f:
            name = f.name
            json.dump(clean(record), f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def snapshot(engine, strategies):
    import pandas as pd
    codes = sorted(engine.data)
    digest = sha256()
    rows = 0
    dates = []
    for code in codes:
        frame = engine.data[code]
        rows += len(frame)
        digest.update(str(code).encode())
        cols = [c for c in ('date', 'open', 'high', 'low', 'close', 'volume', 'amount') if c in frame]
        digest.update('|'.join(cols).encode())
        digest.update(pd.util.hash_pandas_object(frame[cols], index=False).values.tobytes())
        if len(frame) and 'date' in frame:
            dates.extend([str(frame.date.min()), str(frame.date.max())])
    files = {ROOT / 'backtest/engine.py', ROOT / 'utils/execution_policy.py',
             ROOT / 'strategy/b1_reference.py', ROOT / 'utils/research_journal.py'}
    for obj in [engine, *strategies]:
        for cls in type(obj).__mro__:
            try:
                filename = inspect.getsourcefile(cls)
                if filename:
                    files.add(Path(filename))
            except TypeError:
                pass
    sources = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
               for p in sorted(files) if p.is_file() and p.is_relative_to(ROOT)}
    timing = getattr(engine, 'amv_timing', None)
    states = getattr(timing, 'states', {})
    timing_hash = sha256(json.dumps(clean(states), sort_keys=True).encode()).hexdigest() if states else None
    settings = ('initial_cash', 'commission', 'stamp_tax', 'slippage', 'hold_days',
                'take_profit', 'stop_loss', 'max_positions', 'position_size',
                'max_industry_pct', 'use_atr_sizing', 'atr_volatility_cap',
                'dynamic_exit_enabled', 'b1_resonance_enabled', 'strategy_tilt',
                'max_drawdown_limit', 'daily_loss_limit', 'volatility_position_cap',
                'sizing_base', 'sizing_valuation_mark', 'fuse_mode', 'fuse_cooldown_days')
    return dict(strategies=[dict(class_name=type(s).__name__, name=s.name,
                                 params=clean(s.params)) for s in strategies],
                engine=type(engine).__name__, settings={k:clean(getattr(engine,k,None)) for k in settings},
                source_sha256=sources,
                sample=dict(codes=codes, count=len(codes), rows=rows,
                            data_start=min(dates) if dates else None,
                            data_end=max(dates) if dates else None,
                            ohlcv_sha256=digest.hexdigest()),
                requested_start=str(getattr(engine,'evaluation_start',None)),
                requested_end=str(max(engine.trading_days)) if engine.trading_days else None,
                timing=dict(enabled=timing is not None, sha256=timing_hash),
                limitations=['当前股票池不等于历史时点股票池',
                             '数据指纹不是质量认证；未证明独立样本外收益',
                             '源码指纹覆盖核心模块，非完整环境快照'])


def journaled_run(fn):
    @wraps(fn)
    def wrapped(engine, strategies):
        strategies = list(strategies)
        started = time.monotonic()
        run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid4().hex
        directory = Path(os.environ.get('RESEARCH_JOURNAL_DIR', DEFAULT_DIR))
        path = directory / (run_id + '.json')
        record = dict(schema_version=1, run_id=run_id, status='running',
                      started_at=datetime.now().astimezone().isoformat(), promotion_allowed=False)
        engine.research_journal_path = None
        engine.research_journal_error = None

        def save():
            try:
                atomic_write(path, record)
                engine.research_journal_path = str(path)
            except Exception as exc:
                engine.research_journal_error = type(exc).__name__
                logger.warning('研究日记写入失败 [%s] %s', run_id, type(exc).__name__)

        save()  # 即使元信息计算中断，也留下运行开始记录
        try:
            record['context'] = snapshot(engine, strategies)
        except Exception as exc:
            record['metadata_error'] = type(exc).__name__
        save()
        try:
            result = fn(engine, strategies)
        except BaseException as exc:
            record['status'] = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
            record['error_type'] = type(exc).__name__  # 不保存可能含凭据的异常全文
            raise
        else:
            record['status'] = 'skipped' if result in ('insufficient_history', 'empty_window') else 'completed'
            if record['status'] == 'skipped':
                record['reason'] = result
            else:
                try:
                    record['result'] = engine.summary()
                    days = engine.nav_trade_dates
                    record['evaluated_window'] = [str(min(days)), str(max(days))] if days else []
                except Exception as exc:
                    record['summary_error'] = type(exc).__name__
            return None  # 保持原run接口返回约定
        finally:
            record['finished_at'] = datetime.now().astimezone().isoformat()
            record['elapsed_seconds'] = round(time.monotonic()-started, 3)
            save()
    return wrapped


def main():
    import argparse
    parser = argparse.ArgumentParser(description='查看自动策略研究日记')
    parser.add_argument('--directory', default=str(DEFAULT_DIR))
    parser.add_argument('--limit', type=int, default=20)
    args = parser.parse_args()
    print('# 策略研究日记\n')
    for path in sorted(Path(args.directory).glob('*.json'), reverse=True)[:max(0,args.limit)]:
        try:
            r = json.loads(path.read_text(encoding='utf-8'))
            names = ', '.join(s['class_name'] for s in r.get('context',{}).get('strategies',[]))
            result = r.get('result',{})
            print(f"{r['started_at']} | {r['status']} | {names}")
            print(f"  收益 {result.get('total_return','未生成')}；回撤 {result.get('max_drawdown','未生成')}；成交 {result.get('total_trades','未生成')}")
            print(f"  {path}\n")
        except (ValueError, KeyError, OSError):
            print(f'无法读取记录：{path}')


if __name__ == '__main__':
    main()
