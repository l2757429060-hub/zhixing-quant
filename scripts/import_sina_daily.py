"""用新浪全历史日线（经 akshare）灌入项目标准CSV。

为什么单独一个脚本：
- 通达信直连服务器在部分网络下只回空数据；腾讯 K 线对单 IP 限流（HTTP 501），
  且单次硬上限 640 根，拿不到长历史。
- akshare 的 ``stock_zh_a_daily``（新浪源）能一次给出全历史前复权日线，
  字段完整（开高低收/成交量/成交额/流通股本），适合做首次全量落地。

用法：
    python scripts/import_sina_daily.py --max-stocks 100       # 抽样验证
    python scripts/import_sina_daily.py                       # 全市场
    python scripts/import_sina_daily.py --keep-bars 1600      # 只保留最近N根

注意：必须清掉环境里的转发代理变量，否则 akshare 的请求会被代理接管并失败。
"""
import argparse
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# 必须在 import akshare 之前清代理
for _key in list(os.environ):
    if 'proxy' in _key.lower():
        os.environ.pop(_key, None)

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.csv_manager import CSVManager
from utils.kline_schema import KLINE_COLUMNS

DEFAULT_KEEP_BARS = 1600          # 约6年交易日
_print_lock = threading.Lock()
_pace_lock = threading.Lock()
_last_call = [0.0]


def log(msg):
    with _print_lock:
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def sina_symbol(code):
    """项目6位代码 → 新浪带市场前缀代码。"""
    if code.startswith('6'):
        return 'sh' + code
    if code.startswith(('4', '8', '9')):
        return 'bj' + code
    return 'sz' + code


def pace(seconds):
    with _pace_lock:
        gap = time.monotonic() - _last_call[0]
        if gap < seconds:
            time.sleep(seconds - gap)
        _last_call[0] = time.monotonic()


def to_standard_frame(raw, keep_bars):
    """新浪日线 → 项目标准K线列（按日期倒序）。"""
    df = raw.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date', ascending=False).drop_duplicates('date', keep='last')

    out = pd.DataFrame({
        'date': df['date'],
        'open': pd.to_numeric(df['open'], errors='coerce'),
        'high': pd.to_numeric(df['high'], errors='coerce'),
        'low': pd.to_numeric(df['low'], errors='coerce'),
        'close': pd.to_numeric(df['close'], errors='coerce'),
        'volume': pd.to_numeric(df['volume'], errors='coerce').fillna(0).astype('int64'),
        'amount': pd.to_numeric(df.get('amount'), errors='coerce').fillna(0.0),
        # 新浪 turnover 是小数比例，项目契约为百分数
        'turnover': (pd.to_numeric(df.get('turnover'), errors='coerce').fillna(0.0) * 100).round(4),
    })
    shares = pd.to_numeric(df.get('outstanding_share'), errors='coerce').fillna(0.0)
    out['market_cap'] = (out['close'] * shares).round(0)
    out = out[out['close'] > 0]
    return out.head(keep_bars)[KLINE_COLUMNS]


def import_one(code, cmd, keep_bars):
    import akshare as ak
    for attempt in range(3):
        try:
            pace(0.08)
            raw = ak.stock_zh_a_daily(symbol=sina_symbol(code), adjust='qfq')
            if raw is None or len(raw) == 0:
                return code, 0, 'empty'
            frame = to_standard_frame(raw, keep_bars)
            if len(frame) < 10:
                return code, 0, 'too_short'
            cmd.write_stock(code, frame)
            return code, len(frame), None
        except Exception as exc:
            last = exc
            time.sleep(0.5 * (attempt + 1))
    return code, 0, f'{type(last).__name__}: {str(last)[:60]}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-stocks', type=int, default=None)
    parser.add_argument('--keep-bars', type=int, default=DEFAULT_KEEP_BARS)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--resume', action='store_true',
                        help='跳过已有足量数据的CSV，用于中断后续跑')
    parser.add_argument('--min-existing-bars', type=int, default=300)
    args = parser.parse_args()

    cmd = CSVManager(args.data_dir)
    names_file = Path(args.data_dir) / 'stock_names.json'
    if not names_file.exists():
        raise SystemExit('缺少 data/stock_names.json，请先跑一次 main.py init 生成股票列表')

    import json
    stock_names = json.loads(names_file.read_text(encoding='utf-8'))
    codes = list(stock_names.keys())
    if args.max_stocks:
        codes = codes[:args.max_stocks]

    if args.resume:
        pending = []
        skipped = 0
        for code in codes:
            path = cmd.get_stock_path(code)
            if path.exists() and path.stat().st_size > 0:
                try:
                    with path.open('r', encoding='utf-8') as handle:
                        rows = sum(1 for _ in handle) - 1
                    if rows >= args.min_existing_bars:
                        skipped += 1
                        continue
                except Exception:
                    pass
            pending.append(code)
        log(f'断点续传：已有 {skipped} 只跳过，待导入 {len(pending)} 只')
        codes = pending

    total = len(codes)
    log(f'开始导入 {total} 只（workers={args.workers}, keep_bars={args.keep_bars}）')

    ok = failed = 0
    failures = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(import_one, c, cmd, args.keep_bars): c for c in codes}
        for done, future in enumerate(as_completed(futures), 1):
            code, bars, err = future.result()
            if err is None:
                ok += 1
                if done % 50 == 0 or done == total:
                    log(f'[{done}/{total}] {code} OK({bars}条) 成功{ok} 失败{failed}')
            else:
                failed += 1
                failures.append((code, err))
                log(f'[{done}/{total}] {code} 失败 {err}')

    elapsed = time.time() - started
    log(f'完成: 成功 {ok}, 失败 {failed}, 耗时 {elapsed/60:.1f} 分钟')

    fail_file = Path(args.data_dir) / 'failed_stocks.json'
    fail_file.write_text(json.dumps([c for c, _ in failures], ensure_ascii=False), encoding='utf-8')
    if failures:
        log('失败样例: ' + '; '.join(f'{c}:{e}' for c, e in failures[:5]))


if __name__ == '__main__':
    main()
