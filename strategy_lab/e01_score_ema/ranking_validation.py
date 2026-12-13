"""冻结候选快照的配对检验：基础分+代码 vs 基础分+同分排序。

不重建历史信号、不用结果反调权重；旧快照元数据不足就拒绝。
等额独立交易篮子的诊断，不是全资金组合回测，不自动批准上线。
"""
import argparse
from collections import Counter
from datetime import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab.e01_score_ema.consensus import ConsensusScorer
from utils.csv_manager import CSVManager
from utils.execution_policy import can_fill, market_rows, slippage_rate, commission, stamp_tax_rate, invalid_session_dates
from utils.technical import get_lot_size
from utils.trading_calendar import latest_completed_trading_day, shanghai_now, trading_days_between

VERSION = 'consensus-v2-tiebreak'
FROZEN_ON = '2026-09-04'


def snapshot_metadata(stock_data, candidates, now=None):
    """只标记此刻已完成且候选均有当天数据的快照；不会修饰陈旧数据。"""
    now = pd.Timestamp(now if now is not None else shanghai_now())
    now = now.tz_localize('Asia/Shanghai') if now.tzinfo is None else now.tz_convert('Asia/Shanghai')
    expected = latest_completed_trading_day(now)
    complete = bool(candidates)
    for item in candidates:
        df = stock_data.get(item['code'])
        if df is None or df.empty or 'date' not in df:
            complete = False
            continue
        dates = pd.to_datetime(df['date'], errors='coerce').dropna()
        if (dates.empty or dates.max().date() != expected
                or dates.dt.normalize().duplicated().any() or invalid_session_dates(dates)):
            complete = False
    return dict(schema_version=1, generated_at=now.isoformat(), signal_date=str(expected),
                point_in_time_complete=complete, ranking_version=VERSION,
                ranking_frozen_on=FROZEN_ON, full_candidate_set=True)


def _trade_return(code, signal_date, created, manager, as_of, horizon, budget):
    df = manager.read_stock(code)
    if df is None or df.empty:
        return None
    df = df.copy()
    df['date'] = pd.to_datetime(df['date']).dt.normalize()
    if df['date'].duplicated().any() or invalid_session_dates(df['date']):
        return None
    df = df[df['date'] <= pd.Timestamp(as_of)].sort_values('date').drop_duplicates('date')
    future = df[df['date'] > pd.Timestamp(signal_date)]
    if future.empty:
        return None
    entry = future.iloc[0]
    if trading_days_between(signal_date, entry['date']) != 1:
        return 0.0  # 下一市场交易日停牌/缺行：买单撤销，资金留现金。
    if created >= pd.Timestamp.combine(entry['date'].date(), time(9, 30)).tz_localize('Asia/Shanghai'):
        return None  # 开盘以后生成的快照不能回填该开盘成交。
    current, previous = market_rows(df, entry['date'])
    if not can_fill(code, current, previous, 'buy'):
        return 0.0
    price = float(entry['open']) * (1 + slippage_rate(previous))
    lot = get_lot_size(code)
    shares = int(budget / price / lot) * lot
    while shares >= lot and shares * price + commission(shares * price) > budget:
        shares -= lot
    if shares < lot:
        return 0.0
    cost = shares * price + commission(shares * price)
    # 按市场交易日满horizon后开盘退出，跌停/停牌延后，未能退出不假定零收益。
    for row in future.to_dict('records'):
        if trading_days_between(entry['date'], row['date']) < horizon:
            continue
        current, previous = market_rows(df, row['date'])
        if can_fill(code, current, previous, 'sell', entry['date'], row['date']):
            price = float(row['open']) * (1 - slippage_rate(previous))
            gross = shares * price
            return (gross - commission(gross) - gross * stamp_tax_rate(row['date']) - cost) / budget
    return None


def validate_snapshots(paths, data_dir='data', as_of=None, top_n=5, horizon=5,
                       min_days=30, threshold=50, budget=10000):
    if top_n < 1 or horizon < 1 or min_days < 1 or budget <= 0:
        raise ValueError('top_n/horizon/min_days/budget 必须为正')
    as_of = as_of or str(latest_completed_trading_day(shanghai_now()))
    manager = CSVManager(data_dir)
    rejected, accepted = Counter(), {}
    scanned = 0
    for path in sorted(paths, key=str):
        scanned += 1
        try:
            payload = json.loads(Path(path).read_text(encoding='utf-8'))
            meta = payload.get('evaluation_metadata', {})
            if not (meta.get('point_in_time_complete') and meta.get('full_candidate_set')
                    and meta.get('ranking_version') == VERSION):
                rejected['missing_point_in_time_metadata'] += 1
                continue
            day = meta['signal_date']
            created = pd.Timestamp(meta['generated_at'])
            if created.tzinfo is None:
                created = created.tz_localize('Asia/Shanghai')
            if latest_completed_trading_day(created) != pd.Timestamp(day).date():
                rejected['creation_time_mismatch'] += 1
                continue
            if day < FROZEN_ON or day > as_of:
                rejected['outside_forward_validation_window'] += 1
                continue
            candidates = payload.get('consensus', [])
            if any(item.get('score_version') != VERSION or 'ranking_score' not in item for item in candidates):
                rejected['missing_frozen_rank'] += 1
                continue
            candidates = [x for x in candidates if x.get('composite_score', 0) >= threshold and not x.get('ai_veto')]
            if len(candidates) < top_n or len({x['code'] for x in candidates}) != len(candidates):
                rejected['insufficient_or_duplicate_candidates'] += 1
                continue
            # 每日只采第一个有效快照，不按收益挑选重复运行。
            if day not in accepted or created < accepted[day][0]:
                accepted[day] = (created, candidates)
        except (OSError, ValueError, KeyError, TypeError):
            rejected['invalid_snapshot'] += 1
    pairs, unresolved = [], 0
    for day, (created, candidates) in sorted(accepted.items()):
        baseline = sorted(candidates, key=lambda x: (-x['composite_score'], x['code']))[:top_n]
        variant = sorted(candidates, key=ConsensusScorer.sort_key)[:top_n]
        codes = {x['code'] for x in baseline + variant}
        returns = {code: _trade_return(code, day, created, manager, as_of, horizon, budget) for code in codes}
        if any(value is None for value in returns.values()):
            unresolved += 1
            continue
        base = float(np.mean([returns[x['code']] for x in baseline]))
        ranked = float(np.mean([returns[x['code']] for x in variant]))
        pairs.append(dict(date=day, baseline_return=base, ranked_return=ranked, delta=ranked-base,
                          changed=set(x['code'] for x in baseline) != set(x['code'] for x in variant)))
    sufficient = len(pairs) >= min_days and unresolved == 0
    return dict(status='diagnostic_only' if sufficient else 'insufficient_data',
                promotion_allowed=False, scanned=scanned, accepted_days=len(accepted),
                completed_days=len(pairs), unresolved_days=unresolved, rejected=dict(rejected),
                changed_top_n_days=sum(x['changed'] for x in pairs),
                mean_delta=float(np.mean([x['delta'] for x in pairs])) if pairs else None,
                frozen_on=FROZEN_ON, as_of=as_of, top_n=top_n, horizon=horizon,
                minimum_days=min_days, threshold=threshold, pairs=pairs,
                limitation='独立等额篮子；收益标签有重叠，均值不是显著性证据，不能据此调参或承诺收益。')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--as-of')
    parser.add_argument('--top-n', type=int, default=5)
    parser.add_argument('--horizon', type=int, default=5)
    args = parser.parse_args()
    paths = Path(args.data_dir).joinpath('reports').rglob('selection.json')
    result = validate_snapshots(paths, args.data_dir, args.as_of, args.top_n, args.horizon)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
