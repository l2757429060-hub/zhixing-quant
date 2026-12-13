#!/usr/bin/env python
"""回填申万一级行业映射（data/industry_map.json）。

百度股市通 API 在沙箱代理下返回反爬错误码 10003；请在本机普通网络环境运行：
  python scripts/backfill_industry_map.py            # 全 A 股（~5200 只, ~30min）
  python scripts/backfill_industry_map.py --sample   # 仅回测样本 495 只（~2.5min）
完成后 engine 侧只需注入 map + whitelist 即可按"十五五行业白名单"过滤信号。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.industry_classifier import IndustryClassifier

ROOT = Path(__file__).resolve().parents[1]


def sample_codes(n_per_prefix=125, seed=42):
    import random
    names = json.load(open(ROOT / 'data/stock_names.json', encoding='utf-8'))
    rng = random.Random(seed)
    by_prefix = {}
    for c in sorted(names.keys()):
        by_prefix.setdefault(c[:2], []).append(c)
    out = []
    for p in ('00', '30', '60', '68'):
        out.extend(rng.sample(by_prefix[p], min(n_per_prefix, len(by_prefix[p]))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', action='store_true', help='仅回填 495 只回测样本')
    args = parser.parse_args()
    clf = IndustryClassifier(cache_dir=str(ROOT / 'data'))
    codes = sample_codes() if args.sample else sorted(
        json.load(open(ROOT / 'data/stock_names.json', encoding='utf-8')))
    print(f'回填 {len(codes)} 只...', flush=True)
    m = clf.get_industry_batch(codes)
    ok = {c: v for c, v in m.items() if v and v not in
          ('沪市主板', '深市主板', '创业板', '科创板', '北交所', '未知')}
    print(f'成功 {len(ok)} 只（兜底板块名不计）; 一级行业样例: {sorted(set(ok.values()))[:30]}')
    print(f'映射已写入 {ROOT}/data/industry_map.json')


if __name__ == '__main__':
    main()
