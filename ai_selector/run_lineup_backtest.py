#!/usr/bin/env python3
"""
曼城阵容回测 + AI 复盘 — 指定某天的 lineup.json 运行完整回测分析。

用法:
    # 指定某天的阵容回测
    python ai_selector/run_lineup_backtest.py --lineup 2026-05-14

    # 自定义回测区间
    python ai_selector/run_lineup_backtest.py --lineup 2026-05-14 --start 2025-01-01 --end 2026-05-14

    # 只看回测结果（跳过AI复盘）
    python ai_selector/run_lineup_backtest.py --lineup 2026-05-14 --no-ai
"""

import sys, os, json, time
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.logger import get_logger
from ai_selector.system_log import log_event

logger = get_logger(__name__)


def load_api_key():
    key_file = Path(__file__).parent / "api_key.txt"
    if key_file.exists():
        with open(key_file, 'r', encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith('#'):
                    return s
    return os.environ.get('DEEPSEEK_API_KEY', '')


def find_lineup(date_str: str) -> Path | None:
    """查找指定日期的 lineup.json。"""
    reports_dir = project_root / 'data' / 'reports'
    for d in sorted(reports_dir.iterdir(), reverse=True):
        if d.is_dir() and d.name.startswith(date_str):
            lineup_file = d / 'lineup.json'
            if lineup_file.exists():
                return lineup_file
    return None


def run_lineup_backtest(
    lineup_date: str,
    start_date: str = "2025-01-01",
    end_date: str = "2026-05-14",
    no_ai: bool = False,
):
    """曼城阵容回测 + AI 复盘。

    Args:
        lineup_date: 阵容日期 ('2026-05-14')
        start_date: 回测起始日
        end_date: 回测结束日
        no_ai: 跳过 AI 复盘
    """
    # 1. 加载阵容
    lineup_path = find_lineup(lineup_date)
    if not lineup_path:
        print(f"[FAIL] 未找到 {lineup_date} 的 lineup.json")
        return None

    with open(lineup_path, 'r', encoding='utf-8') as f:
        lineup_data = json.load(f)

    squad = lineup_data.get('squad', {})
    total = sum(len(v) for v in squad.values())
    print(f"\n{'='*60}")
    print(f"  曼城阵容回测 — {lineup_data.get('date', lineup_date)}")
    print(f"  阵容: {total} 只 | 区间: {start_date} ~ {end_date}")
    print(f"{'='*60}")

    role_names = {'forward': '前锋', 'midfielder': '中场',
                  'defender': '后卫', 'goalkeeper': '门将'}
    for role in ['forward', 'midfielder', 'defender', 'goalkeeper']:
        members = squad.get(role, [])
        if members:
            print(f"  {role_names[role]}: {len(members)}只")

    # 2. 收集所有股票代码
    all_codes = []
    role_map = {}
    for role, members in squad.items():
        for m in members:
            code = m['stock_code']
            if code not in role_map:
                all_codes.append(code)
                role_map[code] = role

    if len(all_codes) < 3:
        print(f"\n[ABORT] 阵容仅 {len(all_codes)} 只，无法回测")
        return None

    # 3. 运行回测
    from ai_selector.city_lineup_backtest import (
        CityLineupBacktest, BowlReboundStrategy, BrickChartStrategy,
        SingleNeedleStrategy, LowVolDividendStrategy,
    )
    from utils.csv_manager import CSVManager

    print(f"\n[1/2] 运行动态回测 ({len(all_codes)} 只)...")
    strategies = [
        BowlReboundStrategy(), BrickChartStrategy(),
        SingleNeedleStrategy(), LowVolDividendStrategy(),
    ]
    csv_mgr = CSVManager('data')
    engine = CityLineupBacktest(initial_cash=1_000_000)
    engine.ai_role_map = role_map
    engine.load_data(csv_mgr, all_codes, start_date, end_date, strategies)
    engine.precompute_indicators()
    engine.run()
    engine.print_report()

    summary = engine.summary()
    trades = engine.closed_trades

    # 4. AI 复盘
    report_dir = lineup_path.parent
    ai_review = ""

    if not no_ai:
        api_key = load_api_key()
        if api_key:
            print(f"\n[2/2] AI 深度复盘...")
            ai_review = _run_ai_review(api_key, squad, summary, trades,
                                       start_date, end_date, lineup_data)
            if ai_review:
                md_path = report_dir / 'lineup_backtest_review.md'
                with open(md_path, 'w', encoding='utf-8') as f:
                    f.write(f"# 曼城阵容回测 AI 复盘\n\n")
                    f.write(f"**阵容日期**: {lineup_date}\n\n")
                    f.write(f"**回测区间**: {start_date} ~ {end_date}\n\n")
                    f.write(f"---\n\n{ai_review}")
                print(f"  AI复盘已存档: {md_path}")
        else:
            print(f"\n[2/2] 跳过 AI 复盘（API Key 未配置）")

    log_event('backtest', f'曼城阵容回测 {total}只', status='ok',
              detail={'date': lineup_date, 'stocks': len(all_codes),
                      'trades': len(trades), 'has_ai_review': bool(ai_review)})

    return {'summary': summary, 'trades': trades, 'ai_review': ai_review}


def _run_ai_review(api_key, squad, summary, trades, start_date, end_date, lineup_data):
    """AI 深度复盘回测结果。"""
    import requests
    from ai_selector.ai_prompt_builder import get_full_system_prompt

    role_labels = {
        'forward': '前锋(主线)', 'midfielder': '中场(主题)',
        'defender': '后卫(防守)', 'goalkeeper': '门将(压舱)',
    }

    lines = [
        "# 曼城阵容 (4-2-3-1) 回测复盘",
        f"## 阵容概览 ({lineup_data.get('date','?')})",
    ]
    for role in ['forward', 'midfielder', 'defender', 'goalkeeper']:
        members = squad.get(role, [])
        if members:
            lines.append(f"### {role_labels[role]} ({len(members)}只)")
            for m in members:
                lines.append(f"- {m['stock_code']} {m['stock_name']} | "
                             f"{', '.join(m.get('strategies',[])[:2])}")
    lines += [
        "",
        "## 回测绩效",
        f"区间: {start_date} ~ {end_date}",
    ]
    for k, v in summary.items():
        if not isinstance(v, dict):
            lines.append(f"- {k}: {v}")
    lines += [
        "",
        f"## 全部 {len(trades)} 笔交易",
        "| 代码 | 名称 | 角色 | 入场 | 出场 | 盈亏% | 原因 |",
        "|------|------|------|------|------|-------|------|",
    ]
    for t in trades[:50]:
        entry_d = str(t.entry_date)[:10] if t.entry_date else '-'
        exit_d = str(t.exit_date)[:10] if t.exit_date else '-'
        lines.append(f"| {t.code} | {t.name} | {t.role} | "
                     f"{entry_d} | {exit_d} | {t.pnl_pct:+.2f}% | {t.exit_reason} |")
    lines += [
        "",
        "---",
        "请以Z哥战法体系进行深度复盘，分析:",
        "1. 阵容结构: 前锋/中场/后卫/门将的表现是否符合预期？",
        "2. 动态维护: 换仓机制是否有效？磨损是否严重？",
        "3. 仓位管理: 不同角色的仓位配置是否合理？",
        "4. 改进建议: 至少3条具体可操作的优化方向",
        "5. 综合评分 (0-100)",
        "直接、犀利、Z哥风格。中文输出。",
    ]

    user_prompt = '\n'.join(lines)
    system_prompt = get_full_system_prompt() + "\n\n你是曼城阵容的主教练，负责复盘投资组合表现。"

    t0 = time.time()
    resp = requests.post(
        "https://api.deepseek.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-flash",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 3000, "temperature": 0.3,
        },
        timeout=180,
    )
    elapsed = time.time() - t0
    if resp.status_code == 200:
        text = resp.json()['choices'][0]['message']['content']
        print(f"  AI 复盘完成 ({elapsed:.1f}s)")
        print(f"\n{'─'*50}")
        print(text[:1500] + ("..." if len(text) > 1500 else ""))
        return text
    return f"[API Error {resp.status_code}]"


def main():
    import argparse
    parser = argparse.ArgumentParser(description='曼城阵容回测 + AI 复盘')
    parser.add_argument('--lineup', required=True, help='阵容日期 (YYYY-MM-DD)')
    parser.add_argument('--start', default='2025-01-01', help='回测起始日期')
    parser.add_argument('--end', default='2026-05-14', help='回测结束日期')
    parser.add_argument('--no-ai', action='store_true', help='跳过AI复盘')
    args = parser.parse_args()
    os.chdir(project_root)
    run_lineup_backtest(
        lineup_date=args.lineup,
        start_date=args.start, end_date=args.end,
        no_ai=args.no_ai,
    )


if __name__ == '__main__':
    main()
