#!/usr/bin/env python3
"""
AI 优先回测流水线:
  1. 传统选股 + B1匹配 → 候选池
  2. AI逐只打分（DeepSeek × Z哥战法）→ AI信心/风险
  3. 按AI置信度过滤 → AI认可的标的池
  4. 只对AI认可的标的回测 → 交易绩效
  5. AI复盘回测结果 → 综合报告
"""
import sys, os, json, time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import requests

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from backtest import BacktestEngine, BacktestReport
from strategy.bowl_rebound import BowlReboundStrategy
from strategy.brick_chart import BrickChartStrategy
from strategy.single_needle import SingleNeedleStrategy
from strategy.lowvol_dividend import LowVolDividendStrategy
from utils.csv_manager import CSVManager
from main import QuantSystem
from ai_selector.ai_analyzer import AIAnalyzer
from ai_selector.ai_prompt_builder import get_full_system_prompt


def load_api_key():
    key_file = Path(__file__).parent / "api_key.txt"
    if key_file.exists():
        with open(key_file, 'r', encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith('#'):
                    return s
    return os.environ.get('DEEPSEEK_API_KEY', '')


def call_deepseek(api_key, system_prompt, user_prompt,
                  model="deepseek-flash", max_tokens=4000,
                  temperature=0.3, timeout=180):
    """调用 DeepSeek API (via unified client)"""
    from ai_selector.deepseek_client import DeepSeekClient
    client = DeepSeekClient(
        api_key=api_key, model=model, timeout=timeout,
        temperature=temperature, max_tokens=max_tokens,
    )
    return client.chat(system_prompt, user_prompt)


# ============================================================
# Phase 1: AI 选股
# ============================================================

def ai_stock_selection(max_stocks=2000, top_n=30, min_confidence=60):
    """
    AI 选股：传统选股+B1匹配 → AI逐只打分 → 过滤高置信度标的
    """
    print("=" * 70)
    print("  [Phase 1] AI 选股 — Z哥战法框架下的人工智能筛选")
    print("=" * 70)

    from ai_selector.selection_archive import get_or_create_selection

    quant = QuantSystem("config/config.yaml")

    # 1a. 传统选股 + B1匹配（统一归档入口，放宽阈值让AI做最终判断）
    print("\n[1a] 传统选股 + B1完美图形匹配...")
    match_result, report_dir = get_or_create_selection(
        quant, category='all', max_stocks=max_stocks,
        min_similarity=50.0, lookback_days=25,
        force_refresh=True,
    )

    matched = match_result.get('matched', [])
    total_selected = match_result.get('total_selected', 0)
    results_by_strategy = match_result.get('results', {})
    stock_names = match_result.get('stock_names', {})

    print(f"  传统选股: {total_selected} 只 → B1匹配: {len(matched)} 只")

    if not matched:
        print("\n  B1匹配无结果，扩大范围...")
        return None

    top_stocks = matched[:top_n]
    print(f"  取 Top {len(top_stocks)} 进入 AI 审核")

    # 1b. AI 逐只分析
    print(f"\n[1b] AI 逐只审核 (DeepSeek V4 Pro × Z哥战法19章)...")
    analyzer = AIAnalyzer()
    if not analyzer.is_available:
        print("  AI 不可用")
        return None

    from strategy.pattern_feature_extractor import PatternFeatureExtractor
    extractor = PatternFeatureExtractor()

    ai_input = []
    for stock in top_stocks:
        code = stock.get('stock_code', '')
        name = stock.get('stock_name', '')
        df = quant.csv_manager.read_stock(code)
        if df.empty:
            continue

        # 用第一个策略计算指标
        df_ind = None
        for sname, strategy in quant.registry.strategies.items():
            try:
                df_ind = strategy.calculate_indicators(df)
                break
            except Exception:
                continue
        if df_ind is None:
            continue

        feat = extractor.extract(df_ind, lookback_days=25)

        # 提取策略理由
        b1_reasons = []
        for sname, signals in results_by_strategy.items():
            for sig in signals:
                if sig['code'] == code:
                    for s in sig.get('signals', []):
                        b1_reasons = s.get('reasons', [])
                    break

        ai_input.append({**stock, 'features': feat, 'b1_reasons': b1_reasons})

    if not ai_input:
        print("  无可分析股票")
        return None

    analyzed = analyzer.analyze_batch(ai_input, verbose=True)

    # 1c. 按AI置信度过滤
    print(f"\n[1c] AI 过滤 (最低置信度: {min_confidence})...")
    approved = [s for s in analyzed if s.get('ai_confidence', 0) >= min_confidence]
    rejected = [s for s in analyzed if s.get('ai_confidence', 0) < min_confidence]

    print(f"  AI 认可: {len(approved)} 只 | AI 否决: {len(rejected)} 只")

    if approved:
        print("\n  === AI 认可的标的 ===")
        for i, s in enumerate(sorted(approved, key=lambda x: x.get('ai_confidence', 0), reverse=True), 1):
            print(f"  {i}. {s['stock_code']} {s['stock_name']} | "
                  f"AI信心:{s.get('ai_confidence',0)} | 风险:{s.get('ai_risk','?')} | "
                  f"B1:{s.get('similarity_score',0):.0f}% | {s.get('matched_case','')}")

    if rejected:
        print(f"\n  === AI 否决的标的 ({len(rejected)}只) ===")
        for s in rejected:
            print(f"  ✗ {s['stock_code']} {s['stock_name']} | "
                  f"AI:{s.get('ai_confidence',0)} | {s.get('ai_observations','')[:80]}...")

    return {
        'approved': approved,
        'rejected': rejected,
        'all_analyzed': analyzed,
        'total_selected': total_selected,
        'match_result': match_result,
        'report_dir': report_dir,
    }


# ============================================================
# Phase 2: 回测 AI 认可的标的
# ============================================================

def backtest_ai_stocks(ai_result, start_date, end_date, **params):
    """只对AI认可的标的做回测"""
    approved = ai_result['approved']

    print("\n" + "=" * 70)
    print(f"  [Phase 2] 回测 AI 认可的 {len(approved)} 只标的")
    print("=" * 70)

    codes = [s['stock_code'] for s in approved]
    print(f"  标的池: {', '.join(codes)}")

    strategies = [
        BowlReboundStrategy(),
        BrickChartStrategy(),
        SingleNeedleStrategy(),
        LowVolDividendStrategy(),
    ]

    csv_mgr = CSVManager('data')
    engine = BacktestEngine(
        initial_cash=params.get('initial_cash', 1_000_000),
        hold_days=params.get('hold_days', 10),
        take_profit=params.get('take_profit', 0.15),
        stop_loss=params.get('stop_loss', -0.05),
        max_positions=params.get('max_positions', 10),
        position_size=params.get('position_size', 0.1),
    )
    engine.load_data(csv_mgr, codes, start_date, end_date, strategies)
    engine.precompute_indicators(strategies)
    engine.run(strategies)

    summary = engine.summary()
    trades = engine.closed_trades
    nav_series = engine.daily_nav

    BacktestReport(engine).print()

    return {
        'engine': engine,
        'summary': summary,
        'trades': trades,
        'nav_series': nav_series,
        'codes': codes,
    }


# ============================================================
# Phase 3: AI 复盘
# ============================================================

def build_backtest_review_prompt(bt_result, ai_result, params):
    """构建 AI 复盘 prompt"""
    summary = bt_result['summary']
    trades = bt_result['trades']
    nav_series = bt_result['nav_series']
    approved = ai_result['approved']

    lines = [
        "# AI优先回测 — 请求AI深度复盘",
        "",
        "## AI选股回顾",
        f"- 传统选股总数: {ai_result.get('total_selected', '?')} 只",
        f"- B1匹配进入候选: {len(ai_result.get('all_analyzed', []))} 只",
        f"- AI审核通过: {len(approved)} 只",
        f"- AI审核否决: {len(ai_result.get('rejected', []))} 只",
        "",
        "### AI通过的标的及评分",
    ]
    for s in sorted(approved, key=lambda x: x.get('ai_confidence', 0), reverse=True):
        lines.append(f"- {s['stock_code']} {s['stock_name']}: "
                     f"AI信心={s.get('ai_confidence',0)} | 风险={s.get('ai_risk','?')} | "
                     f"B1={s.get('similarity_score',0):.0f}% | "
                     f"AI观察: {s.get('ai_observations','')[:100]}")
    lines.append("")

    lines += [
        "## 回测参数",
        f"- 初始资金: {params.get('initial_cash', 0):,.0f}",
        f"- 回测区间: {params.get('start_date', '?')} ~ {params.get('end_date', '?')}",
        f"- 持仓天数: {params.get('hold_days', 0)}天 | 止盈:+{params.get('take_profit', 0):.0%} | 止损:{params.get('stop_loss', 0):.0%}",
        f"- 最大持仓: {params.get('max_positions', 0)} | 单笔仓位: {params.get('position_size', 0):.0%}",
        "",
        "## 回测绩效",
        f"- 最终净值: {summary.get('final_nav', 0):,.0f}",
        f"- 总收益率: {summary.get('total_return', 'N/A')}",
        f"- 年化收益率: {summary.get('annual_return', 'N/A')}",
        f"- 最大回撤: {summary.get('max_drawdown', 'N/A')}",
        f"- 夏普比率: {summary.get('sharpe_ratio', 'N/A')}",
        f"- 总交易: {summary.get('total_trades', 0)} | 胜率: {summary.get('win_rate', 'N/A')}",
        f"- 平均盈利: {summary.get('avg_win', 'N/A')} | 平均亏损: {summary.get('avg_loss', 'N/A')}",
        f"- 盈亏比: {summary.get('profit_factor', 'N/A')}",
        "",
    ]

    by_strat = summary.get('by_strategy', {})
    if by_strat:
        lines.append("## 按策略分解")
        for name, info in by_strat.items():
            wr = f"{info['wins']/info['trades']:.1%}" if info['trades'] else 'N/A'
            lines.append(f"- {name}: {info['trades']}笔 | 胜率:{wr} | 累计盈亏:{info['total_pnl']:.1%}")
        lines.append("")

    by_exit = summary.get('by_exit', {})
    if by_exit:
        lines.append("## 按退出原因")
        for reason, info in sorted(by_exit.items()):
            lines.append(f"- {reason}: {info['count']}次 | 平均盈亏:{info['avg_pnl']:.1%}")
        lines.append("")

    if nav_series:
        lines.append("## 净值走势（采样）")
        step = max(1, len(nav_series) // 15)
        for i in range(0, len(nav_series), step):
            d = nav_series[i]
            lines.append(f"  {str(d.get('date',''))[:10]} | {d.get('nav',0):,.0f}")
        lines.append("")

    lines.append(f"## 全部 {len(trades)} 笔交易明细")
    lines.append("| # | 代码 | 名称 | 策略 | 入场日 | 出场日 | 盈亏% | 出场原因 |")
    lines.append("|---|------|------|------|--------|--------|-------|----------|")
    for i, t in enumerate(trades, 1):
        entry_d = str(t.entry_date)[:10]
        exit_d = str(t.exit_date)[:10] if t.exit_date else '-'
        lines.append(f"| {i} | {t.code} | {t.name} | {t.strategy} | "
                     f"{entry_d} | {exit_d} | {t.pnl_pct:+.2%} | {t.exit_reason} |")
    lines.append("")

    lines += [
        "---",
        "## AI复盘要求（Z哥战法19章为最高权重）",
        "",
        "核心问题：**AI选股通过的标的，实盘回测表现如何？AI的判断是否经得起检验？**",
        "",
        "### 一、AI选股质量评估",
        "- AI通过的标的回测盈亏如何？AI高分标的是否确实表现更好？",
        "- AI否决的标的中，是否有被冤枉的（即回测表现其实不错的）？",
        "- AI的「置信度评分」与「实际盈亏」的相关系数大致多少？",
        "",
        "### 二、战法对照",
        "- 盈利交易是否都符合战法？（B1+B2共振、MACD零轴上、放量确认等）",
        "- 亏损交易违反了哪些战法纪律？",
        "",
        "### 三、改进建议（3条）",
        "每条引用战法章节 + 具体参数改动 + 预期效果",
        "",
        "### 四、综合评分（0-100）",
        "对「AI选股→回测」这套流水线打分。维度：AI筛选质量(40%) + 策略执行(30%) + 风险控制(20%) + 收益质量(10%)",
    ]

    return "\n".join(lines)


def get_review_system_prompt():
    zge = get_full_system_prompt()
    instructions = """

# 【最高权重】回测复盘任务

以上Z哥战法19章体系是你分析的绝对准则。

你的任务：审视「AI选股 → 回测」的完整链路，评估AI作为选股守门人的表现。

重点关注：
1. AI的Z哥战法判断是否准确？AI说"假碗口"的，回测是否真的亏了？
2. AI高分标的 vs AI低分标的，回测表现有区分度吗？
3. AI选股机制还能怎么加强？

使用中文输出。犀利直接，Z哥风格。"""
    return zge + instructions


# ============================================================
# 主流水线
# ============================================================

def run_ai_first_backtest(
    start_date="2025-01-01", end_date="2026-05-10",
    max_stocks=2000, top_n=30, min_confidence=60,
    hold_days=10, take_profit=0.15, stop_loss=-0.05,
    max_positions=10, position_size=0.1,
    initial_cash=1_000_000,
):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    print("=" * 70)
    print("  AI 优先回测系统")
    print("  Phase 1: AI选股 → Phase 2: 回测 → Phase 3: AI复盘")
    print("=" * 70)
    print(f"  时间: {now_str}")
    print(f"  区间: {start_date} ~ {end_date}")
    print(f"  AI最小置信度: {min_confidence}")
    print()

    api_key = load_api_key()
    if not api_key:
        print("[ABORT] API Key 未配置")
        return None

    # ---- Phase 1: AI 选股 ----
    ai_result = ai_stock_selection(
        max_stocks=max_stocks, top_n=top_n, min_confidence=min_confidence
    )

    if not ai_result or not ai_result.get('approved'):
        print("\n[ABORT] AI 未认可任何标的，回测终止")
        print("  AI 的判断：当前市场没有值得出手的 B1 机会")
        print("  这恰恰证明了「该等的时候等」—— 不将就，也是一种胜利")
        return {'ai_result': ai_result, 'backtest': None, 'review': None}

    # ---- Phase 2: 回测 ----
    bt_params = {
        'initial_cash': initial_cash, 'hold_days': hold_days,
        'take_profit': take_profit, 'stop_loss': stop_loss,
        'max_positions': max_positions, 'position_size': position_size,
        'start_date': start_date, 'end_date': end_date,
    }
    bt_result = backtest_ai_stocks(ai_result, start_date, end_date, **bt_params)

    # ---- Phase 3: AI 复盘 ----
    print("\n" + "=" * 70)
    print("  [Phase 3] AI 复盘 — DeepSeek 深度审视回测结果")
    print("=" * 70)

    user_prompt = build_backtest_review_prompt(bt_result, ai_result, bt_params)
    system_prompt = get_review_system_prompt()

    print(f"  System Prompt: {len(system_prompt)} 字符")
    print(f"  User Prompt: {len(user_prompt)} 字符")
    print(f"  调用 DeepSeek API...")

    t0 = time.time()
    ai_review = call_deepseek(api_key, system_prompt, user_prompt,
                              max_tokens=4000, temperature=0.3, timeout=180)
    print(f"  AI 复盘完成 ({time.time()-t0:.1f}s)")

    # ---- 输出最终报告 ----
    print("\n" + "=" * 70)
    print("  最终报告：AI 优先回测")
    print("=" * 70)

    print("\n--- AI 选股结果 ---")
    for s in sorted(ai_result['approved'], key=lambda x: x.get('ai_confidence', 0), reverse=True):
        print(f"  ✓ {s['stock_code']} {s['stock_name']} | AI:{s.get('ai_confidence',0)} | {s.get('ai_risk','?')}")

    print("\n--- 回测绩效 ---")
    for k, v in bt_result['summary'].items():
        if not isinstance(v, dict):
            print(f"  {k}: {v}")

    print("\n--- AI 复盘 ---")
    print(ai_review)
    print("\n" + "=" * 70)

    # 保存报告到统一归档目录
    report_dir = ai_result.get('report_dir')
    if report_dir:
        report_path = Path(report_dir) / 'ai_first_backtest_report.md'
    else:
        from ai_selector.selection_archive import create_report_dir
        report_path = create_report_dir("backtests", "first") / 'ai_first_backtest_report.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# AI 优先回测报告\n\n")
        f.write(f"**生成时间**: {now_str}\n\n")
        f.write(f"**回测区间**: {start_date} ~ {end_date}\n\n")
        f.write(f"**AI 最小置信度**: {min_confidence}\n\n")
        f.write("## AI 选股结果\n\n")
        f.write("| 代码 | 名称 | AI置信度 | 风险 |\n")
        f.write("|------|------|----------|------|\n")
        for s in ai_result.get('all_analyzed', []):
            f.write(f"| {s['stock_code']} | {s['stock_name']} | {s.get('ai_confidence',0)} | {s.get('ai_risk','?')} |\n")
        f.write("\n## 回测绩效\n\n")
        for k, v in bt_result['summary'].items():
            if not isinstance(v, dict):
                f.write(f"- **{k}**: {v}\n")
        f.write(f"\n## AI 复盘\n\n{ai_review}")
    print(f"\n报告已保存: {report_path}")

    return {'ai_result': ai_result, 'backtest': bt_result, 'review': ai_review}


def main():
    import argparse
    parser = argparse.ArgumentParser(description='AI 优先回测')
    parser.add_argument('--start', default='2025-01-01')
    parser.add_argument('--end', default='2026-05-10')
    parser.add_argument('--max-stocks', type=int, default=2000)
    parser.add_argument('--top-n', type=int, default=30, help='AI分析候选数')
    parser.add_argument('--min-confidence', type=int, default=60, help='AI最低置信度')
    parser.add_argument('--hold-days', type=int, default=10)
    parser.add_argument('--take-profit', type=float, default=0.15)
    parser.add_argument('--stop-loss', type=float, default=-0.05)
    parser.add_argument('--max-positions', type=int, default=10)
    parser.add_argument('--position-size', type=float, default=0.1)
    args = parser.parse_args()
    os.chdir(project_root)
    run_ai_first_backtest(
        start_date=args.start, end_date=args.end,
        max_stocks=args.max_stocks, top_n=args.top_n,
        min_confidence=args.min_confidence,
        hold_days=args.hold_days, take_profit=args.take_profit,
        stop_loss=args.stop_loss, max_positions=args.max_positions,
        position_size=args.position_size,
    )


if __name__ == '__main__':
    main()
