#!/usr/bin/env python3
"""
AI 增强回测分析 — 选股先行 + 回测跟进 + DeepSeek AI 深度复盘

流程（修正版）:
  1. 先跑选股模块，各策略筛出符合条件的股票
  2. 汇总去重，得到「策略认可」的股票池
  3. 只对筛出的股票运行事件驱动回测
  4. 提取交易记录 & 绩效指标
  5. 构建 AI 分析 Prompt（Z哥战法19章为最高权重）
  6. DeepSeek 深度分析策略表现
  7. 输出综合报告
"""
import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

# 项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from backtest import BacktestEngine, BacktestReport
from backtest.engine_factory import DEFAULTS as BACKTEST_DEFAULTS
from strategy.bowl_rebound import BowlReboundStrategy
from strategy.brick_chart import BrickChartStrategy
from strategy.single_needle import SingleNeedleStrategy
from strategy.lowvol_dividend import LowVolDividendStrategy
from utils.csv_manager import CSVManager
from main import QuantSystem

# 复用归档系统
from ai_selector.selection_archive import (
    get_or_create_selection, find_today_selection, create_report_dir,
    save_backtest_summary, REPORTS_DIR,
)


def load_api_key():
    key_file = Path(__file__).parent / "api_key.txt"
    if key_file.exists():
        with open(key_file, 'r', encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith('#'):
                    return s
    return os.environ.get('DEEPSEEK_API_KEY', '')


def call_deepseek(api_key: str, system_prompt: str, user_prompt: str,
                  model: str = "deepseek-flash", max_tokens: int = 4000,
                  temperature: float = 0.3, timeout: int = 180) -> str:
    """调用 DeepSeek API (via unified client)"""
    from ai_selector.deepseek_client import DeepSeekClient
    client = DeepSeekClient(
        api_key=api_key, model=model, timeout=timeout,
        temperature=temperature, max_tokens=max_tokens,
    )
    return client.chat(system_prompt, user_prompt)


# ============================================================
# 回测 Prompt 构建
# ============================================================

def build_backtest_analysis_prompt(summary: dict, trades: list,
                                   nav_series: list, params: dict,
                                   strategy_details: dict,
                                   selection_summary: dict) -> str:
    """构建回测分析 prompt"""

    lines = [
        "# 回测策略绩效 — 请求 AI 深度分析（基于Z哥战法最高权重框架）",
        "",
        "## 选股结果",
        f"- 全量股票池: {selection_summary.get('total_available', 0)} 只",
        f"- 策略选出（去重）: {selection_summary.get('unique_stocks', 0)} 只",
        f"- 各策略信号数:",
    ]
    for sname, count in selection_summary.get('strategy_signals', {}).items():
        lines.append(f"  - {sname}: {count} 只")
    lines.append("")

    lines += [
        "## 回测参数",
        f"- 初始资金: {params.get('initial_cash', 0):,.0f}",
        f"- 持仓天数: {params.get('hold_days', 0)} 天",
        f"- 止盈线: {params.get('take_profit', 0):.1%}",
        f"- 止损线: {params.get('stop_loss', 0):.1%}",
        f"- 最大持仓数: {params.get('max_positions', 0)}",
        f"- 单笔仓位: {params.get('position_size', 0):.0%}",
        f"- 印花税: 0.1% | 佣金: 0.03% | 滑点: 0.2%",
        f"- 回测区间: {params.get('start_date', '?')} ~ {params.get('end_date', '?')}",
        f"- 回测股票池: {params.get('stock_count', 0)} 只（选股模块筛出）",
        "",
        "## 策略说明",
    ]

    for name, detail in strategy_details.items():
        lines.append(f"### {name}")
        lines.append(f"  {detail}")
        lines.append("")

    lines += [
        "## 核心绩效指标",
        f"- 最终净值: {summary.get('final_nav', 0):,.0f}",
        f"- 总收益率: {summary.get('total_return', 'N/A')}",
        f"- 年化收益率: {summary.get('annual_return', 'N/A')}",
        f"- 最大回撤: {summary.get('max_drawdown', 'N/A')}",
        f"- 夏普比率: {summary.get('sharpe_ratio', 'N/A')}",
        f"- 总交易次数: {summary.get('total_trades', 0)}",
        f"- 胜率: {summary.get('win_rate', 'N/A')}",
        f"- 平均盈利: {summary.get('avg_win', 'N/A')}",
        f"- 平均亏损: {summary.get('avg_loss', 'N/A')}",
        f"- 最大单笔盈利: {summary.get('max_win', 'N/A')}",
        f"- 最大单笔亏损: {summary.get('max_loss', 'N/A')}",
        f"- 盈亏比: {summary.get('profit_factor', 'N/A')}",
        "",
    ]

    by_strat = summary.get('by_strategy', {})
    if by_strat:
        lines.append("## 按策略分解")
        lines.append("| 策略 | 交易数 | 胜率 | 累计盈亏 |")
        lines.append("|------|--------|------|----------|")
        for name, info in by_strat.items():
            wr = f"{info['wins']/info['trades']:.1%}" if info['trades'] else 'N/A'
            lines.append(f"| {name} | {info['trades']} | {wr} | {info['total_pnl']:.1%} |")
        lines.append("")

    by_exit = summary.get('by_exit', {})
    if by_exit:
        lines.append("## 按退出原因统计")
        lines.append("| 原因 | 次数 | 平均盈亏 |")
        lines.append("|------|------|----------|")
        for reason, info in sorted(by_exit.items()):
            lines.append(f"| {reason} | {info['count']} | {info['avg_pnl']:.1%} |")
        lines.append("")

    by_year = summary.get('by_year', {})
    if by_year:
        lines.append("## 分年度收益率")
        for yr, ret in sorted(by_year.items()):
            lines.append(f"- {yr}: {ret}")
        lines.append("")

    if nav_series:
        lines.append("## 净值走势概要（月度采样）")
        lines.append("| 日期 | 净值 |")
        lines.append("|------|------|")
        step = max(1, len(nav_series) // 20)
        for i in range(0, len(nav_series), step):
            d = nav_series[i]
            dt = str(d.get('date', ''))[:10]
            nav = d.get('nav', 0)
            lines.append(f"| {dt} | {nav:,.0f} |")
        if len(nav_series) > 1:
            d = nav_series[-1]
            lines.append(f"| {str(d.get('date', ''))[:10]} | {d.get('nav', 0):,.0f} |")
        lines.append("")

    lines.append(f"## 全部 {len(trades)} 笔交易明细")
    lines.append("| # | 代码 | 名称 | 策略 | 入场日 | 出场日 | 入场价 | 出场价 | 盈亏% | 出场原因 |")
    lines.append("|---|------|------|------|--------|--------|--------|--------|-------|----------|")
    for i, t in enumerate(trades, 1):
        entry_d = str(t.entry_date)[:10]
        exit_d = str(t.exit_date)[:10] if t.exit_date else '-'
        lines.append(
            f"| {i} | {t.code} | {t.name} | {t.strategy} | "
            f"{entry_d} | {exit_d} | "
            f"{t.entry_price:.2f} | {t.exit_price:.2f} | "
            f"{t.pnl_pct:+.2%} | {t.exit_reason} |"
        )
    lines.append("")

    lines += [
        "---",
        "## 分析要求（基于Z哥战法最高权重框架）",
        "",
        "请严格以上述Z哥战法19章体系为最高参考框架，对回测结果进行深度复盘：",
        "",
        "### 一、战法对照总评",
        "- 策略整体执行与Z哥战法的吻合度打分（0-100）",
        "- 最遵守战法的方面 & 最违背战法的方面",
        "- 净值曲线是否体现「该等的时候等，该干的时候干」？",
        "",
        "### 二、逐策略战法审查",
        "对照战法具体条文，逐一审查：",
        "- 砖型图策略：是否符合「红持绿空」纪律？XG信号是否有MACD零轴上共振？",
        "- 碗口反弹策略：B1是否带B2确认？J值是否真正低位拐头+金叉？",
        "- B2补票战法：机构线>80+散户线<20是否严格执行？次日不脱离成本是否清仓？",
        "- 低波红利策略：周线J<-10是否为真超卖？周线多头排列+DIF>0是否确认？",
        "",
        "### 三、四大命门诊断",
        "- **MACD一票否决权**：零轴下的交易占比？有多少笔违反此铁律？",
        "- **活跃市值择时**：回测期内大盘环境对应什么仓位？（多头/空头波段）策略仓位是否匹配？",
        "- **3/4量阴线风控**：亏损交易中有多少是3/4量阴线未及时离场？",
        "- **放飞规则/滴滴战法**：止盈是否及时放飞？止损是否做到「输一根K线」？",
        "",
        "### 四、心理维度",
        "对照「反心理交易八诫」分析：策略表现中暴露了哪些心理弱点？",
        "",
        "### 五、战法对齐改进",
        "给出3-5条改进建议，每条必须：",
        "1. 引用具体战法章节作为依据 2. 说明改什么参数/逻辑 3. 预期效果 4. 风险/代价",
        "",
        "### 六、综合评分（0-100，基于战法执行度）",
        "评分维度：战法纪律执行(40%) + 风控落地(25%) + 收益质量(20%) + 心理素质(15%)",
    ]

    return "\n".join(lines)


def get_backtest_system_prompt() -> str:
    """构建回测AI分析专用 system prompt = Z哥战法全体系 + 回测分析指引"""
    from ai_selector.ai_prompt_builder import get_full_system_prompt

    zge_prompt = get_full_system_prompt()

    backtest_instructions = """

# 【最高权重】回测分析任务

以上是Z哥战法完整体系（19章），是你分析判断的**最高权重参考框架**。
你必须严格基于Z哥战法的核心理念来审视回测结果。

## 回测分析的核心视角

### 1. 对照战法检验策略执行
- 每笔交易是否符合战法准则？B1是否带B2？MACD是否在零轴上？
- 止损执行是否符合「输一根K线」原则？是否符合滴滴战法？
- 止盈是否符合「放飞规则」？是否贪了最后一块肉？

### 2. 不确定性与仓位
- 策略是否体现了「斥候策略」——轻仓试探→确认信号→滑进去？
- 是否存在"完美图形就干"的勇气？是否因上次失败影响了下次判断？
- 仓位管理是否符合活跃市值择时原则？

### 3. 风控是否落实战法纪律
- 是否出现了3/4量阴线未离场的情况？
- 是否严格遵循"赚钱的票绝不做亏"？
- 是否存在"劣仓驱逐良仓"——走坏的没砍、没走坏的卖了？

### 4. 策略与市场节奏匹配
- 回测期间的大盘环境属于战法中的哪个阶段？（建仓波/主升波/冲刺波/派发波）
- 当前阶段应该用什么策略？（B1/B2/B3/少妇/低波红利）
- 策略是否在正确的阶段做了正确的事？

### 5. 改进方向必须对齐战法
- 所有改进建议必须引用具体战法章节
- 不能提出与战法矛盾的建议
- 优先修补战法执行层面的漏洞，而非引入新概念

## 分析输出格式要求

### 一、战法对照总评
策略执行与Z哥战法的吻合度？（0-100）最遵守和最违背战法的分别是什么？

### 二、逐策略战法审查
按战法逐一审查每个策略的表现，对照具体战法条文。

### 三、四大命门诊断
- **MACD一票否决权**执行情况
- **活跃市值择时**有无体现
- **3/4量阴线风控**有无触发
- **放飞规则/滴滴战法**执行情况

### 四、心理维度
策略表现中反映出的交易心理问题（恐惧/贪婪/犹豫），对照「反心理交易八诫」。

### 五、战法对齐改进
3-5条改进建议，每条对应具体战法章节。

### 六、综合评分
0-100分，基于战法执行度评分。

使用中文输出。直接、犀利、不客气——Z哥风格。"""

    return zge_prompt + backtest_instructions


# ============================================================
# 报告构建
# ============================================================

def _build_backtest_markdown(
    now_str: str,
    start_date: str, end_date: str,
    codes: list, total_available: int,
    selection_results: dict,
    summary: dict,
    trades: list,
    nav_series: list,
    params: dict,
    ai_response: str,
) -> str:
    """构建详细的 Markdown 回测报告"""
    import pandas as pd

    lines = [
        f"# AI 增强回测报告",
        f"",
        f"**生成时间**: {now_str}",
        f"**回测区间**: {start_date} ~ {end_date}",
        f"**选股池**: {len(codes)} 只（全量 {total_available} 只）",
        f"**回测参数**: 初始{params['initial_cash']:,.0f} | 持仓{params['hold_days']}天 | "
        f"止盈+{params['take_profit']:.0%} | 止损{params['stop_loss']:.0%} | "
        f"最大{params['max_positions']}仓 | 单仓{params['position_size']:.0%}",
        f"",
        f"---",
        f"",
    ]

    # ---- 选股结果 ----
    lines.append("## 一、选股结果")
    lines.append("")
    lines.append("| 策略 | 选出数量 |")
    lines.append("|------|------|")
    for name, signals in selection_results.items():
        lines.append(f"| {name} | {len(signals)} |")
    lines.append("")

    # ---- 传统指标 ----
    lines.append("## 二、绩效指标")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|------|------|")
    metric_labels = {
        'initial_cash': '初始资金', 'final_nav': '最终净值',
        'total_return': '总收益', 'annual_return': '年化收益',
        'max_drawdown': '最大回撤', 'sharpe_ratio': '夏普比率',
        'total_trades': '总交易', 'win_rate': '胜率',
        'avg_win': '均盈', 'avg_loss': '均亏',
        'max_win': '最大盈利', 'max_loss': '最大亏损',
        'profit_factor': '盈亏比',
    }
    for k, label in metric_labels.items():
        if k in summary:
            lines.append(f"| {label} | {summary[k]} |")
    # 分年度收益
    if 'by_year' in summary:
        lines.append(f"| **分年度收益** | |")
        for yr, ret in summary['by_year'].items():
            lines.append(f"| {yr}年 | {ret} |")
    lines.append("")

    # ---- 按策略分解 ----
    if 'by_strategy' in summary:
        lines.append("### 按策略分解")
        lines.append("")
        lines.append("| 策略 | 交易数 | 胜率 | 累计盈亏 |")
        lines.append("|------|------|------|------|")
        for sname, sdata in summary['by_strategy'].items():
            wr = f"{sdata['wins']/sdata['trades']:.1%}" if sdata['trades'] > 0 else 'N/A'
            lines.append(f"| {sname} | {sdata['trades']} | {wr} | {sdata['total_pnl']:.2%} |")
        lines.append("")

    # ---- 按离场原因 ----
    if 'by_exit' in summary:
        lines.append("### 按离场原因")
        lines.append("")
        lines.append("| 原因 | 笔数 | 均盈亏 |")
        lines.append("|------|------|------|")
        for reason, rdata in summary['by_exit'].items():
            lines.append(f"| {reason} | {rdata['count']} | {rdata['avg_pnl']:.2%} |")
        lines.append("")

    # ---- 净值曲线 ----
    lines.append("## 三、净值曲线")
    lines.append("")
    if nav_series:
        nav_df = pd.DataFrame(nav_series)
        nav_df['date'] = pd.to_datetime(nav_df['date'])
        nav_df = nav_df.set_index('date').sort_index()

        # 月度净值快照
        monthly = nav_df['nav'].resample('ME').last().dropna()
        lines.append("### 月度净值快照")
        lines.append("")
        lines.append("| 月份 | 净值 | 月涨跌 |")
        lines.append("|------|------|------|")
        prev = None
        for d, v in monthly.items():
            if prev:
                chg = f"{(v - prev) / prev:+.2%}"
            else:
                chg = "-"
            lines.append(f"| {d.strftime('%Y-%m')} | {v:,.0f} | {chg} |")
            prev = v
        lines.append("")

        # 关键回撤期
        peak = nav_df['nav'].cummax()
        dd = (nav_df['nav'] - peak) / peak
        # 找最大回撤区间
        dd_start = dd.idxmin()
        # 回撤开始日期：dd_start 之前的净值峰值
        before_peak = nav_df.loc[:dd_start, 'nav']
        if len(before_peak) > 0:
            dd_peak_date = before_peak.idxmax()
            dd_val = dd.min()
            lines.append(f"**最大回撤**: {dd_val:.2%} — 从 {dd_peak_date.strftime('%Y-%m-%d')} "
                         f"(净值 {nav_df.loc[dd_peak_date, 'nav']:,.0f}) "
                         f"到 {dd_start.strftime('%Y-%m-%d')} "
                         f"(净值 {nav_df.loc[dd_start, 'nav']:,.0f})")
            lines.append("")

        # 首末净值
        first_nav = nav_df['nav'].iloc[0]
        last_nav = nav_df['nav'].iloc[-1]
        lines.append(f"**净值走势**: {first_nav:,.0f} → {last_nav:,.0f} ({params['start_date']} ~ {params['end_date']})")
        lines.append("")

    # ---- 交易明细 ----
    lines.append("## 四、交易明细")
    lines.append("")
    if trades:
        # 按开仓日期排序
        sorted_trades = sorted(trades, key=lambda t: t.entry_date)
        lines.append("| # | 代码 | 名称 | 策略 | 开仓日 | 开仓价 | 平仓日 | 平仓价 | 持天 | 盈亏 | 离场原因 |")
        lines.append("|---|------|------|------|------|------|------|------|------|------|------|")
        for i, t in enumerate(sorted_trades, 1):
            hold_days_val = (t.exit_date - t.entry_date).days if t.exit_date else '-'
            strategy_short = t.strategy[:10] if t.strategy else '?'
            lines.append(
                f"| {i} | {t.code} | {t.name} | {strategy_short} | "
                f"{t.entry_date.strftime('%Y-%m-%d') if hasattr(t.entry_date, 'strftime') else str(t.entry_date)[:10]} | "
                f"{t.entry_price:.2f} | "
                f"{t.exit_date.strftime('%Y-%m-%d') if hasattr(t.exit_date, 'strftime') else str(t.exit_date)[:10] if t.exit_date else '-'} | "
                f"{t.exit_price:.2f} | "
                f"{hold_days_val} | "
                f"{t.pnl_pct:+.2%} | "
                f"{t.exit_reason} |"
            )
        lines.append("")
        # 交易统计
        wins = [t for t in trades if t.pnl_pct > 0]
        losses = [t for t in trades if t.pnl_pct <= 0]
        lines.append(f"**合计**: {len(trades)} 笔 | 盈 {len(wins)} 笔 | 亏 {len(losses)} 笔 | "
                     f"胜率 {len(wins)/len(trades):.1%} | 均盈 {sum(t.pnl_pct for t in wins)/len(wins):.2%} | "
                     f"均亏 {sum(t.pnl_pct for t in losses)/len(losses):.2%}" if wins and losses else "")
        lines.append("")

        # 最佳/最差交易
        best = max(trades, key=lambda t: t.pnl_pct)
        worst = min(trades, key=lambda t: t.pnl_pct)
        lines.append(f"**最佳**: {best.code} {best.name} {best.pnl_pct:+.2%} "
                     f"({best.entry_date.strftime('%Y-%m-%d') if hasattr(best.entry_date, 'strftime') else ''} → "
                     f"{best.exit_date.strftime('%Y-%m-%d') if hasattr(best.exit_date, 'strftime') else ''})")
        lines.append(f"**最差**: {worst.code} {worst.name} {worst.pnl_pct:+.2%} "
                     f"({worst.entry_date.strftime('%Y-%m-%d') if hasattr(worst.entry_date, 'strftime') else ''} → "
                     f"{worst.exit_date.strftime('%Y-%m-%d') if hasattr(worst.exit_date, 'strftime') else ''})")
        lines.append("")
    else:
        lines.append("*无已平仓交易*")
        lines.append("")

    # ---- AI 深度分析 ----
    lines.append("---")
    lines.append("")
    lines.append("## 五、AI 深度分析（Z哥战法框架）")
    lines.append("")
    lines.append(ai_response)
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"*报告由 AI 增强回测系统自动生成 | {now_str}*")

    return '\n'.join(lines)


def _save_backtest_summary_json(report_dir: Path, summary: dict, trades: list,
                                 nav_series: list, params: dict, selection: dict,
                                 ai_response: str):
    """保存回测 JSON 摘要，便于快速索引"""
    import pandas as pd
    try:
        # 月度净值
        monthly_nav = {}
        if nav_series:
            nav_df = pd.DataFrame(nav_series)
            nav_df['date'] = pd.to_datetime(nav_df['date'])
            nav_df = nav_df.set_index('date').sort_index()
            monthly = nav_df['nav'].resample('ME').last().dropna()
            for d, v in monthly.items():
                monthly_nav[d.strftime('%Y-%m')] = round(float(v), 2)

        summary_json = {
            'datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'params': params,
            'selection': {
                'total_available': selection['selection_stats']['total_available'],
                'unique_stocks': selection['selection_stats']['unique_stocks'],
                'by_strategy': {k: len(v) for k, v in selection['selection_results'].items()},
            },
            'metrics': {k: v for k, v in summary.items() if not isinstance(v, dict)},
            'by_year': summary.get('by_year', {}),
            'by_strategy': summary.get('by_strategy', {}),
            'by_exit': summary.get('by_exit', {}),
            'monthly_nav': monthly_nav,
            'nav_first': monthly_nav.get(list(monthly_nav.keys())[0], 0) if monthly_nav else 0,
            'nav_last': monthly_nav.get(list(monthly_nav.keys())[-1], 0) if monthly_nav else 0,
            'total_trades': len(trades),
            'top5_wins': sorted(
                [{'code': t.code, 'name': t.name, 'pnl': round(t.pnl_pct, 4),
                  'entry': str(t.entry_date)[:10], 'exit': str(t.exit_date)[:10]}
                 for t in trades if t.pnl_pct > 0],
                key=lambda x: x['pnl'], reverse=True
            )[:5],
            'top5_losses': sorted(
                [{'code': t.code, 'name': t.name, 'pnl': round(t.pnl_pct, 4),
                  'entry': str(t.entry_date)[:10], 'exit': str(t.exit_date)[:10]}
                 for t in trades if t.pnl_pct <= 0],
                key=lambda x: x['pnl']
            )[:5],
            'ai_summary': ai_response[:500] if ai_response else '',
        }
        sj_path = report_dir / 'backtest_summary.json'
        with open(sj_path, 'w', encoding='utf-8') as f:
            json.dump(summary_json, f, ensure_ascii=False, default=str)
    except Exception as e:
        print(f"  ⚠️ 回测JSON摘要保存失败: {e}")


# ============================================================
# 主流程
# ============================================================

def run_ai_backtest(
    start_date: str = "2025-01-01",
    end_date: str = "2026-05-10",
    max_stocks: int = None,
    initial_cash: float = BACKTEST_DEFAULTS["initial_cash"],
    hold_days: int = BACKTEST_DEFAULTS["hold_days"],
    take_profit: float = BACKTEST_DEFAULTS["take_profit"],
    stop_loss: float = BACKTEST_DEFAULTS["stop_loss"],
    max_positions: int = BACKTEST_DEFAULTS["max_positions"],
    position_size: float = BACKTEST_DEFAULTS["position_size"],
):
    """执行 AI 增强回测 —— 先选股，再回测，最后AI分析"""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    print("=" * 70)
    print("  AI 增强回测分析系统")
    print("  选股模块先行 → 回测引擎跟进 → DeepSeek AI 深度复盘")
    print("=" * 70)
    print(f"  时间: {now_str}")
    print(f"  区间: {start_date} ~ {end_date}")
    print(f"  模型: DeepSeek V4 Pro")
    print()

    # ================================================================
    # 第一步：获取选股结果（归档优先）
    # ================================================================
    print("=" * 60)
    print("  [第一步] 获取选股结果 — 归档优先")
    print("=" * 60)

    quant = QuantSystem("config/config.yaml")
    match_result, _ = get_or_create_selection(
        quant, category='all', max_stocks=max_stocks,
    )
    report_dir = create_report_dir("backtests", "B1")

    # 从统一归档中提取所有 signal codes（原始信号，不仅仅是B1匹配）
    results = match_result['results']
    stock_names = match_result.get('stock_names', {})
    all_selected = set()
    strategy_codes = {}
    total_signal_count = 0

    for sname, signals in results.items():
        codes = [s['code'] for s in signals]
        strategy_codes[sname] = codes
        all_selected.update(codes)
        total_signal_count += len(signals)

    selection_stats = {
        'total_available': len(stock_names),
        'strategies_loaded': len(results),
        'total_signals': total_signal_count,
        'unique_stocks': len(all_selected),
    }

    print(f"\n  选股汇总:")
    print(f"    全量股票池: {selection_stats['total_available']} 只")
    for sname, signals in results.items():
        print(f"    {sname}: 选出 {len(signals)} 只")
    print(f"    去重后合计: {len(all_selected)} 只")

    selection = {
        'selection_results': results,
        'selected_codes': all_selected,
        'strategy_codes': strategy_codes,
        'selection_stats': selection_stats,
        'stock_names': stock_names,
    }

    selected_codes = all_selected
    selection_results = results

    if not selected_codes:
        print("\n[ABORT] 选股模块未选出任何股票，无法继续回测")
        print("  提示：尝试放宽策略参数阈值，或扩大 max_stocks 范围")
        return None

    codes = sorted(selected_codes)

    # ================================================================
    # 第二步：初始化回测策略
    # ================================================================
    print(f"\n{'='*60}")
    print(f"  [第二步] 回测引擎 — 对 {len(codes)} 只选股结果进行回测")
    print(f"{'='*60}")

    strategies = [
        BowlReboundStrategy(),
        BrickChartStrategy(),
        SingleNeedleStrategy(),
        LowVolDividendStrategy(),
    ]

    strategy_details = {
        "碗口反弹策略": "B1主战法：趋势向上 + J值低位拐头 + 放量阳线 + 股价在知行双线之间（碗口）",
        "砖型图策略": "XG信号：砖型翻红买入 + 红持绿空纪律 + MACD一票否决（DIF<0直接否决）",
        "B2补票战法(单针下二十)": "B2超短线补救：机构线(红)>80 + 散户线(白)<20 + MACD DIF>0，次日不脱离成本清仓",
        "低波红利策略": "周线中线压舱石：周线J值<-10 + 周线MA多头排列 + 周线DIF>0 + 日线低波",
    }

    # ================================================================
    # 第三步：运行事件驱动回测
    # ================================================================
    csv_mgr = CSVManager('data')

    # 行业分类器（按需加载，控制单一行业集中度 ≤ 30%）
    try:
        from utils.industry_classifier import IndustryClassifier
        industry_clf = IndustryClassifier()
    except Exception:
        industry_clf = None

    engine = BacktestEngine(
        initial_cash=initial_cash,
        hold_days=hold_days,
        take_profit=take_profit,
        stop_loss=stop_loss,
        max_positions=max_positions,
        position_size=position_size,
        max_industry_pct=0.30,
        industry_classifier=industry_clf,
        use_atr_sizing=True,
        atr_volatility_cap=0.03,
    )
    engine.load_data(csv_mgr, codes, start_date, end_date, strategies)
    engine.precompute_indicators(strategies)
    engine.run(strategies)

    # ================================================================
    # 第四步：提取回测结果
    # ================================================================
    print(f"\n{'='*60}")
    print(f"  [第三步] 提取回测结果")
    print(f"{'='*60}")

    summary = engine.summary()
    trades = engine.closed_trades
    nav_series = engine.daily_nav

    BacktestReport(engine).print()

    # ================================================================
    # 第五步：AI 深度分析
    # ================================================================
    print(f"\n{'='*60}")
    print(f"  [第四步] AI 深度分析 (DeepSeek V4 Pro + Z哥战法19章)")
    print(f"{'='*60}")

    api_key = load_api_key()
    if not api_key:
        print("  [跳过] API Key 未配置")
        print("\n  === 以上为传统回测报告（无 AI 分析） ===")
        return {'summary': summary, 'trades': trades, 'selection': selection, 'ai_analysis': None}

    params = {
        'initial_cash': initial_cash,
        'hold_days': hold_days,
        'take_profit': take_profit,
        'stop_loss': stop_loss,
        'max_positions': max_positions,
        'position_size': position_size,
        'start_date': start_date,
        'end_date': end_date,
        'stock_count': len(codes),
    }

    # 构建选股摘要
    selection_summary = {
        'total_available': selection['selection_stats']['total_available'],
        'unique_stocks': selection['selection_stats']['unique_stocks'],
        'strategy_signals': {
            name: len(signals) for name, signals in selection_results.items()
        },
    }

    user_prompt = build_backtest_analysis_prompt(
        summary, trades, nav_series, params, strategy_details, selection_summary
    )

    prompt_file = Path(__file__).parent / "backtest_prompt_debug.txt"
    with open(prompt_file, 'w', encoding='utf-8') as f:
        f.write(user_prompt)

    system_prompt = get_backtest_system_prompt()
    print(f"  System Prompt: {len(system_prompt)} 字符")
    print(f"  User Prompt:   {len(user_prompt)} 字符")
    print(f"  调用 DeepSeek API...")

    t0 = time.time()
    ai_response = call_deepseek(
        api_key,
        system_prompt,
        user_prompt,
        max_tokens=4000,
        temperature=0.3,
        timeout=180,
    )
    elapsed = time.time() - t0
    print(f"  AI 分析完成 ({elapsed:.1f}s)")

    # ================================================================
    # 第六步：归档报告到 data/reports/
    # ================================================================
    print(f"\n{'='*60}")
    print(f"  [第五步] 归档报告")
    print(f"{'='*60}")

    # report_dir 已由 get_or_create_selection() 统一创建

    # ---- 构建详细 Markdown 报告 ----
    md = _build_backtest_markdown(
        now_str=now_str,
        start_date=start_date, end_date=end_date,
        codes=codes, total_available=selection['selection_stats']['total_available'],
        selection_results=selection_results,
        summary=summary,
        trades=trades,
        nav_series=nav_series,
        params=params,
        ai_response=ai_response,
    )

    md_path = report_dir / 'backtest_report.md'
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f"  [OK] 回测报告已存档: {md_path}")

    # ---- JSON 摘要 ----
    save_backtest_summary(report_dir, summary, trades, nav_series, params, selection, ai_response)

    print(f"  [OK] 报告文件夹: {report_dir}")

    # 控制台输出 AI 分析
    print("\n" + "=" * 70)
    print("  AI 深度分析报告 (DeepSeek V4 Pro × Z哥战法19章)")
    print("=" * 70)
    print(ai_response[:2000] + ("..." if len(ai_response) > 2000 else ""))
    print("\n" + "=" * 70)
    print("  报告结束 (完整内容见归档文件)")
    print("=" * 70)

    return {
        'summary': summary,
        'trades': trades,
        'selection': selection,
        'ai_analysis': ai_response,
        'report_dir': str(report_dir),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='AI 增强回测分析 — 选股先行 + 回测跟进')
    parser.add_argument('--start', default='2025-01-01', help='回测起始日期')
    parser.add_argument('--end', default='2026-05-10', help='回测结束日期')
    parser.add_argument('--max-stocks', type=int, default=None,
                        help='选股模块处理股票上限（默认全量）')
    parser.add_argument('--hold-days', type=int, default=BACKTEST_DEFAULTS["hold_days"],
                        help='持仓天数')
    parser.add_argument('--take-profit', type=float, default=BACKTEST_DEFAULTS["take_profit"],
                        help='止盈线')
    parser.add_argument('--stop-loss', type=float, default=BACKTEST_DEFAULTS["stop_loss"],
                        help='止损线（默认与回测引擎 engine_factory 一致）')
    parser.add_argument('--max-positions', type=int, default=BACKTEST_DEFAULTS["max_positions"],
                        help='最大持仓数')
    parser.add_argument('--position-size', type=float, default=BACKTEST_DEFAULTS["position_size"],
                        help='单笔仓位')

    args = parser.parse_args()
    os.chdir(project_root)
    run_ai_backtest(
        start_date=args.start,
        end_date=args.end,
        max_stocks=args.max_stocks,
        hold_days=args.hold_days,
        take_profit=args.take_profit,
        stop_loss=args.stop_loss,
        max_positions=args.max_positions,
        position_size=args.position_size,
    )


if __name__ == '__main__':
    main()
