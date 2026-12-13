#!/usr/bin/env python3
"""
AI 选股分析 - 独立 CLI 入口

在传统 B1 完美图形匹配的基础上，调用 DeepSeek V4 Pro
对入选股票进行 AI "第二意见"分析，并将结果推送至钉钉。

不修改任何现有源码，通过 import 复用已有能力。

使用方式:
    python ai_selector/run_ai_analysis.py --max-stocks 50
    python ai_selector/run_ai_analysis.py --max-stocks 50 --top-n 5
    python ai_selector/run_ai_analysis.py --category bowl_center
    python ai_selector/run_ai_analysis.py --no-dingtalk  # 仅控制台输出
"""
import sys
import os
import argparse
import json
import yaml
from pathlib import Path
from datetime import datetime

# 确保项目根目录在 path 中
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.logger import get_logger
logger = get_logger(__name__)

from ai_selector.selection_archive import (
    get_or_create_selection, load_selection_archive, create_report_dir,
    save_selection_archive, DataQualityError,
)


# ============================================================
# 工具函数
# ============================================================

def _extract_api_key_from_file(filepath: Path) -> str:
    """从文件中提取 API Key，跳过注释和空行"""
    if not filepath.exists():
        return ''
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                continue
            # 找到第一个非注释非空行就是 key
            return stripped
    return ''


def check_api_key() -> bool:
    """检查 API key 文件是否存在并包含有效 key"""
    key_file = Path(__file__).parent / "api_key.txt"
    if _extract_api_key_from_file(key_file):
        return True

    example_file = Path(__file__).parent / "api_key.txt.example"
    logger.info("=" * 60)
    logger.info("DeepSeek API Key not configured")
    logger.info("=" * 60)
    logger.info(f"\nCopy {example_file} to api_key.txt and add your key:")
    logger.info(f"\n  cp {example_file} {key_file}")
    logger.info(f"  Edit {key_file} with your real API Key")
    logger.info(f"\nGet API Key: https://platform.deepseek.com/api_keys")
    logger.info()
    return False


def load_ai_config():
    """加载 AI 配置文件"""
    config_path = Path(__file__).parent / "ai_config.yaml"
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    return {}


def load_main_config(config_file: str) -> dict:
    """加载主配置文件"""
    config_path = Path(config_file)
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    return {}


# ============================================================
# 钉钉消息格式化
# ============================================================

def format_ai_dingtalk_summary(analyzed_stocks: list, summary: str = None) -> str:
    """将 AI 分析结果格式化为钉钉 Markdown 汇总消息"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        "## AI 选股分析报告",
        "",
        f"**时间**: {now}",
        f"**分析模型**: DeepSeek V4 Pro",
        f"**分析数量**: {len(analyzed_stocks)} 只",
        "",
        "━" * 30,
        "",
    ]

    # 按 AI 置信度排序
    sorted_stocks = sorted(analyzed_stocks, key=lambda x: x.get('ai_confidence', 0), reverse=True)

    for i, s in enumerate(sorted_stocks, 1):
        code = s.get('stock_code', '')
        name = s.get('stock_name', '')
        b1_score = s.get('similarity_score', 0)
        ai_conf = s.get('ai_confidence', 0)
        ai_risk = s.get('ai_risk', '未知')
        ai_obs = s.get('ai_observations', '')
        matched_case = s.get('matched_case', '')
        category = s.get('category', '')
        close = s.get('close', '-')
        j_val = s.get('j_value', '-')

        cat_names = {
            'bowl_center': '[回落碗中]',
            'near_duokong': '[靠近多空线]',
            'near_short_trend': '[靠近短期趋势线]',
        }
        cat_name = cat_names.get(category, category)

        risk_icon = {'低': '[低风险]', '中': '[中风险]', '高': '[高风险]'}.get(ai_risk, '')

        if ai_conf >= 70:
            recommend = "**重点关注**"
        elif ai_conf >= 60:
            recommend = "持续跟踪"
        else:
            recommend = "暂时观望"

        lines.append(f"### {i}. {code} {name} {risk_icon}")
        lines.append(f"**{recommend}** | {cat_name}")
        lines.append(f"- B1相似度: {b1_score}% | AI置信度: **{ai_conf}%** | 风险: {ai_risk}")
        lines.append(f"- 价格: {close} | J值: {j_val} | 匹配案例: {matched_case}")

        if ai_obs:
            obs_short = ai_obs[:120].replace('\n', ' ')
            lines.append(f"- AI观察: {obs_short}...")

        lines.append("")

    if summary:
        lines.append("---")
        lines.append("## AI 整体评估")
        lines.append(summary)
        lines.append("")

    lines.append("---")
    lines.append("**评分体系**: B1(传统规则匹配) + AI(大模型第二意见)")
    lines.append("**免责声明**: AI 分析仅供参考，不构成投资建议")

    return "\n".join(lines)


def format_ai_stock_detail(stock: dict) -> str:
    """为单只股票格式化详细的 AI 分析"""
    code = stock.get('stock_code', '')
    name = stock.get('stock_name', '')
    ai_conf = stock.get('ai_confidence', 0)
    ai_risk = stock.get('ai_risk', '未知')
    ai_obs = stock.get('ai_observations', '')
    ai_comp = stock.get('ai_comparison', '')
    ai_watch = stock.get('ai_watch_points', '')
    b1_score = stock.get('similarity_score', 0)
    matched_case = stock.get('matched_case', '')
    category = stock.get('category', '')

    cat_names = {
        'bowl_center': '[回落碗中]',
        'near_duokong': '[靠近多空线]',
        'near_short_trend': '[靠近短期趋势线]',
    }
    cat_name = cat_names.get(category, category)
    risk_icon = {'低': '[低风险]', '中': '[中风险]', '高': '[高风险]'}.get(ai_risk, '')

    lines = [
        f"## AI 详细分析: {code} {name}",
        "",
        f"**{cat_name}** | B1: {b1_score}% | AI: {ai_conf}% | 风险: {risk_icon} {ai_risk}",
        f"**匹配案例**: {matched_case}",
        "",
        "### 关键观察",
        ai_obs,
        "",
    ]

    if ai_comp:
        lines.append("### 与案例异同")
        lines.append(ai_comp)
        lines.append("")

    if ai_watch:
        lines.append("### 重点关注信号")
        lines.append(ai_watch)
        lines.append("")

    lines.append("---")
    lines.append("AI 分析仅供参考，不构成投资建议")

    return "\n".join(lines)


# ============================================================
# 主流程
# ============================================================

def _save_ai_report(report_dir: Path, analyzed: list, summary: str, match_result: dict,
                    news_ctx=None):
    """保存 AI 分析报告（Markdown + JSON summary）"""
    try:
        # Markdown 详细报告
        md_lines = [
            f"# AI 选股分析报告",
            f"",
            f"**时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**模型**: DeepSeek V4 Pro",
            f"**选股数量**: {match_result.get('total_selected', 0)} 只",
            f"**B1匹配**: {len(match_result.get('matched', []))} 只",
            f"**AI分析**: {len(analyzed)} 只",
            f"",
        ]

        # === 行业新闻总览（权重排序 TOP 30） ===
        if news_ctx and news_ctx.news:
            md_lines.append("---")
            md_lines.append("")
            md_lines.append("## 今日行业新闻/政策总览")
            md_lines.append("")
            top_news = sorted(news_ctx.news, key=lambda x: -x.get('weight', 0))[:30]
            # 按来源分组
            sources_order = ['国务院政策', '央视财经', '央视新闻', '财联社', '新浪财经']
            for src in sources_order:
                src_news = [n for n in top_news if n.get('source') == src]
                if not src_news:
                    continue
                weight = src_news[0].get('weight', 1)
                star = '⭐' if weight >= 15 else ('🔶' if weight >= 10 else ('🔸' if weight >= 5 else '·'))
                md_lines.append(f"### {star} {src} ({len(src_news)}条)")
                md_lines.append("")
                for n in src_news[:12]:
                    md_lines.append(f"- {n.get('title', '')[:100]}")
                md_lines.append("")
            md_lines.append("---")
            md_lines.append("")

        md_lines.append("---")
        md_lines.append("")

        sorted_stocks = sorted(analyzed, key=lambda x: x.get('ai_confidence', 0), reverse=True)
        for i, s in enumerate(sorted_stocks, 1):
            code = s.get('stock_code', '')
            name = s.get('stock_name', '')
            b1 = s.get('similarity_score', 0)
            ai_c = s.get('ai_confidence', 0)
            ai_r = s.get('ai_risk', '?')
            ai_o = s.get('ai_observations', '')
            matched_case = s.get('matched_case', '')
            category = s.get('category', '')
            n_bonus = s.get('news_bonus', 0)
            n_count = s.get('news_count', 0)

            md_lines.append(f"## {i}. {code} {name}")
            md_lines.append(f"")
            md_lines.append(f"- **B1相似度**: {b1}% | **AI置信度**: {ai_c}% | **风险**: {ai_r}")
            md_lines.append(f"- **分类**: {category} | **匹配案例**: {matched_case}")
            if n_count > 0:
                news_tag = '⭐CCTV+' if n_bonus >= 50 else ('📰' if n_bonus >= 25 else '📄')
                md_lines.append(f"- **新闻支撑**: {news_tag} {n_count}条相关 | 新闻加分: {n_bonus}")
            md_lines.append(f"")

            # 个股关联新闻
            if news_ctx:
                stock_news = news_ctx.get_stock_news_context(code)
                if stock_news:
                    md_lines.append(f"### 📋 关联新闻")
                    md_lines.append(f"")
                    for sn in stock_news[:5]:
                        w = sn.get('weight', 1)
                        tag = '⭐' if w >= 10 else ('🔸' if w >= 5 else '·')
                        md_lines.append(f"- {tag} [{sn.get('source', '')}] {sn.get('title', '')[:100]}")
                    md_lines.append(f"")

            if ai_o:
                md_lines.append(f"### AI 观察")
                md_lines.append(f"")
                md_lines.append(ai_o)
                md_lines.append(f"")

        if summary:
            md_lines.append("---")
            md_lines.append("")
            md_lines.append("## AI 整体评估")
            md_lines.append("")
            md_lines.append(summary)
            md_lines.append("")

        md_lines.append("---")
        md_lines.append("*报告由 AI 增强选股系统自动生成，仅供参考*")

        md_file = report_dir / 'ai_analysis.md'
        with open(md_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(md_lines))
        logger.info(f"  ✓ AI报告已存档: {md_file}")

        # JSON summary（快速索引）
        summary_json = {
            'datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_selected': match_result.get('total_selected', 0),
            'b1_matched': len(match_result.get('matched', [])),
            'ai_analyzed': len(analyzed),
            'top3': [
                {
                    'code': s.get('stock_code'),
                    'name': s.get('stock_name'),
                    'b1_score': s.get('similarity_score'),
                    'ai_confidence': s.get('ai_confidence'),
                    'ai_risk': s.get('ai_risk'),
                }
                for s in sorted(analyzed, key=lambda x: x.get('ai_confidence', 0), reverse=True)[:3]
            ],
            'ai_summary': summary[:500] if summary else '',
        }
        summary_file = report_dir / 'summary.json'
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_json, f, ensure_ascii=False, default=str)

    except Exception as e:
        logger.info(f"  ⚠️ AI报告存档失败: {e}")
        raise RuntimeError(f'AI报告存档失败: {report_dir}') from e


def _split_ai_results(analyzed: list) -> tuple[list, list]:
    """将真实 AI 结论与调用失败分开，失败项不得进入候选排序。"""
    succeeded = [item for item in analyzed if not item.get('error')]
    failed = [item for item in analyzed if item.get('error')]
    return succeeded, failed


def _build_analysis_result(match_result: dict, ranked: list, summary: str,
                           today_news: list, report_dir: Path,
                           ai_failed: list | None = None) -> dict:
    """返回给编排层的结果，包含可追溯的数据报告目录。"""
    return {
        'match_result': match_result,
        'ai_analyzed': ranked,
        'ai_summary': summary,
        'today_news': today_news,
        # daily_pipeline 使用该路径把选股结果关联到数据快照。
        'report_dir': str(report_dir),
        'ai_failed': ai_failed or [],
    }


def _build_no_candidate_result(match_result: dict, summary: str, today_news: list,
                               report_dir: Path) -> dict:
    """为正常的空候选结果保留与成功分析相同的编排契约。"""
    return _build_analysis_result(match_result, [], summary, today_news, report_dir)


def run_ai_analysis(
    category: str = 'all',
    max_stocks: int = None,
    top_n: int = None,
    min_similarity: float = None,
    lookback_days: int = None,
    no_dingtalk: bool = False,
    skip_selection: bool = False,
    config_file: str = "config/config.yaml",
):
    """
    执行 AI 增强选股分析

    完整流程: 数据更新 → 选股 → B1匹配 → AI分析 → 推送
    若 skip_selection=True，跳过全量选股，直接用上次缓存结果。
    """
    from main import QuantSystem
    from ai_selector.ai_analyzer import AIAnalyzer
    from strategy.pattern_feature_extractor import PatternFeatureExtractor
    from utils.kline_chart import generate_kline_chart
    from utils.dingtalk_notifier import DingTalkNotifier

    # 加载配置
    ai_config = load_ai_config()
    if top_n is None:
        top_n = ai_config.get('analysis', {}).get('top_n', 10)

    logger.info("=" * 60)
    logger.info("AI 增强选股分析")
    logger.info("=" * 60)
    logger.info(f"   模型: DeepSeek V4 Pro (官方 API)")
    logger.info(f"   AI 分析数量: Top {top_n}")
    if max_stocks:
        logger.info(f"   快速测试模式: 前 {max_stocks} 只股票")
    logger.info("")

    # ---- 0. 初始化 AI 分析器 ----
    logger.info("[0/5] 初始化 AI 分析器...")
    analyzer = AIAnalyzer()
    if not analyzer.is_available:
        logger.info("AI 分析器不可用，请先配置 API Key")
        return None
    logger.info(f"  AI 分析器就绪 (模型: {analyzer.model})")

    # ---- 0.5. 启动新闻抓取（并行，不阻塞选股） ----
    from concurrent.futures import ThreadPoolExecutor
    from ai_selector.news_context import NewsContext
    news_ctx = NewsContext()
    with ThreadPoolExecutor(max_workers=2) as executor:
        news_future = executor.submit(news_ctx.fetch_news)
        # 与选股并行
        logger.info("\n[1/5] 获取选股结果（归档优先，新闻并行抓取中）...")
        quant = QuantSystem(config_file)
        match_result, _ = get_or_create_selection(
            quant, category=category, max_stocks=max_stocks,
            min_similarity=min_similarity, lookback_days=lookback_days,
            force_refresh=not skip_selection,
        )
        report_dir = create_report_dir("ai_analysis", "B1")
        # 等待新闻抓取完成
        today_news = news_future.result()
        logger.info(f"  新闻: {len(today_news)} 条 | 选股: {match_result.get('total_selected', 0)} 只")

    matched = match_result.get('matched', [])
    total_selected = match_result.get('total_selected', 0)
    results_by_strategy = match_result.get('results', {})  # {strategy_name: [signals]}
    stock_names = match_result.get('stock_names', {})
    stock_data_dict = match_result.get('stock_data_dict', {})

    # 从存档加载时 stock_data_dict 为空，需按需重建指标
    if not stock_data_dict and matched:
        logger.info("  从存档加载，重建技术指标...")
        from utils.shared_indicators import calculate_shared_indicators
        codes_to_rebuild = [s.get('stock_code', '') for s in matched[:top_n]]
        for code in codes_to_rebuild:
            df = quant.csv_manager.read_stock(code)
            if df is not None and not df.empty:
                try:
                    stock_data_dict[code] = calculate_shared_indicators(df)
                except Exception:
                    continue
        logger.info(f"  已重建 {len(stock_data_dict)} 只股票的技术指标")

    if not matched:
        logger.info("\n传统 B1 匹配未选出任何股票，跳过 AI 分析")
        summary = "传统 B1 匹配未选出股票，未调用 AI 分析。"
        _save_ai_report(report_dir, [], summary, match_result, news_ctx)
        return _build_no_candidate_result(match_result, summary, today_news, report_dir)

    logger.info(f"  传统选股: {total_selected} 只 -> B1匹配: {len(matched)} 只")

    top_stocks = matched[:top_n]
    logger.info(f"  取 Top {len(top_stocks)} 进行 AI 分析")

    # ---- 1.5. AI 语义匹配新闻到个股 ----
    logger.info(f"\n[1.5/5] AI 语义匹配新闻到个股...")
    top_matched = matched[:top_n]

    # 先抓行业新闻（覆盖多只同行业股票，替代逐只个股新闻）
    try:
        from utils.industry_classifier import IndustryClassifier
        ic = IndustryClassifier("data")
        codes = [s.get('stock_code', '') for s in top_matched]
        industry_map = ic.get_industry_batch(codes)
        industries = [i for i in dict.fromkeys(industry_map.values()) if i]
        news_ctx.fetch_industry_news(industries)
    except Exception as e:
        logger.info(f"  行业新闻抓取失败: {e}")

    news_ctx.match_news_to_stocks(top_matched, use_ai=True)
    matched_count = sum(1 for s in top_matched if news_ctx.get_stock_news_context(s.get('stock_code', '')))
    logger.info(f"  新闻覆盖: {matched_count}/{len(top_matched)} 只")

    # ---- 2. AI 逐只分析 ----
    logger.info(f"\n[2/5] AI 逐只分析 (DeepSeek V4 Pro)...")
    extractor = PatternFeatureExtractor()

    ai_input = []
    for stock in top_stocks:
        code = stock.get('stock_code', '')
        name = stock.get('stock_name', '')

        # 复用 select_with_b1_match 已计算好指标的 DataFrame
        df_with_indicators = stock_data_dict.get(code)
        if df_with_indicators is None or df_with_indicators.empty:
            logger.info(f"  {code} 无数据，跳过")
            continue

        # 提取 AI 所需特征
        feat = extractor.extract(df_with_indicators, lookback_days=lookback_days or 25)

        # 获取策略选股理由
        b1_reasons = []
        for strategy_name, signals in results_by_strategy.items():
            for sig in signals:
                if sig['code'] == code:
                    for s in sig.get('signals', []):
                        b1_reasons = s.get('reasons', [])
                    break

        ai_input.append({
            **stock,
            'features': feat,
            'b1_reasons': b1_reasons,
            'news_context': news_ctx.get_stock_news_context(code),
        })

    if not ai_input:
        logger.info("\n没有可用于 AI 分析的股票")
        summary = "没有可用于 AI 分析且指标完整的股票。"
        _save_ai_report(report_dir, [], summary, match_result, news_ctx)
        return _build_no_candidate_result(match_result, summary, today_news, report_dir)

    analyzed = analyzer.analyze_batch(ai_input, verbose=True)
    analyzed, ai_failed = _split_ai_results(analyzed)
    if ai_failed:
        logger.warning("AI 分析失败 %d/%d 只；失败项不参与排序或推送",
                       len(ai_failed), len(ai_input))
    if not analyzed:
        summary = "AI 分析全部失败，未生成候选排序。"
        _save_ai_report(report_dir, [], summary, match_result, news_ctx)
        from ai_selector.system_log import log_event
        log_event(
            'ai_analysis', summary, status='error',
            detail={'analyzed_count': 0, 'failed_count': len(ai_failed),
                    'total_selected': total_selected},
            module='run_ai_analysis'
        )
        return _build_analysis_result(
            match_result, [], summary, today_news, report_dir, ai_failed
        )

    # ---- 3. AI 汇总评估 ----
    logger.info(f"\n[3/5] AI 整体评估...")
    summary = analyzer.batch_summary(analyzed)
    if summary:
        logger.info(f"  汇总: {summary[:200]}...")
    else:
        logger.info("  汇总评估跳过")

    # ---- 4. 综合排名（AI置信度 + 新闻支撑 + B1相似度） ----
    logger.info(f"\n[4/5] 综合排名（AI置信度 + 新闻+政策 + B1匹配）")
    ranked = news_ctx.rank_by_news(analyzed)

    logger.info("\n" + "=" * 60)
    logger.info("AI 选股排名 (综合: AI60% + 新闻政策25% + B115%)")
    logger.info("=" * 60)

    for i, s in enumerate(ranked, 1):
        code = s.get('stock_code', '')
        name = s.get('stock_name', '')
        b1 = s.get('similarity_score', 0)
        ai_c = s.get('ai_confidence', 0)
        ai_r = s.get('ai_risk', '?')
        comp = s.get('composite_score', 0)
        n_bonus = s.get('news_bonus', 0)
        n_count = s.get('news_count', 0)
        ai_o = s.get('ai_observations', '')[:100].replace('\n', ' ')

        news_tag = f' 📰{n_count}条' if n_count > 0 else ''
        cctv_tag = ' ⭐CCTV' if n_bonus >= 50 else ''

        logger.info(f"{i:2d}. {code} {name}{news_tag}{cctv_tag}")
        logger.info(f"    综合:{comp:5.1f} | AI:{ai_c:3d}% | B1:{b1:5.1f}% | 新闻加分:{n_bonus}")
        logger.info(f"    风险:{ai_r}")
        if ai_o:
            logger.info(f"    {ai_o}...")

    # ---- 4.5 存档 AI 分析报告 ----
    _save_ai_report(report_dir, ranked, summary, match_result, news_ctx)
    logger.info(f"  📁 报告文件夹: {report_dir}")

    # ---- 5. 推送钉钉 ----
    if not no_dingtalk:
        main_config = load_main_config(config_file)
        from utils.wechat_notifier import build_notifier
        notifier = build_notifier(main_config)
        logger.info(f"推送结果（通道: {type(notifier).__name__}）...")

        if notifier._webhook_ready():
            # 5a. 发送 AI 汇总报告
            summary_msg = format_ai_dingtalk_summary(ranked, summary)
            notifier.send_markdown("AI 选股分析报告", summary_msg)
            logger.info("  汇总报告已发送")

            # 5b. 给 Top 3 发送详细分析 + K线图
            send_charts = ai_config.get('notification', {}).get('send_charts', True)
            if send_charts:
                detail_top_n = min(3, len(ranked))
                strategy_params = {}
                if quant.registry.strategies:
                    first_strategy = list(quant.registry.strategies.values())[0]
                    strategy_params = first_strategy.params

                for i, s in enumerate(ranked[:detail_top_n], 1):
                    code = s.get('stock_code', '')
                    name = s.get('stock_name', '')
                    cat = s.get('category', '')
                    logger.info(f"  [{i}/{detail_top_n}] 发送 {code} {name} 详细分析...")

                    # 发送 AI 详细分析文字
                    detail_msg = format_ai_stock_detail(s)
                    notifier.send_markdown(f"{code} {name} - AI详细分析", detail_msg)

                    # 生成并发送 K 线图
                    df_indicators = stock_data_dict.get(code)
                    if df_indicators is not None and not df_indicators.empty:
                        try:
                            # 获取关键日期
                            key_dates = []
                            for strategy_name, signals in results_by_strategy.items():
                                for sig in signals:
                                    if sig['code'] == code:
                                        for sd in sig.get('signals', []):
                                            kd = sd.get('key_candle_date')
                                            if kd:
                                                key_dates.append(kd)

                            chart_path = generate_kline_chart(
                                stock_code=code,
                                stock_name=name,
                                df=df_indicators,
                                category=cat,
                                params=strategy_params,
                                key_candle_dates=key_dates,
                                output_dir=None,  # 使用 kline_chart 模块默认跨平台路径
                                show_text=False,
                                show_legend=True,
                            )
                            if chart_path:
                                notifier.send_image(chart_path, f"{code} K线图")
                                logger.info(f"    K线图已发送")
                        except Exception as e:
                            logger.info(f"    K线图失败: {e}")

            logger.info("\n钉钉推送完成")
        else:
            logger.info("  钉钉未配置，跳过推送")

    # ---- 6. 控制台详细输出 ----
    console_output = ai_config.get('notification', {}).get('console_output', True)
    if console_output:
        logger.info("\n" + "=" * 60)
        logger.info("AI 详细分析 (Top 3)")
        logger.info("=" * 60)
        for i, s in enumerate(ranked[:3], 1):
            logger.info(f"\n{'─' * 40}")
            logger.info(format_ai_stock_detail(s))

    from ai_selector.system_log import log_event
    news_count = sum(1 for s in ranked if s.get('news_count', 0) > 0)
    cctv_count = sum(1 for s in ranked if s.get('news_bonus', 0) >= 50)
    analysis_status = 'warn' if ai_failed else 'ok'
    log_event('ai_analysis', f'AI分析完成 {len(ranked)}只 (新闻覆盖:{news_count}只 CCTV:{cctv_count}只)', status=analysis_status,
              detail={'analyzed_count': len(ranked), 'total_selected': total_selected,
                      'b1_matched': len(matched), 'news_covered': news_count,
                      'cctv_matched': cctv_count, 'failed_count': len(ai_failed)},
              module='run_ai_analysis')

    return _build_analysis_result(
        match_result, ranked, summary, today_news, report_dir, ai_failed
    )


def main():
    parser = argparse.ArgumentParser(
        description='AI 增强选股分析 - DeepSeek V4 Pro 第二意见',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python ai_selector/run_ai_analysis.py                          # 全量分析
  python ai_selector/run_ai_analysis.py --max-stocks 50          # 快速测试
  python ai_selector/run_ai_analysis.py --top-n 5                 # 只分析 Top 5
  python ai_selector/run_ai_analysis.py --category bowl_center    # 只看碗中股
  python ai_selector/run_ai_analysis.py --no-dingtalk             # 仅控制台
  python ai_selector/run_ai_analysis.py --lookback-days 30        # 30天回看
        """,
    )

    parser.add_argument('--max-stocks', type=int, default=None,
                        help='限制处理股票数量（快速测试用）')
    parser.add_argument('--top-n', type=int, default=None,
                        help='AI 分析 Top N 只股票（默认从配置读取）')
    parser.add_argument('--category', type=str, default='all',
                        choices=['all', 'bowl_center', 'near_duokong', 'near_short_trend'],
                        help='筛选股票分类')
    parser.add_argument('--min-similarity', type=float, default=None,
                        help='B1 最小相似度阈值')
    parser.add_argument('--lookback-days', type=int, default=None,
                        help='回看天数')
    parser.add_argument('--no-dingtalk', action='store_true',
                        help='不推送钉钉，仅控制台输出')
    parser.add_argument('--skip-selection', action='store_true',
                        help='跳过全量选股，使用上次缓存的结果直接进入AI分析')
    parser.add_argument('--config', default='config/config.yaml',
                        help='主配置文件路径')

    args = parser.parse_args()

    # 检查 API Key
    if not check_api_key():
        sys.exit(1)

    # 切换到项目根目录
    os.chdir(project_root)

    # 执行
    try:
        run_ai_analysis(
            category=args.category,
            max_stocks=args.max_stocks,
            top_n=args.top_n,
            min_similarity=args.min_similarity,
            lookback_days=args.lookback_days,
            no_dingtalk=args.no_dingtalk,
            skip_selection=args.skip_selection,
            config_file=args.config,
        )
    except DataQualityError as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == '__main__':
    main()
