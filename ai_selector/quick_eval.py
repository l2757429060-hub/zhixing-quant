#!/usr/bin/env python3
"""
快速个股AI评估 — 结合实时新闻 + Z哥战法体系。

用法:
    python ai_selector/quick_eval.py 600519
    python ai_selector/quick_eval.py 688981 --top-news 5
"""

import sys, os, json, time
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.logger import get_logger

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


def get_stock_name(quant, code: str) -> str:
    """从本地数据获取股票名称。"""
    df = quant.csv_manager.read_stock(code)
    if df is not None and not df.empty:
        # 尝试从CSV文件名推断
        pass
    # Fallback: 腾讯行情
    try:
        from data_sources.market import MarketDataSource
        m = MarketDataSource(cache_dir="data/signal_cache")
        q = m.get_tencent_quotes([code])
        if code in q:
            return q[code].get('name', code)
    except Exception:
        pass
    return code


def evaluate_stock(code: str, top_news: int = 8, verbose: bool = True):
    """单只股票快速评估：新闻+战法+AI综合意见。

    Args:
        code: 6位股票代码
        top_news: 匹配最多N条新闻
        verbose: 是否打印详细信息到控制台
    """
    from main import QuantSystem
    from ai_selector.news_context import NewsContext
    from ai_selector.ai_prompt_builder import get_full_system_prompt
    from strategy.pattern_feature_extractor import PatternFeatureExtractor
    from utils.shared_indicators import calculate_shared_indicators
    import requests

    api_key = load_api_key()
    if not api_key:
        print("[FAIL] API Key 未配置")
        return None

    # 1. 获取股票数据
    quant = QuantSystem("config/config.yaml")
    name = get_stock_name(quant, code)
    df = quant.csv_manager.read_stock(code)
    if df is None or df.empty:
        print(f"[FAIL] {code} 无本地数据")
        return None

    df_ind = calculate_shared_indicators(df)
    extractor = PatternFeatureExtractor()
    features = extractor.extract(df_ind, lookback_days=25)
    latest = df_ind.iloc[0]

    # 行情
    try:
        from data_sources.market import MarketDataSource
        m = MarketDataSource(cache_dir="data/signal_cache")
        quotes = m.get_tencent_quotes([code])
        quote = quotes.get(code, {})
    except Exception:
        quote = {}

    if verbose:
        print(f"\n{'='*60}")
        print(f"  {code} {name} — AI 快速评估")
        print(f"{'='*60}")
        print(f"  现价: {quote.get('price', latest.get('close','?'))} | "
              f"PE:{quote.get('pe_ttm','?')} | 市值:{quote.get('mcap_yi','?')}亿")
        print(f"  KDJ: K={latest.get('K',0):.1f} D={latest.get('D',0):.1f} J={latest.get('J',0):.1f}")
        print(f"  MACD: DIF={latest.get('dif',0):.2f} DEA={latest.get('dea',0):.2f}")
        print(f"  砖型图: {latest.get('brick_color','?')} | 双线: "
              f"短期{latest.get('short_term_trend',0):.2f}/多空{latest.get('bull_bear_line',0):.2f}")

    # 2. 获取新闻（仅抓一次，若今天已抓则复用）
    if verbose:
        print(f"\n[1/3] 获取今日实时新闻...")
    news_ctx = NewsContext()
    news_ctx.fetch_news()

    if verbose:
        print(f"  共 {len(news_ctx.news)} 条新闻（央视+新浪）")

    # 3. AI 语义匹配新闻
    if verbose:
        print(f"\n[2/3] AI 语义匹配新闻到 {name}...")
    result = news_ctx.match_news_to_stocks(
        [{'stock_code': code, 'stock_name': name, 'category': ''}],
        use_ai=True,
    )
    matched = news_ctx.get_stock_news_context(code)
    if verbose:
        print(f"  匹配到 {len(matched)} 条相关新闻")
        for n in matched[:top_news]:
            weight_label = '⭐' if n.get('weight',1) >= 10 else '🔸'
            print(f"  {weight_label} [{n.get('source','')}] {n.get('title','')[:80]}")

    # 4. 构建 AI prompt + 调用
    if verbose:
        print(f"\n[3/3] AI 综合评估 (DeepSeek V4 Pro × Z哥战法)...")

    # 技术面
    tech_lines = [
        f"## 股票: {code} {name}",
        f"**现价**: {quote.get('price', latest.get('close','?'))} | "
        f"涨跌: {quote.get('change_pct',0):+.2f}% | PE(TTM):{quote.get('pe_ttm','?')} | "
        f"市值:{quote.get('mcap_yi','?')}亿",
        "",
        "### 技术指标",
        f"KDJ: K={latest.get('K',0):.2f} D={latest.get('D',0):.2f} J={latest.get('J',0):.2f}",
        f"MACD: DIF={latest.get('dif',0):.3f} DEA={latest.get('dea',0):.3f} "
        f"MACD柱={latest.get('macd',0):.3f}",
        f"金叉: {'是' if latest.get('golden_cross') else '否'} | "
        f"死叉: {'是' if latest.get('death_cross') else '否'}",
        f"DIF>0: {'是' if latest.get('dif',0)>0 else '否（一票否决风险）'}",
        "",
        "### 知行双线",
        f"短期趋势线: {latest.get('short_term_trend',0):.2f}",
        f"多空线: {latest.get('bull_bear_line',0):.2f}",
        f"股价 vs 双线: close={latest.get('close',0):.2f}",
        f"碗口状态: {'在碗中' if latest.get('short_term_trend',0) > latest.get('close',0) > latest.get('bull_bear_line',0) else '不在碗中'}",
        "",
        "### 砖型图",
        f"颜色: {latest.get('brick_color','?')} | XG信号: {'触发' if latest.get('brick_xg') else '未触发'}",
        "",
        "### 量能",
        f"量比: {latest.get('vol_ratio',0):.2f} | 换手率: {quote.get('turnover_pct','?')}%",
        "",
    ]

    # 趋势特征
    trend = features.get('trend_structure', {})
    if trend:
        tech_lines += [
            "### 趋势结构",
            f"- 短期趋势线斜率: {trend.get('short_slope','?')}%",
            f"- 多空线斜率: {trend.get('bullbear_slope','?')}%",
            f"- 双线发散度: {trend.get('trend_spread_pct','?')}%",
            f"- 股价偏离短期: {trend.get('price_vs_short_pct','?')}%",
            f"- 股价偏离多空: {trend.get('price_vs_bullbear_pct','?')}%",
            "",
        ]

    # 新闻
    if matched:
        tech_lines.append("### 今日相关新闻/政策（实时）")
        for n in matched[:top_news]:
            w = '⭐' if n.get('weight',1) >= 10 else '🔸'
            tech_lines.append(f"- {w} [{n.get('source','')}] {n.get('title','')[:100]}")
        tech_lines.append("")

    tech_lines += [
        "---",
        "请基于以上数据，以Z哥战法19章为最高准则，给出综合评估：",
        "",
        "**1. 战法合规度** (0-100): 当前走势是否符合战法买入条件？",
        "**2. 风险等级** (低/中/高): ",
        "**3. MACD一票否决**: DIF是否>0？是否触发否决？",
        "**4. 新闻/政策支撑**: 是否有政策或行业利好支撑？",
        "**5. 操作建议**: 买入/观望/卖出，具体理由",
        "**6. 关键价位**: 支撑位和压力位",
        "",
        "直接、犀利、Z哥风格。若不符合战法，明确指出哪里不符合。中文输出。",
    ]

    user_prompt = '\n'.join(tech_lines)
    system_prompt = get_full_system_prompt()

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
            "max_tokens": 800,
            "temperature": 0.3,
        },
        timeout=60,
    )
    elapsed = time.time() - t0

    if resp.status_code != 200:
        print(f"  [FAIL] API返回 {resp.status_code}")
        return None

    ai_text = resp.json()['choices'][0]['message']['content']

    print(f"\n{'─'*60}")
    print(ai_text)
    print(f"{'─'*60}")
    print(f"  耗时: {elapsed:.1f}s | 新闻: {len(matched)}条")

    return {
        'code': code, 'name': name, 'ai_evaluation': ai_text,
        'news_count': len(matched), 'indicators': {
            'K': latest.get('K', 0), 'D': latest.get('D', 0), 'J': latest.get('J', 0),
            'dif': latest.get('dif', 0), 'dea': latest.get('dea', 0),
            'brick_color': latest.get('brick_color', ''),
        }
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='快速个股AI评估 — 新闻+战法')
    parser.add_argument('code', help='6位股票代码')
    parser.add_argument('--top-news', type=int, default=8, help='最多展示N条相关新闻')
    args = parser.parse_args()
    os.chdir(project_root)
    evaluate_stock(args.code, top_news=args.top_news)


if __name__ == '__main__':
    main()
