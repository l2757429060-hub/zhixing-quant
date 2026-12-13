#!/usr/bin/env python3
"""
行业消息聚合模块 — 实时联网获取新闻/政策/财报/公告，按行业→个股层级组织。

数据源:
  - 新浪财经 / 东方财富: 实时新闻抓取
  - 腾讯行情: 股票价格/PE/市值 (零鉴权)
  - data/industry_tags.json: 行业/概念分类体系
  - DeepSeek API: AI 结构化总结

用法:
    python ai_selector/industry_news.py                    # 全行业
    python ai_selector/industry_news.py --top-n 5           # Top 5 领涨行业
    python ai_selector/industry_news.py --industry 半导体    # 单行业
    python ai_selector/industry_news.py --max-stocks 3       # 每行业最多3只成分股
"""
import sys, os, json, time, re
from pathlib import Path
from datetime import datetime
from collections import defaultdict

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from ai_selector.system_log import log_event
from ai_selector.news_context import (
    scrape_cctv_news, scrape_sina_news,
)
from utils.logger import get_logger

logger = get_logger(__name__)


def aggregate_news() -> list[dict]:
    """聚合所有新闻源（通过 NewsContext 统一获取）。"""
    from ai_selector.news_context import NewsContext
    ctx = NewsContext()
    return ctx.fetch_news()


# ============================================================
# 行业分类
# ============================================================

def load_industry_tags() -> dict:
    """加载行业/概念分类数据。"""
    tag_file = project_root / 'data' / 'industry_tags.json'
    if not tag_file.exists():
        return {}
    with open(tag_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def classify_news_by_industry(news_list: list, tags: dict) -> dict:
    """将新闻按行业/概念分类。先用关键词快速匹配，剩余的交由 AI 分类。"""
    # 基础关键词匹配
    all_tags = []
    for tag_type in ['concept', 'industry', 'region']:
        for t in tags.get(tag_type, []):
            name = t['name']
            if 2 <= len(name) <= 5:
                all_tags.append(name)
    all_tags = list(dict.fromkeys(all_tags))

    extra_kw = ['AI', '芯片', '算力', '机器人', '新能源', '光伏', '锂电', '医药',
                '军工', '央企', '重组', '并购', 'ST', 'ETF', '央行', '降息',
                '外资', '北向', '分红', '回购', '涨停', '跌停', 'IPO']
    all_tags = extra_kw + all_tags

    classified = defaultdict(list)
    unmatched = []
    for item in news_list:
        text = item.get('title', '') + ' ' + item.get('brief', '')
        matched = False
        for tag_name in all_tags:
            if tag_name in text:
                classified[tag_name].append(item)
                matched = True
                break
        if not matched:
            unmatched.append(item)

    # 尝试 AI 分类未匹配的（传入可用标签列表）
    if unmatched and load_api_key():
        # 取高频标签：概念标签中2-4字的，按长度排序（短的优先）
        concept_tags = []
        for tag_type in ['concept', 'industry']:
            for t in tags.get(tag_type, []):
                name = t['name']
                if 2 <= len(name) <= 4:
                    concept_tags.append(name)
        concept_tags = list(dict.fromkeys(concept_tags))
        ai_result = _ai_classify_news(unmatched, available_tags=concept_tags)
        for tag_name, items in ai_result.items():
            classified[tag_name].extend(items)

    # 仍未分类的归入综合
    for item in unmatched:
        already_classified = any(item in v for v in classified.values())
        if not already_classified:
            classified['综合/市场'].append(item)

    return dict(classified)


def _ai_classify_news(news_items: list, available_tags: list = None) -> dict:
    """调用 DeepSeek 将新闻按行业/概念分类。"""
    import requests
    api_key = load_api_key()
    if not api_key:
        return {}

    headlines = '\n'.join([f"{i+1}. {n['title'][:80]}" for i, n in enumerate(news_items[:30])])

    # 构建可用标签列表
    tag_list = ''
    if available_tags:
        sample_tags = available_tags[:80]  # 取前80个最常用标签
        tag_list = '\n可用类别：' + '、'.join(sample_tags)

    prompt = (
        f"将以下A股财经新闻按行业/概念分类，每篇只归入一个类别。\n"
        f"优先使用给定的类别名称。\n"
        f"{tag_list}\n\n"
        f"{headlines}\n\n"
        f"请用JSON格式返回：{{\"行业名\": [序号列表], ...}}。只返回JSON，不要其他文字。"
    )
    try:
        resp = requests.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "deepseek-flash",
                "messages": [
                    {"role": "system", "content": "你是财经新闻分类专家。返回纯JSON。"},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 500,
                "temperature": 0.1,
            },
            timeout=20,
        )
        if resp.status_code == 200:
            data = resp.json()
            if 'choices' in data:
                text = data['choices'][0]['message']['content'].strip()
                # 提取JSON
                start = text.find('{')
                end = text.rfind('}') + 1
                if start >= 0 and end > start:
                    mapping = json.loads(text[start:end])
                    result = defaultdict(list)
                    for tag, indices in mapping.items():
                        for idx in indices:
                            if isinstance(idx, int) and 1 <= idx <= len(news_items):
                                result[tag].append(news_items[idx-1])
                            elif isinstance(idx, str) and idx.isdigit():
                                i = int(idx)
                                if 1 <= i <= len(news_items):
                                    result[tag].append(news_items[i-1])
                    return dict(result)
    except Exception:
        pass
    return {}


# ============================================================
# 股票关联
# ============================================================

def get_industry_stocks_from_archive(industry_stock_map: dict, industry_name: str,
                                     max_stocks: int = 5) -> list:
    """从预构建映射获取行业成分股。"""
    return industry_stock_map.get(industry_name, [])[:max_stocks]


def build_stock_industry_map(max_stocks_per_industry: int = 5) -> dict:
    """构建行业→成分股映射（腾讯行情 + AI 行业分类）。"""
    from data_sources.market import MarketDataSource
    import requests

    market = MarketDataSource(cache_dir="data/signal_cache")

    data_root = project_root / 'data'
    all_codes = []
    for prefix in ['00', '30', '60', '68', '88', 'no']:
        prefix_dir = data_root / prefix
        if prefix_dir.exists():
            for f in prefix_dir.glob('*.csv'):
                all_codes.append(f.stem)

    if not all_codes:
        return {}

    # 批量获取行情（取前200只按市值排）
    industry_map = defaultdict(list)
    sample_codes = all_codes[:200]
    quotes_all = {}
    batch_size = 50
    for i in range(0, len(sample_codes), batch_size):
        batch = sample_codes[i:i+batch_size]
        try:
            quotes_all.update(market.get_tencent_quotes(batch))
        except Exception:
            continue
        time.sleep(0.3)

    if not quotes_all:
        return {}

    # 按市值排序取前100只
    ranked = sorted(quotes_all.items(), key=lambda x: x[1].get('mcap_yi', 0) or 0, reverse=True)
    top_codes = [code for code, q in ranked[:100]]

    # 加载行业标签（用于 AI 分类参考）
    tags = load_industry_tags()
    all_tag_names = []
    for tag_type in ['concept', 'industry']:
        for t in tags.get(tag_type, []):
            name = t['name']
            if 2 <= len(name) <= 6:
                all_tag_names.append(name)
    all_tag_names = list(dict.fromkeys(all_tag_names))[:80]

    # AI 批量分类
    api_key = load_api_key()
    if api_key:
        stocks_text = '\n'.join([
            f"{code}: {quotes_all[code].get('name', code)}"
            for code in top_codes[:60]
        ])
        try:
            resp = requests.post(
                "https://api.deepseek.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "deepseek-flash",
                    "messages": [
                        {"role": "system", "content": f"将股票按行业/概念分类。可用类别：{'、'.join(all_tag_names[:50])}。返回JSON: {{\"类别\": [\"代码\"], ...}}"},
                        {"role": "user", "content": f"分类以下股票：\n{stocks_text}\n\n返回纯JSON。"},
                    ],
                    "max_tokens": 800, "temperature": 0.1,
                },
                timeout=30,
            )
            if resp.status_code == 200:
                text = resp.json()['choices'][0]['message']['content'].strip()
                start, end = text.find('{'), text.rfind('}') + 1
                if start >= 0:
                    mapping = json.loads(text[start:end])
                    for tag, codes in mapping.items():
                        for code in (codes if isinstance(codes, list) else []):
                            q = quotes_all.get(str(code), {})
                            if q:
                                industry_map[tag].append({
                                    'code': code, 'name': q.get('name', code),
                                    'price': q.get('price', 0),
                                    'change_pct': q.get('change_pct', 0),
                                    'mcap_yi': q.get('mcap_yi', 0),
                                })
        except Exception:
            pass

    # AI 失败时用关键词兜底
    if not industry_map:
        for code, q in quotes_all.items():
            name = q.get('name', '')
            for tag_name in all_tag_names:
                if tag_name in name:
                    industry_map[tag_name].append({
                        'code': code, 'name': name, 'price': q.get('price', 0),
                        'change_pct': q.get('change_pct', 0), 'mcap_yi': q.get('mcap_yi', 0),
                    })
                    break

    for ind in industry_map:
        industry_map[ind].sort(key=lambda x: x.get('mcap_yi', 0) or 0, reverse=True)
        industry_map[ind] = industry_map[ind][:max_stocks_per_industry]

    return dict(industry_map)


# ============================================================
# AI 总结
# ============================================================

def load_api_key() -> str:
    key_file = Path(__file__).parent / "api_key.txt"
    if key_file.exists():
        with open(key_file, 'r', encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith('#'):
                    return s
    return os.environ.get('DEEPSEEK_API_KEY', '')


def ai_summarize_industry(industry_name: str, news_items: list, stocks: list) -> str:
    """DeepSeek 总结行业新闻+成分股动态。"""
    import requests
    api_key = load_api_key()
    if not api_key:
        return ""

    # 截取关键信息
    news_text = '\n'.join([f"- {n.get('title','')[:80]} ({n.get('source','')})" for n in news_items[:10]])
    stocks_text = '\n'.join([f"- {s['code']} {s['name']} 价格:{s.get('price',0)} 涨幅:{s.get('change_pct',0)}% 市值:{s.get('mcap_yi',0)}亿" for s in stocks[:5]])

    system_prompt = (
        "你是一位A股行业研究员。根据提供的实时新闻和成分股数据，"
        "对该行业进行简洁分析。用中文，直接、犀利，150字以内。"
    )
    user_prompt = (
        f"### {industry_name} 行业\n\n"
        f"**今日新闻**:\n{news_text}\n\n"
        f"**成分股**:\n{stocks_text}\n\n"
        f"请用一段话总结该行业今日动态，包括：政策/新闻要点、板块走势、关注标的。"
    )

    try:
        resp = requests.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "deepseek-flash",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": 400,
                "temperature": 0.3,
            },
            timeout=30,
        )
        if resp.status_code == 200:
            data = resp.json()
            if 'choices' in data:
                return data['choices'][0]['message']['content']
    except Exception:
        pass
    return ""


# ============================================================
# 主流程
# ============================================================

def run_industry_news(top_n: int = None, industry_filter: str = None,
                      max_stocks: int = 5, skip_ai: bool = False):
    """行业消息聚合主流程。

    1. 抓取全网实时新闻（新浪/东财/CLS）
    2. 按行业/概念分类
    3. 关联成分股
    4. AI 总结
    5. 保存 Markdown 报告
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    print("=" * 60)
    print("  行业消息聚合 — 实时联网新闻+行情")
    print("  数据源: 新浪财经 + 东方财富 + 财联社 + 腾讯行情")
    print("=" * 60)
    print(f"  时间: {now_str}")

    # 1. 抓取实时新闻
    print(f"\n[1/4] 抓取实时新闻...")
    all_news = aggregate_news()
    print(f"  共获取 {len(all_news)} 条新闻")

    if not all_news:
        print("  [FAIL] 未获取到任何新闻")
        return None

    # 2. 按行业分类
    print(f"\n[2/4] 按行业/概念分类...")
    tags = load_industry_tags()
    classified = classify_news_by_industry(all_news, tags)
    print(f"  共 {len(classified)} 个行业/概念")

    # 按新闻数量排序
    sorted_industries = sorted(classified.keys(), key=lambda k: len(classified[k]), reverse=True)
    if industry_filter:
        sorted_industries = [i for i in sorted_industries if industry_filter in i]
    if top_n:
        sorted_industries = sorted_industries[:top_n]

    # 3. 构建行业→成分股映射
    print(f"\n[3/4] 构建行业→成分股映射（腾讯行情）...")
    industry_stock_map = build_stock_industry_map(max_stocks_per_industry=max_stocks)
    print(f"  共 {len(industry_stock_map)} 个行业，{sum(len(v) for v in industry_stock_map.values())} 只成分股")

    # 4. 创建报告
    from ai_selector.selection_archive import create_report_dir
    report_dir = create_report_dir("industry")

    md_lines = [
        f"# 行业/概念消息汇总",
        f"",
        f"**生成时间**: {now_str}",
        f"**新闻总数**: {len(all_news)} 条 | **行业/概念**: {len(sorted_industries)} 个",
        f"**数据源**: 央视(CCTV) > 财联社 > 新浪财经 > 东方财富 | 腾讯行情 | DeepSeek AI",
        f"",
        f"> **权重**: 央视财经/新闻 = 最高优先级（政策信号） | 财联社 = 高 | 新浪/东财 = 常规",
        f"",
        "---",
        "",
    ]

    results = []
    for idx, ind_name in enumerate(sorted_industries, 1):
        ind_news = classified[ind_name]
        ind_stocks = industry_stock_map.get(ind_name, [])

        if not ind_news:
            continue

        print(f"\n  [{idx}/{len(sorted_industries)}] {ind_name} ({len(ind_news)}条新闻, {len(ind_stocks)}只成分股)")

        # AI 总结
        ai_summary = ""
        if not skip_ai and ind_news:
            ai_summary = ai_summarize_industry(ind_name, ind_news, ind_stocks)
            time.sleep(0.3)

        results.append({
            'industry': ind_name,
            'news_count': len(ind_news),
            'stocks': ind_stocks,
            'news': ind_news[:10],
            'ai_summary': ai_summary,
        })

        # Markdown
        md_lines.append(f"## {idx}. {ind_name}")
        md_lines.append("")

        if ai_summary:
            md_lines.append(f"> **AI 总结**: {ai_summary}")
            md_lines.append("")

        md_lines.append(f"### 新闻 ({len(ind_news)}条)")
        # 权重高的在前
        sorted_news = sorted(ind_news, key=lambda x: x.get('weight', 1), reverse=True)
        for n in sorted_news[:8]:
            weight_star = '⭐' if n.get('weight', 1) >= 10 else ('🔸' if n.get('weight', 1) >= 5 else '')
            md_lines.append(f"- {weight_star} [{n.get('source','')}] {n.get('title','')[:80]}")
        md_lines.append("")

        if ind_stocks:
            md_lines.append(f"### 成分股")
            md_lines.append(f"| 代码 | 名称 | 现价 | 涨跌幅 | 市值(亿) |")
            md_lines.append(f"|------|------|------|--------|----------|")
            for s in ind_stocks:
                change_str = f"{s.get('change_pct',0):+.2f}%"
                md_lines.append(f"| {s['code']} | {s['name']} | {s.get('price',0):.2f} | {change_str} | {s.get('mcap_yi',0):.0f} |")
            md_lines.append("")

    # 5. 保存
    md_path = report_dir / 'industry_news.md'
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines))

    json_path = report_dir / 'industry_news.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'date': datetime.now().strftime('%Y-%m-%d'),
            'datetime': now_str,
            'total_news': len(all_news),
            'industries': results,
        }, f, ensure_ascii=False, default=str)

    print(f"\n{'='*60}")
    print(f"  报告已保存:")
    print(f"    {md_path}")
    print(f"    {json_path}")

    log_event('data_update', f'行业消息聚合完成 {len(results)}个行业', status='ok',
              detail={'news': len(all_news), 'industries': len(results)},
              module='industry_news')

    return results, report_dir


# ============================================================
# CLI
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='行业消息聚合 — 实时联网新闻+行情')
    parser.add_argument('--top-n', type=int, default=10, help='只处理 Top N 个行业（默认10）')
    parser.add_argument('--industry', type=str, default=None, help='行业关键词过滤')
    parser.add_argument('--max-stocks', type=int, default=5, help='每行业最多成分股数')
    parser.add_argument('--skip-ai', action='store_true', help='跳过 AI 总结')
    args = parser.parse_args()
    os.chdir(project_root)
    run_industry_news(
        top_n=args.top_n, industry_filter=args.industry,
        max_stocks=args.max_stocks, skip_ai=args.skip_ai,
    )


if __name__ == '__main__':
    main()
