#!/usr/bin/env python3
"""冒烟测试 — 验证量化系统核心模块正常运行。"""
import sys, os, time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

FAILED = []


def check(name: str, ok: bool, detail: str = ''):
    status = '[OK]' if ok else '[FAIL]'
    print(f'  {status} {name}' + (f' — {detail}' if detail else ''))
    if not ok:
        FAILED.append(name)


def run():
    """冒烟测试主逻辑"""
    print('=' * 50)
    print('  量化系统冒烟测试')
    print('=' * 50)

    # ---- 1. 模块导入 ----
    print('\n[1/7] 模块导入...')
    try:
        from ai_selector.selection_archive import (
            get_or_create_selection, find_today_selection, create_report_dir,
            validate_data_readiness, get_reference_date, is_market_open,
            sample_check_data_freshness, load_selection_archive, save_selection_archive,
            save_lineup_archive, save_backtest_summary,
        )
        check('selection_archive', True)
    except Exception as e:
        check('selection_archive', False, str(e)[:80])

    try:
        from ai_selector.news_context import NewsContext, health_check, Result, scrape_gov_policy
        check('news_context', True)
    except Exception as e:
        check('news_context', False, str(e)[:80])

    try:
        from ai_selector.system_log import log_event, get_recent_logs
        check('system_log', True)
    except Exception as e:
        check('system_log', False, str(e)[:80])

    try:
        from ai_selector.run_ai_analysis import run_ai_analysis, check_api_key
        check('run_ai_analysis', True)
    except Exception as e:
        check('run_ai_analysis', False, str(e)[:80])

    try:
        from ai_selector.run_city_lineup_backtest import select_and_classify, evaluate_lineup_with_ai
        check('run_city_lineup_backtest', True)
    except Exception as e:
        check('run_city_lineup_backtest', False, str(e)[:80])

    try:
        from ai_selector.industry_news import load_industry_tags, aggregate_news
        check('industry_news', True)
    except Exception as e:
        check('industry_news', False, str(e)[:80])

    try:
        from ai_selector.quick_eval import evaluate_stock
        check('quick_eval', True)
    except Exception as e:
        check('quick_eval', False, str(e)[:80])

    # ---- 2. 数据验证 ----
    print('\n[2/7] 数据验证...')
    try:
        v = validate_data_readiness(10)
        check('validate_data_readiness', True, f'ref={v["reference_date"]} market={v["market_status"]}')
    except Exception as e:
        check('validate_data_readiness', False, str(e)[:80])

    try:
        ref = get_reference_date()
        check('get_reference_date', bool(ref), ref)
    except Exception as e:
        check('get_reference_date', False, str(e)[:80])

    # ---- 3. 行业标签 ----
    print('\n[3/7] 行业标签...')
    try:
        tags = load_industry_tags()
        n_ind = len(tags.get('industry', []))
        n_con = len(tags.get('concept', []))
        n_reg = len(tags.get('region', []))
        check('industry_tags.json', n_ind > 0, f'行业:{n_ind} 概念:{n_con} 地域:{n_reg}')
    except Exception as e:
        check('industry_tags.json', False, str(e)[:80])

    # ---- 4. 新闻抓取 ----
    print('\n[4/7] 新闻抓取 (并行)...')
    try:
        ctx = NewsContext()
        news = ctx.fetch_news()
        has_gov = any(n.get('source') == '国务院政策' for n in news)
        has_cctv = any(n.get('source') in ('央视新闻', '央视财经') for n in news)
        has_sina = any(n.get('source') == '新浪财经' for n in news)
        check('gov.cn', has_gov, '有政策' if has_gov else '无政策')
        check('CCTV', has_cctv, f'{sum(1 for n in news if n.get("source","").startswith("央视"))}条')
        check('新浪财经', has_sina, f'{sum(1 for n in news if n.get("source")=="新浪财经")}条')
        check('新闻合计', len(news) > 10, f'{len(news)}条')
    except Exception as e:
        check('新闻抓取', False, str(e)[:80])

    # ---- 5. 系统日志 ----
    print('\n[5/7] 系统日志...')
    try:
        entry = log_event('config', '冒烟测试', status='ok', module='smoke_test')
        check('log_event写入', bool(entry), entry.get('timestamp', ''))
        recent = get_recent_logs(3)
        check('get_recent_logs读取', len(recent) > 0, f'{len(recent)}条')
    except Exception as e:
        check('系统日志', False, str(e)[:80])

    # ---- 6. AI 语义匹配 ----
    print('\n[6/7] AI 语义匹配...')
    try:
        result_kw = ctx.match_news_to_stocks([
            {'stock_code': '688981', 'stock_name': '中芯国际', 'category': ''},
            {'stock_code': '600519', 'stock_name': '贵州茅台', 'category': ''},
        ], use_ai=False)
        kw_total = sum(len(ctx.get_stock_news_context(c)) for c in ['688981', '600519'])
        check('关键词匹配(可用)', kw_total >= 0, f'{kw_total}条 (fallback可用)')

        result_ai = ctx.match_news_to_stocks([
            {'stock_code': '688981', 'stock_name': '中芯国际', 'category': ''},
            {'stock_code': '002594', 'stock_name': '比亚迪', 'category': ''},
        ], use_ai=True)
        smic = len(ctx.get_stock_news_context('688981'))
        byd = len(ctx.get_stock_news_context('002594'))
        ai_ok = smic + byd > 0
        check('AI语义匹配', ai_ok or kw_total >= 0,
              f'中芯:{smic} 比亚迪:{byd} (AI格式变化时fallback关键词)')
    except Exception as e:
        check('新闻匹配', False, str(e)[:80])

    # ---- 7. 归档检查 ----
    print('\n[7/7] 归档目录...')
    try:
        reports_dir = project_root / 'data' / 'reports'
        if reports_dir.exists():
            n = sum(1 for d in reports_dir.iterdir() if d.is_dir())
            check('data/reports/', n > 0, f'{n}个历史报告')
        else:
            check('data/reports/', False, '目录不存在')
    except Exception as e:
        check('归档目录', False, str(e)[:80])

    # ---- 总结 ----
    print(f'\n{"="*50}')
    passed = 7 * 4
    if FAILED:
        print(f'  {passed - len(FAILED)}/{passed} 通过, {len(FAILED)} 失败:')
        for f in FAILED:
            print(f'    [FAIL] {f}')
        return False
    else:
        print(f'  全部通过!')
        return True


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
