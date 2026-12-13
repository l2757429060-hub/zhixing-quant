#!/usr/bin/env python3
"""
曼城阵容配置 — 选股 + 角色分类 + AI评估 + 归档

统一使用 selection_archive 的选股结果，按 4-2-3-1 阵容分类，
AI 对阵容配置进行评审，结果归档到 data/reports/.../lineup.json。
后续可指定某天的 lineup.json 运行独立回测。

用法:
    python ai_selector/run_city_lineup_backtest.py                     # 全量
    python ai_selector/run_city_lineup_backtest.py --max-stocks 200    # 快速
    python ai_selector/run_city_lineup_backtest.py --no-ai             # 跳过AI评估
"""
import sys, os, json, time
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from main import QuantSystem
from ai_selector.city_lineup_backtest import classify_role
from ai_selector.selection_archive import (
    get_or_create_selection, save_lineup_archive, create_report_dir,
)
from ai_selector.system_log import log_event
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


def call_deepseek(api_key, system_prompt, user_prompt,
                  model="deepseek-flash", max_tokens=4000,
                  temperature=0.3, timeout=180):
    import requests
    resp = requests.post(
        "https://api.deepseek.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"},
        json={"model": model, "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ], "temperature": temperature, "max_tokens": max_tokens},
        timeout=timeout,
    )
    if resp.status_code == 200:
        data = resp.json()
        if 'choices' in data and len(data['choices']) > 0:
            return data['choices'][0]['message']['content']
    return f"[API Error {resp.status_code}] {resp.text[:500]}"


# ============================================================
# Phase 1: 选股 + 角色分类
# ============================================================

def _has_accumulation_structure(quant, code) -> bool:
    """指令1第一刀: 检测建仓波结构"""
    df = quant.csv_manager.read_stock(code)
    if df.empty or len(df) < 120:
        return False

    for sname, strategy in quant.registry.strategies.items():
        if 'BowlRebound' in sname:
            try:
                df_ind = strategy.calculate_indicators(df)
                break
            except Exception:
                continue
    else:
        return False

    if df_ind is None or df_ind.empty:
        return False

    df_view = df_ind.head(120).reset_index(drop=True)
    if len(df_view) < 60:
        return False

    closes = df_view['close'].values
    peak_120 = max(closes[:120]) if len(closes) >= 120 else max(closes)
    trough = min(closes)
    drawdown = (peak_120 - trough) / peak_120
    if drawdown < 0.15:
        return False

    trough_idx = list(closes).index(trough)
    if trough_idx < 20:
        return False

    if 'volume' in df_view.columns:
        recent_vol = df_view['volume'].head(10).mean()
        prior_vol = df_view['volume'].iloc[10:20].mean() if len(df_view) >= 20 else recent_vol * 1.5
        if prior_vol > 0 and recent_vol / prior_vol > 0.7:
            return False

    return True


def select_and_classify(max_stocks=2000):
    """全策略选股 + 铁律过滤 + 角色分类 + 归档。

    Returns:
        (squad_dict, report_dir)
    """
    print("=" * 70)
    print("  曼城阵容配置 — 选股 + 角色分类")
    print("  [铁律] 知行短期趋势线 > 多空线 -> 否则不入选")
    print("=" * 70)

    quant = QuantSystem("config/config.yaml")

    # 统一归档入口
    match_result, _ = get_or_create_selection(
        quant, category='all', max_stocks=max_stocks, force_refresh=False,
    )
    report_dir = create_report_dir("lineups", "city")
    results = match_result['results']
    stock_names = match_result.get('stock_names', {})

    # 汇总去重 + 附加策略来源
    all_stocks = {}
    for sname, signals in results.items():
        for sig in signals:
            code = sig['code']
            name = sig.get('name', stock_names.get(code, code))
            if code not in all_stocks:
                all_stocks[code] = {
                    'stock_code': code,
                    'stock_name': name,
                    'strategies': [],
                    'reasons': [],
                    'categories': set(),
                }
            all_stocks[code]['strategies'].append(sname)
            for s in sig.get('signals', []):
                all_stocks[code]['reasons'].extend(s.get('reasons', []))
                all_stocks[code]['categories'].add(s.get('category', 'unknown'))

    print(f"  四策略去重合计: {len(all_stocks)} 只")

    # 铁律过滤
    print(f"\n  应用铁律过滤（短期趋势线 > 多空线）...")
    passed = {}
    rejected_trend = 0
    for code, info in all_stocks.items():
        df = quant.csv_manager.read_stock(code)
        if df.empty or len(df) < 60:
            continue
        df_ind = None
        for sname, strategy in quant.registry.strategies.items():
            try:
                df_ind = strategy.calculate_indicators(df)
                break
            except Exception:
                continue
        if df_ind is None or df_ind.empty:
            continue
        latest = df_ind.iloc[0]
        short_trend = latest.get('short_term_trend', 0)
        bull_bear = latest.get('bull_bear_line', 0)
        if short_trend > 0 and bull_bear > 0 and short_trend > bull_bear:
            passed[code] = info
        else:
            rejected_trend += 1

    print(f"  通过: {len(passed)} 只 | 趋势不达标(否决): {rejected_trend} 只")

    # 建仓波检测
    print(f"\n  应用前锋建仓波检测（指令1第一刀）...")
    rejected_no_acc = 0
    for code in list(passed.keys()):
        info = passed[code]
        if 'BowlReboundStrategy' in info['strategies']:
            if not _has_accumulation_structure(quant, code):
                del passed[code]
                rejected_no_acc += 1
    print(f"  建仓波否决: {rejected_no_acc} 只 | 剩余: {len(passed)} 只")

    # 后卫关键词识别
    DEFENDER_KW = ['白酒', '茅台', '五粮', '泸州', '汾酒', '洋河', '古井', '水井',
                   '煤炭', '神华', '陕煤', '中煤', '兖矿', '华阳', '潞安',
                   '证券', '保险', '平安', '太保', '人保', '人寿']
    for code in list(passed.keys()):
        info = passed[code]
        if any(k in info['stock_name'] for k in DEFENDER_KW):
            info['force_role'] = 'defender'

    # 角色分类
    squad = {'forward': [], 'midfielder': [], 'defender': [], 'goalkeeper': []}
    role_names = {'forward': '前锋(主线)', 'midfielder': '中场(主题)',
                  'defender': '后卫(防守)', 'goalkeeper': '门将(压舱)'}

    for code, info in passed.items():
        name = info['stock_name']
        strategies = info['strategies']

        if info.get('force_role') == 'defender':
            role = 'defender'
        elif 'LowVolDividendStrategy' in strategies:
            role = 'defender'
        elif 'SingleNeedleStrategy' in strategies:
            role = 'midfielder'
        elif 'BowlReboundStrategy' in strategies or 'BrickChartStrategy' in strategies:
            role = classify_role(code, name, 'BowlReboundStrategy')
        else:
            role = 'midfielder'

        squad[role].append({
            'stock_code': code,
            'stock_name': name,
            'role': role,
            'strategies': strategies,
            'reasons': info['reasons'][:3],
        })

    # 门将
    if squad['defender'] and not squad['goalkeeper']:
        for s in squad['defender']:
            if 'LowVolDividendStrategy' in s['strategies']:
                squad['goalkeeper'].append(s)
                squad['defender'].remove(s)
                break

    total = sum(len(v) for v in squad.values())
    print(f"\n  曼城阵容合计: {total} 只")
    for role in ['forward', 'midfielder', 'defender', 'goalkeeper']:
        members = squad[role]
        if members:
            print(f"    {role_names[role]}: {len(members)} 只")
            for m in members[:5]:
                print(f"      {m['stock_code']} {m['stock_name']} | {' '.join(m['strategies'])}")
            if len(members) > 5:
                print(f"      ... 还有 {len(members)-5} 只")

    lineup = {'squad': squad, 'total_passed': len(passed), 'total_all': len(all_stocks)}
    save_lineup_archive(report_dir, lineup)

    log_event('city_lineup', f'曼城阵容配置完成 {total}只', status='ok',
              detail={'forward': len(squad['forward']), 'midfielder': len(squad['midfielder']),
                      'defender': len(squad['defender']), 'goalkeeper': len(squad['goalkeeper'])},
              module='run_city_lineup_backtest')

    return lineup, report_dir


# ============================================================
# Phase 2: AI 阵容评估（无回测，纯 AI 评审）
# ============================================================

def build_lineup_eval_prompt(lineup: dict) -> str:
    """构建 AI 阵容评估 prompt。"""
    squad = lineup['squad']
    lines = [
        "# 曼城阵容 (4-2-3-1) 配置 — 请求 AI 评审",
        "",
        f"## 选股概况",
        f"- 四策略选出(去重): {lineup.get('total_all', '?')} 只",
        f"- 铁律通过: {lineup.get('total_passed', '?')} 只",
        "",
    ]

    role_labels = {
        'forward': '前锋(主线攻击)',
        'midfielder': '中场(主题轮动)',
        'defender': '后卫(防守压舱)',
        'goalkeeper': '门将(终极压舱)',
    }

    for role in ['forward', 'midfielder', 'defender', 'goalkeeper']:
        members = squad.get(role, [])
        if members:
            lines.append(f"## {role_labels[role]} ({len(members)}只)")
            for m in members:
                lines.append(f"- {m['stock_code']} {m['stock_name']} | "
                             f"策略: {', '.join(m.get('strategies', []))} | "
                             f"理由: {', '.join(m.get('reasons', [])[:2])}")
            lines.append("")

    lines += [
        "---",
        "## AI 评估要求",
        "",
        "请以Z哥战法体系为最高准则，评估此阵容配置:",
        "",
        "1. **角色分配合理性**: 前锋/中场/后卫/门将的分类是否合理？有无错配？",
        "2. **各角色质量**: 各组内股票的基本面和技术面质量如何？",
        "3. **阵容平衡性**: 攻防配比是否合理？是否过度集中某一板块？",
        "4. **风险提示**: 有哪些潜在风险？哪些股票可能需要替换？",
        "5. **综合评分** (0-100): 从角色分配(25%) + 个股质量(40%) + 阵容平衡(20%) + 风控(15%) 打分",
        "",
        "直接、犀利、Z哥风格。中文输出。",
    ]
    return "\n".join(lines)


def evaluate_lineup_with_ai(lineup: dict, report_dir: Path) -> str:
    """调用 DeepSeek 对阵容配置进行 AI 评估，结果写入 lineup_ai_review.md。"""
    api_key = load_api_key()
    if not api_key:
        print("  [跳过] API Key 未配置，无法进行AI评估")
        return ""

    from ai_selector.ai_prompt_builder import get_full_system_prompt

    user_prompt = build_lineup_eval_prompt(lineup)
    system_prompt = get_full_system_prompt() + "\n\n你是一位A股量化基金经理，擅长用Z哥战法体系审视投资组合配置。"

    print(f"\n  调用 DeepSeek API 进行阵容评估...")
    t0 = time.time()
    ai_review = call_deepseek(api_key, system_prompt, user_prompt,
                              max_tokens=3000, temperature=0.3, timeout=180)
    elapsed = time.time() - t0
    print(f"  AI 评估完成 ({elapsed:.1f}s)")

    # 保存 AI 评估报告
    md_path = report_dir / 'lineup_ai_review.md'
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(f"# 曼城阵容 AI 评估报告\n\n")
        f.write(f"**时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"---\n\n")
        f.write(ai_review)
    print(f"  AI评估已存档: {md_path}")

    log_event('city_lineup', 'AI阵容评估完成', status='ok',
              detail={'duration_sec': round(elapsed, 1)},
              module='run_city_lineup_backtest')

    return ai_review


# ============================================================
# 主入口
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='曼城阵容配置 — 选股+分类+AI评估')
    parser.add_argument('--max-stocks', type=int, default=2000)
    parser.add_argument('--no-ai', action='store_true', help='跳过AI评估')
    args = parser.parse_args()
    os.chdir(project_root)

    lineup, report_dir = select_and_classify(max_stocks=args.max_stocks)
    squad = lineup['squad']
    total = sum(len(v) for v in squad.values())

    role_names = {'forward': '前锋(主线)', 'midfielder': '中场(主题)',
                  'defender': '后卫(防守)', 'goalkeeper': '门将(压舱)'}

    print(f"\n{'='*60}")
    print(f"  阵容配置完成")
    print(f"{'='*60}")
    for role in ['forward', 'midfielder', 'defender', 'goalkeeper']:
        members = squad.get(role, [])
        if members:
            print(f"  {role_names[role]}:")
            for m in members:
                print(f"    {m['stock_code']} {m['stock_name']} | {' '.join(m['strategies'][:2])}")
    print(f"\n  阵容已存档: {report_dir / 'lineup.json'}")

    if not args.no_ai:
        ai_review = evaluate_lineup_with_ai(lineup, report_dir)
        if ai_review:
            print(f"\n--- AI 阵容评估 ---")
            print(ai_review[:2000] + ("..." if len(ai_review) > 2000 else ""))

    print(f"\n  报告文件夹: {report_dir}")


if __name__ == '__main__':
    main()
