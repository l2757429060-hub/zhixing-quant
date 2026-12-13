"""
统一选股归档服务 — 一次选股，全局复用

所有模块共享同一份选股结果，归档到 data/reports/YYYY-MM-DD_HHMMSS/。
归档包含：选股信号 + B1匹配详情 + 股票基本面行情数据。

用法:
    from ai_selector.selection_archive import get_or_create_selection

    match_result, report_dir = get_or_create_selection(quant)
    # match_result: {results, stock_names, matched, total_selected, quotes}
"""

import sys
import os
import json
import random
from pathlib import Path
from datetime import datetime, date, timedelta

import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.logger import get_logger
from utils.data_freshness import summarize_freshness
from utils.trading_calendar import is_trading_day, latest_completed_trading_day, shanghai_now

logger = get_logger(__name__)

REPORTS_DIR = project_root / 'data' / 'reports'


class DataQualityError(Exception):
    """数据真实性校验不合格时抛出 — 阻止选股/AI分析等一切下游流程。

    数据坏了（异常价格/日期/空文件）时，任何分析结果都无意义，
    必须先校准数据再跑。
    """

# 系统日志（延迟导入避免循环依赖）
_syslog = None


def _get_syslog():
    global _syslog
    if _syslog is None:
        from ai_selector.system_log import log_event
        _syslog = log_event
    return _syslog


# ============================================================
# 存档查找 / 创建
# ============================================================

def find_today_selection() -> Path | None:
    """查找今日已有的选股结果，返回 selection.json 路径，无则 None。
    优先查 data/reports/selections/ (新结构)，兜底查 data/reports/ (旧结构)。
    只返回 save_selection_archive 格式的归档（含 datetime + matched_count），
    跳过 pipeline OutputStage 写的报告格式（避免 schema 冲突导致 load 崩溃）。
    """
    if not REPORTS_DIR.exists():
        return None
    ref_date = get_reference_date()
    # 新结构优先: data/reports/selections/
    sel_dir = REPORTS_DIR / "selections"
    search_dirs = [sel_dir] if sel_dir.exists() else []
    search_dirs.append(REPORTS_DIR)  # 旧结构兜底
    for base in search_dirs:
        for d in sorted(base.iterdir(), reverse=True):
            if d.is_dir() and d.name.startswith(ref_date):
                sel_file = d / 'selection.json'
                if not sel_file.exists():
                    continue
                try:
                    probe = json.loads(sel_file.read_text(encoding='utf-8'))
                except Exception:
                    continue
                if 'datetime' in probe and 'matched_count' in probe:
                    return sel_file
    return None


def selection_dir_name(now: datetime | None = None, label: str = "") -> str:
    """选股目录名：``YYYY-MM-DD_HHMMSS_%f``（6 位微秒，q-266）。

    与 ``pipeline/stages.py`` 的落盘口径统一，历史目录保持原样不动。
    """
    ts = (now or datetime.now()).strftime('%Y-%m-%d_%H%M%S_%f')
    return f"{label}_{ts}" if label else ts


def create_report_dir(category: str = "selections", label: str = "",
                      *, with_microseconds: bool | None = None,
                      now: datetime | None = None) -> Path:
    """创建分类报告目录

    Args:
        category: selections | backtests | ai_analysis | lineups | swarm | industry
        label: 可读标签，如 B1_63combo, entry_scan。为空则只用时间戳。
        with_microseconds: None 表示按类目默认——选股目录带 6 位微秒（q-266，
            与 pipeline/stages 口径一致、同日多跑不撞名），其余类目沿用旧格式。
        now: 仅供测试注入固定时刻；默认系统时间。

    Returns: Path
    目录结构: data/reports/{category}/{label_}{YYYY-MM-DD}_{HHMMSS[_%f]}/
    """
    if with_microseconds is None:
        with_microseconds = category == "selections"
    if with_microseconds:
        base = now or datetime.now()
        for bump in range(1000):
            dirname = selection_dir_name(base + timedelta(microseconds=bump), label)
            report_dir = REPORTS_DIR / category / dirname
            try:
                report_dir.mkdir(parents=True, exist_ok=False)
                return report_dir
            except FileExistsError:
                continue      # 同一微秒撞名：往后挪 1µs 再试，不让两次选股共用目录
        raise RuntimeError(f"{category} 目录连续 1000 次撞名，时间戳异常")
    ts = (now or datetime.now()).strftime('%Y-%m-%d_%H%M%S')
    dirname = f"{label}_{ts}" if label else ts
    report_dir = REPORTS_DIR / category / dirname
    report_dir.mkdir(parents=True, exist_ok=True)
    return report_dir


# ============================================================
# 数据验证模块：交易日判断 + 开盘检测 + 数据真实性校验
# ============================================================

# A股交易时间（北京时间）
_MARKET_MORNING_START = (9, 30)
_MARKET_MORNING_END = (11, 30)
_MARKET_AFTERNOON_START = (13, 0)
_MARKET_AFTERNOON_END = (15, 0)

def is_market_open() -> bool:
    """判断当前是否处于 A 股交易时段。

    Returns:
        True: 当前在 9:30-11:30 或 13:00-15:00，且是交易所交易日
    """
    now = shanghai_now()
    if not is_trading_day(now.date()):
        return False
    t = (now.hour, now.minute)
    morning = _MARKET_MORNING_START <= t < _MARKET_MORNING_END
    afternoon = _MARKET_AFTERNOON_START <= t < _MARKET_AFTERNOON_END
    return morning or afternoon


def is_market_closed_today() -> bool:
    """判断今天是否已收盘（当前时间晚于 15:00 且不是休息日）。

    Returns:
        True: 今天已收盘，可以使用今日数据
    """
    now = shanghai_now()
    if not is_trading_day(now.date()):
        return False
    return (now.hour, now.minute) >= _MARKET_AFTERNOON_END


def get_reference_date() -> str:
    """获取数据参考日期——根据当前时间和交易状态智能判定。

    规则:
      - 交易日 16:00 后（预留数据发布缓冲）→ 返回今天
      - 交易中（9:30-15:00）→ 返回前一交易日（昨天）
      - 开盘前（<9:30 工作日）→ 返回前一交易日（昨天）
      - 周末/节假日 → 返回最近一个交易日

    Returns:
        'YYYY-MM-DD' 格式的参考日期
    """
    return str(latest_completed_trading_day(shanghai_now()))


# ============================================================
# 数据新鲜度抽样
# ============================================================

def sample_check_data_freshness(sample_count: int = 20) -> bool:
    """抽样检查 CSV 数据是否已更新到最新交易日。

    从不同代码段（00/30/60/68/88/no）各抽多只，检查最新数据日期。
    使用 get_reference_date() 智能判定参考日期。
    返回 True 表示数据新鲜，无需重新更新。
    """
    data_root = project_root / 'data'
    prefixes = ['00', '30', '60', '68', 'no']  # 不含 '88'：881xxx 是 TDX 板块指数，非个股
    per_prefix = max(3, sample_count // len(prefixes))

    samples = []
    for prefix in prefixes:
        prefix_dir = data_root / prefix
        if not prefix_dir.exists():
            continue
        csv_files = sorted(f for f in prefix_dir.glob('*.csv') if f.stem.isdigit() and len(f.stem) == 6)
        if csv_files:
            n = min(per_prefix, len(csv_files))
            samples.extend(random.Random(0).sample(csv_files, n))

    if len(samples) < 5:
        logger.info("  [WARN] 样本不足，无法判断数据新鲜度")
        return False

    dates = {}
    for f in samples:
        try:
            values = pd.to_datetime(pd.read_csv(f, usecols=['date'])['date'], errors='coerce')
            if values.notna().any():
                dates[f.stem] = values.max().date()
        except Exception:
            continue

    if not dates:
        return False

    ref_date = get_reference_date()
    summary = summarize_freshness(dates, date.fromisoformat(ref_date), len(samples))
    mode_date, mode_count = summary['mode_date'], summary['mode_count']
    market_status = "交易中" if is_market_open() else ("已收盘" if is_market_closed_today() else "休市")

    fresh = summary['ok']
    consistency = summary['fresh_ratio']

    logger.info(
        f"  [{market_status}] 抽样 {len(dates)} 只 | "
        f"众数日期={mode_date}({mode_count}只, {consistency:.0%}) | "
        f"参考日期={ref_date}"
    )
    for d, cnt in summary['date_distribution']:
        flag = '[OK]' if d == ref_date else '[OLD]'
        logger.info(f"    {flag} {d}: {cnt}只")
    if summary['read_error_count'] or summary['invalid_samples']:
        logger.warning(f"  读取失败{summary['read_error_count']}只；无效日期: {summary['invalid_samples']}")

    return fresh


def validate_data_readiness(sample_count: int = 30) -> dict:
    """全面验证数据就绪状态：真实性 + 新鲜度 + 完整性。

    Returns:
        {
            'ready': bool,           # 数据是否就绪可用
            'reference_date': str,   # 参考日期
            'market_status': str,    # 市场状态
            'freshness_ok': bool,    # 新鲜度检查通过
            'authenticity_ok': bool, # 真实性检查通过
            'sample_count': int,     # 抽样数量
            'issues': [str],         # 发现的问题列表
        }
    """
    ref_date = get_reference_date()
    if is_market_open():
        market_status = "交易中"
    elif is_market_closed_today():
        market_status = "已收盘"
    else:
        market_status = "休市"

    issues = []
    authenticity_ok = True

    # 1. 数据真实性检查：抽样验证 CSV 内容合理性
    data_root = project_root / 'data'
    prefixes = ['00', '30', '60', '68', 'no']  # 不含 '88'：881xxx 是 TDX 板块指数，非个股
    val_samples = []
    for prefix in prefixes:
        prefix_dir = data_root / prefix
        if not prefix_dir.exists():
            continue
        csv_files = list(prefix_dir.glob('*.csv'))
        if csv_files:
            n = min(max(2, sample_count // len(prefixes)), len(csv_files))
            val_samples.extend(random.sample(csv_files, n))

    empty_files = []
    bad_dates = []
    bad_prices = []

    for f in val_samples[:sample_count]:
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                lines = fh.readlines()
            if len(lines) < 2:
                empty_files.append(f.name)
                continue
            # 检查数据行
            data_lines = lines[1:min(11, len(lines))]  # 最近10行
            for line in data_lines:
                parts = line.strip().split(',')
                if len(parts) < 5:
                    continue
                # 日期格式
                date_str = parts[0]
                if len(date_str) < 8:
                    bad_dates.append(f"{f.name}:{date_str}")
                # 价格合理性（>0）
                try:
                    close_p = float(parts[4])
                    if close_p <= 0 or close_p > 10000:
                        bad_prices.append(f"{f.name}:{close_p}")
                except ValueError:
                    bad_prices.append(f"{f.name}:{parts[4]}")
        except Exception as e:
            issues.append(f"读取失败 {f.name}: {e}")

    if empty_files:
        issues.append(f"空文件: {len(empty_files)} 个 ({empty_files[:3]}...)")
        authenticity_ok = False
    if bad_dates:
        issues.append(f"异常日期: {len(bad_dates)} 处")
        authenticity_ok = False
    if bad_prices:
        issues.append(f"异常价格: {len(bad_prices)} 处")
        authenticity_ok = False

    # 2. 新鲜度检查
    freshness_ok = sample_check_data_freshness(sample_count=max(15, sample_count // 2))
    if not freshness_ok:
        issues.append(f"数据未更新到参考日期 {ref_date}")

    ready = authenticity_ok and freshness_ok

    return {
        'ready': ready,
        'reference_date': ref_date,
        'market_status': market_status,
        'freshness_ok': freshness_ok,
        'authenticity_ok': authenticity_ok,
        'sample_count': len(val_samples),
        'issues': issues,
    }


# ============================================================
# 腾讯行情批量获取（零鉴权）
# ============================================================

def _fetch_tencent_quotes(codes: list) -> dict:
    """批量获取腾讯实时行情，返回 {code: {name, price, pe_ttm, pb, mcap_yi, ...}}"""
    if not codes:
        return {}
    from data_sources.market import MarketDataSource
    try:
        svc = MarketDataSource(cache_dir="data/signal_cache")
        return svc.get_tencent_quotes(codes)
    except Exception:
        return {}


# ============================================================
# 选股结果存档 (详细版)
# ============================================================

def save_selection_archive(report_dir: Path, match_result: dict):
    """保存选股+B1匹配结果到 selection.json，含完整行情数据。

    archive 结构:
        date, datetime
        total_selected, matched_count
        results: {strategy_name: [{code, name, category, reasons, price}]}
        matched: [{stock_code, stock_name, similarity_score, matched_case,
                   trend_score, kdj_score, volume_score, pattern_score,
                   category, reasons, strategy}]
        stock_names: {code: name}
        quotes: {code: {name, price, change_pct, pe_ttm, pb, mcap_yi,
                        float_mcap_yi, turnover_pct, vol_ratio,
                        limit_up, limit_down, last_close, open, high, low}}
    """
    try:
        # 收集所有涉及到的股票代码
        all_codes = set()
        matched_list = match_result.get('matched', [])
        for m in matched_list:
            all_codes.add(m.get('stock_code', ''))
        for sname, signals in match_result.get('results', {}).items():
            for sig in signals:
                all_codes.add(sig.get('code', ''))

        all_codes.discard('')

        # 拉取行情数据
        quotes = _fetch_tencent_quotes(list(all_codes)) if all_codes else {}

        # 提取技术指标快照（最新一行的 KDJ/MACD/双线/砖型图）
        indicators = {}
        stock_data_dict = match_result.get('stock_data_dict', {})
        for code, df in stock_data_dict.items():
            if df is None or df.empty:
                continue
            try:
                latest = df.iloc[0]  # 降序，索引0=最新
                indicators[code] = {
                    'K': round(float(latest.get('K', 0)), 2),
                    'D': round(float(latest.get('D', 0)), 2),
                    'J': round(float(latest.get('J', 0)), 2),
                    'dif': round(float(latest.get('dif', 0)), 2),
                    'dea': round(float(latest.get('dea', 0)), 2),
                    'macd': round(float(latest.get('macd', 0)), 2),
                    'short_term_trend': round(float(latest.get('short_term_trend', 0)), 2),
                    'bull_bear_line': round(float(latest.get('bull_bear_line', 0)), 2),
                    'brick_color': str(latest.get('brick_color', '')),
                    'brick_xg': bool(latest.get('brick_xg', False)),
                    'golden_cross': bool(latest.get('golden_cross', False)),
                    'death_cross': bool(latest.get('death_cross', False)),
                    'vol_ratio': round(float(latest.get('vol_ratio', 0)), 2),
                    'close': round(float(latest.get('close', 0)), 2),
                }
            except Exception:
                continue

        # 构建完整 matched 列表
        matched_archive = []
        for m in matched_list:
            entry = {
                'stock_code': m.get('stock_code', ''),
                'stock_name': m.get('stock_name', ''),
                'similarity_score': m.get('similarity_score', 0),
                'matched_case': m.get('matched_case', ''),
                'trend_score': m.get('trend_score', 0),
                'kdj_score': m.get('kdj_score', 0),
                'volume_score': m.get('volume_score', 0),
                'pattern_score': m.get('pattern_score', 0),
                'category': m.get('category', ''),
                'reasons': m.get('reasons', []),
                'strategy': m.get('strategy', ''),
            }
            # 附上行情数据
            code = entry['stock_code']
            if code in quotes:
                entry['quote'] = quotes[code]
            # 附上技术指标
            if code in indicators:
                entry['indicators'] = indicators[code]
            matched_archive.append(entry)

        # 构建完整 results（每个信号附带行情）
        results_archive = {}
        for sname, signals in match_result.get('results', {}).items():
            results_archive[sname] = []
            for sig in signals:
                sig_entry = {
                    'code': sig.get('code', ''),
                    'name': sig.get('name', ''),
                    'signals': sig.get('signals', []),
                }
                code = sig_entry['code']
                if code in quotes:
                    sig_entry['quote'] = quotes[code]
                results_archive[sname].append(sig_entry)

        archive = {
            'date': datetime.now().strftime('%Y-%m-%d'),
            'datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_selected': match_result.get('total_selected', 0),
            'matched_count': len(matched_archive),
            'matched': matched_archive,
            'results': results_archive,
            'stock_names': match_result.get('stock_names', {}),
            'quotes': quotes,
            'indicators': indicators,
            'reference_date': get_reference_date(),
            'market_status': "交易中" if is_market_open() else ("已收盘" if is_market_closed_today() else "休市"),
        }

        sel_file = report_dir / 'selection.json'
        with open(sel_file, 'w', encoding='utf-8') as f:
            json.dump(archive, f, ensure_ascii=False, default=str)
        logger.info(f"  [OK] 选股结果已存档: {sel_file} ({len(matched_archive)}只B1匹配, {len(quotes)}只有行情, {len(indicators)}只有指标)")
        _get_syslog()('selection', f'全量选股完成 {len(matched_archive)}只B1匹配', status='ok',
                      detail={'total_selected': len(matched_archive), 'matched_count': len(matched_archive),
                              'quotes': len(quotes), 'indicators': len(indicators)})
    except Exception as e:
        logger.info(f"  [WARN] 选股存档失败: {e}")
        _get_syslog()('error', f'选股存档失败: {e}', status='error')


def load_selection_archive(sel_file: Path) -> dict | None:
    """从 selection.json 加载选股结果，还原为 match_result 结构。"""
    try:
        with open(sel_file, 'r', encoding='utf-8') as f:
            archive = json.load(f)
        # schema 守卫：非 save_selection_archive 格式直接拒绝，避免 KeyError 被裸 except 掩盖
        if 'datetime' not in archive or 'matched_count' not in archive:
            logger.info(f"  [WARN] 存档 schema 不匹配（非选股归档），跳过: {sel_file.name}")
            return None
        match_result = {
            'total_selected': archive.get('total_selected', 0),
            'matched': archive.get('matched', []),
            'results': archive.get('results', {}),
            'stock_names': archive.get('stock_names', {}),
            'quotes': archive.get('quotes', {}),
            'indicators': archive.get('indicators', {}),
            'reference_date': archive.get('reference_date', ''),
        }
        logger.info(
            f"  [OK] 加载存档: {archive.get('datetime', '?')} | 参考日期: {archive.get('reference_date', '?')} | "
            f"{archive.get('total_selected', 0)}只选出 -> B1匹配{archive.get('matched_count', 0)}只 | "
            f"{len(archive.get('quotes', {}))}只有行情 | {len(archive.get('indicators', {}))}只有指标"
        )
        return match_result
    except Exception as e:
        logger.info(f"  [WARN] 存档加载失败: {e}")
        return None


# ============================================================
# 阵容归档
# ============================================================

def save_lineup_archive(report_dir: Path, lineup: dict):
    """保存曼城阵容配置到 lineup.json。

    lineup 结构:
        squad: {forward: [{stock_code, stock_name, role, strategies, reasons, quote}], ...}
        total_passed, total_all
    """
    try:
        # 收集所有股票代码、拉行情
        all_codes = set()
        for role_members in lineup.get('squad', {}).values():
            for m in role_members:
                all_codes.add(m.get('stock_code', ''))
        all_codes.discard('')
        quotes = _fetch_tencent_quotes(list(all_codes)) if all_codes else {}

        # 为每个成员附上行情
        squad_with_quotes = {}
        for role, members in lineup.get('squad', {}).items():
            squad_with_quotes[role] = []
            for m in members:
                entry = dict(m)
                code = entry.get('stock_code', '')
                if code in quotes:
                    entry['quote'] = quotes[code]
                squad_with_quotes[role].append(entry)

        archive = {
            'date': datetime.now().strftime('%Y-%m-%d'),
            'datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'squad': squad_with_quotes,
            'total_passed': lineup.get('total_passed', 0),
            'total_all': lineup.get('total_all', 0),
            'quotes': quotes,
        }

        lineup_path = report_dir / 'lineup.json'
        with open(lineup_path, 'w', encoding='utf-8') as f:
            json.dump(archive, f, ensure_ascii=False, default=str)
        logger.info(f"  [OK] 阵容已存档: {lineup_path}")
    except Exception as e:
        logger.info(f"  [WARN] 阵容存档失败: {e}")


# ============================================================
# 回测摘要归档（从 ai_backtest.py 移入）
# ============================================================

def save_backtest_summary(report_dir: Path, summary: dict, trades: list,
                          nav_series: list, params: dict, selection: dict,
                          ai_response: str):
    """保存回测 JSON 摘要"""
    import pandas as pd
    try:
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
                key=lambda x: x['pnl'], reverse=True,
            )[:5],
            'top5_losses': sorted(
                [{'code': t.code, 'name': t.name, 'pnl': round(t.pnl_pct, 4),
                  'entry': str(t.entry_date)[:10], 'exit': str(t.exit_date)[:10]}
                 for t in trades if t.pnl_pct <= 0],
                key=lambda x: x['pnl'],
            )[:5],
            'ai_summary': ai_response[:500] if ai_response else '',
        }
        sj_path = report_dir / 'backtest_summary.json'
        with open(sj_path, 'w', encoding='utf-8') as f:
            json.dump(summary_json, f, ensure_ascii=False, default=str)
    except Exception as e:
        print(f"  [WARN] 回测JSON摘要保存失败: {e}")


# ============================================================
# 核心入口：归档优先的统一选股
# ============================================================

def get_or_create_selection(
    quant,
    *,
    category: str = 'all',
    max_stocks: int = None,
    min_similarity: float = None,
    lookback_days: int = None,
    force_refresh: bool = False,
) -> tuple:
    """统一的归档优先选股入口。

    逻辑:
      1. 若 force_refresh=False，先查今日存档
      2. 找到存档 + 数据新鲜 → 直接加载返回
      3. 否则跑全量选股（smart_update + select_with_b1_match）并存档

    Returns:
        (match_result, report_dir)
        match_result: {results, stock_names, matched, total_selected, quotes}
    """
    # 前置验证
    validation = validate_data_readiness()
    logger.info(
        f"  数据验证: {'[OK]' if validation['ready'] else '[FAIL]'} | "
        f"市场: {validation['market_status']} | 参考日期: {validation['reference_date']}"
    )
    if validation['issues']:
        for issue in validation['issues']:
            logger.info(f"    [WARN] {issue}")

    # ── 数据质量门禁 ──────────────────────────────────────
    # 数据真实性不合格（异常价格/日期/空文件）→ 硬中止，禁止选股/AI分析。
    # 数据坏了，任何下游分析都是垃圾进垃圾出，必须先校准数据。
    if not validation['authenticity_ok']:
        issues = "\n".join(f"  - {i}" for i in validation['issues'])
        raise DataQualityError(
            f"数据真实性校验失败，已中止选股/AI分析。请先校准数据再跑：\n{issues}"
        )

    # 尝试从存档加载
    # 旧归档没有保存请求参数，不能证明与显式筛选条件等价。
    custom_request = (min_similarity is not None or lookback_days is not None
                      or category != 'all' or max_stocks is not None)
    if not force_refresh and not custom_request:
        existing_sel = find_today_selection()
        if existing_sel:
            if validation['freshness_ok']:
                match_result = load_selection_archive(existing_sel)
                if match_result is not None:
                    logger.info("  数据新鲜+存档存在 → 跳过选股，直接加载")
                    _get_syslog()('selection', f'从存档加载 {match_result.get("total_selected", 0)}只选出',
                                  status='ok', detail={'source': 'archive', 'matched': len(match_result.get('matched', []))})
                    return match_result, existing_sel.parent
            else:
                logger.info("  数据已过期，需要重新选股")

    # 全量选股
    from main import QuantSystem

    logger.info("\n  执行全量选股 + B1匹配...")
    quant.smart_update(max_stocks=max_stocks)

    match_result = quant.select_with_b1_match(
        category=category,
        max_stocks=max_stocks,
        min_similarity=min_similarity,
        lookback_days=lookback_days,
    )

    if match_result is None:
        match_result = {'results': {}, 'stock_names': {}, 'matched': [], 'total_selected': 0}

    report_dir = create_report_dir("selections")

    if match_result.get('matched'):
        save_selection_archive(report_dir, match_result)
    else:
        logger.info("  策略未选出任何股票，跳过存档")

    return match_result, report_dir
