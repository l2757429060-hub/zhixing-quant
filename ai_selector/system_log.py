"""
系统更新日志模块 — 记录每次操作的完整历史。

日志写入 data/system_log.md（Markdown 表格格式，人类可读），
保留最近 30 天的日志，自动轮转。

用法:
    from ai_selector.system_log import log_event, get_recent_logs

    log_event('selection', '全量选股完成', status='ok',
              detail={'total': 5518, 'selected': 400, 'b1_matched': 86})

    recent = get_recent_logs(10)  # 最近10条
"""

import logging
import os
import re
from pathlib import Path
from datetime import datetime, timedelta

project_root = Path(__file__).parent.parent
LOG_PATH = project_root / 'data' / 'system_log.md'
LOG_MAX_AGE_DAYS = 30

logger = logging.getLogger(__name__)


# ============================================================
# 核心函数
# ============================================================

_TYPE_NAMES = {
    'selection': '选股',
    'ai_analysis': 'AI分析',
    'city_lineup': '曼城阵容',
    'backtest': '回测',
    'data_update': '数据更新',
    'error': '异常',
    'config': '配置',
}

_STATUS_ICONS = {'ok': '✓', 'warn': '⚠', 'error': '✗'}


def log_event(event_type: str, summary: str = '', *,
              status: str = 'ok', detail: dict = None,
              module: str = '', duration_sec: float = None) -> dict:
    """记录一条系统事件到 Markdown 日志。

    Args:
        event_type: 事件类型 (selection/ai_analysis/city_lineup/backtest/data_update/error/config)
        summary: 一句话摘要
        status: ok / warn / error
        detail: 详细数据（可选的键值对，写入日志备注列）
        module: 触发模块名
        duration_sec: 耗时（秒）

    Returns:
        写入的日志条目 dict。除 timestamp/date/type/status/summary 外，
        还带两个可判定的写入状态键：``written``（是否真的落盘）、
        ``error``（失败原因，成功为 None）。写入失败只会记 warning + 返回状态，
        不再静默吞掉——调用方（盘后对账、选股归档）据此能发现日志链断了。
    """
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')

    status_icon = _STATUS_ICONS.get(status, '?')
    type_name = _TYPE_NAMES.get(event_type, event_type)

    entry = {
        'timestamp': f'{date_str} {time_str}',
        'date': date_str,
        'type': event_type,
        'status': status,
        'summary': summary,
    }
    if module:
        entry['module'] = module
    if duration_sec is not None:
        entry['duration_sec'] = round(duration_sec, 1)

    written, error = False, None
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        _append_entry(date_str, time_str, status_icon, type_name, summary,
                      duration_sec, detail)
        written = True
    except Exception as exc:                      # 不抛，但必须可见
        error = f'{type(exc).__name__}: {exc}'
        logger.warning('system_log 写入失败（%s）：%s', LOG_PATH, error)

    entry['written'] = written
    entry['error'] = error
    return entry


def _ensure_header():
    """如果文件不存在或为空，写入文件头和表格头。

    文件存在但读不出来（编码损坏/权限）时**不覆盖**——静默重写会把历史日志
    一起抹掉。这种情况抛 RuntimeError，由 log_event 记 warning 并返回 error。
    """
    write_header = False
    if not LOG_PATH.exists():
        write_header = True
    else:
        try:
            content = LOG_PATH.read_text(encoding='utf-8').strip()
        except (UnicodeDecodeError, PermissionError, IsADirectoryError) as exc:
            raise RuntimeError(f'日志文件存在但不可读，拒绝覆盖：{exc}') from exc
        if not content:
            write_header = True

    if write_header:
        with open(LOG_PATH, 'w', encoding='utf-8') as f:
            f.write('# 系统更新日志\n\n')
            f.write('> 自动记录每次选股、AI分析、阵容配置、回测等操作。\n\n')


def _ensure_date_section(date_str: str):
    """确保日志文件中有指定日期的 ## 小节。"""
    try:
        content = LOG_PATH.read_text(encoding='utf-8')
    except Exception:
        _ensure_header()
        content = LOG_PATH.read_text(encoding='utf-8')

    section_marker = f'## {date_str}'
    if section_marker in content:
        return  # 今日小节已存在

    # 需要插入今日小节：在第一个 ## 之前，或在文件末尾
    lines = content.split('\n')
    new_lines = []
    inserted = False
    for i, line in enumerate(lines):
        if not inserted and line.startswith('## '):
            # 在此处插入今日小节（新日期在前）
            new_lines.append('')
            new_lines.append(section_marker)
            new_lines.append('')
            new_lines.append('| 时间 | 类型 | 状态 | 摘要 | 耗时 |')
            new_lines.append('|------|------|------|------|------|')
            inserted = True
        new_lines.append(line)

    if not inserted:
        # 文件末尾追加
        new_lines.append('')
        new_lines.append(section_marker)
        new_lines.append('')
        new_lines.append('| 时间 | 类型 | 状态 | 摘要 | 耗时 |')
        new_lines.append('|------|------|------|------|------|')

    LOG_PATH.write_text('\n'.join(new_lines), encoding='utf-8')


def _append_entry(date_str: str, time_str: str, status_icon: str,
                  type_name: str, summary: str,
                  duration_sec: float = None, detail: dict = None):
    """向日志文件追加一行表格记录。"""
    _ensure_header()

    try:
        content = LOG_PATH.read_text(encoding='utf-8')
    except Exception:
        content = ''

    section_marker = f'## {date_str}'
    if section_marker not in content:
        _ensure_date_section(date_str)
        content = LOG_PATH.read_text(encoding='utf-8')

    # 在当日小节的表格末尾追加新行
    lines = content.split('\n')
    in_section = False
    insert_at = None
    for i, line in enumerate(lines):
        if line.strip() == section_marker:
            in_section = True
            continue
        if in_section and line.startswith('## '):
            # 到达下一个日期小节 → 在之前插入
            insert_at = i - 1
            break
        if in_section and line.startswith('|------'):
            # 记录表头分隔行位置，继续往下找最后一行
            pass
        if in_section:
            insert_at = i  # 持续更新到最后一行

    # 构建表格行
    dur_str = f'{duration_sec}s' if duration_sec is not None else '-'
    detail_str = ''
    if detail:
        parts = [f'{k}={v}' for k, v in detail.items()]
        detail_str = ' | '.join(parts[:5])  # 最多5个键值对

    row = f'| {time_str} | {type_name} | {status_icon} | {summary} | {dur_str} |'
    if detail_str:
        row += f' {detail_str} |'

    if insert_at is not None and insert_at < len(lines):
        lines.insert(insert_at + 1, row)
    else:
        lines.append(row)

    LOG_PATH.write_text('\n'.join(lines), encoding='utf-8')


# ============================================================
# 查询函数
# ============================================================

def _parse_log() -> list:
    """从 Markdown 日志解析所有条目，返回列表。"""
    if not LOG_PATH.exists():
        return []

    entries = []
    try:
        content = LOG_PATH.read_text(encoding='utf-8')
    except Exception:
        return []

    current_date = None
    for line in content.split('\n'):
        # 匹配日期小节: ## 2026-05-14
        m = re.match(r'^##\s+(\d{4}-\d{2}-\d{2})', line)
        if m:
            current_date = m.group(1)
            continue

        # 匹配表格行: | 00:30:15 | 选股 | ✓ | 摘要 | 14.2s |
        if line.startswith('| ') and '|------' not in line:
            # 跳过表头行
            parts = [p.strip() for p in line.split('|')[1:-1]]
            if len(parts) < 4:
                continue
            if parts[1] in ('类型', '------', ''):
                continue

            time_str = parts[0] if len(parts) > 0 else ''
            type_name = parts[1] if len(parts) > 1 else ''
            status_icon = parts[2] if len(parts) > 2 else ''
            summary = parts[3] if len(parts) > 3 else ''
            duration_str = parts[4] if len(parts) > 4 else ''

            # 反向映射类型名
            event_type = ''
            for k, v in _TYPE_NAMES.items():
                if v == type_name:
                    event_type = k
                    break

            # 反向映射状态图标
            status = 'ok'
            for k, v in _STATUS_ICONS.items():
                if v == status_icon:
                    status = k
                    break

            duration = None
            if duration_str and duration_str != '-':
                try:
                    duration = float(duration_str.replace('s', ''))
                except ValueError:
                    pass

            entries.append({
                'timestamp': f'{current_date} {time_str}' if current_date else time_str,
                'date': current_date or '',
                'type': event_type,
                'status': status,
                'summary': summary,
                'duration_sec': duration,
            })

    return entries


def get_recent_logs(n: int = 20, event_type: str = None) -> list:
    """获取最近 n 条日志记录。"""
    entries = _parse_log()
    if event_type:
        entries = [e for e in entries if e.get('type') == event_type]
    return entries[-n:][::-1]


def get_today_logs() -> list:
    """获取今日所有日志记录。"""
    today = datetime.now().strftime('%Y-%m-%d')
    entries = _parse_log()
    return [e for e in entries if e.get('date') == today]


def get_last_event(event_type: str) -> dict | None:
    """获取最近一次指定类型的事件。"""
    entries = _parse_log()
    for e in reversed(entries):
        if e.get('type') == event_type:
            return e
    return None


# ============================================================
# 日志维护
# ============================================================

def cleanup_old_logs():
    """删除超过 LOG_MAX_AGE_DAYS 的旧日期小节。"""
    if not LOG_PATH.exists():
        return

    cutoff = (datetime.now() - timedelta(days=LOG_MAX_AGE_DAYS)).strftime('%Y-%m-%d')

    try:
        content = LOG_PATH.read_text(encoding='utf-8')
    except Exception:
        return

    lines = content.split('\n')
    new_lines = []
    skip_section = False

    for line in lines:
        m = re.match(r'^##\s+(\d{4}-\d{2}-\d{2})', line)
        if m:
            skip_section = m.group(1) < cutoff
        if not skip_section or line.startswith('# ') or line.startswith('> '):
            new_lines.append(line)

    LOG_PATH.write_text('\n'.join(new_lines), encoding='utf-8')


# ============================================================
# 日志摘要（控制台输出用）
# ============================================================

def print_today_summary():
    """打印今日操作摘要到控制台。"""
    today_logs = get_today_logs()
    if not today_logs:
        print("  今日暂无操作记录")
        return

    print(f"\n  === 今日操作日志 ({len(today_logs)} 条) ===")

    type_icons = {
        'selection': '[选股]',
        'ai_analysis': '[AI分析]',
        'city_lineup': '[曼城阵容]',
        'backtest': '[回测]',
        'data_update': '[数据更新]',
        'error': '[ERROR]',
        'config': '[配置]',
    }

    for entry in today_logs:
        icon = type_icons.get(entry.get('type', ''), '[?]')
        status_icon = {'ok': '[OK]', 'warn': '[!!]', 'error': '[XX]'}.get(entry.get('status', ''), '?')
        duration = f" ({entry['duration_sec']}s)" if entry.get('duration_sec') else ''
        print(f"  {status_icon} {icon} {entry['timestamp'][:19]} {entry['summary']}{duration}")
