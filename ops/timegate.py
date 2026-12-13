"""ops/timegate.py — 时点闸的唯一口径（q-294 立，q-320 扩到 refill 自动灌入）

标题/验收口径里写着「17:30 后」「22:30 落盘后」「收盘后」「次日」这类开工前提，
却没把时点落到机器可读的 `not_before` 时，派工器只看 pending 就派人——白烧一次唤起
（q-275：07:17 被派，07:21 才发现前置未到点）。

q-294 只在手工新增入口（`queue.py add` / `plan.py add`）上装闸；q-320 发现
`plan_supply → queue.py refill` 这条自动灌入路径绕过了它——同一批 backlog 条目
人工加会被拦，被 refill 灌进去却畅通。一个闸只拦一半入口等于没拦，所以口径上提到
本文件，plan 与 queue 各按路径加载一次（ops/ 不是包，queue.py 也不能进 sys.path）。

改时点词只改这里，别在调用方再抄一份正则。
"""

from __future__ import annotations

import re
from typing import Any

# 时点词：标题/验收里写「22:30」「22 点后」「收盘后」「次日」「落盘后」都算。
TIME_HINT_RE = re.compile(
    r"\d{1,2}\s*[:：]\s*\d{2}"                        # 17:30 / 22：30
    r"|\d{1,2}\s*点\s*(?:半|整|钟)?(?:之?后|以后|起)"   # 22 点后 / 17 点半
    r"|收盘(?:之?后)|盘后"                             # 收盘后 / 盘后
    r"|次日|翌日|明早|明日|明天"                        # 次日 / 明早
    r"|(?:首跑|落盘|揭封|开跑|复跑)(?:之?后)"            # 首跑后 / 落盘后
)


def time_hint(title: Any, accept: Any = None) -> str | None:
    """标题或验收口径里命中的第一个时点词；没有就 None（纯函数，单测直接喂）。"""
    text = " ".join([str(title or "")] + [str(a) for a in (accept or [])])
    m = TIME_HINT_RE.search(text)
    return m.group(0) if m else None


def add_time_gate(title: Any, accept: Any, not_before: Any, allow_early: bool = False) -> str | None:
    """新增入口的时点闸：命中时点词却没有 not_before（且未 allow_early）→ 返回该词。

    返回 None = 放行；返回字符串 = 调用方必须拒写并把该词写进提示。
    只看新增，不回溯已有条目——老条目的排期不该被一条新规则改写（q-294）。
    """
    if not_before or allow_early:
        return None
    return time_hint(title, accept)
