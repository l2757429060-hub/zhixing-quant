"""续跑轮次预算 + 剩余时间护栏的回归守卫。

背景一：`--max-rounds` 曾经按**绝对轮号**比较（`round_no < max_rounds`）。续跑一个已经
跑到第 45 轮的 run 时，`45 < 8` 为假，夜间窗口会「闸门通过、暂停已解除、然后一轮不跑」。
背景二：deadline 只在开轮前判。2026-12-06 03:55 起的一轮跑到 04:03；若 03:59 起轮就会
越过 04:10 复核线（ops/check_night.py 判失败）。故另加 min_round_seconds 护栏。
这个测试只守这两条语义，不启动模型、不占显存。
"""
from __future__ import annotations

from datetime import datetime, timedelta

from qwen_tuning.self_train_loop import DEFAULT_MIN_ROUND_SECONDS, should_start_round

BASE = datetime(2026, 12, 6, 2, 0, 0)
DEADLINE = datetime(2026, 12, 6, 4, 0, 0)
# 只验轮次预算时显式关掉时间护栏，两件事分开守
NO_GUARD = 0


def test_resume_at_round_45_still_runs_full_budget():
    """核心回归：历史轮号 45 不影响本次 8 轮预算。"""
    rounds_done = 0
    started = 0
    while should_start_round(rounds_done, 8, BASE + timedelta(minutes=started * 10), DEADLINE,
                             min_round_seconds=NO_GUARD):
        rounds_done += 1
        started += 1
        assert started < 100, "预算没生效，循环没被 max_rounds 拦住"
    assert rounds_done == 8


def test_zero_budget_runs_nothing():
    assert not should_start_round(0, 0, BASE, DEADLINE)


def test_deadline_wins_over_budget():
    assert not should_start_round(0, 8, DEADLINE, DEADLINE, min_round_seconds=NO_GUARD)
    assert not should_start_round(0, 8, DEADLINE + timedelta(seconds=1), DEADLINE,
                                  min_round_seconds=NO_GUARD)
    assert should_start_round(0, 8, DEADLINE - timedelta(seconds=1), DEADLINE,
                              min_round_seconds=NO_GUARD)


def test_budget_exhausted_stops():
    assert should_start_round(7, 8, BASE, DEADLINE)
    assert not should_start_round(8, 8, BASE, DEADLINE)
    assert not should_start_round(9, 8, BASE, DEADLINE)


def test_replay_mode_budget_12():
    rounds_done = 0
    while should_start_round(rounds_done, 12, BASE, DEADLINE, min_round_seconds=NO_GUARD):
        rounds_done += 1
        assert rounds_done < 100
    assert rounds_done == 12


# ---- 剩余时间护栏（q-018）----

def test_guard_blocks_start_with_60s_left():
    """03:59 起一轮必然越过 04:10 复核线 —— 不开。"""
    at = datetime(2026, 12, 6, 3, 59, 0)
    assert not should_start_round(0, 8, at, DEADLINE, min_round_seconds=15 * 60)


def test_guard_allows_start_with_20min_left():
    """03:40 距 deadline 还有 20 分钟，够跑完一轮 —— 可开。"""
    at = datetime(2026, 12, 6, 3, 40, 0)
    assert should_start_round(0, 8, at, DEADLINE, min_round_seconds=15 * 60)


def test_guard_default_matches_measured_round_time():
    """默认护栏 900s（实测中位 13.15 分钟留余量），边界取等号允许。"""
    assert DEFAULT_MIN_ROUND_SECONDS == 900
    # 03:45 正好剩 900s -> 允许
    assert should_start_round(0, 8, datetime(2026, 12, 6, 3, 45, 0), DEADLINE)
    # 03:45:01 只剩 899s -> 拒绝
    assert not should_start_round(0, 8, datetime(2026, 12, 6, 3, 45, 1), DEADLINE)


def test_guard_can_be_disabled():
    """--min-round-seconds 0 时退回纯 deadline 语义（跑长任务用）。"""
    at = DEADLINE - timedelta(seconds=1)
    assert should_start_round(0, 8, at, DEADLINE, min_round_seconds=0)
