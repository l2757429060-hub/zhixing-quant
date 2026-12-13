"""
模拟盘交易模块 — Paper Trading

选股信号 → 模拟买入 → 持仓跟踪 → 策略离场 → 盈亏统计 → 反馈案例库

用法:
    from simulation import SimAccount, SimBroker
    account = SimAccount.load_or_create("data/simulation", initial_cash=1_000_000)
    broker = SimBroker(account)
    broker.execute_signals(today_signals, today_date)
    broker.check_exits(today_data, today_date)
    account.save()
"""
from .account import SimAccount
from .broker import SimBroker

__all__ = ["SimAccount", "SimBroker"]
