"""Timing overlay retaining base engine costs, T+1 and execution restrictions."""
from backtest.engine import BacktestEngine


class OriginalAmvEngine(BacktestEngine):
    def __init__(self, *args, amv_timing=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.amv_timing = amv_timing

    def _before_trading(self, today, strategies=None):
        if self.amv_timing is not None and not self.amv_timing.at_open(today)['active']:
            self.pending_orders.clear()
            for pos in self.positions:
                pos.pending_exit = getattr(pos, 'pending_exit', None) or 'amv_gate_off'
        # Pending exits remain until the base engine can actually fill them.
        super()._before_trading(today, strategies)

    def _on_bar(self, idx, today, strategies):
        if self.amv_timing is not None and not self.amv_timing.at_close(today)['active']:
            self.pending_orders.clear()
            return
        super()._on_bar(idx, today, strategies)

    def _execute_pending_orders(self, today):
        if self.amv_timing is not None and not self.amv_timing.at_open(today)['active']:
            self.pending_orders.clear()
            return
        super()._execute_pending_orders(today)
