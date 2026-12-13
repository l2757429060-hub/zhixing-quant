"""
模拟账户 — 资金、持仓、交易记录，持久化到 JSON。
"""
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

from utils.execution_policy import commission, stamp_tax_rate, sell_date_allowed, positive
from utils.account_store import (
    AccountIntegrityError, digest, read_snapshot, validate, atomic_write, account_lock,
)

logger = logging.getLogger(__name__)


class SimAccount:
    """模拟交易账户。"""

    def __init__(self, data_dir: str = "data/simulation",
                 initial_cash: float = 1_000_000):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions: dict = {}       # {code: {entry_date, entry_price, shares, strategy, category, reasons}}
        self.pending_orders: list = []  # 收盘后产生、下一交易日开盘执行的买入委托
        self.closed_trades: list = []   # [{code, entry/exit date/price, pnl_pct, reason}]
        self.daily_nav: list = []       # [{date, nav, cash, positions_value}]
        self.last_settled_date = None
        self.risk_frozen = False
        self.recovery_required = False
        self._disk_digest = None
        self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    @classmethod
    def load_or_create(cls, data_dir: str = "data/simulation",
                       initial_cash: float = 1_000_000) -> "SimAccount":
        """加载已有账户，不存在则创建。"""
        account_file = Path(data_dir) / "account.json"
        backup_file = Path(data_dir) / "account.json.bak"
        if not account_file.exists() and not backup_file.exists():
            return cls(data_dir, initial_cash)
        recovered = False
        try:
            data, disk_digest = read_snapshot(account_file, with_digest=True)
        except AccountIntegrityError:
            if not backup_file.exists():
                raise
            data = read_snapshot(backup_file)
            recovered = True
            disk_digest = digest(account_file)
            logger.error("账户主文件损坏/缺失，已读取备份。必须人工核对后 acknowledge_recovery() 才能继续交易。")
        acc = cls(data_dir, initial_cash=data['initial_cash'])
        for key in ('cash', 'positions', 'pending_orders', 'closed_trades', 'daily_nav',
                    'created_at', 'last_settled_date', 'risk_frozen'):
            if key in data:
                setattr(acc, key, data[key])
        acc._disk_digest = disk_digest
        acc.recovery_required = recovered or data.get('recovery_required', False)
        return acc

    def acknowledge_recovery(self):
        """仅供人工对账后显式调用；保留损坏主文件供审计。"""
        if self.recovery_required:
            source = self.data_dir / 'account.json'
            if source.exists():
                target = self.data_dir / ('account.corrupt.' + datetime.now().strftime('%Y%m%d%H%M%S%f') + '.json')
                atomic_write(target, source.read_bytes())
            self.recovery_required = False

    def _assert_ready(self):
        if self.recovery_required:
            raise AccountIntegrityError('账户由备份恢复，尚未确认对账，禁止交易或覆盖保存')

    @property
    def total_value(self) -> float:
        """账户总资产（现金 + 持仓市值）。"""
        pos_val = sum(p.get('market_value', 0) for p in self.positions.values())
        return self.cash + pos_val

    @property
    def total_return_pct(self) -> float:
        """总收益率。"""
        if self.initial_cash <= 0:
            return 0
        return (self.total_value - self.initial_cash) / self.initial_cash * 100

    @property
    def win_rate(self) -> float:
        """胜率。"""
        if not self.closed_trades:
            return 0
        wins = sum(1 for t in self.closed_trades if t.get('pnl_pct', 0) > 0)
        return wins / len(self.closed_trades)

    def open_position(self, code: str, name: str, entry_date: str,
                      entry_price: float, shares: int, strategy: str,
                      category: str = "", reasons: list = None):
        """开仓。"""
        self._assert_ready()
        if (code in self.positions or not positive(entry_price)
                or not isinstance(shares, int) or shares <= 0 or not entry_date):
            return False
        cost = entry_price * shares + self._commission(entry_price * shares)
        if cost > self.cash:
            logger.warning(f"资金不足: 需要{cost:.0f} 剩余{self.cash:.0f}")
            return False
        self.cash -= cost
        self.positions[code] = {
            'code': code, 'name': name,
            'entry_date': entry_date,
            'entry_price': entry_price,
            'shares': shares,
            'initial_shares': shares,
            'cost': cost,
            'entry_cost': cost,
            'strategy': strategy,
            'category': category,
            'reasons': reasons or [],
            'partial_exits': [],
            'market_value': entry_price * shares,
        }
        logger.info(f"开仓: {code} {name} {shares}股@{entry_price:.2f} [{strategy}]")
        return True

    def reduce_position(self, code: str, exit_date: str, exit_price: float,
                        shares: int, reason: str = 'partial_exit'):
        """部分平仓并保留剩余持仓，所有成交均按真实净回款记账。"""
        self._assert_ready()
        if code not in self.positions:
            return False
        pos = self.positions[code]
        remaining = int(pos.get('shares', 0))
        if (shares <= 0 or shares >= remaining or not positive(exit_price)
                or not sell_date_allowed(pos['entry_date'], exit_date)):
            return False

        gross = exit_price * shares
        commission = self._commission(gross)
        stamp_tax = self._stamp_tax(gross, exit_date)
        net_proceeds = gross - commission - stamp_tax
        self.cash += net_proceeds
        pos['shares'] = remaining - shares
        pos['market_value'] = exit_price * pos['shares']
        pos.setdefault('partial_exits', []).append({
            'date': exit_date,
            'price': exit_price,
            'shares': shares,
            'reason': reason,
            'net_proceeds': round(net_proceeds, 2),
        })
        logger.info(
            f"部分平仓: {code} {pos['name']} {shares}股@{exit_price:.2f} "
            f"剩余{pos['shares']}股 [{reason}]"
        )
        return True

    def close_position(self, code: str, exit_date: str, exit_price: float,
                       reason: str = "manual"):
        """平仓。"""
        self._assert_ready()
        if code not in self.positions:
            return False
        pos = self.positions[code]
        remaining_shares = int(pos.get('shares', 0))
        if (remaining_shares <= 0 or not positive(exit_price)
                or not sell_date_allowed(pos['entry_date'], exit_date)):
            logger.warning(f"平仓失败，剩余股数无效: {code}")
            return False
        self.positions.pop(code)
        gross = exit_price * remaining_shares
        commission = self._commission(gross) + self._stamp_tax(gross, exit_date)
        self.cash += gross - commission
        net_proceeds = gross - commission
        partial_proceeds = sum(
            item.get('net_proceeds', 0) for item in pos.get('partial_exits', [])
        )
        entry_cost = pos.get('entry_cost', pos.get('cost', pos['entry_price'] * remaining_shares))
        pnl_amount = partial_proceeds + net_proceeds - entry_cost
        pnl_pct = pnl_amount / entry_cost * 100 if entry_cost else 0
        trade = {
            'code': code, 'name': pos['name'],
            'entry_date': pos['entry_date'], 'entry_price': pos['entry_price'],
            'exit_date': exit_date, 'exit_price': exit_price,
            'shares': pos.get('initial_shares', remaining_shares), 'strategy': pos['strategy'],
            'category': pos['category'],
            'pnl_pct': round(pnl_pct, 2),
            'pnl_amount': round(pnl_amount, 2),
            'exit_reason': reason,
            'partial_exits': pos.get('partial_exits', []),
        }
        self.closed_trades.append(trade)
        logger.info(f"平仓: {code} {pos['name']} {pnl_pct:+.1f}% [{reason}]")
        return True

    def update_market_values(self, prices: dict):
        """更新持仓市值（从实时行情）。"""
        for code, price in prices.items():
            if code in self.positions and price > 0:
                self.positions[code]['market_value'] = price * self.positions[code]['shares']

    def record_nav(self, date_str: str):
        """记录当日净值。"""
        pos_val = sum(p.get('market_value', 0) for p in self.positions.values())
        self.daily_nav = [r for r in self.daily_nav if r['date'] != date_str]
        self.daily_nav.append({
            'date': date_str,
            'nav': round(self.cash + pos_val, 2),
            'cash': round(self.cash, 2),
            'positions_value': round(pos_val, 2),
            'position_count': len(self.positions),
        })

    def save(self):
        """持久化。"""
        self._assert_ready()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        account_file = self.data_dir / "account.json"
        data = {
            'initial_cash': self.initial_cash,
            'cash': self.cash,
            'positions': self.positions,
            'pending_orders': self.pending_orders,
            'closed_trades': self.closed_trades,
            'daily_nav': self.daily_nav,
            'schema_version': 2,
            'last_settled_date': self.last_settled_date,
            'risk_frozen': self.risk_frozen,
            'created_at': self.created_at,
            'updated_at': datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        validate(data)
        payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
        with account_lock(self.data_dir):
            if digest(account_file) != self._disk_digest:
                raise AccountIntegrityError('账户已被另一进程修改，拒绝覆盖；请重新加载后重试')
            if account_file.exists():
                try:
                    read_snapshot(account_file)
                except AccountIntegrityError:
                    pass  # 不以损坏主文件覆盖有效备份
                else:
                    atomic_write(self.data_dir / 'account.json.bak', account_file.read_bytes())
            atomic_write(account_file, payload)
            self._disk_digest = digest(account_file)

        # CSV 是派生导出，完整保留；导出失败不回滚已经提交的账本。
        try:
            import csv
            import io
            stream = io.StringIO(newline='')
            writer = csv.DictWriter(stream, fieldnames=[
                'code', 'name', 'entry_date', 'entry_price', 'exit_date',
                'exit_price', 'shares', 'strategy', 'pnl_pct', 'exit_reason'
            ])
            writer.writeheader()
            for trade in self.closed_trades:
                writer.writerow({k: trade.get(k, '') for k in writer.fieldnames})
            atomic_write(self.data_dir / 'trades.csv', stream.getvalue().encode('utf-8-sig'))
        except OSError:
            logger.exception('账本已保存，但交易CSV导出失败；可从 account.json 重建')

    @staticmethod
    def _commission(amount: float) -> float:
        return commission(amount)

    @staticmethod
    def _stamp_tax(amount: float, date) -> float:
        return amount * stamp_tax_rate(date)
