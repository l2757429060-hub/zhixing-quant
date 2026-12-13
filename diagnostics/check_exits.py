"""检查离场原因分布"""
import sys,random
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0,'.')
from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from backtest.engine import BacktestEngine

csv=CSVManager('data')
codes=csv.list_all_stocks()
sample=[c for c in codes if c.startswith(('6','0','3','688'))]
rng=random.Random(42);rng.shuffle(sample);sample=sample[:100]

b1=BowlReboundStrategy(params={
    'N':2,'M':40,'CAP':4_000_000_000,'J_VAL':10,
    'duokong_pct':5,'short_pct':3,'prior_shrink_days':5,
    'macd':{'enabled':True,'fast':12,'slow':26,'signal':9,'signal_lookback':21,'veto_mode':'moderate'},
})
engine=BacktestEngine(initial_cash=1_000_000,hold_days=10,take_profit=0.15,stop_loss=-0.05,max_positions=10,position_size=0.1)
engine.data_dir='data'
engine.load_data(csv,sample,'2024-06-01','2026-05-15',[b1])
engine.precompute_indicators([b1])
engine.run([b1])
s=engine.summary()

print(f'收益:{s["total_return"]} 最大回撤:{s["max_drawdown"]} Sharpe:{s["sharpe_ratio"]} 交易:{s["total_trades"]}')
print()
print('离场原因分布:')
by_exit=s.get('by_exit',{})
for k,v in sorted(by_exit.items(),key=lambda x:-x[1]['count']):
    print(f'  {k:25s}: {v["count"]:>4d}笔  平均盈亏{v["avg_pnl"]}')
