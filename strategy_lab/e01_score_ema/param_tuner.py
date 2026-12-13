"""
参数因子动态调优 — 网格搜索最优参数组合。

基于回测引擎的 Sharpe 比率自动寻优，结果直接回写 strategy_params.yaml。
支持 BowlRebound / BrickChart / LowVolDividend 三个策略。

用法:
    from strategy_lab.e01_score_ema.param_tuner import tune_b1_params
    best = tune_b1_params(data_dir="data", max_stocks=200)
    # best = {'N': 3, 'J_VAL': 15, ...} → 自动写入 yaml
"""
import itertools
import json
import time
import logging
from copy import deepcopy
from pathlib import Path
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)


# ── B1 参数搜索空间 ──────────────────────────────

B1_PARAM_GRID = {
    'N': [2, 3],                    # 成交量倍数
    'M': [20, 30, 40],              # 回溯天数
    'J_VAL': [10, 15, 20],          # J值上限
    'duokong_pct': [3, 5, 7],       # 多空线容差%
    'short_pct': [3, 4, 6],         # 短期趋势线容差%
    'prior_shrink_days': [3, 5, 7], # 缩量确认天数
}

# 文献约束（Z哥战法硬性限制）
LITERATURE_CONSTRAINTS = {
    'N': (2, 4),          # 成交量倍数: 1.5~4倍
    'M': (15, 45),        # 回溯天数: 15~45天
    'J_VAL': (5, 25),     # J值: 5~25 (极限超卖~温和超卖)
    'duokong_pct': (2, 10),
    'short_pct': (2, 8),
    'prior_shrink_days': (2, 10),
}


def _check_constraints(params: dict) -> bool:
    """检查参数是否在文献约束范围内。"""
    for k, (lo, hi) in LITERATURE_CONSTRAINTS.items():
        if k in params:
            v = params[k]
            if v < lo or v > hi:
                return False
    return True


def _gen_combos(grid: dict, max_combos: int = 200) -> list[dict]:
    """生成参数组合（限制总数避免爆炸）。"""
    keys = list(grid.keys())
    values = list(grid.values())
    all_combos = list(itertools.product(*values))
    if len(all_combos) > max_combos:
        import random
        random.shuffle(all_combos)
        all_combos = all_combos[:max_combos]
    combos = []
    for combo in all_combos:
        params = dict(zip(keys, combo))
        if _check_constraints(params):
            combos.append(params)
    return combos


def tune_b1_params(
    data_dir: str = "data",
    max_stocks: int = 200,
    min_combo_stocks: int = 50,
    start_date: str = "2024-06-01",
    end_date: str = None,
) -> dict:
    """B1 策略参数网格搜索调优。

    用回测引擎评估每个参数组合的 Sharpe 比率，
    选出最优组合并回写 strategy_params.yaml。

    Returns: {best_params, best_sharpe, all_results, applied}
    """
    from strategy_lab.e01_score_ema.bowl_rebound import BowlReboundStrategy
    from utils.csv_manager import CSVManager
    from backtest.engine import BacktestEngine

    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    csv = CSVManager(data_dir)
    all_codes = csv.list_all_stocks()[:max_stocks]

    # 抽样股票（分层：主板/创业板/科创板）
    main_codes = [c for c in all_codes if c.startswith(('6', '0'))]
    gem_codes = [c for c in all_codes if c.startswith('3')]
    star_codes = [c for c in all_codes if c.startswith('688')]
    import random
    sample = (random.sample(main_codes, min(len(main_codes), min_combo_stocks * 6 // 10)) +
              random.sample(gem_codes, min(len(gem_codes), min_combo_stocks * 2 // 10)) +
              random.sample(star_codes, min(len(star_codes), min_combo_stocks * 2 // 10)))

    combos = _gen_combos(B1_PARAM_GRID, max_combos=100)
    logger.info(f"B1参数调优: {len(combos)}个组合 × {len(sample)}只股票")
    logger.info(f"  日期: {start_date} → {end_date}")

    results = []
    best_sharpe = -999
    best_params = None
    t0 = time.time()

    for i, params in enumerate(combos):
        # 构建完整参数
        full_params = {
            'N': params['N'], 'M': params['M'], 'CAP': 4_000_000_000,
            'J_VAL': params['J_VAL'],
            'duokong_pct': params['duokong_pct'],
            'short_pct': params['short_pct'],
            'prior_shrink_days': params['prior_shrink_days'],
            'macd': {'enabled': True, 'fast': 12, 'slow': 26, 'signal': 9,
                     'signal_lookback': 21, 'veto_mode': 'moderate'},
        }
        b1 = BowlReboundStrategy(params=full_params)

        try:
            engine = BacktestEngine(
                initial_cash=500_000, hold_days=10,
                take_profit=0.15, stop_loss=-0.05,
                max_positions=8, position_size=0.125,
            )
            engine.data_dir = str(data_dir)
            engine.load_data(csv, sample, start_date, end_date, [b1])
            engine.precompute_indicators([b1])
            engine.run([b1])
            s = engine.summary()
            sharpe = float(s.get('sharpe_ratio', -999))
            # total_return 和 win_rate 是格式化字符串 "12.50%"，需解析
            ret_str = s.get('total_return', '-999%')
            ret = float(ret_str.strip('%')) / 100 if '%' in str(ret_str) else float(ret_str)
            wr_str = s.get('win_rate', '0%')
            wr = float(wr_str.strip('%')) / 100 if '%' in str(wr_str) else float(wr_str)
            trades = int(s.get('total_trades', 0))

            results.append({
                'params': params,
                'sharpe': round(sharpe, 3),
                'return': round(ret, 3),
                'win_rate': round(wr, 3),
                'trades': trades,
            })

            if sharpe > best_sharpe and trades >= 5:
                best_sharpe = sharpe
                best_params = deepcopy(params)

        except Exception as e:
            logger.debug(f"组合{i}失败: {e}")
            continue

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            remain = (len(combos) - i - 1) / rate if rate > 0 else 0
            logger.info(f"  调优: [{i+1}/{len(combos)}] best Sharpe={best_sharpe:.3f} "
                        f"({elapsed:.0f}s 剩余{remain:.0f}s)")

    # 排序
    results.sort(key=lambda x: x['sharpe'], reverse=True)

    # 应用最优参数
    applied = False
    if best_params:
        applied = _apply_best_params(best_params, 'BowlReboundStrategy')

    report = {
        'best_params': best_params,
        'best_sharpe': round(best_sharpe, 3),
        'top5': results[:5],
        'total_combos': len(combos),
        'applied': applied,
        'elapsed': round(time.time() - t0, 1),
    }

    logger.info(f"调优完成: best Sharpe={best_sharpe:.3f} params={best_params} "
                f"applied={applied} ({report['elapsed']}s)")
    return report


def _apply_best_params(best_params: dict, strategy_name: str) -> bool:
    """将最优参数写入 strategy_params.yaml。"""
    import yaml
    config_path = Path("config/strategy_params.yaml")
    if not config_path.exists():
        return False

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}

    if strategy_name not in config:
        return False

    for k, v in best_params.items():
        config[strategy_name][k] = v

    # 备份
    backup_path = config_path.with_suffix('.yaml.bak')
    config_path.rename(backup_path)

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

    logger.info(f"参数已应用: {strategy_name} ← {best_params}")
    logger.info(f"  旧配置备份: {backup_path}")
    return True
