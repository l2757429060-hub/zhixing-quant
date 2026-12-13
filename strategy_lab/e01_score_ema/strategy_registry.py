"""
策略注册器 - 支持动态加载策略
"""
import importlib
import json
import logging
import sys
from pathlib import Path
import yaml

logger = logging.getLogger(__name__)


class StrategyRegistry:
    """策略注册器"""
    
    def __init__(self, params_file="config/strategy_params.yaml"):
        self.strategies = {}
        self.params_file = Path(params_file)
        self.params = self._load_params()
    
    def _load_params(self):
        """加载策略参数配置"""
        params = {}
        if self.params_file.exists():
            with open(self.params_file, 'r', encoding='utf-8') as f:
                params = yaml.safe_load(f) or {}
        from utils.config_validator import validate_strategy_params
        validate_strategy_params(params)
        return params
    
    def register(self, strategy_class, name=None):
        """
        注册策略
        :param strategy_class: 策略类
        :param name: 策略名称（默认使用类名）
        """
        strategy_name = name or strategy_class.__name__

        # 去重：同名或同类已注册则跳过（避免 import 导致的重复注册）
        if strategy_name in self.strategies:
            return self.strategies[strategy_name]
        for existing in self.strategies.values():
            if type(existing) is strategy_class:
                return existing

        # 获取该策略的参数
        params = self.params.get(strategy_name, {})

        # 实例化策略
        strategy = strategy_class(params=params)
        self.strategies[strategy_name] = strategy

        return strategy
    
    def get_strategy(self, name):
        """获取已注册的策略"""
        return self.strategies.get(name)
    
    def list_strategies(self):
        """列出所有已注册的策略"""
        return list(self.strategies.keys())
    
    def auto_register_from_directory(self, strategy_dir="strategy_lab.e01_score_ema"):
        """
        从目录加载策略（显式白名单，不再反射扫描）。

        白名单以外的 .py 文件不会被当成策略加载。
        """
        WHITELIST = [
            "dual_ma",                    # 双均线基线 — 新策略必须赢过它
            "bowl_rebound", "brick_chart",
            "single_needle", "lowvol_dividend",
            "bowl_rebound_optimized",
            "bucket_portfolio",           # 4/3/3 三仓桶：低波袖套 + 政策龙头袖套
        ]
        strategy_path = Path(strategy_dir)
        if not strategy_path.exists():
            strategy_path = Path(__file__).parent

        if str(strategy_path) not in sys.path:
            sys.path.insert(0, str(strategy_path))

        for module_name in WHITELIST:
            try:
                pkg_name = f"strategy_lab.e01_score_ema.{module_name}"
                if pkg_name in sys.modules:
                    # 优先复用包路径模块，避免同一文件以两个模块名执行两次
                    module = sys.modules[pkg_name]
                elif module_name in sys.modules:
                    module = sys.modules[module_name]
                else:
                    try:
                        module = importlib.import_module(pkg_name)
                    except ModuleNotFoundError:
                        module = importlib.import_module(module_name)

                from strategy_lab.e01_score_ema.base_strategy import BaseStrategy

                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if (isinstance(attr, type) and
                        issubclass(attr, BaseStrategy) and
                        attr is not BaseStrategy):

                        # 仅对真正新注册的策略打日志，去重命中时不再误导
                        is_new = (
                            attr_name not in self.strategies
                            and not any(
                                type(s) is attr for s in self.strategies.values()
                            )
                        )
                        self.register(attr, name=attr_name)
                        if is_new:
                            logger.info(f"  [OK] 注册策略: {attr_name}")
                        else:
                            logger.debug(f"  [SKIP] 重复注册已跳过: {attr_name}")

            except Exception as e:
                logger.info(f"  [FAIL] 加载 {module_name} 失败: {e}")
    
    def run_strategy(self, strategy_name, stock_data_dict, realtime_caps: dict = None):
        """
        运行单个策略
        :param strategy_name: 策略名称
        :param stock_data_dict: {code: (name, df)} 格式的股票数据
        :param realtime_caps: 可选，{code: 市值(元)}，避免市值过滤静默失效
        :return: {strategy_name: [signals]} 格式的结果
        """
        if strategy_name not in self.strategies:
            return {}

        strategy = self.strategies[strategy_name]
        total_stocks = len(stock_data_dict)

        logger.info(f"\n执行策略: {strategy_name}")
        logger.info(f"  共 {total_stocks} 只股票待分析...")
        signals = []
        processed = 0

        for code, (name, df) in stock_data_dict.items():
            result = strategy.analyze_stock(code, name, df, realtime_caps=realtime_caps)
            if result:
                signals.append(result)
            
            processed += 1
            # 每100只股票显示一次进度
            if processed % 100 == 0 or processed == total_stocks:
                logger.info(f"  进度: [{processed}/{total_stocks}] 已分析 {processed} 只，选出 {len(signals)} 只...")
        
        logger.info(f"  [OK] 选股完成: 共 {len(signals)} 只股票符合策略")
        return {strategy_name: signals}
    
    def run_all(self, stock_data_dict, return_indicators=False, realtime_caps: dict = None):
        """
        运行所有策略
        :param stock_data_dict: {code: (name, df)} 格式的股票数据
        :param return_indicators: 是否返回计算了指标的数据
        :param realtime_caps: 可选，{code: 市值(元)}，避免市值过滤静默失效
        :return: {strategy_name: [signals]} 格式的结果，或 (results, indicators_dict)
        """
        results = {}
        indicators_dict = {}  # 存储计算了指标的数据
        total_stocks = len(stock_data_dict)

        for strategy_name, strategy in self.strategies.items():
            logger.info(f"\n执行策略: {strategy_name}")
            logger.info(f"  共 {total_stocks} 只股票待分析...")
            signals = []
            processed = 0

            for code, (name, df) in stock_data_dict.items():
                # 计算指标并保存
                if return_indicators:
                    df_with_indicators = strategy.calculate_indicators(df, realtime_caps)
                    indicators_dict[code] = df_with_indicators
                    result = strategy.select_stocks(df_with_indicators, name)
                    if result:
                        signals.append({
                            'code': code,
                            'name': name,
                            'signals': result
                        })
                else:
                    result = strategy.analyze_stock(code, name, df, realtime_caps=realtime_caps)
                    if result:
                        signals.append(result)
                
                processed += 1
                # 每100只股票显示一次进度
                if processed % 100 == 0 or processed == total_stocks:
                    logger.info(f"  进度: [{processed}/{total_stocks}] 已分析 {processed} 只，选出 {len(signals)} 只...")
            
            results[strategy_name] = signals
            logger.info(f"  [OK] 选股完成: 共 {len(signals)} 只股票符合策略")
        
        if return_indicators:
            return results, indicators_dict
        return results


    # ── AI 参数反馈 ────────────────────────────────
    PARAM_HINTS_FILE = Path("data/ai_param_hints.json")

    def load_ai_param_hints(self) -> list:
        """加载 AI 生成的参数调整建议。"""
        if not self.PARAM_HINTS_FILE.exists():
            return []
        try:
            return json.loads(self.PARAM_HINTS_FILE.read_text(encoding='utf-8'))
        except Exception:
            return []

    def print_param_hints(self):
        """打印 AI 参数建议供人工审核。"""
        hints = self.load_ai_param_hints()
        if not hints:
            return
        logger.info("\n" + "=" * 60)
        logger.info("🤖 AI 参数调整建议")
        logger.info("=" * 60)
        for h in hints:
            sev = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(h.get('severity', ''), '')
            logger.info(f"  {sev} [{h.get('param', '')}] {h.get('direction', '')}")
            logger.info(f"     {h.get('current_hint', '')}")

    def apply_param_hint(self, hint_index: int):
        """应用单条 AI 建议（人工确认后调用）。"""
        hints = self.load_ai_param_hints()
        if hint_index < 0 or hint_index >= len(hints):
            logger.info(f"无效索引: {hint_index}")
            return False
        hint = hints.pop(hint_index)
        # 写入 yaml（仅更新 strategy_params.yaml 中对应参数）
        self._update_yaml_param(hint['param'], hint.get('suggested_value'))
        self.PARAM_HINTS_FILE.write_text(
            json.dumps(hints, ensure_ascii=False, indent=2), encoding='utf-8')
        logger.info(f"✅ 已应用: {hint['param']}")
        return True

    def _update_yaml_param(self, param_path: str, value):
        """回写策略参数到 yaml。param_path 如 'BowlReboundStrategy.J_VAL'"""
        import yaml
        parts = param_path.split('.')
        if not self.params_file.exists():
            return
        with open(self.params_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}
        node = config
        for part in parts[:-1]:
            if part not in node:
                node[part] = {}
            node = node[part]
        if value is not None:
            node[parts[-1]] = value
        with open(self.params_file, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
        self.params = self._load_params()


# 全局注册器实例
_registry = None

def get_registry(params_file="config/strategy_params.yaml"):
    """获取全局策略注册器"""
    global _registry
    if _registry is None:
        _registry = StrategyRegistry(params_file)
    return _registry
