"""
配置校验 — 启动时 fail fast，列出所有配置问题。

用法:
    from utils.config_validator import validate_main_config, validate_strategy_params
    validate_main_config(config_dict)       # config.yaml
    validate_strategy_params(params_dict)   # strategy_params.yaml
"""


class ConfigValidationError(Exception):
    """配置校验失败，包含所有错误的明细"""
    def __init__(self, errors, file_name):
        self.errors = errors
        self.file_name = file_name
        msg = f"\n配置校验失败 ({file_name}):\n"
        for e in errors:
            msg += f"  - {e}\n"
        msg += f"\n请在 config/ 目录下修复以上 {len(errors)} 个问题后重新运行。"
        super().__init__(msg)


def _check_required(data, schema, prefix=""):
    errors = []
    for key in schema.get('required', []):
        p = f"{prefix}.{key}" if prefix else key
        if key not in data:
            errors.append(f"缺少必需配置项: {p}")
    return errors


def _check_types(data, schema, prefix=""):
    errors = []
    for key, expected in schema.get('types', {}).items():
        if key not in data:
            continue
        p = f"{prefix}.{key}" if prefix else key
        types = expected if isinstance(expected, tuple) else (expected,)
        actual = data[key]
        if not isinstance(actual, types):
            type_names = " | ".join(t.__name__ for t in types)
            errors.append(f"类型错误: {p} 期望 {type_names}, 实际为 {type(actual).__name__}")
    return errors


def _check_choices(data, schema, prefix=""):
    errors = []
    for key, allowed in schema.get('choices', {}).items():
        if key not in data:
            continue
        p = f"{prefix}.{key}" if prefix else key
        if data[key] not in allowed:
            errors.append(f"非法值: {p}='{data[key]}', 允许: {', '.join(allowed)}")
    return errors


def _check_nested(data, schema, prefix=""):
    errors = []
    for key, sub_schema in schema.get('nested', {}).items():
        if key not in data or data[key] is None:
            continue
        p = f"{prefix}.{key}" if prefix else key
        if not isinstance(data[key], dict):
            errors.append(f"类型错误: {p} 期望 dict, 实际为 {type(data[key]).__name__}")
            continue
        errors.extend(_validate(data[key], sub_schema, p))
    return errors


def _validate(data, schema, prefix=""):
    return (
        _check_required(data, schema, prefix)
        + _check_types(data, schema, prefix)
        + _check_choices(data, schema, prefix)
        + _check_nested(data, schema, prefix)
    )


# ═══════════════════════════════════════════════════════════════
# Schema: config/config.yaml
# ═══════════════════════════════════════════════════════════════

MAIN_CONFIG_SCHEMA = {
    'required': ['data_dir', 'data_source'],
    'types': {
        'data_dir': str,
        'data_source': str,
        'dingtalk': dict,
        'schedule': dict,
        'update': dict,
        'data_sources': dict,
    },
    'choices': {
        'data_source': ['tdx', 'akshare'],
    },
    'nested': {
        'dingtalk': {
            'required': ['webhook_url', 'secret'],
            'types': {'webhook_url': str, 'secret': str},
        },
        'schedule': {
            'required': ['time'],
            'types': {'time': str},
        },
        'update': {
            'types': {'lookback_days': int, 'skip_failed': bool},
        },
        'data_sources': {
            'types': {'enabled': bool},
            'nested': {
                'signal_boost': {
                    'types': {
                        'hot_stock_weight': (int, float),
                        'northbound_buy_weight': (int, float),
                        'northbound_sell_weight': (int, float),
                        'fund_inflow_weight': (int, float),
                        'dragon_tiger_weight': (int, float),
                        'lockup_penalty': (int, float),
                    },
                },
            },
        },
    },
}


def validate_main_config(config: dict):
    """校验 config.yaml。有问题抛出 ConfigValidationError。"""
    errors = _validate(config, MAIN_CONFIG_SCHEMA)
    if errors:
        raise ConfigValidationError(errors, "config/config.yaml")


# ═══════════════════════════════════════════════════════════════
# Schema: config/strategy_params.yaml
# ═══════════════════════════════════════════════════════════════

STRATEGY_PARAMS_SCHEMA = {
    'required': ['BowlReboundStrategy', 'BrickChartStrategy'],
    'types': {
        'BowlReboundStrategy': dict,
        'BrickChartStrategy': dict,
        'SingleNeedleStrategy': dict,
        'LowVolDividendStrategy': dict,
        'B1PatternMatch': dict,
    },
    'nested': {
        'BowlReboundStrategy': {
            'required': ['CAP', 'J_VAL', 'M', 'N'],
            'types': {'CAP': (int, float), 'J_VAL': (int, float), 'M': int, 'N': (int, float)},
        },
        'BrickChartStrategy': {
            'required': ['min_red_days'],
            'types': {'min_red_days': int},
        },
    },
}


def validate_strategy_params(params: dict):
    """校验 strategy_params.yaml。有问题抛出 ConfigValidationError。"""
    errors = _validate(params, STRATEGY_PARAMS_SCHEMA)
    if errors:
        raise ConfigValidationError(errors, "config/strategy_params.yaml")
