"""内置实现登记表 — 现有模块在这里对上 core 的六组契约。

只登记，不改写：每一项都指向原有类或原有工厂，行为与直接 import 完全一致。
新增数据源 / 模型 / 通知通道时，在文件末尾追加一条 register 即可。
"""
from __future__ import annotations

from core.registry import register


# ----------------------------------------------------------------------
# 日线仓库（读）
# ----------------------------------------------------------------------
register(
    "store", "csv", "utils.csv_manager:CSVManager",
    description="本地 CSV 日线仓库，按代码前两位分目录，写入前做同日 OHLCV 冲突校验",
)


# ----------------------------------------------------------------------
# 日线取数（写）
# ----------------------------------------------------------------------
register(
    "bars", "tdx", "utils.tdx_fetcher:TdxFetcher",
    description="通达信协议直连（mootdx），多路 HTTP 兜底",
)
register(
    "bars", "akshare", "utils.akshare_fetcher:AKShareFetcher",
    description="AKShare 网络抓取",
)


# ----------------------------------------------------------------------
# 指数与实时报价
# ----------------------------------------------------------------------
register(
    "quotes", "mootdx", "data_sources.market:MarketDataSource",
    description="指数 K 线 / 腾讯批量报价 / 市场概览",
)


# ----------------------------------------------------------------------
# 情绪与资金信号
# ----------------------------------------------------------------------
register(
    "signals", "default", "data_sources.signals:SignalDataSource",
    aliases=("ths",),
    description="同花顺热股、北向、行业对比、龙虎榜、解禁（带 TTL 缓存）",
)


# ----------------------------------------------------------------------
# 大模型
# ----------------------------------------------------------------------
register(
    "llm", "default", "utils.llm_client:LLMClient",
    aliases=("local", "deepseek", "openai"),
    description="统一 chat / chat_json / ping；provider 由创建参数决定",
)


# ----------------------------------------------------------------------
# 通知通道
# ----------------------------------------------------------------------
def _build_notifier(config=None, channel=None, **_kwargs):
    """统一走 utils.wechat_notifier.build_notifier，保留原通道选择逻辑。"""
    from utils.wechat_notifier import build_notifier

    return build_notifier(config or {}, channel=channel)


register(
    "notifier", "wechat", _build_notifier,
    description="微信 ClawBot 子进程桥（默认通道）",
)
register(
    "notifier", "dingtalk", _build_notifier,
    aliases=("ding",),
    description="钉钉机器人（webhook + 加签）",
)


# ----------------------------------------------------------------------
# 成交与费用口径
# ----------------------------------------------------------------------
register(
    "execution", "cn_a_share", "core.execution:ExecutionPolicy",
    aliases=("policy", "default"),
    description="A 股口径：T+1、涨跌停不可成交、印花税、滑点（委托 utils.execution_policy）",
)


# ----------------------------------------------------------------------
# 归档
# ----------------------------------------------------------------------
register(
    "archive", "files", "core.archive:FileArchive",
    description="本地文件归档，临时文件 + os.replace 原子落盘",
)


# ----------------------------------------------------------------------
# 回测引擎
# ----------------------------------------------------------------------
register(
    "engine", "event", "backtest.engine_factory:create_engine",
    aliases=("default", "backtest"),
    description="事件驱动回测引擎（engine_factory 统一参数）",
)
register(
    "engine", "amv", "core.engines:_create_amv",
    description="0AMV 择时叠加引擎（继承事件引擎）",
)
