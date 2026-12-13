"""跨模块接缝的结构契约（typing.Protocol）。

只描述"一个实现必须长什么样"，不规定内部行为，也不做任何包装：
现有类只要方法齐全就自动满足契约，`isinstance` 可运行时校验。
行为口径仍由原实现决定（成交与费用见 utils/execution_policy.py）。

新增实现时不需要继承这些类，签名对齐即可。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class BarStore(Protocol):
    """日线仓库：本地读取。现有实现 utils.csv_manager.CSVManager。"""

    def read_stock(self, stock_code: str) -> Any:
        """返回单只股票的日线 DataFrame；不存在时返回空 DataFrame。"""

    def list_all_stocks(self) -> list[str]:
        """返回仓库内全部 6 位 A 股代码。"""

    def stock_exists(self, stock_code: str) -> bool:
        """判断某只股票是否已有本地数据。"""


@runtime_checkable
class BarProvider(Protocol):
    """日线取数器：全量初始化 + 每日增量。

    现有实现：utils.tdx_fetcher.TdxFetcher（协议直连）、
    utils.akshare_fetcher.AKShareFetcher（网络抓取）。
    两者公开方法一致，可互换。
    """

    def get_all_stock_codes(self, max_retries: int = 3) -> Any:
        """拉取全市场代码表。"""

    def fetch_stock_history(self, stock_code: str, years: int = 6) -> Any:
        """拉取单只股票的历史日线。"""

    def fetch_stock_update(self, stock_code: str, days: int = 10) -> Any:
        """拉取单只股票最近 N 天的增量日线。"""

    def init_full_data(self, max_stocks: int | None = None,
                       skip_failed: bool = True) -> Any:
        """首次全量抓取。"""

    def daily_update(self, max_stocks: int | None = None) -> Any:
        """每日增量更新。"""


@runtime_checkable
class QuoteProvider(Protocol):
    """指数与实时报价。现有实现 data_sources.market.MarketDataSource。"""

    def get_index_kline(self, code: str = "999999", count: int = 250) -> Any:
        """指数日线。"""

    def get_tencent_quotes(self, codes: list, wait_time: float | None = None) -> dict:
        """批量实时报价。"""

    def get_market_overview(self) -> dict:
        """市场概览。"""


@runtime_checkable
class SignalProvider(Protocol):
    """情绪与资金信号。现有实现 data_sources.signals.SignalDataSource。"""

    def get_hot_stocks(self, date: str | None = None, use_cache: bool = True) -> Any:
        """热股榜。"""

    def get_northbound_flow(self) -> dict:
        """北向资金当日流向。"""

    def get_industry_comparison(self, top_n: int = 20, use_cache: bool = True) -> dict:
        """行业对比。"""

    def build_signal_matrix(self, candidate_codes: list, **kwargs) -> Any:
        """把多路信号折成候选股打分矩阵。"""


@runtime_checkable
class LLMProvider(Protocol):
    """大模型调用。现有实现 utils.llm_client.LLMClient。"""

    @property
    def provider(self) -> str:
        """local / deepseek / openai。"""

    @property
    def model(self) -> str:
        """当前模型名。"""

    @property
    def available(self) -> bool:
        """是否具备调用条件（key / 端点）。"""

    def ping(self, timeout: int = 10) -> bool:
        """健康检查。"""

    def chat(self, messages: Any, **kwargs) -> Any:
        """对话补全。"""

    def chat_json(self, messages: Any, **kwargs) -> Any:
        """要求 JSON 输出并解析。"""


@runtime_checkable
class Notifier(Protocol):
    """通知通道。现有实现 DingTalkNotifier / WeChatNotifier（后者继承前者）。"""

    def send_text(self, content: str) -> bool:
        """发纯文本。"""

    def send_markdown(self, title: str, content: str) -> bool:
        """发 markdown。"""

    def send_image(self, image_path: str, title: str = "K线图") -> bool:
        """发图片。"""


@runtime_checkable
class ExecutionModel(Protocol):
    """成交与费用口径。现有实现 core.execution.ExecutionPolicy（委托 utils.execution_policy）。"""

    def market_rows(self, df: Any, today: Any) -> Any:
        """取当日与上一完成日的行情行。"""

    def can_fill(self, code: str, current: Any, previous: Any, side: str,
                 entry_date: Any = None, date: Any = None) -> bool:
        """涨跌停 / 停牌 / T+1 可成交判断。"""

    def slippage_rate(self, previous: Any, fallback: float = 0.002) -> float:
        """按前一日振幅估滑点。"""

    def exit_decision(self, strategy: Any, entry_price: float, previous: Any,
                      open_price: float, held_days: int, hold_days: int = 20,
                      take_profit: float = .15, stop_loss: float = -.05,
                      dynamic: bool = True, b1_confirmed: bool = False) -> Any:
        """离场判定，返回 (原因, 是否半仓)。"""

    def sell_date_allowed(self, entry_date: Any, exit_date: Any) -> bool:
        """T+1 卖出限制。"""

    def commission(self, amount: float, rate: float = 0.0003) -> float:
        """佣金。"""

    def stamp_tax_rate(self, date: Any, override: float | None = None) -> float:
        """按日期切换的印花税。"""


@runtime_checkable
class ArchiveSink(Protocol):
    """归档落盘。现有实现 core.archive.FileArchive。"""

    def new_dir(self, name: str, *, exist_ok: bool = False) -> Path:
        """建归档子目录。"""

    def write_text(self, path: str | Path, text: str) -> Path:
        """原子写文本。"""

    def write_json(self, path: str | Path, payload: Any, *,
                   indent: int | None = None, default: Any = str) -> Path:
        """原子写 JSON。"""


# 组名 → 契约。用于 `python -m core list` 展示与文档校验。
CONTRACTS: dict[str, type] = {
    "store": BarStore,
    "bars": BarProvider,
    "quotes": QuoteProvider,
    "signals": SignalProvider,
    "llm": LLMProvider,
    "notifier": Notifier,
    "execution": ExecutionModel,
    "archive": ArchiveSink,
}

__all__ = [
    "BarStore", "BarProvider", "QuoteProvider", "SignalProvider",
    "LLMProvider", "Notifier", "ExecutionModel", "ArchiveSink", "CONTRACTS",
]
