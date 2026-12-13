"""
A-Share Data Sources Module
============================
Multi-layer data integration for the quant selector system.

Six layers (mirroring a-stock-data V2.1):
  Layer 1: 行情 — MarketDataSource (mootdx + 腾讯财经)
  Layer 2: 研报 — ResearchDataSource (东财 reportapi + iwencai)
  Layer 3: 新闻 — NewsDataSource (akshare)
  Layer 4: 基础数据 — FundamentalsDataSource (mootdx finance/F10)
  Layer 5: 公告 — AnnouncementsDataSource (巨潮 cninfo)
  Layer 6: 信号 — SignalDataSource (同花顺/北向/百度/龙虎榜/解禁/行业)

Usage:
    from data_sources import get_signal_service, get_market_service

    signals = get_signal_service()
    hot = signals.get_hot_stocks()

    market = get_market_service()
    macd = market.get_index_macd("999999")
"""

from .base import BaseDataSource
from .cache_manager import SignalCacheManager
from .market import MarketDataSource
from .signals import SignalDataSource
from .research import ResearchDataSource
from .news import NewsDataSource
from .fundamentals import FundamentalsDataSource
from .announcements import AnnouncementsDataSource
from .context import DataContext


def get_signal_service(cache_dir: str = "data/signal_cache") -> SignalDataSource:
    """Factory for SignalDataSource — the most commonly used layer."""
    return SignalDataSource(cache_dir=cache_dir)


def get_market_service(cache_dir: str = "data/signal_cache") -> MarketDataSource:
    """Factory for MarketDataSource — index data & real-time quotes."""
    return MarketDataSource(cache_dir=cache_dir)


def get_research_service(cache_dir: str = "data/signal_cache") -> ResearchDataSource:
    return ResearchDataSource(cache_dir=cache_dir)


def get_news_service(cache_dir: str = "data/signal_cache") -> NewsDataSource:
    return NewsDataSource(cache_dir=cache_dir)


def get_fundamentals_service(cache_dir: str = "data/signal_cache") -> FundamentalsDataSource:
    return FundamentalsDataSource(cache_dir=cache_dir)


def get_announcements_service(cache_dir: str = "data/signal_cache") -> AnnouncementsDataSource:
    return AnnouncementsDataSource(cache_dir=cache_dir)


__all__ = [
    "BaseDataSource", "DataContext",
    "SignalCacheManager",
    "MarketDataSource", "get_market_service",
    "ResearchDataSource", "get_research_service",
    "NewsDataSource", "get_news_service",
    "FundamentalsDataSource", "get_fundamentals_service",
    "AnnouncementsDataSource", "get_announcements_service",
    "SignalDataSource", "get_signal_service",
]
