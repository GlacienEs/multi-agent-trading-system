"""
Abstract base class for all toolkits.

Each market mode (stocks, forex) implements this interface so that the rest of
the system (agents, graph) can depend on a stable contract regardless of which
toolkit is active.
"""
from abc import ABC, abstractmethod
from typing import List
from langchain_core.tools import BaseTool


class BaseToolkit(ABC):
    """Common interface for market-specific toolkits."""

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def get_price_data(self, symbol: str, start_date: str, end_date: str) -> str:
        """Return OHLCV price data as CSV."""

    @abstractmethod
    def get_technical_indicators(self, symbol: str, start_date: str, end_date: str) -> str:
        """Return technical indicators (MACD, RSI, Bollinger…) as CSV."""

    @abstractmethod
    def get_news(self, symbol: str, start_date: str, end_date: str) -> str:
        """Return recent news headlines and summaries."""

    @abstractmethod
    def get_sentiment(self, symbol: str, trade_date: str) -> str:
        """Return market sentiment from social/web sources."""

    @abstractmethod
    def get_fundamental_analysis(self, symbol: str, trade_date: str) -> str:
        """Return fundamental or macro analysis."""

    @abstractmethod
    def get_macro_context(self, trade_date: str) -> str:
        """Return broad macroeconomic context."""

    @property
    @abstractmethod
    def tools(self) -> List[BaseTool]:
        """Return the list of LangChain tools to bind to agents."""
