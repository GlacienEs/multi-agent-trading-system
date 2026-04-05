"""
Forex toolkit — tools for currency pair analysis (active trading mode).

Uses Yahoo Finance (pairs via EURUSD=X convention), Tavily for macro news and
economic calendars, and stockstats for technical indicators.

Forex-specific considerations baked in:
- Pairs are expressed as BASE/QUOTE (e.g. "EUR/USD") and converted to yfinance
  format automatically (e.g. "EURUSD=X").
- Macro context focuses on central bank decisions, interest rate differentials,
  and high-impact economic releases (NFP, CPI, PMI…).
- Timeframes are shorter (intraday to swing), so technical indicators use
  shorter look-back windows where relevant.
"""
from typing import Annotated, List

import pandas as pd
import yfinance as yf
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import BaseTool, tool
from stockstats import wrap as stockstats_wrap

from src.toolkit_base import BaseToolkit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_yf_symbol(pair: str) -> str:
    """Convert 'EUR/USD' → 'EURUSD=X' for Yahoo Finance."""
    return pair.replace("/", "") + "=X"


def _currencies(pair: str):
    """Return (base, quote) from 'EUR/USD'."""
    parts = pair.replace("=X", "").split("/")
    if len(parts) == 2:
        return parts[0].upper(), parts[1].upper()
    # Handle compact format like 'EURUSD'
    return pair[:3].upper(), pair[3:6].upper()


def _tavily():
    return TavilySearchResults(max_results=3)


# ---------------------------------------------------------------------------
# Tool functions
# ---------------------------------------------------------------------------

@tool
def forex_get_price_data(
    pair: Annotated[str, "Currency pair in BASE/QUOTE format, e.g. EUR/USD"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Retrieve OHLCV price data for a forex pair from Yahoo Finance."""
    try:
        symbol = _to_yf_symbol(pair)
        ticker = yf.Ticker(symbol)
        data = ticker.history(start=start_date, end=end_date)
        if data.empty:
            return f"No data found for pair '{pair}' ({symbol}) between {start_date} and {end_date}"
        return data.to_csv()
    except Exception as e:
        return f"Error fetching forex price data: {e}"


@tool
def forex_get_technical_indicators(
    pair: Annotated[str, "Currency pair in BASE/QUOTE format, e.g. EUR/USD"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Retrieve technical indicators for a forex pair (MACD, RSI, Bollinger Bands, SMAs)."""
    try:
        symbol = _to_yf_symbol(pair)
        df = yf.download(symbol, start=start_date, end=end_date, progress=False)
        if df.empty:
            return "No data to calculate indicators."
        stock_df = stockstats_wrap(df)
        indicators = stock_df[
            ["macd", "rsi_14", "boll", "boll_ub", "boll_lb", "close_14_sma", "close_50_sma"]
        ]
        return indicators.tail().to_csv()
    except Exception as e:
        return f"Error calculating forex technical indicators: {e}"


@tool
def forex_get_central_bank_news(
    pair: Annotated[str, "Currency pair in BASE/QUOTE format, e.g. EUR/USD"],
    trade_date: Annotated[str, "Reference date in yyyy-mm-dd format"],
) -> str:
    """Search for recent central bank statements and decisions for the currencies in the pair."""
    try:
        base, quote = _currencies(pair)
        query = (
            f"central bank decision interest rate statement {base} {quote} "
            f"monetary policy around {trade_date}"
        )
        return _tavily().invoke({"query": query})
    except Exception as e:
        return f"Error fetching central bank news: {e}"


@tool
def forex_get_economic_calendar(
    trade_date: Annotated[str, "Reference date in yyyy-mm-dd format"],
) -> str:
    """Search for high-impact economic releases near the trade date (NFP, CPI, PMI, GDP…)."""
    try:
        query = (
            f"economic calendar high impact events NFP CPI PMI GDP "
            f"interest rate decision around {trade_date}"
        )
        return _tavily().invoke({"query": query})
    except Exception as e:
        return f"Error fetching economic calendar: {e}"


@tool
def forex_get_sentiment(
    pair: Annotated[str, "Currency pair in BASE/QUOTE format, e.g. EUR/USD"],
    trade_date: Annotated[str, "Reference date in yyyy-mm-dd format"],
) -> str:
    """Search for trader sentiment and positioning for a forex pair (COT data, retail sentiment)."""
    try:
        query = (
            f"forex trader sentiment COT positioning retail sentiment "
            f"{pair} currency around {trade_date}"
        )
        return _tavily().invoke({"query": query})
    except Exception as e:
        return f"Error fetching forex sentiment: {e}"


@tool
def forex_get_macro_analysis(
    pair: Annotated[str, "Currency pair in BASE/QUOTE format, e.g. EUR/USD"],
    trade_date: Annotated[str, "Reference date in yyyy-mm-dd format"],
) -> str:
    """Search for macroeconomic analysis and interest rate differential commentary."""
    try:
        base, quote = _currencies(pair)
        query = (
            f"macroeconomic analysis interest rate differential {base} vs {quote} "
            f"forex outlook around {trade_date}"
        )
        return _tavily().invoke({"query": query})
    except Exception as e:
        return f"Error fetching macro analysis: {e}"


@tool
def forex_get_macro_context(
    trade_date: Annotated[str, "Reference date in yyyy-mm-dd format"],
) -> str:
    """Search for global macro context: risk-on/risk-off, USD strength, geopolitical events."""
    try:
        query = (
            f"global macro context risk sentiment USD strength geopolitical "
            f"forex market outlook on {trade_date}"
        )
        return _tavily().invoke({"query": query})
    except Exception as e:
        return f"Error fetching macro context: {e}"


# ---------------------------------------------------------------------------
# Toolkit class
# ---------------------------------------------------------------------------

class ForexToolkit(BaseToolkit):
    """Toolkit for forex (currency pair) active trading."""

    ANALYST_TOOLS = [
        forex_get_price_data,
        forex_get_technical_indicators,
        forex_get_central_bank_news,
        forex_get_economic_calendar,
        forex_get_sentiment,
        forex_get_macro_analysis,
        forex_get_macro_context,
    ]

    ANALYST_DESCRIPTIONS = {
        "Market Analyst": (
            "You are a Forex Market Analyst. Analyze price action and technical indicators "
            "for the currency pair. Pay attention to support/resistance levels, trend direction, "
            "and momentum indicators. Consider the 24-hour nature of the forex market and "
            "relevant trading sessions (London, New York, Tokyo)."
        ),
        "Social Analyst": (
            "You are a Forex Sentiment Analyst. Assess retail trader positioning, COT data, "
            "and market sentiment for the currency pair. Identify potential contrarian signals."
        ),
        "News Analyst": (
            "You are a Forex News Analyst. Identify upcoming and recent high-impact economic "
            "releases (NFP, CPI, PMI, GDP), central bank decisions, and geopolitical events "
            "that could move the currency pair."
        ),
        "Fundamentals Analyst": (
            "You are a Forex Macro Analyst. Evaluate the macroeconomic fundamentals: "
            "interest rate differentials, inflation trends, and central bank policy divergence "
            "between the base and quote currency countries."
        ),
    }

    ANALYST_TOOL_MAPPING = {
        "Market Analyst": [forex_get_price_data, forex_get_technical_indicators],
        "Social Analyst": [forex_get_sentiment],
        "News Analyst": [forex_get_central_bank_news, forex_get_economic_calendar],
        "Fundamentals Analyst": [forex_get_macro_analysis, forex_get_macro_context],
    }

    @property
    def tools(self) -> List[BaseTool]:
        return self.ANALYST_TOOLS

    def get_price_data(self, symbol, start_date, end_date):
        return forex_get_price_data.invoke(
            {"pair": symbol, "start_date": start_date, "end_date": end_date}
        )

    def get_technical_indicators(self, symbol, start_date, end_date):
        return forex_get_technical_indicators.invoke(
            {"pair": symbol, "start_date": start_date, "end_date": end_date}
        )

    def get_news(self, symbol, start_date, end_date):
        return forex_get_central_bank_news.invoke(
            {"pair": symbol, "trade_date": end_date}
        )

    def get_sentiment(self, symbol, trade_date):
        return forex_get_sentiment.invoke({"pair": symbol, "trade_date": trade_date})

    def get_fundamental_analysis(self, symbol, trade_date):
        return forex_get_macro_analysis.invoke({"pair": symbol, "trade_date": trade_date})

    def get_macro_context(self, trade_date):
        return forex_get_macro_context.invoke({"trade_date": trade_date})
